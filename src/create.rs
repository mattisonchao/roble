// Copyright 2026 Matteo Merli <matteo.merli@gmail.com>
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! A database where there was none: the other half of `crate::destroy`
//! (§6, §11).
//!
//! Oxia places a shard on a node and opens its store, and the same call does
//! it whether the shard has been there all along or arrived a moment ago —
//! `newKVPebble` builds a path and hands it to `pebble.Open`, which creates
//! what it does not find. So the decision belongs where Pebble puts it,
//! inside the open, behind [`crate::Options::create_if_missing`]: a caller
//! that cannot tell the two apart should not have to.
//!
//! **What a database is, at its smallest.** An
//! [`open`](crate::open::open_with) refuses a directory with no
//! `marker.manifest.*`, and the whole of this module is writing the least
//! that marker can truthfully name:
//!
//! 1. `MANIFEST-000001`, holding one version edit that describes a version
//!    with no tables in it. The same edit a rotation writes
//!    (`crate::rotate::snapshot_edit`), of a version set with nothing in it,
//!    so a created MANIFEST and a rotated one are the same claim made about
//!    different contents.
//! 2. `000002.log`, empty. See below — this is the one file whose presence
//!    takes some arguing.
//! 3. `marker.manifest.000001.MANIFEST-000001`, and
//!    `marker.format-version.000001.016`. Iteration one for both, as
//!    `crate::checkpoint`'s are, because a directory with no markers has
//!    nothing for them to supersede.
//!
//! Pebble's own creation reaches almost the same place from further away: it
//! creates the database at `FormatMinSupported` and then upgrades it to the
//! version asked for, which is why every fixture in `tests/golden` carries
//! `marker.format-version.000003.016` — iteration three, after two upgrade
//! steps. roble writes the pin at iteration one instead. Pebble reads either,
//! because a marker's iteration says only which of several is current, and
//! `compat/wal-replay --checkpoint` has been making that claim about a
//! roble-written iteration one since M4.
//!
//! **Why an empty log.** With the WAL on, a write has to go to a log or it
//! is not acknowledged (`crate::open`). An open that finds no log to resume
//! creates one, as Pebble's does — a Pebble killed in its own open can leave
//! such a directory — but writing it here as well means the created
//! directory is complete the moment this returns rather than once something
//! has opened it.
//!
//! So the edit says the minimum unflushed log is 2, and log 2 is there and
//! holds nothing. Those agree: a log that holds nothing has nothing to
//! replay, which is what `crate::checkpoint` says from the other direction
//! about a log it does not hold at all. The next file number is 3, so the
//! first flush numbers its table past the log rather than beside it.
//!
//! **The directory's own name is made durable too** ([`make_dir`]), before
//! anything is written in it. Syncing the directory makes the names in it
//! durable, not its own, and a power loss that takes that takes the whole
//! database, however old it is and whatever it synced since.

use std::io;
use std::path::Path;

use roble_format::files::{
    self, FORMAT_VERSION_PIN, FileType, MARKER_FORMAT_VERSION, MARKER_MANIFEST,
};
use roble_format::record::RecordWriter;

use crate::buf::WriteBuf;
use crate::env::{Disk, Fs};
use crate::error::{Error, Result};
use crate::version::{BYTEWISE_COMPARER, Version, VersionSet};

/// The MANIFEST a creation writes, and the log it names as unflushed.
///
/// Pebble's numbering, which every fixture in `tests/golden` shows: the
/// MANIFEST takes file number one, the first log takes two.
const MANIFEST_NUM: u64 = 1;
const LOG_NUM: u64 = 2;

/// Creates `dir` with its missing parents, and makes their names durable, as
/// Pebble's `mkdirAllAndSyncParents` does.
///
/// The name of the closest directory that is there already is synced as well,
/// `dir`'s own when it is the one, because whoever made it may have died
/// before syncing that.
///
/// Unlike Pebble's, it makes one level at a time, and makes its name durable
/// before it makes the next. A call that stops then leaves at most one name
/// that is not durable, that of the deepest directory, which is the one the
/// next call syncs first. Made all at once, a stop would leave the levels
/// above it for no later call to sync.
pub(crate) async fn make_dir<F: Fs>(fs: &F, dir: &Path) -> Result<()> {
    // The levels to make, the deepest first, each with the directory that
    // holds its name: up to the closest one that is there already.
    let mut missing = Vec::new();
    let mut at = dir;
    // "." is where a relative path starts: it is there, and no path names it.
    while at != Path::new(".")
        && let Some(parent) = at.parent()
    {
        // The parent of a bare name is "", which no file system opens.
        let parent = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        match fs.list(at).await {
            Ok(_) => {
                fs.sync_dir(parent).await?;
                break;
            }
            Err(Error::Io(e)) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        missing.push((at, parent));
        at = parent;
    }
    for (level, parent) in missing.into_iter().rev() {
        fs.mkdir_all(level).await?;
        fs.sync_dir(parent).await?;
    }
    Ok(())
}

/// Writes an empty database into `dir`, whose listing is `names`.
///
/// Refuses a directory holding any `marker.` file, unless it is the remains
/// of a creation that did not finish. Two markers are what this is about to
/// write, so one already there means either a database whose manifest marker
/// is missing — which this would be overwriting — or a creation that
/// stopped between its two markers. That one is finished rather than
/// refused: a refusal would leave a directory that neither `open` nor this
/// will ever touch again, where the database it was meant to be holds
/// nothing anyone wrote ([`unfinished`]).
///
/// Refuses one with no marker too if it holds a table, or a log that is not
/// empty: a database that lost both. A creation would empty its log 2, and the
/// open would sweep its tables.
pub(crate) async fn create<F: Fs>(fs: &F, dir: &Path, names: &[String]) -> Result<()> {
    if let Some(marker) = names.iter().find(|n| n.starts_with("marker."))
        && !unfinished(fs, dir, names).await?
    {
        return Err(Error::Unsupported(format!(
            "will not create a database in {}: it already holds {marker}",
            dir.display()
        )));
    }

    let unmarked = !names.iter().any(|n| n.starts_with("marker."));
    if unmarked {
        for name in names {
            let holds_data = match files::parse_filename(name).map(|p| p.file_type) {
                Some(FileType::Table) => true,
                Some(FileType::Log) => !is_empty(fs, &dir.join(name)).await?,
                _ => false,
            };
            if holds_data {
                return Err(Error::Unsupported(format!(
                    "will not create a database in {}: it holds {name} and no marker.* file, so it \
                     may be a database that lost its markers; none of its files was changed",
                    dir.display()
                )));
            }
        }
    }

    // A MANIFEST that no marker names, beside no marker at all, is what a
    // destroy leaves when it stops once its own marker is gone
    // (`crate::destroy`). It goes before anything is written here, and
    // durably before either marker can be: were this creation to stop between
    // its two markers with that file still there, the next open would find a
    // database file no creation writes and refuse the directory for good
    // ([`unfinished`]). Nothing is lost that was not about to be, since the
    // sweep that ends a creating open removes such a file anyway. The
    // creation's own MANIFEST is left to be written over, as it always was.
    if unmarked {
        let own = files::manifest_filename(MANIFEST_NUM);
        let mut removed = false;
        for name in names.iter().filter(|n| **n != own) {
            if files::parse_filename(name).is_some_and(|p| p.file_type == FileType::Manifest) {
                fs.remove(&dir.join(name)).await?;
                removed = true;
            }
        }
        if removed {
            fs.sync_dir(dir).await?;
        }
    }

    // A version set with nothing in it, described by the edit a rotation
    // would write about it. Building it this way rather than filling a
    // `VersionEdit` in by hand is the point: whatever a rotation has to say
    // about a version, a creation says about the empty one.
    let versions = VersionSet {
        comparer_name: BYTEWISE_COMPARER.to_string(),
        // Pebble's own creation writes 0 here, because it writes the MANIFEST
        // before the WAL manager has made a log to name; both values behave
        // identically, since a replay takes every log at or above this one
        // and the only log there is is 2. So a mutation either way survives —
        // stated rather than tested (§12). This one is the true statement:
        // log 2 is there, and it is the oldest whose records no table holds.
        min_unflushed_log_num: LOG_NUM,
        next_file_num: LOG_NUM + 1,
        // Nothing has been committed, so nothing has been numbered. Writing 9
        // instead would reach the same place — an open adds one and would
        // land on Pebble's floor without clamping — and that mutation
        // survives too, for the reason the clamp exists: where the first key
        // is numbered is a rule about opening a database, not a fact about
        // this one, so it belongs in `crate::open` and not in these bytes.
        last_seq_num: 0,
        version: std::rc::Rc::new(Version::new()),
    };
    let manifest = write_manifest(fs, dir, MANIFEST_NUM, &versions).await?;

    // Empty, and created rather than left for the open to find missing: see
    // the module's documentation.
    write_file(fs, &dir.join(files::log_filename(LOG_NUM)), &[]).await?;

    // The manifest marker last of the two, so that the moment the directory
    // reads as a database is the moment every file it names is already in
    // it: `move_marker` syncs the directory as it goes, and an `open` that
    // raced this one would find no marker at all rather than one naming a
    // MANIFEST whose own bytes had not landed.
    crate::rotate::move_marker(
        fs,
        dir,
        MARKER_FORMAT_VERSION,
        1,
        &files::format_version_value(FORMAT_VERSION_PIN),
    )
    .await?;
    crate::rotate::move_marker(fs, dir, MARKER_MANIFEST, 1, &manifest).await?;
    Ok(())
}

/// Writes MANIFEST `num`, holding one edit that describes `versions`, and
/// returns its name. The name is not durable yet.
pub(crate) async fn write_manifest<F: Fs>(
    fs: &F,
    dir: &Path,
    num: u64,
    versions: &VersionSet,
) -> Result<String> {
    let edit = crate::rotate::snapshot_edit(versions, versions.next_file_num);
    let manifest = files::manifest_filename(num);
    let mut writer = RecordWriter::legacy();
    writer.write_record(&edit.encode())?;
    write_file(fs, &dir.join(&manifest), writer.as_bytes()).await?;
    Ok(manifest)
}

/// Whether the database files in `names` are what a creation that stopped
/// before its manifest marker leaves, and nothing else.
///
/// Only this creation's own files, by name — no table, no other log or
/// MANIFEST, and the format marker at the iteration and value written above
/// — and the log empty. A database that lost its manifest marker after a
/// write reached the log has the same names, and the empty log is what
/// tells the two apart: writing over that log would discard an acknowledged
/// write. Anything a database grows beyond this, a table or a second log,
/// is a name a creation never writes. Everything here is rewritten whole, so
/// what the leftovers hold beyond their names does not matter.
///
/// A file no database owns ([`files::is_database_file`]) decides nothing: a caller
/// may keep one of its own in the directory, as Oxia does, and a creation
/// writes over none of them.
async fn unfinished<F: Fs>(fs: &F, dir: &Path, names: &[String]) -> Result<bool> {
    let log = files::log_filename(LOG_NUM);
    let own = [
        "LOCK".to_string(),
        files::manifest_filename(MANIFEST_NUM),
        log.clone(),
        files::marker_filename(
            MARKER_FORMAT_VERSION,
            1,
            &files::format_version_value(FORMAT_VERSION_PIN),
        ),
    ];
    if names
        .iter()
        .any(|n| files::is_database_file(n) && !own.contains(n))
    {
        return Ok(false);
    }
    Ok(!names.contains(&log) || is_empty(fs, &dir.join(&log)).await?)
}

async fn is_empty<F: Fs>(fs: &F, path: &Path) -> Result<bool> {
    let disk = fs.open(path, crate::env::Access::ReadOnly).await?;
    let len = disk.len().await;
    disk.close().await?;
    Ok(len? == 0)
}

/// Writes `bytes` to a new file and makes both the bytes and the name
/// durable.
async fn write_file<F: Fs>(fs: &F, path: &Path, bytes: &[u8]) -> Result<()> {
    let disk = fs.create(path).await?;
    if !bytes.is_empty() {
        let (result, _) = disk
            .write(WriteBuf::new(bytes.to_vec()), 0, Default::default())
            .await;
        result?;
    }
    disk.sync(Default::default()).await?;
    disk.close().await?;
    Ok(())
}
