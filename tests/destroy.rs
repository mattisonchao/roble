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

//! Removing a database.
//!
//! The thing worth testing is not that files go — one `remove` per name does
//! that — but what is left afterwards: nothing that a later open would try to
//! replay, no reader still holding bytes the filesystem could reclaim, and no
//! table written by a flush nobody asked for.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::task::{Context, Waker};

use roble::sim::{SimEnv, SimFs};
use roble::{Caches, Comparison, Disk, Fs, Options, WriteBuf};
use roble::{DEFAULT_BLOCK_BYTES, DEFAULT_OPEN_TABLES};
use roble_format::batch::Batch;

async fn load(name: &str) -> (SimEnv, PathBuf) {
    let src = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(name);
    let env = SimEnv::new();
    let dir = PathBuf::from("/db");
    let fs: &SimFs = env.sim();
    fs.mkdir_all(&dir).await.expect("mkdir");
    for entry in std::fs::read_dir(&src).expect("read fixture") {
        let entry = entry.expect("entry");
        let bytes = std::fs::read(entry.path()).expect("read file");
        let disk = fs
            .create(&dir.join(entry.file_name()))
            .await
            .expect("create");
        let (result, _) = disk.write(WriteBuf::new(bytes), 0, ()).await;
        result.expect("write");
        disk.sync(()).await.expect("sync");
        disk.close().await.expect("close");
    }
    fs.sync_dir(&dir).await.expect("sync dir");
    (env, dir)
}

/// What the directory holds, sorted.
async fn listing(fs: &SimFs, dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs
        .list(dir)
        .await
        .expect("list")
        .iter()
        .map(|e| e.name.to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[compio::test]
async fn destroy_removes_every_file_the_database_had() {
    let (env, dir) = load("db-reads").await;
    let db = roble::open(&env, &dir).await.expect("open");

    let before = listing(env.sim(), &dir).await;
    assert!(
        before.iter().any(|n| n.starts_with("LOCK")),
        "the open store should have taken a lock file: {before:?}"
    );

    let mut removed = db.destroy().await.expect("destroy");
    removed.sort();
    assert_eq!(
        removed, before,
        "destroy should name every file that was there, LOCK included"
    );
    assert!(
        listing(env.sim(), &dir).await.is_empty(),
        "and leave none of them"
    );
}

#[compio::test]
async fn destroy_does_not_flush_what_was_still_in_the_memtable() {
    // Oxia's `Delete` goes through `Close`, which flushes; a table written
    // and then removed in the same call is work for nobody.
    let (env, dir) = load("db-reads").await;
    let db = roble::open(&env, &dir).await.expect("open");

    let mut batch = Batch::new();
    batch.put(b"/unflushed", b"v").expect("put");
    db.write_raw(&mut batch, true).await.expect("write");

    let before = listing(env.sim(), &dir).await;
    let mut removed = db.destroy().await.expect("destroy");
    removed.sort();
    assert_eq!(
        removed, before,
        "nothing should have been written between the listing and the removal"
    );
}

#[compio::test]
async fn a_destroyed_directory_is_not_a_database_any_more() {
    // What a destroy has to leave behind is a directory indistinguishable
    // from one that never held a database: the lock released, and nothing a
    // replay could find. roble cannot create a database from nothing — an
    // `open` reads `marker.format-version.*` and refuses without it (§6) —
    // so the statement is that both directories are refused in the same
    // words, rather than that the empty one opens.
    let (env, dir) = load("db-reads").await;
    let db = roble::open(&env, &dir).await.expect("open");
    db.destroy().await.expect("destroy");

    let destroyed = roble::open(&env, &dir)
        .await
        .expect_err("a destroyed directory is not a database");

    let empty = PathBuf::from("/never-used");
    env.sim().mkdir_all(&empty).await.expect("mkdir");
    let fresh = roble::open(&env, &empty)
        .await
        .expect_err("nor is an empty one");

    assert_eq!(
        destroyed.to_string(),
        fresh.to_string(),
        "a destroyed database should be refused exactly as an empty directory is"
    );
}

#[compio::test]
async fn destroy_lets_go_of_the_table_readers() {
    // A reader is an open file, and no filesystem reclaims the bytes of one.
    // A destroy that left the table cache holding readers would free the
    // names and not the space.
    let (env, dir) = load("db-reads").await;
    let caches: Caches<SimFs> = Caches::new(DEFAULT_OPEN_TABLES, DEFAULT_BLOCK_BYTES);
    let db = roble::open_with(&env, &dir, Options::new().caches(caches.clone()))
        .await
        .expect("open");

    let mut scan = db.range(..).expect("scan");
    scan.first().await.expect("first");
    drop(scan);
    assert!(
        caches.tables_held() > 0,
        "reading should have left tables in the cache"
    );

    db.destroy().await.expect("destroy");
    assert_eq!(
        caches.tables_held(),
        0,
        "and a destroy should have let go of every one of them"
    );
}

#[compio::test]
async fn destroy_leaves_a_subdirectory_alone() {
    // On a real filesystem, which is the only one that reports directories at
    // all: `SimFs::list` returns files and nothing else, so this is the one
    // place the check can be made. The fixture is copied in with `std::fs`
    // because an `open` cannot make a database, only find one.
    let tmp = tempfile::tempdir().expect("temp dir");
    let dir = tmp.path().join("db");
    std::fs::create_dir(&dir).expect("mkdir");
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/db-reads");
    for entry in std::fs::read_dir(&src).expect("read fixture") {
        let entry = entry.expect("entry");
        std::fs::copy(entry.path(), dir.join(entry.file_name())).expect("copy");
    }
    let db = roble::open(&roble::DefaultEnv, &dir).await.expect("open");

    let kept = dir.join("not-a-database-file");
    std::fs::create_dir(&kept).expect("mkdir");
    std::fs::write(kept.join("inside"), b"x").expect("write");

    let removed = db.destroy().await.expect("destroy");
    assert!(
        !removed.iter().any(|n| n == "not-a-database-file"),
        "a directory is not a file this call removes: {removed:?}"
    );
    assert!(kept.join("inside").exists(), "and it should still be there");

    let left: Vec<String> = std::fs::read_dir(&dir)
        .expect("read dir")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        left,
        vec!["not-a-database-file".to_string()],
        "everything else should be gone, and the directory itself should stay"
    );
}

#[compio::test]
async fn a_destroyed_database_stays_gone_after_a_crash() {
    // A removal lasts once its directory is synced after it, and a crash
    // before that brings the names back. An obsolete file that comes back is
    // swept again, but a database that comes back is a shard the node was
    // told to forget, holding data it would open and serve. So a destroy
    // syncs the directory once its files are gone, and a crash after it finds
    // nothing there.
    let (env, dir) = load("db-reads").await;
    let db = roble::open(&env, &dir).await.expect("open");
    db.destroy().await.expect("destroy");
    env.sim().crash();

    assert!(
        listing(env.sim(), &dir).await.is_empty(),
        "a crash brought back files of the destroyed database: {:?}",
        listing(env.sim(), &dir).await
    );
    roble::open(&env, &dir)
        .await
        .expect_err("a destroyed directory is not a database, after a crash either");
}

/// Every file of `fs` under `dir`, with the bytes a crash leaves it.
async fn durable(fs: &SimFs, dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut files = BTreeMap::new();
    for name in listing(fs, dir).await {
        let bytes = fs.durable(&dir.join(&name)).expect("a file that is listed");
        files.insert(name, bytes);
    }
    files
}

/// A filesystem holding `files`, all of them durable.
async fn holding(files: &BTreeMap<String, Vec<u8>>, dir: &Path) -> SimEnv {
    let env = SimEnv::new();
    let fs = env.sim();
    fs.mkdir_all(dir).await.expect("mkdir");
    for (name, bytes) in files {
        let disk = fs.create(&dir.join(name)).await.expect("create");
        let (result, _) = disk.write(WriteBuf::new(bytes.clone()), 0, ()).await;
        result.expect("write");
        disk.sync(()).await.expect("sync");
        disk.close().await.expect("close");
    }
    fs.sync_dir(dir).await.expect("sync dir");
    env
}

/// The file Oxia keeps of its own beside a database.
const THEIRS: &str = "oxia-key-encoding-format";

/// Without background tasks: a destroy waits for them to end, and the one poll
/// that [`stopped`] gives it would stop there, before any operation.
fn options() -> Options<SimFs> {
    Options::new()
        .create_if_missing(true)
        .background_tasks(false)
}

/// More operations than a destroy of [`a_database`] has.
const MANY: u64 = 60;

/// A database with a table, a log that holds a write, and one of the caller's
/// files.
async fn a_database(dir: &Path) -> SimEnv {
    let env = SimEnv::new();
    let fs: &SimFs = env.sim();
    let db = roble::open_with(&env, dir, options())
        .await
        .expect("create");
    db.put(b"flushed", b"v").await.expect("put");
    db.flush().await.expect("flush");
    db.put(b"logged", b"v").await.expect("put");
    drop(db);
    fs.create(&dir.join(THEIRS)).await.expect("create");
    fs.sync_dir(dir).await.expect("sync dir");
    env
}

/// What is left opens as the whole database or an empty one, takes a write
/// that the next open finds, and can be destroyed.
async fn finishes(env: &SimEnv, dir: &Path, when: &str) -> bool {
    let fs = env.sim();
    let theirs = listing(fs, dir).await.iter().any(|n| n == THEIRS);
    let db = roble::open_with(env, dir, options())
        .await
        .unwrap_or_else(|e| panic!("{when}: {e}"));
    let held = [
        db.get(b"flushed", Comparison::Equal).await.expect("get"),
        db.get(b"logged", Comparison::Equal).await.expect("get"),
    ]
    .map(|found| found.is_some());
    assert_eq!(held[0], held[1], "{when}: a part of the database is left");
    db.put(b"new", b"v").await.expect("put");
    drop(db);
    assert_eq!(
        listing(fs, dir).await.iter().any(|n| n == THEIRS),
        theirs,
        "{when}: the open took the caller's file"
    );

    let db = roble::open_with(env, dir, options())
        .await
        .unwrap_or_else(|e| panic!("{when}, opened again: {e}"));
    for (key, there) in [
        (&b"new"[..], true),
        (b"flushed", held[0]),
        (b"logged", held[0]),
    ] {
        let found = db.get(key, Comparison::Equal).await.expect("get");
        assert_eq!(found.is_some(), there, "{when}: {}", key.escape_ascii());
    }
    db.destroy()
        .await
        .unwrap_or_else(|e| panic!("{when}, destroyed again: {e}"));
    assert!(listing(fs, dir).await.is_empty(), "{when}");
    held[0]
}

/// How a destroy stops short of its `n`th operation.
#[derive(Clone, Copy, Debug)]
enum Stop {
    /// The operation fails.
    Failure,
    /// The process dies.
    Kill,
}

/// Runs a destroy that stops at operation `n`, and says whether there was one.
async fn stopped(env: &SimEnv, dir: &Path, stop: Stop, n: u64) -> bool {
    let db = roble::open_with(env, dir, options()).await.expect("open");
    // One a sweep failed to remove, under the name the destroy's own takes.
    let fs = env.sim();
    fs.create(&dir.join("MANIFEST-000001"))
        .await
        .expect("create");
    fs.sync_dir(dir).await.expect("sync dir");
    match stop {
        Stop::Failure => {
            env.sim().fail_at(n);
            let stopped = db.destroy().await.is_err();
            env.sim().stop_failing();
            stopped
        }
        Stop::Kill => {
            let before = env.sim().ops();
            env.sim().pause_at(n);
            let mut destroy = std::pin::pin!(db.destroy());
            let mut cx = Context::from_waker(Waker::noop());
            let stopped = destroy.as_mut().poll(&mut cx).is_pending();
            if stopped {
                assert_eq!(env.sim().ops(), before + n - 1, "stopped elsewhere");
            }
            stopped
        }
    }
}

#[compio::test]
async fn a_destroy_that_stopped_is_finished_by_the_next() {
    let dir = PathBuf::from("/db");
    for stop in [Stop::Failure, Stop::Kill] {
        let (mut whole, mut empty) = (0, 0);
        for n in 1.. {
            assert!(n < MANY, "{stop:?}: the destroy never gets to its end");
            let env = a_database(&dir).await;
            if !stopped(&env, &dir, stop, n).await {
                break;
            }
            match finishes(&env, &dir, &format!("{stop:?} at operation {n}")).await {
                true => whole += 1,
                false => empty += 1,
            }
        }
        assert!(
            whole > 0 && empty > 8,
            "{stop:?}: {whole} whole, {empty} empty"
        );
    }
}

/// A crash keeps any part of what was not synced, not all of it or none: each
/// name made or removed since the directory's last sync may be there or not.
#[compio::test]
async fn a_destroy_that_a_crash_stopped_is_finished_by_the_next() {
    let dir = PathBuf::from("/db");
    let mut tried = BTreeSet::new();
    let (mut whole, mut empty) = (0, 0);
    for n in 1.. {
        assert!(n < MANY, "the destroy never gets to its end");
        let env = a_database(&dir).await;
        if !stopped(&env, &dir, Stop::Kill, n).await {
            break;
        }
        let after = durable(env.sim(), &dir).await;
        env.sim().crash();
        let before = durable(env.sim(), &dir).await;
        let unsure: Vec<&String> = before
            .keys()
            .filter(|name| !after.contains_key(*name))
            .chain(after.keys().filter(|name| !before.contains_key(*name)))
            .collect();

        assert!(unsure.len() <= 10, "too many to try: {unsure:?}");
        for kept in 0..1u32 << unsure.len() {
            let mut files = before.clone();
            files.extend(after.clone());
            for (i, name) in unsure.iter().enumerate() {
                if kept & (1 << i) == 0 {
                    files.remove(*name);
                }
            }
            let names: Vec<String> = files.keys().cloned().collect();
            if tried.insert(names.clone()) {
                let env = holding(&files, &dir).await;
                match finishes(&env, &dir, &format!("crash at operation {n}, {names:?}")).await {
                    true => whole += 1,
                    false => empty += 1,
                }
            }
        }
    }
    // The old files alone, each there or not once it has gone.
    assert!(whole > 0 && empty > 32, "{whole} whole, {empty} empty");
}
