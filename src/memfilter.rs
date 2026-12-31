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

//! A Bloom filter over the user keys of a memtable, for its point lookups.
//!
//! A lookup asks every memtable before it asks a table, and a memtable of a
//! few megabytes holds a small part of a store's keys: most of those searches
//! find nothing, and each is a descent through the skiplist that compares some
//! thirty keys. The filter answers most of them from one cache line. RocksDB
//! has the same under `memtable_whole_key_filtering`. A store has it when it
//! asks for it ([`crate::Options::memtable_filter`]).
//!
//! It is a structure of its own rather than the tables' filter
//! (`roble_format::filter`), whose layout is Pebble's and is built once from
//! all its keys: this one is never written out, and takes keys one at a time.
//! It uses the same hash.

use roble_format::filter::hash;

/// The entries a memtable holds before it has a filter: with fewer, the search
/// is short. It is also what keeps the memtable of an idle store from having
/// one.
const FROM: usize = 512;

/// The bits of a cache line, which holds all of a key's.
const LINE_BITS: usize = 512;

/// One cache line of the filter. Aligned to one, or a key's bits could be in
/// two.
#[derive(Clone)]
#[repr(align(64))]
struct Line([u64; LINE_BITS / 64]);

/// The fewest bits there are for an entry. A filter that would have fewer is
/// made again, larger.
const BITS_PER_ENTRY: usize = 8;

/// The bits a key sets. Nine bits of a mixed hash pick each.
const PROBES: u32 = 5;

/// The user keys of a memtable, or none of them while it is small or keeps no
/// filter.
#[derive(Default)]
pub(crate) struct MemFilter {
    /// None until there are [`FROM`] entries, and a power of two after.
    lines: Vec<Line>,
}

impl MemFilter {
    /// Whether it has room for `entries`. If not, it is to be [made
    /// again](Self::for_entries) from all of them.
    pub(crate) fn fits(&self, entries: usize) -> bool {
        entries < FROM || entries * BITS_PER_ENTRY <= self.lines.len() * LINE_BITS
    }

    /// An empty one with room for `entries`, and for up to twice as many: its
    /// size is a power of two.
    pub(crate) fn for_entries(entries: usize) -> Self {
        let lines = (entries * BITS_PER_ENTRY).div_ceil(LINE_BITS);
        MemFilter {
            lines: vec![Line([0; LINE_BITS / 64]); lines.next_power_of_two()],
        }
    }

    /// How many cache lines it takes.
    #[cfg(test)]
    pub(crate) fn lines(&self) -> usize {
        self.lines.len()
    }

    pub(crate) fn add(&mut self, user_key: &[u8]) {
        if self.lines.is_empty() {
            return;
        }
        let (line, bits) = self.place(user_key);
        for bit in bits {
            self.lines[line].0[bit / 64] |= 1 << (bit % 64);
        }
    }

    /// Whether the key may be there. False is definitive; true may be wrong.
    pub(crate) fn may_contain(&self, user_key: &[u8]) -> bool {
        if self.lines.is_empty() {
            return true;
        }
        let (line, mut bits) = self.place(user_key);
        let line = &self.lines[line].0;
        bits.all(|bit| line[bit / 64] & (1 << (bit % 64)) != 0)
    }

    /// The line of a key, and its bits there.
    fn place(&self, user_key: &[u8]) -> (usize, impl Iterator<Item = usize> + use<>) {
        let mixed = u64::from(hash(user_key)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        // The low bits pick the line and the high ones the bits. They overlap
        // past sixteen million entries, which costs only false positives
        let line = (mixed >> 1) as usize & (self.lines.len() - 1);
        let bits = (1..=PROBES).map(move |i| (mixed >> (64 - 9 * i)) as usize % LINE_BITS);
        (line, bits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(i: usize) -> Vec<u8> {
        format!("/tenant/namespace/key-{i:08}").into_bytes()
    }

    #[test]
    fn holds_every_key_it_was_given_and_few_others() {
        for entries in [FROM, FROM + 1, 3000, 40_000] {
            let mut filter = MemFilter::for_entries(entries);
            assert!(filter.fits(entries), "{entries} entries");
            for i in 0..entries {
                filter.add(&key(i));
            }
            assert!((0..entries).all(|i| filter.may_contain(&key(i))));
            let wrong = (entries..entries + 10_000)
                .filter(|&i| filter.may_contain(&key(i)))
                .count();
            // Three in a hundred at the fewest bits an entry has
            assert!(wrong < 500, "{wrong} of 10000 with {entries} entries");
        }
    }

    #[test]
    fn a_keys_bits_are_in_one_cache_line() {
        for entries in [FROM, 3000, 40_000] {
            let filter = MemFilter::for_entries(entries);
            for line in &filter.lines {
                assert_eq!(size_of_val(line) * 8, LINE_BITS);
                assert!(
                    std::ptr::from_ref(line)
                        .addr()
                        .is_multiple_of(LINE_BITS / 8)
                );
            }
        }
    }

    #[test]
    fn a_small_memtable_has_no_filter() {
        let filter = MemFilter::default();
        assert!(filter.fits(FROM - 1));
        assert!(!filter.fits(FROM));
        assert!(filter.may_contain(b"anything"));
    }
}
