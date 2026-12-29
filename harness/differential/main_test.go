// Copyright 2026 Matteo Merli <matteo.merli@gmail.com>
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//	http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/cockroachdb/pebble/v2"
)

// A checkpoint taken as soon as a store is open holds what the store does,
// when the store's directory has no log: what roble leaves once it has
// flushed with the WAL off. Pebble's own checkpoint of it has an empty
// MANIFEST, which nothing opens (takeCheckpoint).
func TestCheckpointOfAStoreOpenedWithoutALog(t *testing.T) {
	for _, walOff := range []bool{false, true} {
		dir := filepath.Join(t.TempDir(), "db")
		opts := &pebble.Options{
			FormatMajorVersion: pebble.FormatVirtualSSTables,
			DisableWAL:         walOff,
			Logger:             quiet{t},
		}
		db, err := pebble.Open(dir, opts)
		must(t, err)
		must(t, db.Set([]byte("k"), []byte("v"), pebble.NoSync))
		must(t, db.Flush())
		must(t, db.Close())
		// Everything is in a table, so the log Pebble leaves holds nothing.
		logs, err := filepath.Glob(filepath.Join(dir, "*.log"))
		must(t, err)
		if len(logs) == 0 {
			t.Fatal("Pebble left no log to remove")
		}
		for _, l := range logs {
			must(t, os.Remove(l))
		}

		db, manifest, err := openStore(dir, opts)
		must(t, err)
		must(t, takeCheckpoint(db, manifest, checkpointDir(dir, "0"), walOff))
		must(t, db.Close())

		cp, err := pebble.Open(checkpointDir(dir, "0"), opts)
		if err != nil {
			t.Fatalf("WAL off %v: the checkpoint does not open: %v", walOff, err)
		}
		_, closer, err := cp.Get([]byte("k"))
		if err != nil {
			t.Fatalf("WAL off %v: the checkpoint is missing the key: %v", walOff, err)
		}
		must(t, closer.Close())
		must(t, cp.Close())
	}
}

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

// quiet keeps Pebble's messages with the test's.
type quiet struct{ t *testing.T }

func (q quiet) Infof(string, ...any)              {}
func (q quiet) Errorf(format string, args ...any) { q.t.Logf(format, args...) }
func (q quiet) Fatalf(format string, args ...any) { q.t.Fatalf(format, args...) }
