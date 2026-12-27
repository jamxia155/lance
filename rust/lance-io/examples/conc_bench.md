# conc_bench

Benchmark driver for the `local_writer_thread` storage option (PR #14031). Not intended to be merged.

Build: `cargo build --release -p lance-io --example conc_bench`

Usage: `conc_bench <dir> <writers> <mib_per_writer> <chunk_kib> <threaded|default>`

Environment: `WORKERS` (tokio workers, default 8), `FILES_PER_WRITER`, `FSYNC=1` (sets `local_fsync`),
`KEEP=1` (do not delete output), `DEVICE=<blockdev>` (report device bytes written from `/sys/block/<dev>/stat`),
`MODE=write|idle|mixed`.

Pick `<dir>` on the disk under test, and `DEVICE` as the block device behind it, e.g. `nvme0n1`.
Check that "device wrote" matches the reported volume. If it is far lower, the run was absorbed by the page cache.

## Runs (compare `default` vs `threaded`, alternate them, repeat)

1. Disk-bound writes. Make the total at least a few times the dirty-page limit, or use `FSYNC=1`.
   `for N in 1 2 4 8 16 32; do for m in default threaded; do WORKERS=8 DEVICE=nvme0n1 FSYNC=1 KEEP=1 ./conc_bench $D $N $((TOTAL_MIB/N)) 8192 $m; rm -f $D/cb_*; sync; done; done`
2. Mixed read/write. A cold read set is written first and dropped from the cache. Run readers alone first
   (`MODE=mixed READERS=8 READ_SECS=10 ... conc_bench $D 0 1 8192 default`), then with writers, then writers alone.
   `MODE=mixed READERS=8 READ_SET_MIB=65536 WORKERS=8 DEVICE=nvme0n1 FSYNC=1 ./conc_bench $D 4 4096 8192 $m`
3. Idle writers (thread and memory cost of many open writers).
   `MODE=idle OPEN=1000 ACTIVE=4 ./conc_bench $D 0 256 8192 $m`
4. Small files. `FILES_PER_WRITER=300 ./conc_bench $D 32 1 256 $m`
5. Runtime starvation check: look at `hb max` when writers exceed `WORKERS`.
