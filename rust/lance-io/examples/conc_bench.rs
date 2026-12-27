// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#![allow(clippy::print_stdout)]
// usage: conc_bench <dir> <writers> <mib_per_writer> <chunk_kib> <threaded|default>
// env: WORKERS (tokio workers, default 8), FILES_PER_WRITER, FSYNC=1 (local_fsync), DEVICE=<blockdev>
//      (report device write bytes from /sys/block/<dev>/stat), MODE=write|idle|mixed
//      idle : OPEN=<open writers> ACTIVE=<writers actually written>, writers = ACTIVE unused
//      mixed: READERS=<n> READ_SET_MIB=<size of cold read set>, readers use 1 MiB random reads + fadvise(DONTNEED)
use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use lance_io::storage::{Path, Storage, StorageOptionsAccessor, StorageParams, StorageRegistry};
use lance_io::traits::Writer;
use tokio::io::AsyncWriteExt;

fn envn(k: &str, d: usize) -> usize {
    std::env::var(k).ok().map_or(d, |v| v.parse().unwrap())
}
fn status(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status").unwrap().lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1)?.parse().ok()).unwrap_or(0)
}
fn dev_written() -> Option<u64> {
    let d = std::env::var("DEVICE").ok()?;
    let s = std::fs::read_to_string(format!("/sys/block/{d}/stat")).ok()?;
    Some(s.split_whitespace().nth(6)?.parse::<u64>().ok()? * 512)
}
fn pct(v: &[Duration], p: usize) -> f64 {
    if v.is_empty() { return 0.0 }
    v[(v.len() * p / 100).min(v.len() - 1)].as_secs_f64() * 1e3
}

fn main() {
    let workers = envn("WORKERS", 8);
    tokio::runtime::Builder::new_multi_thread().worker_threads(workers).enable_all().build().unwrap()
        .block_on(run(workers));
}

async fn run(workers: usize) {
    let a: Vec<String> = std::env::args().collect();
    let dir = a[1].trim_start_matches('/').to_owned();
    let writers: usize = a[2].parse().unwrap();
    let mib: usize = a[3].parse().unwrap();
    let chunk: usize = a[4].parse::<usize>().unwrap() << 10;
    let threaded = a[5] == "threaded";
    let files = envn("FILES_PER_WRITER", 1);
    let mode = std::env::var("MODE").unwrap_or_else(|_| "write".into());
    let mut opts = HashMap::from([("local_writer_thread".to_owned(), threaded.to_string())]);
    if envn("FSYNC", 0) == 1 { opts.insert("local_fsync".to_owned(), "true".to_owned()); }
    let params = StorageParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(opts))),
        ..Default::default()
    };
    let (store, _) = Storage::from_uri_and_params(
        Arc::new(StorageRegistry::default()), &format!("file:///{dir}/x"), &params).await.unwrap();
    let store = Arc::new(store);
    let p = |n: &str| Path::from_absolute_path(format!("/{dir}/{n}")).unwrap();
    let base_threads = status("Threads:");

    if mode == "idle" {
        let open = envn("OPEN", 1000);
        let active = envn("ACTIVE", 4);
        let buf = vec![0x5au8; chunk];
        let mut ws = vec![];
        let t0 = Instant::now();
        for i in 0..open {
            let mut w = store.create(&p(&format!("idle_{i}.bin"))).await.unwrap();
            w.write_all(&buf[..4096]).await.unwrap(); // idle writers have written one small buffer
            ws.push(w);
        }
        let t_open = t0.elapsed();
        let (rss_open, thr_open) = (status("VmRSS:") >> 10, status("Threads:") - base_threads);
        let t1 = Instant::now();
        for w in ws.iter_mut().take(active) {
            let mut n = 0;
            while n < mib << 20 { w.write_all(&buf).await.unwrap(); n += chunk; }
        }
        let t_act = t1.elapsed();
        let (rss_act, thr_act, hwm) = (status("VmRSS:") >> 10, status("Threads:") - base_threads, status("VmHWM:") >> 10);
        let t2 = Instant::now();
        for mut w in ws { Writer::shutdown(&mut w).await.unwrap(); }
        println!("IDLE threaded={threaded} open={open} active={active}x{mib}MiB | open {:.2}s +{thr_open} threads RSS {rss_open} MiB | active phase {:.2}s +{thr_act} threads RSS {rss_act} MiB | close {:.2}s | peak RSS {hwm} MiB",
            t_open.as_secs_f64(), t_act.as_secs_f64(), t2.elapsed().as_secs_f64());
        for i in 0..open { let _ = std::fs::remove_file(format!("/{dir}/idle_{i}.bin")); }
        return;
    }

    // mixed: build a cold read set first
    let readers = if mode == "mixed" { envn("READERS", 4) } else { 0 };
    let set_mib = envn("READ_SET_MIB", 4096);
    let nset = 16usize;
    if readers > 0 {
        let per = set_mib / nset;
        for i in 0..nset {
            let mut w = store.create(&p(&format!("rd_{i}.bin"))).await.unwrap();
            let buf = vec![0x33u8; 1 << 20];
            for _ in 0..per { w.write_all(&buf).await.unwrap(); }
            Writer::shutdown(&mut w).await.unwrap();
        }
    }
    let stop = Arc::new(AtomicBool::new(false));
    let rbytes = Arc::new(AtomicU64::new(0));
    let mut rhs = vec![];
    let rd_start = Instant::now();
    for r in 0..readers {
        let (stop, rbytes, dir) = (stop.clone(), rbytes.clone(), dir.clone());
        let per = (set_mib / nset) as u64;
        rhs.push(tokio::task::spawn_blocking(move || {
            let files: Vec<_> = (0..nset).map(|i| std::fs::File::open(format!("/{dir}/rd_{i}.bin")).unwrap()).collect();
            for f in &files {
                unsafe { libc::posix_fadvise(std::os::unix::io::AsRawFd::as_raw_fd(f), 0, 0, libc::POSIX_FADV_DONTNEED); }
            }
            let mut buf = vec![0u8; 1 << 20];
            let mut x =0x9e3779b97f4a7c15u64 ^ r as u64;
            let mut lats = vec![];
            while !stop.load(Relaxed) {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                let f = &files[(x as usize) % nset];
                let off = ((x >> 20) % per) << 20;
                let t = Instant::now();
                f.read_exact_at(&mut buf, off).unwrap();
                lats.push(t.elapsed());
                rbytes.fetch_add(1 << 20, Relaxed);
                unsafe { libc::posix_fadvise(std::os::unix::io::AsRawFd::as_raw_fd(f), off as i64, 1 << 20, libc::POSIX_FADV_DONTNEED); }
            }
            lats
        }));
    }

    let hb_stop = Arc::new(AtomicBool::new(false));
    let s2 = hb_stop.clone();
    let hb = tokio::spawn(async move {
        let (mut md, mut mt) = (Duration::ZERO, 0);
        while !s2.load(Relaxed) {
            let t = Instant::now();
            tokio::time::sleep(Duration::from_millis(5)).await;
            md = md.max(t.elapsed().saturating_sub(Duration::from_millis(5)));
            mt = mt.max(status("Threads:"));
        }
        (md, mt)
    });

    let dev0 = dev_written();
    let start = Instant::now();
    let keep = envn("KEEP", 0) == 1;
    if writers == 0 { tokio::time::sleep(Duration::from_secs(envn("READ_SECS", 10) as u64)).await; }
    let mut hs = vec![];
    for w in 0..writers {
        let store = store.clone();
        let dir = dir.clone();
        hs.push(tokio::spawn(async move {
            let buf = vec![0x5au8; chunk];
            let mut lats = vec![];
            for f in 0..files {
                let t0 = Instant::now();
                let path = Path::from_absolute_path(format!("/{dir}/cb_{w}_{f}.bin")).unwrap();
                let mut wr = store.create(&path).await.unwrap();
                let mut n = 0;
                while n < mib << 20 {
                    let k = chunk.min((mib << 20) - n);
                    wr.write_all(&buf[..k]).await.unwrap();
                    n += k;
                }
                Writer::shutdown(&mut wr).await.unwrap();
                lats.push(t0.elapsed());
            }
            (Instant::now(), lats)
        }));
    }
    let (mut ends, mut lats) = (vec![], vec![]);
    for h in hs {
        let (e, l) = h.await.unwrap();
        ends.push(e.duration_since(start).as_secs_f64());
        lats.extend(l);
    }
    let total = start.elapsed().as_secs_f64();
    let dev1 = dev_written();
    stop.store(true, Relaxed);
    hb_stop.store(true, Relaxed);
    let (hb_max, thr) = hb.await.unwrap();
    let mut rl = vec![];
    for h in rhs { rl.extend(h.await.unwrap()); }
    rl.sort();
    lats.sort();
    ends.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let bytes = (writers * files * mib) as f64 / 1024.0;
    let disk = match (dev0, dev1) {
        (Some(a), Some(b)) => format!(" | device wrote {:.1} GiB ({:.2} GiB/s)", (b - a) as f64 / (1u64 << 30) as f64, (b - a) as f64 / (1u64 << 30) as f64 / total),
        _ => String::new(),
    };
    let rd = if readers > 0 {
        format!(" | readers={readers}: {:.2} GiB/s, read lat p50 {:.1}ms p99 {:.1}ms",
            rbytes.load(Relaxed) as f64 / (1u64 << 30) as f64 / rd_start.elapsed().as_secs_f64().max(total), pct(&rl, 50), pct(&rl, 99))
    } else { String::new() };
    println!("threaded={threaded} workers={workers} writers={writers} files/w={files} {mib}MiB chunk={}KiB fsync={} | {:.2}s {:.2} GiB/s {:.0} files/s | file lat p50 {:.1}ms p99 {:.1}ms | finish {:.2}-{:.2}s | peakRSS {} MiB threads +{} | hb max {:.1}ms{disk}{rd}",
        chunk >> 10, envn("FSYNC", 0), total, bytes / total, (writers * files) as f64 / total,
        pct(&lats, 50), pct(&lats, 99), ends.first().copied().unwrap_or(0.0), ends.last().copied().unwrap_or(0.0),
        status("VmHWM:") >> 10, thr - base_threads, hb_max.as_secs_f64() * 1e3);
    if !keep {
        for w in 0..writers { for f in 0..files { let _ = std::fs::remove_file(format!("/{dir}/cb_{w}_{f}.bin")); } }
    }
    for i in 0..nset { let _ = std::fs::remove_file(format!("/{dir}/rd_{i}.bin")); }
}
