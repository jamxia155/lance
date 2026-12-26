// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#![allow(clippy::print_stdout)]

//! Experiment: write N GiB of fixed-size buffers through the real `LocalWriter`.
//! usage: write_bench <dir> <total_gib> <chunk_mib>   [threaded]   (pass `threaded` to use the dedicated-thread sink)
use std::collections::HashMap;
use std::sync::Arc;

use lance_io::storage::{Storage, StorageOptionsAccessor, StorageParams, StorageRegistry};
use lance_io::traits::Writer;
use tokio::io::AsyncWriteExt;

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = &args[1];
    let total: u64 = args[2].parse::<u64>().unwrap() << 30;
    let chunk: usize = args[3].parse::<usize>().unwrap() << 20;
    let mode = std::env::var("MODE").unwrap_or_else(|_| "lance".into());
    if mode != "lance" {
        use std::io::Write;
        let file = format!("/{}/write_bench_raw.bin", dir.trim_start_matches('/'));
        let buf = vec![0x5au8; chunk];
        let start = std::time::Instant::now();
        let mut n = 0u64;
        match mode.as_str() {
            "std" => {
                let mut f = std::fs::File::create(&file).unwrap();
                while n < total {
                    f.write_all(&buf).unwrap();
                    n += chunk as u64;
                }
            }
            "tokio" => {
                let mut f = tokio::fs::File::create(&file).await.unwrap();
                while n < total {
                    f.write_all(&buf).await.unwrap();
                    n += chunk as u64;
                }
                f.flush().await.unwrap();
            }
            "tokiobuf" => {
                let f = tokio::fs::File::create(&file).await.unwrap();
                let mut f = tokio::io::BufWriter::with_capacity(256 * 1024, f);
                while n < total {
                    f.write_all(&buf).await.unwrap();
                    n += chunk as u64;
                }
                f.flush().await.unwrap();
            }
            _ => panic!("unknown MODE"),
        }
        let t = start.elapsed().as_secs_f64();
        println!(
            "mode={mode} chunk={}MiB {} GiB in {:.1}s = {:.2} GiB/s",
            chunk >> 20,
            total >> 30,
            t,
            (total >> 30) as f64 / t
        );
        let _ = std::fs::remove_file(&file);
        return;
    }
    let threaded = args.get(4).is_some_and(|a| a == "threaded");
    let params = StorageParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            HashMap::from([("local_writer_thread".to_owned(), threaded.to_string())]),
        ))),
        ..Default::default()
    };
    let uri = format!("file:///{}/write_bench.bin", dir.trim_start_matches('/'));
    let (store, path) =
        Storage::from_uri_and_params(Arc::new(StorageRegistry::default()), &uri, &params)
            .await
            .unwrap();
    let mut w = store.create(&path).await.unwrap();
    let buf = vec![0x5au8; chunk];
    let start = std::time::Instant::now();
    let mut n = 0u64;
    while n < total {
        w.write_all(&buf).await.unwrap();
        n += chunk as u64;
    }
    let t_loop = start.elapsed();
    Writer::shutdown(&mut w).await.unwrap();
    let t = start.elapsed();
    println!(
        "threaded={} wrote {} GiB: loop {:.1}s ({:.2} GiB/s), with shutdown {:.1}s ({:.2} GiB/s)",
        threaded,
        total >> 30,
        t_loop.as_secs_f64(),
        (total >> 30) as f64 / t_loop.as_secs_f64(),
        t.as_secs_f64(),
        (total >> 30) as f64 / t.as_secs_f64()
    );
    let _ = std::fs::remove_file(format!("/{}/write_bench.bin", dir.trim_start_matches('/')));
}
