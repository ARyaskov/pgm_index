//! Criterion comparisons on fixed datasets with controlled hit rates.

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use pgm_index::PGMIndex;
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use std::hint::black_box;

const EPSILON: usize = 32;
const LOOKUP_COUNT: usize = 4_096;
const SIZES: [usize; 3] = [4_096, 65_536, 1_000_000];
const PATTERNS: [&str; 4] = ["linear", "irregular", "clustered", "wide_clusters"];

fn dataset(pattern: &str, size: usize) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(42);
    let mut key = 0;
    let split = size as u64 / 2;
    (0..size as u64)
        .map(|n| match pattern {
            "linear" => n * 2,
            "irregular" => {
                key += rng.gen_range(1..=256) * 2;
                key
            }
            "clustered" => n * 2 + (n / 128) * 1_000_000,
            "wide_clusters" if n >= split => u64::MAX - (size as u64 - n) * 2 - 1,
            "wide_clusters" => n * 2,
            _ => unreachable!(),
        })
        .collect()
}

fn queries(data: &[u64], count: usize, hit_percent: usize) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(43);
    let hits = count * hit_percent / 100;
    let mut queries: Vec<_> = (0..count)
        .map(|n| data[rng.gen_range(0..data.len())] + u64::from(n >= hits))
        .collect();
    queries.shuffle(&mut rng);
    queries
}

fn bench_lookup(c: &mut Criterion) {
    for pattern in PATTERNS {
        for size in SIZES {
            let data = dataset(pattern, size);
            let index = PGMIndex::new(data.clone(), EPSILON);

            #[cfg(feature = "metrics")]
            if pattern == "wide_clusters" && size == 65_536 {
                let input = queries(&data, LOOKUP_COUNT, 50);
                assert_eq!(
                    index.get_many(&input),
                    input
                        .iter()
                        .map(|key| data.binary_search(key).ok())
                        .collect::<Vec<_>>()
                );
                eprintln!(
                    "wide_clusters/{size}: {} segments, {}/{} queries used fallback",
                    index.segment_count(),
                    index.stats().fallback_used,
                    input.len(),
                );
            }

            for hit_percent in [10, 50, 90] {
                let input = queries(&data, LOOKUP_COUNT, hit_percent);
                let workload = format!("{pattern}/{size}/hits{hit_percent}");

                let mut group = c.benchmark_group(format!("single/{workload}"));
                group.throughput(Throughput::Elements(input.len() as u64));
                group.bench_function("binary", |b| {
                    b.iter(|| {
                        for key in black_box(&input) {
                            black_box(data.binary_search(key).ok());
                        }
                    });
                });
                group.bench_function("pgm", |b| {
                    b.iter(|| {
                        for &key in black_box(&input) {
                            black_box(index.get(key));
                        }
                    });
                });
                group.finish();

                let mut group = c.benchmark_group(format!("lower_bound/{workload}"));
                group.throughput(Throughput::Elements(input.len() as u64));
                group.bench_function("binary", |b| {
                    b.iter(|| {
                        for &key in black_box(&input) {
                            black_box(data.partition_point(|&value| value < key));
                        }
                    });
                });
                group.bench_function("pgm", |b| {
                    b.iter(|| {
                        for &key in black_box(&input) {
                            black_box(index.lower_bound(key));
                        }
                    });
                });
                group.finish();
            }
        }
    }
}

fn bench_batch(c: &mut Criterion) {
    let data = dataset("irregular", 1_000_000);
    let index = PGMIndex::new(data.clone(), EPSILON);
    let mut group = c.benchmark_group("batch/irregular");
    for size in [256, 4_096, 65_536] {
        let keys = queries(&data, size, 50);
        group.throughput(Throughput::Elements(size as u64));
        group.bench_function(BenchmarkId::new("binary_serial", size), |b| {
            b.iter(|| {
                black_box(
                    black_box(&keys)
                        .iter()
                        .map(|key| data.binary_search(key).ok())
                        .collect::<Vec<_>>(),
                )
            });
        });
        group.bench_function(BenchmarkId::new("pgm_serial", size), |b| {
            b.iter(|| black_box(index.get_many(black_box(&keys))));
        });
        group.bench_function(BenchmarkId::new("binary_parallel", size), |b| {
            b.iter(|| {
                black_box(
                    black_box(&keys)
                        .par_iter()
                        .map(|key| data.binary_search(key).ok())
                        .collect::<Vec<_>>(),
                )
            });
        });
        group.bench_function(BenchmarkId::new("pgm_parallel", size), |b| {
            b.iter(|| black_box(index.get_many_parallel(black_box(&keys))));
        });
    }
    group.finish();
}

fn bench_build(c: &mut Criterion) {
    for pattern in PATTERNS {
        for size in SIZES {
            let data = dataset(pattern, size);
            #[cfg(feature = "metrics")]
            if size == 1_000_000 {
                let (_, timings) = PGMIndex::try_new_profiled(data.clone(), EPSILON).unwrap();
                eprintln!(
                    "build_phases/{pattern}/{size}: fitting and validation {:?}, error scan {:?}, routing {:?}, key storage {:?}",
                    timings.segmentation, timings.error_scan, timings.routing, timings.key_storage,
                );
            }
            let mut group = c.benchmark_group(format!("build/{pattern}/{size}"));
            group.throughput(Throughput::Elements(data.len() as u64));
            group.bench_function("pgm", |b| {
                b.iter_batched(
                    || data.clone(),
                    |input| black_box(PGMIndex::new(input, EPSILON)),
                    BatchSize::PerIteration,
                );
            });
            group.finish();
        }
    }
}

fn bench_small_directory(c: &mut Criterion) {
    let mut group = c.benchmark_group("route_small");
    for blocks in [2, 4, 8, 16, 32] {
        let data: Vec<u64> = (0..blocks * 256)
            .map(|n| n * 2 + (n / 256) * 1_000_000)
            .collect();
        let index = PGMIndex::new(data.clone(), 4);
        let keys = queries(&data, LOOKUP_COUNT, 50);
        assert_eq!(
            index.get_many(&keys),
            keys.iter()
                .map(|key| data.binary_search(key).ok())
                .collect::<Vec<_>>()
        );
        eprintln!(
            "route_small/{blocks}: {} segments, {} model bytes",
            index.segment_count(),
            index.memory_usage() - std::mem::size_of_val(data.as_slice()),
        );
        group.throughput(Throughput::Elements(keys.len() as u64));
        group.bench_function(BenchmarkId::new("lookup", blocks), |b| {
            b.iter(|| {
                for &key in black_box(&keys) {
                    black_box(index.get(key));
                }
            });
        });
    }
    group.finish();
}

fn bench_sorted_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("sorted_batch");
    for workload in ["dense", "sparse", "duplicates"] {
        let data = if workload == "duplicates" {
            dataset("irregular", 500_000)
                .into_iter()
                .flat_map(|key| [key, key])
                .collect()
        } else {
            dataset("irregular", 1_000_000)
        };
        let mut keys: Vec<_> = (0..LOOKUP_COUNT)
            .map(|i| {
                let position = match workload {
                    "dense" => data.len() / 2 + i,
                    "duplicates" => data.len() / 2 + i / 8,
                    _ => i * (data.len() / LOOKUP_COUNT),
                };
                data[position] + (i % 2) as u64
            })
            .collect();
        keys.sort_unstable();

        let index = PGMIndex::new(data, EPSILON);
        let expected: Vec<_> = index
            .get_many(&keys)
            .into_iter()
            .map(|position| position.map(|i| index.data()[i]))
            .collect();
        let mut results = Vec::with_capacity(keys.len());
        index.get_many_sorted_into(&keys, &mut results).unwrap();
        assert!(
            results
                .iter()
                .map(|p| p.map(|i| index.data()[i]))
                .eq(expected)
        );

        group.throughput(Throughput::Elements(keys.len() as u64));
        group.bench_function(BenchmarkId::new(workload, "independent"), |b| {
            b.iter(|| {
                index.get_many_into(black_box(&keys), &mut results);
                black_box(&results);
            });
        });
        group.bench_function(BenchmarkId::new(workload, "cursor"), |b| {
            b.iter(|| {
                index
                    .get_many_sorted_into(black_box(&keys), &mut results)
                    .unwrap();
                black_box(&results);
            });
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_lookup,
    bench_batch,
    bench_build,
    bench_small_directory,
    bench_sorted_batch
);
criterion_main!(benches);
