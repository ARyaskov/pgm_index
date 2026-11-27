//! Criterion comparisons on fixed datasets with controlled hit rates.

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use pgm_index::PGMIndex;
use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use std::hint::black_box;

fn datasets(size: usize) -> [(&'static str, Vec<u64>); 3] {
    let mut rng = StdRng::seed_from_u64(42);
    let mut key = 0;
    [
        ("linear", (0..size as u64).map(|n| n * 2).collect()),
        (
            "irregular",
            (0..size)
                .map(|_| {
                    key += rng.gen_range(1..=256) * 2;
                    key
                })
                .collect(),
        ),
        (
            "clustered",
            (0..size as u64)
                .map(|n| n * 2 + (n / 128) * 1_000_000)
                .collect(),
        ),
    ]
}

fn queries(data: &[u64], count: usize, hit_every: usize) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(43);
    (0..count)
        .map(|n| {
            let key = data[rng.gen_range(0..data.len())];
            key + u64::from(n % hit_every != 0)
        })
        .collect()
}

fn bench_lookup(c: &mut Criterion) {
    for (pattern, data) in datasets(1_000_000) {
        let input = queries(&data, 4_096, 2);
        let mut group = c.benchmark_group(format!("single/{pattern}"));
        group.throughput(Throughput::Elements(input.len() as u64));
        group.bench_function("binary", |b| {
            b.iter(|| {
                for &key in black_box(&input) {
                    black_box(data.binary_search(&key).ok());
                }
            });
        });
        for epsilon in [16, 32, 128] {
            let index = PGMIndex::new(data.clone(), epsilon);
            group.bench_function(BenchmarkId::new("pgm", epsilon), |b| {
                b.iter(|| {
                    for &key in black_box(&input) {
                        black_box(index.get(key));
                    }
                });
            });
        }
        group.finish();
    }
}

fn bench_batch(c: &mut Criterion) {
    let [_, (_, data), _] = datasets(1_000_000);
    let index = PGMIndex::new(data.clone(), 32);
    let mut group = c.benchmark_group("batch/irregular");
    for size in [256, 4_096, 65_536] {
        let keys = queries(&data, size, 2);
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
    let mut group = c.benchmark_group("build");
    for (pattern, data) in datasets(1_000_000) {
        group.throughput(Throughput::Elements(data.len() as u64));
        for epsilon in [16, 32, 128] {
            group.bench_function(BenchmarkId::new(pattern, epsilon), |b| {
                b.iter_batched(
                    || data.clone(),
                    |input| black_box(PGMIndex::new(input, epsilon)),
                    BatchSize::LargeInput,
                );
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_lookup, bench_batch, bench_build);
criterion_main!(benches);
