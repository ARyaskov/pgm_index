//! Compare sequential batch lookup on the same mixed queries.

use pgm_index::PGMIndex;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let mut rng = StdRng::seed_from_u64(42);
    let mut key = 0;
    let data: Vec<u64> = (0..1_000_000)
        .map(|_| {
            key += rng.gen_range(1..=256) * 2;
            key
        })
        .collect();
    let queries: Vec<_> = (0..100_000)
        .map(|n| data[rng.gen_range(0..data.len())] + n % 2)
        .collect();

    let start = Instant::now();
    let baseline: Vec<_> = black_box(&queries)
        .iter()
        .map(|key| data.binary_search(key).ok())
        .collect();
    let binary_time = start.elapsed();
    let start = Instant::now();
    let index = PGMIndex::new(data, 32);
    let build_time = start.elapsed();
    let start = Instant::now();
    let results = index.get_many(black_box(&queries));
    let pgm_time = start.elapsed();
    assert_eq!(baseline, results);
    println!("Binary search: {binary_time:?}");
    println!("PGM build: {build_time:?}");
    println!("PGM lookup: {pgm_time:?}");
}
