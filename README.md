# pgm_index

A learned index for exact lookup in sorted numeric data. A piecewise linear model
predicts a position, then the index searches a local window. When the window
cannot rule out a match, lookup can fall back to binary search over the relevant
part of the sorted data.

The model is based on the [PGM-index paper](https://doi.org/10.1145/3373718.3394764)
by Paolo Ferragina and Giorgio Vinciguerra.

## Usage

This release targets Rust 1.100 or later.

```toml
[dependencies]
pgm_index = "0.4"
```

```rust
use pgm_index::PGMIndex;

fn main() {
    let index = PGMIndex::new(vec![5_u64, 9, 12, 20], 32);

    assert_eq!(index.get(9), Some(1));
    assert_eq!(index.get_many(&[12, 7]), vec![Some(2), None]);
    assert_eq!(index.lower_bound(7), 1);
    assert_eq!(index.range(9..=12), &[9, 12]);
}
```

Input keys must be nonempty and sorted in ascending order. Duplicates are
allowed. Exact lookup can return any matching position. Epsilon is the target
prediction error used to build the model. Use `PGMIndex::try_new` to report invalid
input without panicking. Parallel lookups use Rayon and preserve query order.
Use `PGMIndex::try_from_arc` to index an existing `Arc<[K]>` without copying keys.
Use `get_many_into` or `get_many_parallel_into` to reuse the same result vector
across batches.
For ascending queries, `get_many_sorted_into` can reuse the previous search
position and returns the first occurrence of each matching key.

Use `lower_bound` or `upper_bound` for insertion positions, `equal_range` for
positions of duplicate keys, and `range` to borrow a slice between key bounds.

## Benchmarks

```sh
cargo run --release --example simple_benchmark
python3 scripts/benchmark_report.py --run --threads 4
python3 scripts/benchmark_report.py path/to/campaign
```

The example compares serial batch outputs and checks that the results agree.
Criterion measures construction, exact lookup, lower bounds, and serial and
parallel batch throughput. Exact lookup and lower bounds cover datasets of
4,096 to 1,000,000 keys with 10%, 50%, and 90% target hit rates. Each comparison
uses identical queries and output types. Construction timings exclude input
cloning. The report estimates how many exact lookups repay construction from
median timings. A row shows `none` when exact lookup is as slow as or slower
than the baseline. It shows `n/a` for lower bounds, which search the slice
directly.

To measure dense clusters separated by a wide gap and print segment and fallback
counts:

```sh
python3 scripts/benchmark_report.py --run --features metrics --filter 'wide_clusters/65536'
```

The runner creates a fresh directory under `target/benchmark-runs` and prints
its path. Each report uses one completed campaign and includes its Git revision,
Rayon thread count, and features. With the `metrics` feature,
`PGMIndex::try_new_profiled` reports the time spent in construction phases.
Compare runs on the same machine with the same toolchain and feature flags.

## Upgrading

Use `data()` and `epsilon()` to read the index inputs. The application owns the
allocator and may configure Rayon before starting parallel work. Applications
that previously enabled the `jemalloc` feature can configure their own global
allocator.

With the `serde` feature, snapshots contain a version, the sorted keys, and epsilon.
Loading builds and validates a fresh model. Legacy JSON snapshots still load. For
legacy binary snapshots, open them with the previous version and export the sorted keys
and epsilon before upgrading.

## Releasing

Set the package version in `Cargo.toml` and push the matching stable tag, such as
`v0.4.0`, or publish a GitHub Release for that tag. The workflow verifies the
tagged source and publishes it to crates.io. A tag push also creates a GitHub
Release after publication. An existing crate version is skipped on reruns.

Configure [Trusted Publishing](https://crates.io/crates/pgm_index/settings) for
the `pgm_index` crate with GitHub owner `ARyaskov`, repository `pgm_index`, and
workflow filename `release-on-tag.yml`. Leave the environment field blank.
The workflow uses a short-lived OIDC token.

## License

MIT
