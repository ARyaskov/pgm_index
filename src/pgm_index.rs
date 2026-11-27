//! # Ultra-Optimized PGM-Index Implementation
//!
//! A high-performance implementation of the Piecewise Geometric Model (PGM) Index
//! with SIMD optimizations and parallel processing.

mod model;
mod window;

use model::Model;
use num_traits::ToPrimitive;
use rayon::prelude::*;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::{Bound, Range, RangeBounds};
use std::sync::Arc;
use std::time::{Duration, Instant};

type Idx = usize;

/// A primitive integer key supported by the index.
pub trait Key: window::WindowSearch + Send + Sync + ToPrimitive + fmt::Debug + 'static {}

impl Key for u32 {}
impl Key for u64 {}

macro_rules! impl_scalar_keys {
    ($($key:ty),+ $(,)?) => {
        $(
            impl Key for $key {}
            impl window::WindowSearch for $key {}
        )+
    };
}

impl_scalar_keys!(u8, i8, u16, i16, i32, i64, usize, isize);

/// Linear segment: y = slope * x + intercept  (x — key, y — index)
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Segment<K: Key> {
    pub min_key: K,
    pub max_key: K,
    pub slope: f64,
    pub intercept: f64,
    pub start_idx: Idx,
    pub end_idx: Idx,
}

/// Lightweight stats for export
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Clone, Debug, Default)]
pub struct PGMStats {
    pub segments: usize,
    pub avg_segment_size: f64,
    pub memory_bytes: usize,
    /// Batch queries resolved in their initial prediction window.
    pub hits_in_window_queries: usize,
    /// Sum of initial window lengths for batch queries, saturated at `usize::MAX`.
    ///
    /// This counts candidate positions rather than comparisons. Queries outside
    /// the indexed key range contribute zero.
    pub window_probes_total: usize,
    /// Batch queries that used an expanded window or searched outside the window.
    pub fallback_used: usize,
}

/// Invalid input supplied when building an index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildError {
    ZeroEpsilon,
    EmptyData,
    UnsortedData,
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ZeroEpsilon => "epsilon must be > 0",
            Self::EmptyData => "data must not be empty",
            Self::UnsortedData => "data must be sorted",
        })
    }
}

impl std::error::Error for BuildError {}

/// A sorted batch contained keys in descending order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsortedQueries;

impl fmt::Display for UnsortedQueries {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("query keys must be sorted in ascending order")
    }
}

impl std::error::Error for UnsortedQueries {}

/// Time spent in the main construction phases, excluding input creation.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuildTimings {
    /// Fitting the model and validating ascending key order.
    pub segmentation: Duration,
    /// Measuring prediction errors across the fitted segments.
    pub error_scan: Duration,
    /// Building the segment routing directory, if one is needed.
    pub routing: Duration,
    /// Moving the input keys to the index's shared storage.
    pub key_storage: Duration,
}

fn measure_build<T>(elapsed: Option<&mut Duration>, run: impl FnOnce() -> T) -> T {
    if let Some(elapsed) = elapsed {
        let start = Instant::now();
        let result = run();
        *elapsed = start.elapsed();
        result
    } else {
        run()
    }
}

#[derive(Debug)]
pub struct PGMIndex<K: Key> {
    epsilon: usize,
    data: Arc<[K]>,
    model: Arc<Model<K>>,
    #[cfg(feature = "metrics")]
    metrics: std::sync::Mutex<LookupMetrics>,
}

impl<K: Key> Clone for PGMIndex<K> {
    fn clone(&self) -> Self {
        Self {
            epsilon: self.epsilon,
            data: self.data.clone(),
            model: Arc::clone(&self.model),
            #[cfg(feature = "metrics")]
            metrics: std::sync::Mutex::new(self.metrics.lock().unwrap().clone()),
        }
    }
}

impl<K: Key> PGMIndex<K> {
    /// Build an index over nonempty keys sorted in ascending order.
    ///
    /// # Panics
    ///
    /// Panics if the input is empty, unsorted, or epsilon is zero.
    pub fn new(data: Vec<K>, epsilon: usize) -> Self {
        Self::try_new(data, epsilon).unwrap_or_else(|err| panic!("{err}"))
    }

    /// Build an index, returning an error for invalid input.
    pub fn try_new(data: Vec<K>, epsilon: usize) -> Result<Self, BuildError> {
        Self::try_build(data, epsilon, None)
    }

    /// Build an index using an existing shared slice without copying its keys.
    ///
    /// The keys must be nonempty and sorted in ascending order, and epsilon
    /// must be positive.
    pub fn try_from_arc(data: Arc<[K]>, epsilon: usize) -> Result<Self, BuildError> {
        Self::try_build(data, epsilon, None)
    }

    /// Build an index and return the time spent in each construction phase.
    #[cfg(feature = "metrics")]
    pub fn try_new_profiled(
        data: Vec<K>,
        epsilon: usize,
    ) -> Result<(Self, BuildTimings), BuildError> {
        let mut timings = BuildTimings::default();
        let index = Self::try_build(data, epsilon, Some(&mut timings))?;
        Ok((index, timings))
    }

    fn try_build(
        data: impl AsRef<[K]> + Into<Arc<[K]>>,
        epsilon: usize,
        mut timings: Option<&mut BuildTimings>,
    ) -> Result<Self, BuildError> {
        if epsilon == 0 {
            return Err(BuildError::ZeroEpsilon);
        }
        let keys = data.as_ref();
        if keys.is_empty() {
            return Err(BuildError::EmptyData);
        }
        let model = Arc::new(Model::build(keys, epsilon, timings.as_deref_mut())?);
        let data = measure_build(timings.map(|value| &mut value.key_storage), || data.into());
        Ok(Self {
            epsilon,
            data,
            model,
            #[cfg(feature = "metrics")]
            metrics: std::sync::Mutex::new(LookupMetrics::default()),
        })
    }

    /// The indexed keys in ascending order.
    pub fn data(&self) -> &[K] {
        &self.data
    }

    /// The target prediction error used to build the index.
    pub fn epsilon(&self) -> usize {
        self.epsilon
    }

    /// Return model statistics and cumulative counters for batches using model lookup.
    pub fn stats(&self) -> PGMStats {
        #[cfg(feature = "metrics")]
        let totals = self.metrics.lock().unwrap().clone();
        #[cfg(not(feature = "metrics"))]
        let totals = LookupMetrics::default();
        PGMStats {
            segments: self.segment_count(),
            avg_segment_size: self.avg_segment_size(),
            memory_bytes: self.memory_usage(),
            hits_in_window_queries: totals.hits_in_window_queries,
            window_probes_total: totals.window_probes_total,
            fallback_used: totals.fallback_used,
        }
    }

    pub fn segment_count(&self) -> usize {
        self.model.segment_count()
    }

    pub fn avg_segment_size(&self) -> f64 {
        (self.data.len() as f64) / self.segment_count() as f64
    }

    /// Estimate bytes retained by the keys and model, including shared storage.
    ///
    /// Allocator overhead and reference counts are excluded. Cloned indexes
    /// share the allocations, so summing their estimates counts them repeatedly.
    pub fn memory_usage(&self) -> usize {
        std::mem::size_of_val(self.data()) + self.model.heap_bytes()
    }

    /// Find the position of an equal key, if one exists.
    ///
    /// If the key occurs more than once, any matching position may be returned.
    #[inline]
    pub fn get(&self, key: K) -> Option<usize> {
        self.lookup(key, None)
    }

    /// Return the first position whose key is greater than or equal to `key`.
    ///
    /// Returns `data().len()` if there is no such key.
    #[inline]
    pub fn lower_bound(&self, key: K) -> usize {
        self.data.partition_point(|&value| value < key)
    }

    /// Return the first position whose key is strictly greater than `key`.
    ///
    /// Returns `data().len()` if there is no such key.
    #[inline]
    pub fn upper_bound(&self, key: K) -> usize {
        self.data.partition_point(|&value| value <= key)
    }

    /// Return the positions of all equal keys, or an empty range at the insertion point.
    pub fn equal_range(&self, key: K) -> Range<usize> {
        let start = self.lower_bound(key);
        let end = if self.data.get(start) == Some(&key) {
            self.upper_bound(key)
        } else {
            start
        };
        start..end
    }

    /// Borrow the keys between the given bounds. Reversed bounds give an empty slice.
    pub fn range(&self, bounds: impl RangeBounds<K>) -> &[K] {
        let start = match bounds.start_bound() {
            Bound::Included(&key) => self.lower_bound(key),
            Bound::Excluded(&key) => self.upper_bound(key),
            Bound::Unbounded => 0,
        };
        let end = match bounds.end_bound() {
            Bound::Included(&key) => self.upper_bound(key),
            Bound::Excluded(&key) => self.lower_bound(key),
            Bound::Unbounded => self.data.len(),
        };
        &self.data[start..end.max(start)]
    }

    #[inline]
    fn search_window(&self, center: usize, radius: usize) -> Range<usize> {
        let start = center.saturating_sub(radius);
        let end = center
            .saturating_add(radius)
            .saturating_add(1)
            .min(self.data.len());
        start..end
    }

    #[inline]
    fn lookup(&self, key: K, mut metrics: Option<&mut LookupMetrics>) -> Option<usize> {
        if key < self.data[0] || key > self.data[self.data.len() - 1] {
            return None;
        }

        let (center, max_err) = self.model.predict(key);
        let mut window = self.search_window(center, self.epsilon);
        if let Some(m) = metrics.as_deref_mut() {
            m.window_probes_total = m.window_probes_total.saturating_add(window.len());
        }
        if let Some(pos) = window::search(&self.data[window.clone()], key) {
            if let Some(m) = metrics {
                m.hits_in_window_queries = m.hits_in_window_queries.saturating_add(1);
            }
            return Some(window.start + pos);
        }

        let mut used_fallback = false;
        if max_err > self.epsilon {
            window = self.search_window(center, max_err);
            used_fallback = true;
            if let Some(pos) = window::search(&self.data[window.clone()], key) {
                if let Some(m) = metrics {
                    m.fallback_used = m.fallback_used.saturating_add(1);
                }
                return Some(window.start + pos);
            }
        }

        // Sorted endpoints rule out one or both complements of the model window.
        let outside = if key < self.data[window.start] {
            0..window.start
        } else if key > self.data[window.end - 1] {
            window.end..self.data.len()
        } else {
            0..0
        };
        if let Some(m) = metrics
            && (used_fallback || !outside.is_empty())
        {
            m.fallback_used = m.fallback_used.saturating_add(1);
        }
        self.data[outside.clone()]
            .binary_search(&key)
            .ok()
            .map(|pos| outside.start + pos)
    }

    /// Look up keys in parallel, preserving their input order.
    pub fn get_many_parallel(&self, keys: &[K]) -> Vec<Option<usize>> {
        let mut results = Vec::with_capacity(keys.len());
        self.get_many_parallel_into(keys, &mut results);
        results
    }

    /// Replace the results with parallel lookups in input order, reusing capacity.
    pub fn get_many_parallel_into(&self, keys: &[K], results: &mut Vec<Option<usize>>) {
        #[cfg(feature = "metrics")]
        {
            results.resize(keys.len(), None);
            let metrics = results
                .par_iter_mut()
                .zip(keys)
                .fold(LookupMetrics::default, |mut local, (result, &key)| {
                    *result = self.lookup(key, Some(&mut local));
                    local
                })
                .reduce(LookupMetrics::default, LookupMetrics::merge);
            self.add_metrics(metrics);
        }
        #[cfg(not(feature = "metrics"))]
        keys.par_iter()
            .map(|&key| self.get(key))
            .collect_into_vec(results);
    }

    /// Look up keys sequentially, preserving their input order.
    pub fn get_many(&self, keys: &[K]) -> Vec<Option<usize>> {
        let mut results = Vec::with_capacity(keys.len());
        self.get_many_into(keys, &mut results);
        results
    }

    /// Replace the results with sequential lookups in input order, reusing capacity.
    pub fn get_many_into(&self, keys: &[K], results: &mut Vec<Option<usize>>) {
        results.clear();
        #[cfg(feature = "metrics")]
        {
            let mut local = LookupMetrics::default();
            results.extend(keys.iter().map(|&key| self.lookup(key, Some(&mut local))));
            self.add_metrics(local);
        }
        #[cfg(not(feature = "metrics"))]
        results.extend(keys.iter().map(|&key| self.get(key)));
    }

    /// Replace the results with lookups for keys sorted in ascending order.
    ///
    /// Returns the first matching position for each key, reusing the result buffer.
    /// An unsorted batch returns an error and leaves the buffer untouched.
    /// This method bypasses model lookup and its metrics.
    pub fn get_many_sorted_into(
        &self,
        keys: &[K],
        results: &mut Vec<Option<usize>>,
    ) -> Result<(), UnsortedQueries> {
        if !keys.is_sorted() {
            return Err(UnsortedQueries);
        }
        results.clear();
        let mut cursor = keys.first().map_or(0, |&key| self.lower_bound(key));
        results.extend(keys.iter().map(|&key| {
            cursor += advance_sorted_cursor(&self.data[cursor..], key);
            (self.data.get(cursor) == Some(&key)).then_some(cursor)
        }));
        Ok(())
    }

    /// Parallel batch hit count (useful for throughput microbenchmarks).
    pub fn count_hits_parallel(&self, keys: &[K]) -> usize {
        #[cfg(feature = "metrics")]
        let (hits, metrics) = keys
            .par_iter()
            .fold(
                || (0usize, LookupMetrics::default()),
                |mut acc, &k| {
                    if self.lookup(k, Some(&mut acc.1)).is_some() {
                        acc.0 += 1;
                    }
                    acc
                },
            )
            .reduce(
                || (0usize, LookupMetrics::default()),
                |a, b| (a.0 + b.0, a.1.merge(b.1)),
            );
        #[cfg(feature = "metrics")]
        {
            self.add_metrics(metrics);
            hits
        }
        #[cfg(not(feature = "metrics"))]
        {
            keys.par_iter().filter(|&&k| self.get(k).is_some()).count()
        }
    }
}

fn advance_sorted_cursor<K: Key>(remaining: &[K], key: K) -> usize {
    if remaining.first().is_none_or(|&value| value >= key) {
        return 0;
    }

    // Exponentially bracket the first possible match without walking over large gaps.
    let (mut low, mut high) = (1, 1usize);
    while high < remaining.len() && remaining[high] < key {
        low = high + 1;
        high = high.saturating_mul(2);
    }
    low + remaining[low..high.min(remaining.len())].partition_point(|&value| value < key)
}

#[derive(Clone, Default, Debug)]
struct LookupMetrics {
    hits_in_window_queries: usize,
    window_probes_total: usize,
    fallback_used: usize,
}

#[cfg(feature = "metrics")]
impl LookupMetrics {
    fn merge(mut self, other: Self) -> Self {
        self.hits_in_window_queries = self
            .hits_in_window_queries
            .saturating_add(other.hits_in_window_queries);
        self.window_probes_total = self
            .window_probes_total
            .saturating_add(other.window_probes_total);
        self.fallback_used = self.fallback_used.saturating_add(other.fallback_used);
        self
    }
}

#[cfg(feature = "metrics")]
impl<K: Key> PGMIndex<K> {
    fn add_metrics(&self, local: LookupMetrics) {
        let mut totals = self.metrics.lock().unwrap();
        *totals = std::mem::take(&mut *totals).merge(local);
    }
}

#[cfg(feature = "serde")]
mod serde_impl {
    use super::*;
    use serde::{Deserializer, Serializer, de};

    const SNAPSHOT_VERSION: u32 = 1;

    #[derive(Serialize, Deserialize)]
    struct Snapshot<D> {
        #[serde(default)]
        version: Option<u32>,
        epsilon: usize,
        data: D,
    }

    impl<K: Key + Serialize> Serialize for PGMIndex<K> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            Snapshot {
                version: Some(SNAPSHOT_VERSION),
                epsilon: self.epsilon(),
                data: self.data(),
            }
            .serialize(serializer)
        }
    }

    impl<'de, K: Key + Deserialize<'de>> Deserialize<'de> for PGMIndex<K> {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            let snapshot = Snapshot::<Vec<K>>::deserialize(deserializer)?;
            if let Some(version) = snapshot.version
                && version != SNAPSHOT_VERSION
            {
                return Err(de::Error::custom(format_args!(
                    "unsupported PGM index snapshot version {version}"
                )));
            }
            Self::try_new(snapshot.data, snapshot.epsilon).map_err(de::Error::custom)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_build_and_query() {
        let data: Vec<u64> = (0..10_000).collect();
        for &eps in &[16usize, 32, 64, 128] {
            let idx = PGMIndex::new(data.clone(), eps);
            assert!(idx.segment_count() >= 1);
            for &k in &[0u64, 1234, 9999] {
                let got = idx.get(k);
                assert_eq!(got, Some(k as usize));
            }
        }
    }

    #[test]
    fn epsilon_monotonicity_on_segments() {
        let data: Vec<u64> = (0..100_000).collect();
        let idx16 = PGMIndex::new(data.clone(), 16);
        let idx128 = PGMIndex::new(data, 128);
        assert!(idx16.segment_count() >= idx128.segment_count());
    }

    #[test]
    fn lookup_with_maximum_epsilon() {
        let index = PGMIndex::new(vec![1u64, 42, 100], usize::MAX);
        assert_eq!(index.get(1), Some(0));
        assert_eq!(index.get(42), Some(1));
        assert_eq!(index.get(100), Some(2));
        assert_eq!(index.get(43), None);
    }

    #[test]
    fn cloning_shares_the_immutable_index() {
        let index = PGMIndex::new(vec![1u64, 5, 9], 2);
        let copy = index.clone();
        assert!(Arc::ptr_eq(&index.data, &copy.data));
        assert!(Arc::ptr_eq(&index.model, &copy.model));
        assert_eq!(copy.get(5), Some(1));
    }

    #[cfg(feature = "metrics")]
    #[test]
    fn query_counters_saturate_locally_and_when_merging_batches() {
        let index = PGMIndex::new(vec![1u64, 3, 5], usize::MAX);
        let mut local = LookupMetrics {
            hits_in_window_queries: usize::MAX,
            window_probes_total: usize::MAX - 1,
            fallback_used: usize::MAX,
        };
        assert_eq!(index.lookup(3, Some(&mut local)), Some(1));
        assert_eq!(local.window_probes_total, usize::MAX);
        assert_eq!(local.hits_in_window_queries, usize::MAX);

        index.add_metrics(local);
        assert_eq!(index.get_many(&[3, 4]), [Some(1), None]);
        assert_eq!(index.get_many_parallel(&[1, 7]), [Some(0), None]);
        index.add_metrics(LookupMetrics {
            fallback_used: 1,
            ..LookupMetrics::default()
        });
        let stats = index.stats();
        assert_eq!(stats.window_probes_total, usize::MAX);
        assert_eq!(stats.hits_in_window_queries, usize::MAX);
        assert_eq!(stats.fallback_used, usize::MAX);
    }
}
