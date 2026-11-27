#![doc = include_str!("../README.md")]

mod pgm_index;

// Re-export main types
#[cfg(feature = "metrics")]
pub use pgm_index::BuildTimings;
pub use pgm_index::{BuildError, Key, PGMIndex, PGMStats, Segment, UnsortedQueries};

/// Attempt to initialize the global Rayon pool with at least four threads.
///
/// Call this before using Rayon if your application wants this policy.
/// An already initialized pool is left in place.
pub fn init_rayon_min_threads() {
    static RAYON_INIT: std::sync::Once = std::sync::Once::new();
    RAYON_INIT.call_once(|| {
        let n = std::thread::available_parallelism().map_or(4, |count| count.get().max(4));
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_functionality() {
        let data: Vec<u64> = (0..1000).collect();
        let index = PGMIndex::new(data, 32);
        assert_eq!(index.get(123), Some(123));
        assert_eq!(index.get(999), Some(999));
        assert_eq!(index.get(1000), None);
    }

    #[test]
    fn test_edge_cases() {
        // Single element
        let data = vec![42u64];
        let index = PGMIndex::new(data, 1);
        assert_eq!(index.get(42), Some(0));
        assert_eq!(index.get(41), None);

        // Two elements
        let data = vec![10u64, 20u64];
        let index = PGMIndex::new(data, 1);
        assert_eq!(index.get(10), Some(0));
        assert_eq!(index.get(20), Some(1));
    }
}
