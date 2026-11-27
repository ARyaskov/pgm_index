use pgm_index::PGMIndex;
use std::ops::Bound::{Excluded, Included, Unbounded};

#[test]
fn bounds_match_slice_partitions() {
    let mut data = vec![i64::MIN, i64::MIN + 1, -1000, -1000, -2];
    data.extend(std::iter::repeat_n(10, 400));
    data.extend([11, 12, 1000, i64::MAX]);
    for epsilon in [1, 32, usize::MAX] {
        let index = PGMIndex::new(data.clone(), epsilon);
        for key in [
            i64::MIN,
            i64::MIN + 2,
            -1001,
            -1000,
            -999,
            0,
            9,
            10,
            11,
            12,
            999,
            1000,
            1001,
            i64::MAX,
        ] {
            let low = data.partition_point(|&value| value < key);
            let high = data.partition_point(|&value| value <= key);
            assert_eq!(index.lower_bound(key), low, "lower bound for {key}");
            assert_eq!(index.upper_bound(key), high, "upper bound for {key}");
            assert_eq!(index.equal_range(key), low..high, "equal range for {key}");
        }
    }
}

#[test]
fn ranges_support_inclusive_exclusive_and_open_ends() {
    let index = PGMIndex::new(vec![1u64, 3, 3, 5, 8, 8], 1);
    assert_eq!(index.range(..), index.data());
    assert_eq!(index.range(..3), &[1]);
    assert_eq!(index.range(3..=5), &[3, 3, 5]);
    assert_eq!(index.range(8..), &[8, 8]);
    assert_eq!(index.range((Excluded(3), Included(8))), &[5, 8, 8]);
    assert_eq!(index.range((Unbounded, Included(0))), &[]);
    assert!(index.range((Included(5), Excluded(3))).is_empty());
    assert!(index.range(9..).is_empty());
    assert_eq!(index.equal_range(4), 3..3);
}
