use pgm_index::PGMIndex;
use rand::{Rng, SeedableRng, rngs::StdRng};

fn check_results<K: Ord + Copy + std::fmt::Debug>(
    data: &[K],
    queries: &[K],
    results: &[Option<usize>],
) {
    assert_eq!(results.len(), queries.len());
    for (&query, &position) in queries.iter().zip(results) {
        assert_eq!(
            position.map(|index| data[index]),
            data.binary_search(&query).ok().map(|index| data[index]),
            "lookup for {query:?}",
        );
    }
}

#[test]
fn lookup_paths_match_binary_search_for_irregular_unsigned_keys() {
    let mut rng = StdRng::seed_from_u64(42);
    let mut data = vec![0, 1, 2, u64::MAX - 2, u64::MAX - 1, u64::MAX];
    data.extend((0..1500).map(|_| rng.r#gen::<u64>()));
    data.extend((0..500).map(|i| i / 8));
    data.extend(std::iter::repeat_n(1 << 63, 80));
    data.sort_unstable();
    let mut queries = Vec::new();
    for &key in &data {
        queries.extend([key, key.saturating_sub(1), key.saturating_add(1)]);
    }
    use rand::seq::SliceRandom;
    queries.shuffle(&mut rng);
    let expected_hits = queries
        .iter()
        .filter(|key| data.binary_search(key).is_ok())
        .count();

    for epsilon in [1, 16, 32, 128, usize::MAX] {
        let index = PGMIndex::new(data.clone(), epsilon);
        let single: Vec<_> = queries.iter().map(|&key| index.get(key)).collect();
        check_results(&data, &queries, &single);
        assert_eq!(index.get_many(&queries), single);
        assert_eq!(index.get_many_parallel(&queries), single);
        assert_eq!(index.count_hits_parallel(&queries), expected_hits);
        assert!(index.get_many_parallel(&[]).is_empty());
    }
}

#[test]
fn signed_and_u32_lookups_match_binary_search() {
    let signed = [i64::MIN, i64::MIN + 1, -100, -2, -2, -1, 0, 2, i64::MAX];
    let queries = [i64::MIN, i64::MIN + 2, -101, -100, -2, -1, 0, 1, i64::MAX];
    let index = PGMIndex::new(signed.to_vec(), 1);
    check_results(&signed, &queries, &index.get_many(&queries));

    let unsigned: Vec<u32> = (0..600).map(|n| u32::MAX - (600 - n) * 7).collect();
    let queries = [0, unsigned[0], unsigned[81], unsigned[82] + 1, u32::MAX];
    let index = PGMIndex::new(unsigned.clone(), 32);
    check_results(&unsigned, &queries, &index.get_many(&queries));
}

#[test]
fn model_keeps_dense_clusters_across_the_u64_domain_compact() {
    let last = u64::MAX - 1;
    let data: Vec<_> = (0..4096)
        .map(|n| n * 2)
        .chain((0..4096).rev().map(|n| last - n * 2))
        .collect();
    let index = PGMIndex::new(data.clone(), 16);
    assert!(index.segment_count() <= 4, "{}", index.segment_count());

    for key in data
        .iter()
        .flat_map(|&key| [key, key + 1])
        .chain([u64::MAX / 2])
    {
        assert_eq!(index.get(key), data.binary_search(&key).ok());
        assert_eq!(
            index.lower_bound(key),
            data.partition_point(|&value| value < key)
        );
    }
}

#[test]
fn batch_lookups_replace_results_without_reallocating_reserved_storage() {
    let index = PGMIndex::new(vec![10u64, 20, 30, 40], 2);
    let mut results = Vec::with_capacity(8);
    let allocation = results.as_ptr();

    results.extend([Some(100); 8]);
    index.get_many_into(&[40, 5, 10], &mut results);
    assert_eq!(results, [Some(3), None, Some(0)]);
    assert_eq!(results.as_ptr(), allocation);

    index.get_many_parallel_into(&[5, 20, 10, 20], &mut results);
    assert_eq!(results, [None, Some(1), Some(0), Some(1)]);
    assert_eq!(results.as_ptr(), allocation);

    index.get_many_into(&[], &mut results);
    assert!(results.is_empty());
    index.get_many_parallel_into(&[30], &mut results);
    assert_eq!(results, [Some(2)]);
    index.get_many_parallel_into(&[], &mut results);
    assert!(results.is_empty());
    assert_eq!(results.as_ptr(), allocation);
}

#[test]
fn sorted_batches_match_first_positions_and_preserve_results_on_invalid_order() {
    use pgm_index::UnsortedQueries;

    let mut data: Vec<_> = (1..=20_000_i64).flat_map(|n| [n * 3, n * 3]).collect();
    data.insert(0, i64::MIN);
    data.push(i64::MAX - 1);
    let index = PGMIndex::new(data.clone(), 16);
    let mut results = Vec::with_capacity(512);
    let allocation = results.as_ptr();

    let mut queries = vec![i64::MIN, -1, 0, 3, 3, 4, 6];
    queries.extend((1..=250).map(|n| n * 239));
    queries.extend([60_001, i64::MAX - 1, i64::MAX]);
    let expected: Vec<_> = queries
        .iter()
        .map(|key| {
            let pos = data.partition_point(|value| value < key);
            (data.get(pos) == Some(key)).then_some(pos)
        })
        .collect();
    index.get_many_sorted_into(&queries, &mut results).unwrap();
    assert_eq!(results, expected);
    assert_eq!(results.as_ptr(), allocation);

    assert_eq!(
        index.get_many_sorted_into(&[3, 6, 4], &mut results),
        Err(UnsortedQueries),
    );
    assert_eq!(results, expected);
    index.get_many_sorted_into(&[], &mut results).unwrap();
    assert!(results.is_empty());
    index
        .get_many_sorted_into(&[i64::MAX], &mut results)
        .unwrap();
    assert_eq!(results, [None]);
    assert_eq!(results.as_ptr(), allocation);
}
