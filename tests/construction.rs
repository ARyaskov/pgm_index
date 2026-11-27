use pgm_index::{BuildError, PGMIndex};

#[test]
fn fallible_construction_checks_inputs() {
    assert_eq!(
        PGMIndex::try_new(vec![1u64], 0).unwrap_err(),
        BuildError::ZeroEpsilon,
    );
    assert_eq!(
        PGMIndex::<u64>::try_new(vec![], 1).unwrap_err(),
        BuildError::EmptyData,
    );
    assert_eq!(
        PGMIndex::try_new(vec![2u64, 1], 1).unwrap_err(),
        BuildError::UnsortedData,
    );

    let index = PGMIndex::try_new(vec![1u64, 1, 2], 1).unwrap();
    assert_eq!(index.data(), &[1, 1, 2]);
    assert_eq!(index.epsilon(), 1);
}

#[cfg(feature = "serde")]
#[test]
fn snapshot_round_trip_and_legacy_map_loading() {
    let index = PGMIndex::new(vec![1u64, 5, 9], 2);
    let value = serde_json::to_value(&index).unwrap();
    assert_eq!(
        value,
        serde_json::json!({"version": 1, "epsilon": 2, "data": [1, 5, 9]})
    );
    let restored: PGMIndex<u64> = serde_json::from_value(value).unwrap();
    assert_eq!(restored.data(), index.data());
    assert_eq!(restored.epsilon(), index.epsilon());
    assert_eq!(restored.get(9), Some(2));

    let legacy = r#"{"epsilon":2,"data":[1,5,9],"segments":[],"segment_max_err":[],"segment_lookup":[],"lookup_scale":0.0,"min_key_i128":1,"key_scale_shift":0}"#;
    let restored: PGMIndex<u64> = serde_json::from_str(legacy).unwrap();
    assert_eq!(restored.get(5), Some(1));

    for invalid in [
        r#"{"version":2,"epsilon":2,"data":[1]}"#,
        r#"{"version":1,"epsilon":0,"data":[1]}"#,
        r#"{"version":1,"epsilon":2,"data":[2,1]}"#,
        r#"{"epsilon":2,"data":[]}"#,
    ] {
        assert!(serde_json::from_str::<PGMIndex<u64>>(invalid).is_err());
    }
}
