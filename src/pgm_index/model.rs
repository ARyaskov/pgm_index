use super::{BuildError, BuildTimings, Key, measure_build};
use rayon::prelude::*;
use std::mem::size_of;

const DIRECT_SEGMENT_LIMIT: usize = 16;
const PARALLEL_SCAN_MIN_LEN: usize = 50_000;

#[derive(Debug)]
pub(super) struct Model<K> {
    scale: KeyScale,
    segments: SegmentTable<K>,
    lookup: Vec<usize>,
    lookup_scale: f64,
}

#[derive(Debug)]
struct SegmentTable<K> {
    min_keys: Vec<K>,
    max_keys: Vec<K>,
    slopes: Vec<f64>,
    starts: Vec<usize>,
    ends: Vec<usize>,
    errors: Vec<usize>,
}

impl<K: Key> SegmentTable<K> {
    fn scan_errors(&mut self, data: &[K]) {
        let count = self.starts.len();
        self.errors.resize(count, 0);
        let keys = |i: usize| &data[self.starts[i]..self.ends[i]];
        let long_segments = (0..count)
            .filter(|&i| keys(i).len() >= PARALLEL_SCAN_MIN_LEN)
            .count();
        // Only parallelize by segment when long segments can fill the pool.
        // With fewer, let Rayon split the keys of each long segment.
        if long_segments >= 2 && long_segments >= rayon::current_num_threads() {
            self.errors
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, error)| {
                    *error = scan_error(keys(i), self.slopes[i], false);
                });
        } else {
            for (i, error) in self.errors.iter_mut().enumerate() {
                let keys = keys(i);
                *error = scan_error(keys, self.slopes[i], keys.len() >= PARALLEL_SCAN_MIN_LEN);
            }
        }
    }

    fn heap_bytes(&self) -> usize {
        (self.min_keys.capacity() + self.max_keys.capacity()) * size_of::<K>()
            + self.slopes.capacity() * size_of::<f64>()
            + (self.starts.capacity() + self.ends.capacity() + self.errors.capacity())
                * size_of::<usize>()
    }
}

#[derive(Clone, Copy, Debug)]
struct KeyScale {
    origin: i128,
    shift: u32,
}

impl KeyScale {
    fn new<K: Key>(min_key: K, max_key: K) -> Self {
        let origin = min_key.to_i128().unwrap();
        let span = (max_key.to_i128().unwrap() - origin).unsigned_abs();
        let shift = (u128::BITS - span.leading_zeros()).saturating_sub(52);
        Self { origin, shift }
    }

    #[inline]
    fn coordinate(self, key: i128) -> f64 {
        ((key - self.origin) >> self.shift) as f64
    }
}

impl<K: Key> Model<K> {
    pub(super) fn build(
        data: &[K],
        epsilon: usize,
        mut timings: Option<&mut BuildTimings>,
    ) -> Result<Self, BuildError> {
        let mut segments = measure_build(
            timings.as_deref_mut().map(|value| &mut value.segmentation),
            || fit_segments(data, epsilon),
        )?;
        measure_build(
            timings.as_deref_mut().map(|value| &mut value.error_scan),
            || segments.scan_errors(data),
        );
        let scale = KeyScale::new(data[0], data[data.len() - 1]);
        let (lookup, lookup_scale) = measure_build(timings.map(|value| &mut value.routing), || {
            make_lookup_table(&segments.max_keys, scale)
        });
        Ok(Self {
            scale,
            segments,
            lookup,
            lookup_scale,
        })
    }

    pub(super) fn segment_count(&self) -> usize {
        self.segments.min_keys.len()
    }

    pub(super) fn heap_bytes(&self) -> usize {
        size_of::<Self>() + self.segments.heap_bytes() + self.lookup.capacity() * size_of::<usize>()
    }

    #[inline]
    pub(super) fn predict(&self, key: K) -> (usize, usize) {
        let key_i128 = key.to_i128().unwrap();
        let segment = self.segment_for_key(key, key_i128);
        let origin = self.segments.min_keys[segment].to_i128().unwrap();
        let center = predict_index(
            (key_i128 - origin) as f64,
            self.segments.slopes[segment],
            self.segments.starts[segment],
            self.segments.ends[segment] - 1,
        );
        (center, self.segments.errors[segment])
    }

    #[inline]
    fn segment_for_key(&self, key: K, key_i128: i128) -> usize {
        let max_keys = &self.segments.max_keys;
        if max_keys.len() == 1 {
            return 0;
        }
        let (start, end) = if self.lookup.is_empty() {
            (0, max_keys.len())
        } else {
            let x = self.scale.coordinate(key_i128);
            let bin = ((x * self.lookup_scale) as usize).min(self.lookup.len() - 2);
            let start = self.lookup[bin];
            (start, self.lookup[bin + 1].max(start + 1))
        };
        let relative = max_keys[start..end].partition_point(|&max_key| max_key < key);
        let index = (start + relative).min(max_keys.len() - 1);
        if index > 0 && key < self.segments.min_keys[index] {
            index - 1
        } else {
            index
        }
    }
}

fn fit_segments<K: Key>(data: &[K], epsilon: usize) -> Result<SegmentTable<K>, BuildError> {
    let mut segments = SegmentTable {
        min_keys: Vec::new(),
        max_keys: Vec::new(),
        slopes: Vec::new(),
        starts: Vec::new(),
        ends: Vec::new(),
        errors: Vec::new(),
    };
    let epsilon = epsilon as f64;
    let mut start = 0;
    let mut origin = data[start].to_i128().unwrap();
    let mut slope_low = f64::NEG_INFINITY;
    let mut slope_high = f64::INFINITY;
    let mut i = 1;

    while i < data.len() {
        let key = data[i];
        if key < data[i - 1] {
            return Err(BuildError::UnsortedData);
        }
        let dx = (key.to_i128().unwrap() - origin) as f64;
        let dy = (i - start) as f64;
        if dx == 0.0 {
            if dy <= epsilon {
                i += 1;
                continue;
            }
        } else {
            let next_low = slope_low.max((dy - epsilon) / dx);
            let next_high = slope_high.min((dy + epsilon) / dx);
            if next_low <= next_high {
                slope_low = next_low;
                slope_high = next_high;
                i += 1;
                continue;
            }
        }

        let end = i - 1;
        push_segment(&mut segments, data, start, end, (slope_low, slope_high));
        // Adjacent segments share their boundary point. With epsilon >= 1 the
        // first point after an anchor always fits, so the anchor advances.
        debug_assert!(end > start);
        start = end;
        origin = data[start].to_i128().unwrap();
        slope_low = f64::NEG_INFINITY;
        slope_high = f64::INFINITY;
    }

    push_segment(
        &mut segments,
        data,
        start,
        data.len() - 1,
        (slope_low, slope_high),
    );
    Ok(segments)
}

fn push_segment<K: Key>(
    table: &mut SegmentTable<K>,
    data: &[K],
    start: usize,
    end: usize,
    slopes: (f64, f64),
) {
    let min_key = data[start];
    let max_key = data[end];
    let origin = min_key.to_i128().unwrap();
    let span = (max_key.to_i128().unwrap() - origin) as f64;
    let (slope_low, slope_high) = slopes;
    let slope = if slope_low.is_finite() && slope_high.is_finite() {
        slope_low.midpoint(slope_high)
    } else if span != 0.0 {
        (end - start) as f64 / span
    } else {
        0.0
    };
    table.min_keys.push(min_key);
    table.max_keys.push(max_key);
    table.slopes.push(slope);
    table.starts.push(start);
    table.ends.push(end + 1);
}

fn scan_error<K: Key>(keys: &[K], slope: f64, parallel: bool) -> usize {
    let origin = keys[0].to_i128().unwrap();
    let end = keys.len() - 1;
    let error = |(offset, &key): (usize, &K)| {
        let delta = (key.to_i128().unwrap() - origin) as f64;
        predict_index(delta, slope, 0, end).abs_diff(offset)
    };
    if parallel {
        keys.par_iter().enumerate().map(error).max().unwrap_or(0)
    } else {
        keys.iter().enumerate().map(error).max().unwrap_or(0)
    }
}

#[inline]
fn predict_index(delta: f64, slope: f64, start: usize, end: usize) -> usize {
    start + ((slope * delta) as usize).min(end - start)
}

fn make_lookup_table<K: Key>(max_keys: &[K], scale: KeyScale) -> (Vec<usize>, f64) {
    if max_keys.len() <= DIRECT_SEGMENT_LIMIT {
        return (Vec::new(), 0.0);
    }

    let bins = max_keys.len().saturating_mul(4).clamp(1024, 1 << 20);
    let span = scale
        .coordinate(max_keys[max_keys.len() - 1].to_i128().unwrap())
        .max(1.0);
    let lookup_scale = bins as f64 / span;
    let mut seg = 0;
    let lut = (0..=bins)
        .map(|bin| {
            let coordinate = bin as f64 / lookup_scale;
            while seg + 1 < max_keys.len()
                && scale.coordinate(max_keys[seg].to_i128().unwrap()) < coordinate
            {
                seg += 1;
            }
            seg
        })
        .collect();
    (lut, lookup_scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_models_route_without_a_directory() {
        for (count, has_directory) in [
            (DIRECT_SEGMENT_LIMIT, false),
            (DIRECT_SEGMENT_LIMIT + 1, true),
        ] {
            let maxima: Vec<_> = (1..=count as u64).map(|n| n * 100).collect();
            let scale = KeyScale::new(0, *maxima.last().unwrap());
            let (lookup, _) = make_lookup_table(&maxima, scale);
            assert_eq!(!lookup.is_empty(), has_directory);
        }

        let keys: Vec<_> = (0..512_u64)
            .map(|n| n * 2 + (n / 256) * 1_000_000)
            .collect();
        let model = Model::build(&keys, 4, None).unwrap();
        assert!((2..=DIRECT_SEGMENT_LIMIT).contains(&model.segment_count()));
        assert!(model.lookup.is_empty());
        for (i, &key) in keys.iter().enumerate() {
            let (center, measured_error) = model.predict(key);
            assert!(center.abs_diff(i) <= measured_error);
        }
    }
}
