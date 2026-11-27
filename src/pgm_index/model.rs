use super::{Key, Segment};
use rayon::prelude::*;
use std::mem::size_of;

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
    intercepts: Vec<f64>,
    starts: Vec<usize>,
    ends: Vec<usize>,
    errors: Vec<usize>,
}

impl<K: Key> SegmentTable<K> {
    fn push(&mut self, segment: Segment<K>, max_error: usize) {
        self.min_keys.push(segment.min_key);
        self.max_keys.push(segment.max_key);
        self.slopes.push(segment.slope);
        self.intercepts.push(segment.intercept);
        self.starts.push(segment.start_idx);
        self.ends.push(segment.end_idx);
        self.errors.push(max_error);
    }

    fn heap_bytes(&self) -> usize {
        (self.min_keys.capacity() + self.max_keys.capacity()) * size_of::<K>()
            + (self.slopes.capacity() + self.intercepts.capacity()) * size_of::<f64>()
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
    fn coordinate(self, key: impl Key) -> f64 {
        ((key.to_i128().unwrap() - self.origin) >> self.shift) as f64
    }
}

impl<K: Key> Model<K> {
    pub(super) fn build(data: &[K], epsilon: usize) -> Self {
        let scale = KeyScale::new(data[0], data[data.len() - 1]);
        let segments = fit_segments(data, epsilon, scale);
        let (lookup, lookup_scale) = make_lookup_table(&segments.max_keys, scale);
        Self {
            scale,
            segments,
            lookup,
            lookup_scale,
        }
    }

    pub(super) fn segment_count(&self) -> usize {
        self.segments.min_keys.len()
    }

    pub(super) fn heap_bytes(&self) -> usize {
        size_of::<Self>() + self.segments.heap_bytes() + self.lookup.capacity() * size_of::<usize>()
    }

    #[inline]
    pub(super) fn predict(&self, key: K) -> (usize, usize) {
        let x = self.scale.coordinate(key);
        let segment = self.segment_for_key(key, x);
        let center = predict_index(
            x,
            self.segments.slopes[segment],
            self.segments.intercepts[segment],
            self.segments.starts[segment],
            self.segments.ends[segment] - 1,
        );
        (center, self.segments.errors[segment])
    }

    #[inline]
    fn segment_for_key(&self, key: K, x: f64) -> usize {
        if self.lookup.is_empty() {
            return 0;
        }
        let bin = ((x * self.lookup_scale) as usize).min(self.lookup.len() - 2);
        let start = self.lookup[bin];
        let end = self.lookup[bin + 1].max(start + 1);
        let max_keys = &self.segments.max_keys;
        let relative = max_keys[start..end].partition_point(|&max_key| max_key < key);
        let index = (start + relative).min(max_keys.len() - 1);
        if index > 0 && key < self.segments.min_keys[index] {
            index - 1
        } else {
            index
        }
    }
}

fn fit_segments<K: Key>(data: &[K], epsilon: usize, scale: KeyScale) -> SegmentTable<K> {
    let mut segments = SegmentTable {
        min_keys: Vec::new(),
        max_keys: Vec::new(),
        slopes: Vec::new(),
        intercepts: Vec::new(),
        starts: Vec::new(),
        ends: Vec::new(),
        errors: Vec::new(),
    };
    let epsilon = epsilon as f64;
    let mut start = 0;
    let mut x0 = scale.coordinate(data[start]);
    let mut slope_low = f64::NEG_INFINITY;
    let mut slope_high = f64::INFINITY;
    let mut i = 1;

    while i < data.len() {
        let dx = scale.coordinate(data[i]) - x0;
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
        push_segment(
            &mut segments,
            data,
            start,
            end,
            (slope_low, slope_high),
            scale,
        );
        // Adjacent segments share their boundary point. With epsilon >= 1 the
        // first point after an anchor always fits, so the anchor advances.
        debug_assert!(end > start);
        start = end;
        x0 = scale.coordinate(data[start]);
        slope_low = f64::NEG_INFINITY;
        slope_high = f64::INFINITY;
    }

    push_segment(
        &mut segments,
        data,
        start,
        data.len() - 1,
        (slope_low, slope_high),
        scale,
    );
    segments
}

fn push_segment<K: Key>(
    table: &mut SegmentTable<K>,
    data: &[K],
    start: usize,
    end: usize,
    slopes: (f64, f64),
    scale: KeyScale,
) {
    let min_key = data[start];
    let max_key = data[end];
    let x0 = scale.coordinate(min_key);
    let x1 = scale.coordinate(max_key);
    let (slope_low, slope_high) = slopes;
    let slope = if slope_low.is_finite() && slope_high.is_finite() {
        slope_low.midpoint(slope_high)
    } else if x1 != x0 {
        (end - start) as f64 / (x1 - x0)
    } else {
        0.0
    };
    let intercept = start as f64 - slope * x0;
    let error = |(offset, &key): (usize, &K)| {
        predict_index(scale.coordinate(key), slope, intercept, start, end).abs_diff(start + offset)
    };
    let keys = &data[start..=end];
    let max_error = if keys.len() >= 50_000 {
        keys.par_iter().enumerate().map(error).max().unwrap_or(0)
    } else {
        keys.iter().enumerate().map(error).max().unwrap_or(0)
    };
    table.push(
        Segment {
            min_key,
            max_key,
            slope,
            intercept,
            start_idx: start,
            end_idx: end + 1,
        },
        max_error,
    );
}

#[inline]
fn predict_index(x: f64, slope: f64, intercept: f64, start: usize, end: usize) -> usize {
    ((slope * x + intercept) as usize).clamp(start, end)
}

fn make_lookup_table<K: Key>(max_keys: &[K], scale: KeyScale) -> (Vec<usize>, f64) {
    if max_keys.len() == 1 {
        return (Vec::new(), 0.0);
    }

    let bins = max_keys.len().saturating_mul(4).clamp(1024, 1 << 20);
    let span = scale.coordinate(max_keys[max_keys.len() - 1]).max(1.0);
    let lookup_scale = bins as f64 / span;
    let mut seg = 0;
    let lut = (0..=bins)
        .map(|bin| {
            let coordinate = bin as f64 / lookup_scale;
            while seg + 1 < max_keys.len() && scale.coordinate(max_keys[seg]) < coordinate {
                seg += 1;
            }
            seg
        })
        .collect();
    (lut, lookup_scale)
}
