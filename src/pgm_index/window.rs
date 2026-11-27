//! Exact matching within a sorted model window.

pub trait WindowSearch: Copy + Ord {
    #[inline]
    fn search_window(slice: &[Self], key: Self) -> Option<usize> {
        scalar_search(slice, key)
    }
}

#[inline]
pub(super) fn search<K: WindowSearch>(slice: &[K], key: K) -> Option<usize> {
    match slice.len() {
        0..=32 => scalar_search(slice, key),
        33..=256 => K::search_window(slice, key),
        _ => slice.binary_search(&key).ok(),
    }
}

#[inline]
fn scalar_search<K: Copy + Eq>(slice: &[K], key: K) -> Option<usize> {
    let (chunks, tail) = slice.as_chunks::<8>();
    for (chunk_index, chunk) in chunks.iter().enumerate() {
        if let Some(lane) = chunk.iter().position(|&value| value == key) {
            return Some(chunk_index * 8 + lane);
        }
    }
    tail.iter()
        .position(|&value| value == key)
        .map(|lane| chunks.len() * 8 + lane)
}

macro_rules! impl_vector_window_search {
    ($($key:ty => $kernel:ident),+ $(,)?) => {
        $(impl WindowSearch for $key {
            #[inline]
            fn search_window(slice: &[Self], key: Self) -> Option<usize> {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: Runtime detection confirms the AVX2 feature.
                    return unsafe { avx2::$kernel(slice, key) };
                }
                #[cfg(target_arch = "aarch64")]
                if std::arch::is_aarch64_feature_detected!("neon") {
                    // SAFETY: Runtime detection confirms the NEON feature.
                    return unsafe { neon::$kernel(slice, key) };
                }
                scalar_search(slice, key)
            }
        })+
    };
}

impl_vector_window_search!(u32 => search_u32, u64 => search_u64);

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn search_u64(slice: &[u64], key: u64) -> Option<usize> {
        let (chunks, tail) = slice.as_chunks::<4>();
        let needle = _mm256_set1_epi64x(key.cast_signed());
        for (index, chunk) in chunks.iter().enumerate() {
            // SAFETY: Four u64s provide 32 readable bytes. The load permits unaligned data.
            let values = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
            let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi64(values, needle));
            if mask != 0 {
                return Some(index * 4 + mask.trailing_zeros() as usize / 8);
            }
        }
        tail.iter()
            .position(|&value| value == key)
            .map(|lane| chunks.len() * 4 + lane)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn search_u32(slice: &[u32], key: u32) -> Option<usize> {
        let (chunks, tail) = slice.as_chunks::<8>();
        let needle = _mm256_set1_epi32(key.cast_signed());
        for (index, chunk) in chunks.iter().enumerate() {
            // SAFETY: Eight u32s provide 32 readable bytes. The load permits unaligned data.
            let values = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
            let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi32(values, needle));
            if mask != 0 {
                return Some(index * 8 + mask.trailing_zeros() as usize / 4);
            }
        }
        tail.iter()
            .position(|&value| value == key)
            .map(|lane| chunks.len() * 8 + lane)
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn search_u64(slice: &[u64], key: u64) -> Option<usize> {
        let (chunks, tail) = slice.as_chunks::<2>();
        let needle = vdupq_n_u64(key);
        for (index, chunk) in chunks.iter().enumerate() {
            // SAFETY: The array provides two readable u64 lanes.
            let values = unsafe { vld1q_u64(chunk.as_ptr()) };
            let cmp = vceqq_u64(values, needle);
            let lanes = [vgetq_lane_u64(cmp, 0), vgetq_lane_u64(cmp, 1)];
            if let Some(lane) = lanes.iter().position(|&value| value != 0) {
                return Some(index * 2 + lane);
            }
        }
        tail.iter()
            .position(|&value| value == key)
            .map(|lane| chunks.len() * 2 + lane)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn search_u32(slice: &[u32], key: u32) -> Option<usize> {
        let (chunks, tail) = slice.as_chunks::<4>();
        let needle = vdupq_n_u32(key);
        for (index, chunk) in chunks.iter().enumerate() {
            // SAFETY: The array provides four readable u32 lanes.
            let values = unsafe { vld1q_u32(chunk.as_ptr()) };
            let cmp = vceqq_u32(values, needle);
            let lanes = [
                vgetq_lane_u32(cmp, 0),
                vgetq_lane_u32(cmp, 1),
                vgetq_lane_u32(cmp, 2),
                vgetq_lane_u32(cmp, 3),
            ];
            if let Some(lane) = lanes.iter().position(|&value| value != 0) {
                return Some(index * 4 + lane);
            }
        }
        tail.iter()
            .position(|&value| value == key)
            .map(|lane| chunks.len() * 4 + lane)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_matches_scalar_across_window_sizes() {
        let keys64: Vec<_> = (1..=270_u64)
            .map(|key| u64::MAX - (270 - key) * 2)
            .collect();
        let keys32: Vec<_> = (1..=270_u32)
            .map(|key| u32::MAX - (270 - key) * 2)
            .collect();
        for len in [0, 1, 7, 8, 31, 32, 33, 39, 255, 256, 257, 270] {
            let start = usize::from(len != 270);
            let window64 = &keys64[start..start + len];
            let window32 = &keys32[start..start + len];
            for (&key64, &key32) in keys64.iter().zip(&keys32) {
                assert_eq!(search(window64, key64), scalar_search(window64, key64));
                assert_eq!(search(window64, key64 - 1), None);
                assert_eq!(search(window32, key32), scalar_search(window32, key32));
                assert_eq!(search(window32, key32 - 1), None);
            }
        }
    }
}
