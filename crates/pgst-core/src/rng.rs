//! Deterministic, cross-platform, `Copy`-friendly Xoshiro256++ PRNG seeded via SplitMix64.

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RngState([u64; 4]);

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl RngState {
    #[inline]
    pub fn seed_from_u64(mut seed: u64) -> Self {
        let s0 = splitmix64(&mut seed);
        let s1 = splitmix64(&mut seed);
        let s2 = splitmix64(&mut seed);
        let s3 = splitmix64(&mut seed);
        // Xoshiro256++ must never be all-zero; SplitMix64 cannot produce 4 consecutive zeros,
        // but guard defensively anyway.
        if (s0 | s1 | s2 | s3) == 0 {
            Self([1, 0, 0, 0])
        } else {
            Self([s0, s1, s2, s3])
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.0[0]
            .wrapping_add(self.0[3])
            .rotate_left(23)
            .wrapping_add(self.0[0]);

        let t = self.0[1] << 17;

        self.0[2] ^= self.0[0];
        self.0[3] ^= self.0[1];
        self.0[1] ^= self.0[2];
        self.0[0] ^= self.0[3];

        self.0[2] ^= t;
        self.0[3] = self.0[3].rotate_left(45);

        result
    }

    /// Uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    pub fn gen_f32(&mut self) -> f32 {
        // Use top 24 bits for exact IEEE 754 f32 mantissa precision.
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    #[inline]
    pub fn gen_bool(&mut self, prob: f32) -> bool {
        if prob <= 0.0 {
            false
        } else if prob >= 1.0 {
            true
        } else {
            self.gen_f32() < prob
        }
    }

    /// Unbiased uniform integer in `0..upper` (requires `upper > 0`).
    #[inline]
    pub fn gen_range_usize(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        if upper <= 1 {
            return 0;
        }
        let u = upper as u64;
        // Lemire's fast nearly-divisionless unbiased range reduction.
        let mut x = self.next_u64();
        let mut m = (x as u128) * (u as u128);
        let mut l = m as u64;
        if l < u {
            let threshold = u.wrapping_neg() % u;
            while l < threshold {
                x = self.next_u64();
                m = (x as u128) * (u as u128);
                l = m as u64;
            }
        }
        (m >> 64) as usize
    }

    /// Fisher-Yates shuffle for a small mutable slice.
    #[inline]
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let mut i = slice.len();
        while i > 1 {
            let j = self.gen_range_usize(i);
            i -= 1;
            slice.swap(i, j);
        }
    }

    /// Pick an index from `weights` proportionally to positive weights using f64 precision.
    /// Returns `None` if all weights are `<= 0.0`.
    #[inline]
    pub fn weighted_pick(&mut self, weights: &[f32]) -> Option<usize> {
        let mut total = 0.0f64;
        let mut last_pos = None;
        for (idx, &w) in weights.iter().enumerate() {
            if w > 0.0 {
                total += w as f64;
                last_pos = Some(idx);
            }
        }
        let fallback = last_pos?;
        let u01 = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let target = u01 * total;
        let mut acc = 0.0f64;
        for (idx, &w) in weights.iter().enumerate() {
            if w > 0.0 {
                acc += w as f64;
                if target < acc {
                    return Some(idx);
                }
            }
        }
        Some(fallback)
    }
}
