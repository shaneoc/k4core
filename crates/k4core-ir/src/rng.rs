//! Seeded xorshift64 RNG for deterministic model data.
//!
//! The golden model and the CLI both draw inputs/weights from this, so the
//! simulated NPU always sees exactly the data the golden expects.

#[derive(Debug, Clone, Copy)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        // xorshift needs a non-zero state.
        XorShift64 {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    /// Advance and return the next 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Uniform sample in [-127, 127].
    pub fn int8(&mut self) -> i32 {
        (self.next_u64() % 255) as i32 - 127
    }

    /// Uniform sample in [-7, 7].
    pub fn int4(&mut self) -> i32 {
        (self.next_u64() % 15) as i32 - 7
    }

    /// Uniform sample in {-1, 0, +1}.
    pub fn ternary(&mut self) -> i32 {
        (self.next_u64() % 3) as i32 - 1
    }

    /// Per-matmul weight seed for op `i` of a model with base `seed`.
    pub fn weight_seed(seed: u64, op_index: u64) -> u64 {
        seed ^ (0x9E37_79B9_7F4A_7C15u64.wrapping_mul(op_index.wrapping_add(1)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_nonzero() {
        let mut a = XorShift64::new(42);
        let mut b = XorShift64::new(42);
        for _ in 0..64 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut c = XorShift64::new(0);
        assert_ne!(c.next_u64(), 0);
        let mut d = XorShift64::new(1);
        let mut e = XorShift64::new(2);
        // different seeds diverge (u128 accumulation: raw 64-bit values overflow u64 sums)
        let sa: u128 = (0..16).map(|_| d.next_u64() as u128).sum();
        let sb: u128 = (0..16).map(|_| e.next_u64() as u128).sum();
        assert_ne!(sa, sb);
    }

    #[test]
    fn sample_ranges() {
        let mut r = XorShift64::new(7);
        for _ in 0..10_000 {
            let v = r.int8();
            assert!((-127..=127).contains(&v));
            let v = r.int4();
            assert!((-7..=7).contains(&v));
            let v = r.ternary();
            assert!((-1..=1).contains(&v));
        }
        // ternary actually hits all three values
        let mut r = XorShift64::new(9);
        let set: std::collections::HashSet<i32> = (0..100).map(|_| r.ternary()).collect();
        assert_eq!(set.len(), 3);
    }
}
