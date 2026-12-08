//! Fixed-point spec: the one source of truth for all vector-post-processing
//! math. The golden model (`k4core-compiler`), the generated RTL
//! (`k4core-arch`), and the DSE cost model must all agree with these
//! functions bit-for-bit.
//!
//! Data domains (see `docs/architecture.md` §2.2):
//! - activations / Int8-mode weights: signed 8-bit
//! - matmul outputs / vector-pipe data: signed 32-bit
//! - vector-pipe outputs: signed 8-bit (the activation domain)

use std::sync::OnceLock;

/// LUT for SiLU in the Int16 domain (Q10.2: `x16` represents `x/1024`).
///
/// `SILU_LUT[i] = round(32768 * sigmoid(i/16 - 32))`, i in 0..1024.
/// Index for an Int16 input: `idx = clamp((x16 + 32768) >> 6, 0, 1023)`.
pub fn build_silu_lut() -> [u16; 1024] {
    let mut lut = [0u16; 1024];
    for (i, slot) in lut.iter_mut().enumerate() {
        let v = 32768.0 * sigmoid(i as f64 / 16.0 - 32.0);
        *slot = v.round() as u16;
    }
    lut
}

/// LUT for the softmax exp.
///
/// `EXP_LUT[i] = round(2048 * exp(-i / 16))`, i in 0..256.
pub fn build_exp_lut() -> [u32; 256] {
    let mut lut = [0u32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let v = 2048.0 * (-(i as i64) as f64 / 16.0).exp();
        *slot = v.round() as u32;
    }
    lut
}

static SILU_LUT: OnceLock<[u16; 1024]> = OnceLock::new();
static EXP_LUT: OnceLock<[u32; 256]> = OnceLock::new();

pub fn silu_lut() -> &'static [u16; 1024] {
    SILU_LUT.get_or_init(build_silu_lut)
}

pub fn exp_lut() -> &'static [u32; 256] {
    EXP_LUT.get_or_init(build_exp_lut)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Signed range for `bits` bits: `(-(2^(b-1)), 2^(b-1) - 1)`.
pub fn signed_range(bits: u32) -> (i32, i32) {
    let b = bits.clamp(1, 31);
    let half = 1i32 << (b - 1);
    (-half, half - 1)
}

/// Clamp a value to the signed `bits`-bit range.
pub fn clamp_to(v: i32, bits: u32) -> i32 {
    let (lo, hi) = signed_range(bits);
    v.clamp(lo, hi)
}

/// Quantize an f64 to a signed `bits`-bit integer (round-half-away-from-zero,
/// then clamp). Used only to build the *initial* FP-derived data; all
/// pipeline math is integer-exact.
pub fn quantize_f(v: f64, bits: u32) -> i32 {
    let (lo, hi) = signed_range(bits);
    (v.round() as i64).clamp(lo as i64, hi as i64) as i32
}

/// `floor(log2(v))` for v >= 1.
pub fn floor_log2(v: u64) -> u32 {
    assert!(v >= 1, "floor_log2(0)");
    63 - v.leading_zeros()
}

/// `ceil(log2(v))` for v >= 1 (0 for v == 1).
pub fn ceil_log2(v: u64) -> u32 {
    if v <= 1 {
        return 0;
    }
    floor_log2(v - 1) + 1
}

/// Arithmetic right shift + bias, clamped to the output domain.
/// `y = clamp((x >> shift) + add)`, shift in 0..31.
pub fn scale_shift(x: i32, shift: u32, add: i32, out_bits: u32) -> i32 {
    let s = shift.min(31);
    clamp_to((x >> s).wrapping_add(add), out_bits)
}

/// SiLU in the Int16 domain: `y = clamp16((x * LUT[idx] + 2^14) >> 15)` with
/// `idx = clamp((x + 32768) >> 6, 0, 1023)`.
pub fn silu16(x: i32) -> i32 {
    let x16 = clamp_to(x, 16) as i64;
    let idx = ((x16 + 32768) >> 6).clamp(0, 1023) as usize;
    let v = (x16 * silu_lut()[idx] as i64 + (1 << 14)) >> 15;
    clamp_to(v as i32, 16)
}

/// Row-wise RMS norm, Int8 in / Int8 out.
///
/// `ss = max(Σ x², n)` (64-bit), `r = isqrt(n * 2^40 / ss)` (≤ 2^20),
/// `y_i = clamp8((x_i * r) >> 20)`.
pub fn rmsnorm_row(x: &[i32]) -> Vec<i32> {
    let n = x.len() as i64;
    let ss = x
        .iter()
        .map(|&v| {
            let v = v as i64;
            v * v
        })
        .sum::<i64>()
        .max(n);
    let r = isqrt(n * (1i64 << 40) / ss);
    x.iter()
        .map(|&v| clamp_to((((v as i64) * r) >> 20) as i32, 8))
        .collect()
}

/// Row-wise softmax, Int32 in / Int8 out, with the documented temperature
/// parameter `shift` (index = `(max - x) >> shift`).
///
/// `e_i = EXP_LUT[clamp((max - x_i) >> shift, 0, 255)]`
/// `se = Σ e_i`, `q = (2^32 + se/2) / se`
/// `y_i = clamp8(((e_i * q) >> 16 + 64) >> 7)`.
pub fn softmax_row(x: &[i32], shift: u32) -> Vec<i32> {
    let mx = x.iter().copied().max().unwrap_or(0);
    let s = shift.min(31);
    let e: Vec<i64> = x
        .iter()
        .map(|&v| {
            let d = (mx - v) >> s;
            let idx = d.clamp(0, 255) as usize;
            exp_lut()[idx] as i64
        })
        .collect();
    let se: i64 = e.iter().sum();
    // se >= EXP_LUT[0] = 2048 > 0 always (the max element contributes it).
    let q = recip32(1i64 << 32, se);
    x.iter()
        .enumerate()
        .map(|(i, _)| {
            let p16 = (e[i] * q) >> 16;
            clamp_to(((p16 + 64) >> 7) as i32, 8)
        })
        .collect()
}

/// SwiGLU element: `y = clamp8((gate16 * up8 + 2^14) >> 15)`.
pub fn swiglu(gate16: i32, up8: i32) -> i32 {
    let g = clamp_to(gate16, 16) as i64;
    let u = clamp_to(up8, 8) as i64;
    clamp_to(((g * u + (1 << 14)) >> 15) as i32, 8)
}

/// Integer square root (restoring, bit-by-bit).
///
/// Fixed 32 iterations with `bit` starting at 2^62 and halving in width each
/// step — the RTL FSM mirrors this cycle-for-cycle, so the golden must use
/// the fixed-iteration form (no early exit).
pub fn isqrt(n: i64) -> i64 {
    if n <= 0 {
        return 0;
    }
    let mut rem = n;
    let mut res: i64 = 0;
    let mut bit: i64 = 1 << 62;
    for _ in 0..32 {
        let t = res + bit;
        if rem >= t {
            rem -= t;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    res
}

/// Integer reciprocal with rounding: `(num + den / 2) / den`, den > 0.
pub fn recip32(num: i64, den: i64) -> i64 {
    assert!(den > 0, "recip32: den must be > 0");
    (num + den / 2) / den
}

/// Right-shift a k-deep Int8×Int8 accumulator (|acc| ≤ k·127²) into an
/// `out_bits`-bit domain without worst-case clamping.
pub fn shift_to_bits(k: u32, out_bits: u32) -> u32 {
    let range = (k.max(1) as u64) * 16129;
    let bits = ceil_log2(range) + 1; // magnitude bits + sign
    bits.saturating_sub(out_bits).min(31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isqrt_matches_f64() {
        for &n in &[
            0i64,
            1,
            2,
            3,
            4,
            15,
            16,
            17,
            63,
            64,
            65,
            100,
            129,
            999,
            10_000,
            1_000_000,
            (1i64 << 40) - 1,
            1 << 40,
            (1i64 << 62) - 1,
        ] {
            let r = isqrt(n);
            let f = (n as f64).sqrt() as i64;
            assert!(
                (r as i128).pow(2) <= n as i128 && (r + 1) as i128 * ((r + 1) as i128) > n as i128,
                "isqrt({n}) = {r}, f64 {f}"
            );
        }
    }

    #[test]
    fn lut_properties() {
        let silu = build_silu_lut();
        // monotone non-decreasing
        assert!(silu.windows(2).all(|w| w[0] <= w[1]));
        // i=512 -> sigmoid(0) = 0.5
        assert_eq!(silu[512], 16384);
        // i=1023 -> sigmoid(31.9) ~ 1
        assert!((silu[1023] as i32 - 32767).unsigned_abs() <= 2);
        // i=0 -> sigmoid(-32) ~ 0
        assert_eq!(silu[0], 0);

        let exp = build_exp_lut();
        assert_eq!(exp[0], 2048);
        assert!(exp.windows(2).all(|w| w[0] >= w[1]));
        assert_eq!(exp[255], 0);
        assert!((exp[16] as f64 - 2048.0 / std::f64::consts::E).abs() < 1.5);
    }

    #[test]
    fn silu16_values() {
        // Q10.2: silu16(x) ~= 1024 * silu(x/1024)
        for &x in &[-32768i32, -2048, -100, 0, 100, 1000, 2048, 32767] {
            let y = silu16(x);
            let fp = (1024.0 * (x as f64 / 1024.0) * sigmoid(x as f64 / 1024.0)).round() as i32;
            // LUT quantizes the sigmoid argument in steps of 1/16; the sigma
            // error scales with |x|, so the tolerance must too.
            let tol = x.unsigned_abs() / 64 + 2;
            assert!((y - fp).unsigned_abs() <= tol, "silu16({x}) = {y}, fp {fp}");
        }
        assert_eq!(silu16(0), 0);
    }

    #[test]
    fn scale_shift_and_clamp() {
        assert_eq!(scale_shift(1_000_000, 13, 0, 8), 122);
        // arithmetic shift is floor-division: floor(-1000000/8192) = -123
        assert_eq!(scale_shift(-1_000_000, 13, 0, 8), -123);
        assert_eq!(scale_shift(1 << 20, 0, 0, 8), 127);
        assert_eq!(scale_shift(-(1 << 20), 0, 0, 8), -128);
        assert_eq!(scale_shift(5, 1, 1, 16), 3);
    }

    #[test]
    fn rmsnorm_unit_row() {
        // x = [3, -3, 3, -3]: ss = 36, n = 4 -> r = isqrt(4 * 2^40 / 36)
        let x = [3i32, -3, 3, -3];
        let y = rmsnorm_row(&x);
        let r = isqrt(4i64 * (1 << 40) / 36);
        for (xi, yi) in x.iter().zip(&y) {
            assert_eq!(*yi, clamp_to(((*xi as i64 * r) >> 20) as i32, 8));
        }
        // |y| <= |x| (norming can only shrink): ss/n = 9 > 1 here so it shrinks.
        assert!(y.iter().all(|&v| v.abs() < 3));
    }

    #[test]
    fn softmax_partition_and_max() {
        // spread wide enough for shift=14 to resolve the ranking
        let x = [100_000i32, 0, -100_000, 50_000];
        let y = softmax_row(&x, 14);
        // the max element saturates at 127
        assert_eq!(y[0], 127);
        // ranking preserved where LUT resolves (idx = d >> 14: 0, 6, 12, 3)
        assert!(y[1] < y[0] && y[2] < y[1]);
        assert!(y.iter().all(|&v| (0..=127).contains(&v)));
        // the second-largest (d=50000 -> idx 3) beats the third (d=100000)
        assert!(y[3] > y[1]);
    }

    #[test]
    fn swiglu_range() {
        assert_eq!(
            swiglu(32767, 127),
            clamp_to(((32767i64 * 127 + (1 << 14)) >> 15) as i32, 8)
        );
        assert_eq!(swiglu(0, 127), 0);
        assert_eq!(swiglu(-32768, 127), -127);
    }

    #[test]
    fn shifts() {
        // k = 64: |acc| <= 64*127^2 ~ 2^20 -> 21 bits incl sign
        assert_eq!(shift_to_bits(64, 8), 13);
        assert_eq!(shift_to_bits(64, 16), 5);
        assert_eq!(shift_to_bits(1, 8), 7);
        assert_eq!(shift_to_bits(256, 8), 15);
        assert_eq!(ceil_log2(1), 0);
        assert_eq!(ceil_log2(64), 6);
        assert_eq!(ceil_log2(65), 7);
        assert_eq!(floor_log2(63), 5);
    }

    #[test]
    fn quantize() {
        assert_eq!(quantize_f(1.5, 8), 2);
        assert_eq!(quantize_f(-1.5, 8), -2);
        assert_eq!(quantize_f(999.0, 8), 127);
        assert_eq!(quantize_f(-999.0, 8), -128);
    }
}
