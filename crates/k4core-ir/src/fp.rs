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

/// RoPE base (the spec constant; `theta_i = base^(-2i/d_h)` per head pair
/// `i`). Documented like the LUT scales: one base for all builds.
pub const ROPE_THETA_BASE: f64 = 10_000.0;
/// The SIN ROM's full-circle index space (Q10.2 angles: 1024 = 2*pi).
pub const ROPE_ANGLES: u32 = 1024;
/// The FREQ ROM's fixed-point scale: `F_i = round((1024/2pi) * theta_i *
/// 2^26)`, so the angle index is `((pos * F_i) >> 26) & 1023`.
pub const ROPE_FREQ_SCALE: u32 = 26;

static SILU_LUT: OnceLock<[u16; 1024]> = OnceLock::new();
static EXP_LUT: OnceLock<[u32; 256]> = OnceLock::new();
static ROPE_SIN_LUT: OnceLock<[i16; 1024]> = OnceLock::new();
static ROPE_FREQ_ROM: OnceLock<[u64; 512]> = OnceLock::new();

pub fn silu_lut() -> &'static [u16; 1024] {
    SILU_LUT.get_or_init(build_silu_lut)
}

pub fn exp_lut() -> &'static [u32; 256] {
    EXP_LUT.get_or_init(build_exp_lut)
}

/// LUT for the RoPE angle sine, Q1.14 signed (`x` represents `x/16384`,
/// so 1.0 = 16384 and the rotation rounding term is `+8192 = 2^13`).
///
/// `ROPE_SIN_LUT[a] = round(16384 * sin(2*pi*a/1024))`, a in 0..1024
/// (values in [-16384, 16383], fitting i16). The cosine is the same ROM at
/// `(a + 256) mod 1024` (sin(x + pi/2)).
pub fn build_rope_sin_lut() -> [i16; 1024] {
    let mut lut = [0i16; 1024];
    for (a, slot) in lut.iter_mut().enumerate() {
        let v = 16384.0 * ((2.0 * std::f64::consts::PI * a as f64 / 1024.0).sin());
        *slot = v.round() as i16;
    }
    lut
}

pub fn rope_sin_lut() -> &'static [i16; 1024] {
    ROPE_SIN_LUT.get_or_init(build_rope_sin_lut)
}

/// The RoPE frequency of intra-head pair `i` of a head of dimension
/// `head_dim` (a power of two in 2..=128): the fixed-point value
/// `F_i = round((1024/2*pi) * theta_base^(-2*i/head_dim) * 2^26)`. The
/// angle index for position `pos` is `((pos * F_i) >> 26) & 1023`.
pub fn rope_freq(i: u32, head_dim: u32) -> i64 {
    assert!(
        head_dim >= 2 && head_dim.is_power_of_two() && head_dim <= 128 && (2 * i) < head_dim,
        "rope_freq: head_dim={head_dim} pair={i} out of range"
    );
    let theta = ROPE_THETA_BASE.powf((-2.0 * (i as f64)) / (head_dim as f64));
    ((1024.0 / (2.0 * std::f64::consts::PI)) * theta * 2.0f64.powi(ROPE_FREQ_SCALE as i32)).round()
        as i64
}

/// The inlined FREQ ROM of the vector pipe: `ROM[(log2(d_h/2)) << 6 | i]
/// = rope_freq(i, d_h)` for `d_h in {2, 4, ..., 128}` (class `e =
/// log2(d_h/2)` in 0..7) and `i in 0..64`; entries beyond a class's
/// `d_h/2` pairs are unused zeros, and block 7 (d_h = 256, unsupported)
/// is all zero. 34-bit values (max ~1.09e10 at pair 0).
pub fn build_rope_freq_rom() -> [u64; 512] {
    let mut rom = [0u64; 512];
    for (e, slot_e) in rom.chunks_exact_mut(64).enumerate() {
        let d_h = 1u32 << (e + 1); // e=0 -> 2, e=6 -> 128
        if d_h > 128 {
            continue; // reserved block (d_h = 256 unsupported)
        }
        for (i, slot) in slot_e.iter_mut().enumerate() {
            if 2 * (i as u32) < d_h {
                *slot = rope_freq(i as u32, d_h) as u64;
            }
        }
    }
    rom
}

pub fn rope_freq_rom() -> &'static [u64; 512] {
    ROPE_FREQ_ROM.get_or_init(build_rope_freq_rom)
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

/// Row-wise L2 norm, Int8 in / Int8 out.
///
/// `ss = max(Σ x², 1)` (64-bit), `r = isqrt(2^40 / ss)` (≤ 2^20),
/// `y_i = clamp8((x_i * r) >> 20)`.
///
/// The scale is `1/||x||` (no `÷n` average, unlike [`rmsnorm_row`]), so a
/// row is mapped to unit L2 length in the exact math. In this 20-bit-
/// fractional fixed point `x_i/||x||` lies in (-1, 1) for every element of
/// a row with more than one nonzero element, and the arithmetic (toward
/// -∞) shift maps the negative fractions to -1 and the positive ones to 0 —
/// the output is the coarse Int8 image of the unit vector (0/-1 per sign,
/// ±1 only for a row dominated by a single power-of-two spike). `ss` is
/// floored at 1 (not `n`): a zero row keeps `r = 2^20` and normalizes to the
/// zero row.
pub fn l2norm_row(x: &[i32]) -> Vec<i32> {
    let ss = x
        .iter()
        .map(|&v| {
            let v = v as i64;
            v * v
        })
        .sum::<i64>()
        .max(1);
    let r = isqrt((1i64 << 40) / ss);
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

/// Squared ReLU in the Int8 domain: `y = 0` for `x <= 0`, else
/// `clamp8(((x * x) + (1 << (shift - 1))) >> shift)` (round-half-up on the
/// truncating shift; `shift == 0` is a plain clamp of `x * x`). `x` is the
/// Int8 value read from the C word (clamped, like `silu16` clamps to 16).
///
/// The RTL lane mirrors this exactly: `sq = sext(x8) * sext(x8)` (i32),
/// `t = sq + (shift != 0) * (1 << (shift - 1))`, `y = clamp8(ashr(t,
/// shift))`, `0` when `x8 <= 0`.
pub fn relu2(x: i32, shift: u32) -> i32 {
    let x8 = clamp_to(x, 8) as i64;
    if x8 <= 0 {
        return 0;
    }
    let s = shift.min(31);
    let sq = x8 * x8;
    if s == 0 {
        clamp_to(sq as i32, 8)
    } else {
        clamp_to(((sq + (1i64 << (s - 1))) >> s) as i32, 8)
    }
}

/// Element-wise Int8 add: `clamp8(a + b)` (the residual-skip op; `a`, `b`
/// are Int8 values, clamped like every other Int8-domain op).
pub fn add8(a: i32, b: i32) -> i32 {
    clamp_to(clamp_to(a, 8) + clamp_to(b, 8), 8)
}

/// Element-wise Int8 subtract: `clamp8(a − b)` (the `add8` mirror; the
/// GDN state-update `S ← S − err·kᵀ` correction, `err = pred − v`).
pub fn sub8(a: i32, b: i32) -> i32 {
    clamp_to(clamp_to(a, 8) - clamp_to(b, 8), 8)
}

/// Element-wise Int8 scale by an unsigned 8-bit factor:
/// `y = clamp8(x · u >> 7)` with the arithmetic (toward −∞) shift, so the
/// value is `x · u/128` in [−2·128, 2·128) before the Int8 clamp. `x` is
/// clamped to the Int8 domain first, like every other C-read op; `u == 128`
/// is the identity, `u == 0` zeros the region. The RTL lane mirrors this
/// exactly: `clamp8(ashr(sext(x8) · zext(u), 7))`.
pub fn scale8(x: i32, u: u8) -> i32 {
    let x8 = clamp_to(x, 8) as i64;
    clamp_to(((x8 * u as i64) >> 7) as i32, 8)
}

/// Depthwise causal 1-D convolution over the m (row) axis of an `m×n`
/// Int8 region, `K` taps (1..=4): `y[m][c] = clamp8(Σ_{j<K} w[j][c] ·
/// x[m−j][c])` with the input zero-padded below row 0 (rows `m−j < 0`
/// contribute 0). Each column is independent; `w` is the `K×n` weight
/// region (row-major, `w[j][c] = w[j·n + c]`). All values are clamped to
/// the Int8 domain first; `|acc| ≤ 4·127² < 2^31`.
pub fn conv1d(x: &[i32], m: u32, n: u32, w: &[i32], k: u32) -> Vec<i32> {
    assert!(
        (m * n) as usize == x.len(),
        "conv1d: input length {} != m*n ({m}x{n})",
        x.len()
    );
    assert!((1..=4).contains(&k), "conv1d: K = {k} outside 1..=4");
    assert_eq!(
        w.len(),
        (k * n) as usize,
        "conv1d: weight length {} != K*n ({k}x{n})",
        w.len()
    );
    let mut y = vec![0i32; (m * n) as usize];
    for r in 0..m as usize {
        for c in 0..n as usize {
            let mut acc = 0i64;
            for j in 0..k as usize {
                let wv = clamp_to(w[(j * n as usize) + c], 8) as i64;
                let xv = if r >= j {
                    clamp_to(x[(r - j) * n as usize + c], 8) as i64
                } else {
                    0 // zero padding below row 0
                };
                acc += wv * xv;
            }
            y[r * n as usize + c] = clamp_to(acc as i32, 8);
        }
    }
    y
}

/// One RoPE row (doc §2.2/§4.3): rotate each adjacent pair (2i, 2i+1) of
/// the `head_dim` Int8 values for `2i < rope_dim` by the position angle of
/// intra-head pair `i`, leaving `rope_dim` and above unchanged.
///
/// `a_i = ((pos * F_i) >> 26) & 1023` with `F_i = rope_freq(i, head_dim)`,
/// `s = SIN[a_i]`, `c = SIN[(a_i + 256) & 1023]` (Q1.14):
/// - even 2i:    `y0 = clamp8(((x0*c - x1*s) + 8192) >> 14)`
/// - odd  2i+1:  `y1 = clamp8(((x1*c + x0*s) + 8192) >> 14)`
///
/// `pos` is the 16-bit position (row + pos_offset mod 2^16, the pipe's
/// `pos` field). `rope_dim` is even and <= `head_dim` (full RoPE at
/// `rope_dim == head_dim`; Qwen-style partial RoPE below it).
pub fn rope_row(row: &[i32], pos: u32, head_dim: u32, rope_dim: u32) -> Vec<i32> {
    assert_eq!(
        row.len() as u32,
        head_dim,
        "rope_row: row width {len} != head_dim",
        len = row.len()
    );
    let sin = rope_sin_lut();
    let mut out = vec![0i32; row.len()];
    let pos = (pos & 0xFFFF) as i64;
    for (j, &xj) in row.iter().enumerate() {
        if (j as u32) >= rope_dim {
            out[j] = xj; // partial RoPE: pass-through
            continue;
        }
        let i = (j / 2) as u32;
        let f = rope_freq(i, head_dim);
        let a = (((pos * f) >> ROPE_FREQ_SCALE) & (ROPE_ANGLES as i64 - 1)) as usize;
        let s = sin[a] as i64;
        let c = sin[((a + 256) & (ROPE_ANGLES as usize - 1)) as usize] as i64;
        let x0 = if j % 2 == 0 { xj } else { row[j - 1] } as i64;
        let x1 = if j % 2 == 0 { row[j + 1] } else { xj } as i64;
        // The lane computes xj*c ± partner*s: even lanes subtract the
        // (j+1) partner, odd lanes add the (j-1) partner.
        let partner = if j % 2 == 0 { x1 } else { x0 };
        let t = if j % 2 == 0 {
            (x0 * c - x1 * s) + 8192
        } else {
            (x1 * c + x0 * s) + 8192
        };
        debug_assert_eq!(
            t,
            (xj as i64) * c
                + if j % 2 == 0 {
                    -partner * s
                } else {
                    partner * s
                }
                + 8192,
            "rope_row lane-form mismatch at {j}"
        );
        out[j] = clamp_to((t >> 14) as i32, 8);
    }
    out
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
    fn l2norm_unit_row() {
        // Lone power-of-two spikes: x = a·e_i with a | 2^20 gives r = 2^20/a
        // exactly and y_i = a·r >> 20 = 1 (sign preserved).
        for a in [1i32, 2, 4, 8, 16, 32, 64, -1, -2, -4, -8, -16, -32, -64] {
            let mut x = [0i32; 8];
            x[3] = a;
            let y = l2norm_row(&x);
            assert_eq!(y[3], a.signum(), "a = {a}");
            assert!(
                y.iter().enumerate().all(|(j, &v)| j == 3 || v == 0),
                "a = {a}"
            );
        }
        // A lone 127 spike: 2^20 is not divisible by 127, so r = floor(2^20/127)
        // and the product lands 64 below 2^20 — the floor of the isqrt scale
        // truncates to 0 (documented coarse behavior).
        let mut x = [0i32; 8];
        x[0] = 127;
        let y = l2norm_row(&x);
        assert!(y.iter().all(|&v| v == 0), "127 spike: {y:?}");
        // Zero row: ss floors to 1, r = 2^20, stays zero.
        assert!(l2norm_row(&[0i32; 8]).iter().all(|&v| v == 0));
        // Mixed row: |x_i/||x||| < 1 everywhere; the arithmetic shift maps
        // the negative fractions to -1 and the positive ones to 0.
        let y = l2norm_row(&[3, -3, 3, -3, 0, 0, 5, -5]);
        assert_eq!(y, [0, -1, 0, -1, 0, 0, 0, -1], "mixed: {y:?}");
        // Consistency with the hand-unrolled contract: y = clamp8(x*r >> 20)
        // with r = isqrt(2^40 / max(Σx², 1)).
        let x = [30i32, -20, 10, -5, 4, -3, 2, -1];
        let ss: i64 = x
            .iter()
            .map(|&v| (v as i64) * (v as i64))
            .sum::<i64>()
            .max(1);
        let r = isqrt((1i64 << 40) / ss);
        let y = l2norm_row(&x);
        for (xi, yi) in x.iter().zip(&y) {
            assert_eq!(*yi, clamp_to(((*xi as i64 * r) >> 20) as i32, 8));
        }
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
    fn relu2_values() {
        // x <= 0: zero
        assert_eq!(relu2(0, 3), 0);
        assert_eq!(relu2(-128, 3), 0);
        assert_eq!(relu2(-1, 0), 0);
        // shift 0: clamp(x^2) — 11^2 = 121, 12^2 = 144 clamps to 127
        assert_eq!(relu2(1, 0), 1);
        assert_eq!(relu2(11, 0), 121);
        assert_eq!(relu2(12, 0), 127);
        assert_eq!(relu2(127, 0), 127);
        // round-half-up: x=3, shift=2: 9 + 2 = 11, 11 >> 2 = 2
        assert_eq!(relu2(3, 2), 2);
        // x=7, shift=3: 49 + 4 = 53, 53 >> 3 = 6
        assert_eq!(relu2(7, 3), 6);
        // x=2, shift=1: 4 + 1 = 5, 5 >> 1 = 2
        assert_eq!(relu2(2, 1), 2);
        // x=1, shift=5: 1 + 16 = 17, 17 >> 5 = 0 (rounds down, stays 0)
        assert_eq!(relu2(1, 5), 0);
        // the Int8 clamp of the input: out-of-domain words read as Int8
        assert_eq!(relu2(300, 2), relu2(clamp_to(300, 8), 2));
        // monotone non-decreasing on [0, 127]
        let mut prev = -1i32;
        for x in 0..=127i32 {
            let y = relu2(x, 3);
            assert!(y >= prev, "relu2({x}) = {y} < {prev}");
            prev = y;
        }
    }

    #[test]
    fn add8_values() {
        assert_eq!(add8(1, 2), 3);
        assert_eq!(add8(-128, 127), -1);
        assert_eq!(add8(100, 100), 127, "clamps high");
        assert_eq!(add8(-100, -100), -128, "clamps low");
        assert_eq!(add8(300, 1), add8(127, 1), "inputs clamp to Int8");
    }

    #[test]
    fn sub8_values() {
        assert_eq!(sub8(5, 2), 3);
        assert_eq!(sub8(-5, 2), -7);
        assert_eq!(sub8(100, -100), 127, "200 clamps high");
        assert_eq!(sub8(-100, 100), -128, "-200 clamps low");
        assert_eq!(sub8(127, -128), 127, "255 clamps high");
        assert_eq!(sub8(-128, 127), -128, "-255 clamps low");
        assert_eq!(sub8(300, 1), sub8(127, 1), "inputs clamp to Int8");
        assert_eq!(sub8(1, -300), sub8(1, -128), "inputs clamp to Int8");
    }

    #[test]
    fn scale8_values() {
        // u = 128 is the identity (128 >> 7 = 1).
        for x in [-128i32, -100, -1, 0, 1, 100, 127] {
            assert_eq!(scale8(x, 128), x, "identity at x={x}");
        }
        // u = 0 zeros the region.
        assert_eq!(scale8(127, 0), 0);
        assert_eq!(scale8(-128, 0), 0);
        // Arithmetic (toward -inf) shift: negative fractions round down.
        assert_eq!(scale8(-1, 1), -1, "floor(-1/128) = -1");
        assert_eq!(scale8(1, 1), 0, "floor(1/128) = 0");
        assert_eq!(scale8(-1, 127), -1, "floor(-127/128) = -1");
        assert_eq!(
            scale8(-127, 127),
            -127,
            "ashr(-16129, 7) = floor(-126.008) = -127"
        );
        // u = 1: value x/128 in (-1, 0] -> -1 for x < 0, 0 for x >= 0.
        assert_eq!(scale8(-64, 1), -1);
        assert_eq!(scale8(64, 1), 0);
        // u = 200 (~1.5625x): 127*200 = 25400 >> 7 = 198 -> clamps to 127.
        assert_eq!(scale8(127, 200), 127);
        assert_eq!(scale8(-128, 200), -128, "-25600 >> 7 = -200 clamps low");
        assert_eq!(scale8(60, 200), 93, "12000 >> 7 = 93 (no clamp)");
        // The GDN decay range: u = g8 + 128 in [0, 128) (decay < 1).
        assert_eq!(scale8(10, 100), 7, "1000 >> 7 = 7");
        assert_eq!(scale8(-10, 100), -8, "ashr(-1000, 7) = floor(-7.8125) = -8");
        // The input clamps to Int8 first (out-of-domain words read as Int8).
        assert_eq!(scale8(300, 128), scale8(127, 128));
        assert_eq!(scale8(-300, 128), scale8(-128, 128));
    }

    #[test]
    fn conv1d_values() {
        // K = 1: element-wise product with the single tap.
        let x = [1i32, 2, 3, 4];
        let w = [2i32];
        assert_eq!(conv1d(&x, 4, 1, &w, 1), [2, 4, 6, 8]);
        // K = 2, m = 2, n = 2 (x row-major: row 0 = [1, 2], row 1 = [3, 4];
        // w[0] = [10, 1], w[1] = [1, 2]), zero padding below row 0:
        //   y[0][0] = 10*1              = 10
        //   y[0][1] = 1*2               = 2
        //   y[1][0] = 10*3 + 1*1        = 31
        //   y[1][1] = 1*4 + 2*2         = 8
        let x = [1i32, 2, 3, 4];
        let w = [10i32, 1, 1, 2];
        assert_eq!(conv1d(&x, 2, 2, &w, 2), [10, 2, 31, 8]);
        // K = 4 with mixed signs, m = 4, n = 1:
        //   x = [1, -2, 3, -4], w = [1, 2, -3, 4]
        //   y[0] = 1*1                      = 1
        //   y[1] = 1*(-2) + 2*1             = 0
        //   y[2] = 1*3 + 2*(-2) + -3*1      = -4
        //   y[3] = 1*(-4) + 2*3 + -3*(-2) + 4*1 = 12
        let x = [1i32, -2, 3, -4];
        let w = [1i32, 2, -3, 4];
        assert_eq!(conv1d(&x, 4, 1, &w, 4), [1, 0, -4, 12]);
        // Clamp saturation: 4 * 127 * 127 = 64636 -> 127; negative -> -128.
        let x = [127i32; 4];
        let w = [127i32; 4];
        assert_eq!(conv1d(&x, 4, 1, &w, 4), [127, 127, 127, 127]);
        let x = [-128i32; 4];
        let w = [127i32; 4];
        assert_eq!(conv1d(&x, 4, 1, &w, 4), [-128, -128, -128, -128]);
        // Inputs/weights clamp to Int8 first: 127 * clamp8(300) = 127 * 127
        // = 16129 -> 127.
        let x = [300i32, 0, 0, 0];
        let w = [127i32];
        assert_eq!(conv1d(&x, 4, 1, &w, 1), [127, 0, 0, 0]);
    }

    #[test]
    fn rope_lut_properties() {
        let sin = build_rope_sin_lut();
        // quarter-turn marks (Q1.14: 1.0 = 16384)
        assert_eq!(sin[0], 0);
        assert_eq!(sin[256], 16384, "sin(pi/2) = +1");
        assert_eq!(sin[512], 0);
        assert_eq!(sin[768], -16384, "sin(3pi/2) = -1");
        // cos via the +256 rotation: cos(0) = 1, cos(pi/2) = 0
        assert_eq!(sin[256], 16384);
        assert_eq!(sin[512], 0);
        // monotone on [0, 256]
        assert!(sin[..257].windows(2).all(|w| w[0] <= w[1]));

        let rom = build_rope_freq_rom();
        // pair 0 of every class is the max (theta_0 = 1)
        for e in 0..7 {
            let d_h = 1u32 << (e + 1);
            let f0 = rom[e * 64] as i64;
            assert_eq!(f0, rope_freq(0, d_h));
            assert!(f0 < 1i64 << 34, "F_0 fits 34 bits");
            // frequencies decrease with the pair index (valid prefix)
            let class = &rom[e * 64..e * 64 + (d_h / 2) as usize];
            assert!(class.windows(2).all(|w| w[0] >= w[1]));
            // unused tail is zero
            assert!(
                rom[e * 64 + (d_h / 2) as usize..e * 64 + 64]
                    .iter()
                    .all(|&f| f == 0)
            );
        }
        // block 7 (d_h = 256, unsupported) is reserved zero
        assert!(rom[7 * 64..].iter().all(|&f| f == 0));
        // d_h = 4 (e = 1): F_0 = round((1024/2pi) * 2^26),
        // F_1 = F_0/100 (theta_1 = 10000^(-2/4) = 10000^(-1/2) = 0.01)
        assert_eq!(rom[64], rope_freq(0, 4) as u64);
        assert_eq!(rom[65], rope_freq(1, 4) as u64);
        assert!(rom[64] > rom[65]);
    }

    #[test]
    fn rope_row_values() {
        // d_h = 4, full RoPE, pos = 0: every angle is 0 (s = 0, c = 16384),
        // so the rotation is the identity: y = clamp8(x * 16384 >> 14) = x.
        let row = [3i32, -5, 127, -128];
        let y = rope_row(&row, 0, 4, 4);
        assert_eq!(y, row);
        // pos = 512 angles: a_i = (512 * F_i) >> 26 & 1023; for the pair-0
        // frequency F_0 ~ 2^34/(2pi) * 512 / 2^26 = 512 * 1024/(2pi) / 2^... —
        // check the rotate-by-90 deg case numerically instead: pick the pos
        // that makes a_0 = 256 (sin = 1, cos = 0): a_0 = pos*F_0 >> 26 = 256.
        let f0 = rope_freq(0, 4);
        let pos = ((256i64 << ROPE_FREQ_SCALE) + f0 / 2) / f0; // round div
        let row = [1i32, 2, 7, -3];
        let y = rope_row(&row, pos as u32, 4, 4);
        // pair 0 rotated 90 deg: y0 = -x1 = -2, y1 = x0 = 1
        let a0 = (((pos * f0) >> ROPE_FREQ_SCALE) & 1023) as usize;
        let sin = rope_sin_lut();
        // (the division above lands on a_0 in {255, 256, 257}: use the LUT
        // directly to assert the formula instead of the exact angle)
        let s0 = sin[a0] as i64;
        let c0 = sin[(a0 + 256) & 1023] as i64;
        assert_eq!(y[0], clamp_to((((c0 - 2 * s0) + 8192) >> 14) as i32, 8));
        assert_eq!(y[1], clamp_to((((2 * c0 + s0) + 8192) >> 14) as i32, 8));
        // partial RoPE: rope_dim = 2 leaves dims 2, 3 untouched, and
        // rotates pair 0 exactly like the full-RoPE result
        let y2 = rope_row(&row, pos as u32, 4, 2);
        assert_eq!(y2[2], 7);
        assert_eq!(y2[3], -3);
        assert_eq!(&y2[..2], &y[..2]);
        // positions wrap at 2^16
        assert_eq!(rope_row(&row, 1, 4, 4), rope_row(&row, 1 + 0x1_0000, 4, 4));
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
