//! Tile-fit rules and matmul tiling — shared by `k4core-dse` (candidate
//! rejection with a reason) and `k4core-compiler` (tiler/scheduler). See
//! `docs/architecture.md` §5.2.
//!
//! Bank geometry (doc §4.1/§4.2) drives the fit rules:
//! - the A bank has `pe_rows` slices, one per *k element* of a region (the
//!   tile reads the A region at bank address (0,0)), so a matmul's `k`
//!   cannot exceed `pe_rows` (and the slice depths);
//! - the C bank has `pe_cols` slices and the DMA C store is **bank-wide**
//!   (a full `pe_cols`-word row per offchip slot), so a matmul's output
//!   width `n` cannot exceed `pe_cols` — there is no n-tile staging;
//! - the A store is likewise bank-wide (full `pe_rows`-byte row per slot),
//!   so an A-stored row is re-loadable only when the slot fits the
//!   destination bank's slice count (A load: `pe_rows`, W load:
//!   `phys_cols`).

use anyhow::{bail, Result};

use crate::fp::shift_to_bits;
use crate::microcode::VecKind;
use crate::HwConfig;

/// Tiling of one matmul (doc §5.2). `n_t = n` and `k_t = k` (fit-checked;
/// neither dimension is tiled — see the module docs); only `m` is tiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatMulTiles {
    /// Rows per m-tile.
    pub m_t: u32,
    /// Number of m-tiles (exact last tile, no padding).
    pub m_tiles: u32,
    /// Full output width (the tile's n dimension).
    pub n_t: u32,
    /// Full reduction depth (the tile's k dimension).
    pub k_t: u32,
}

impl MatMulTiles {
    /// Array cycles for one tile: the stream sweeps the full physical width
    /// (doc §4.1): `k_t + 2*m_t + pcols - 1`.
    pub fn tile_cycles(&self, cfg: &HwConfig) -> u64 {
        let pcols = cfg.phys_cols();
        u64::from(self.k_t) + 2 * u64::from(self.m_t) + u64::from(pcols) - 1
    }
}

/// Tile fit + tiling for `C(m×n) = A(m×k)·B(k×n)`.
pub fn matmul_tiles(m: u32, n: u32, k: u32, cfg: &HwConfig) -> Result<MatMulTiles> {
    if n > cfg.pe_cols {
        bail!(
            "matmul output n={n} exceeds pe_cols={} — the C store is bank-wide \
             (pe_cols words per offchip row), so the output width cannot be tiled",
            cfg.pe_cols
        );
    }
    if k > cfg.pe_rows {
        bail!(
            "matmul k={k} exceeds pe_rows={} — the A bank has one slice per k \
             element and the tile reads the A region at bank address (0,0)",
            cfg.pe_rows
        );
    }
    if k > cfg.a_slice_depth() {
        bail!(
            "matmul k={k} exceeds the A slice depth {}",
            cfg.a_slice_depth()
        );
    }
    if k > cfg.w_slice_depth() {
        bail!(
            "matmul k={k} exceeds the W slice depth {}",
            cfg.w_slice_depth()
        );
    }
    // The quantizing ScaleShift after this matmul shifts the Int32 C region
    // by `shift_to_bits(k, 8)`; the uop `shift` field is 5 bits (0..=31).
    // `shift_to_bits` clamps to 31, so with the 5-bit field the shift is no
    // longer the binding constraint on k (that is now the geometry above);
    // the guard remains as a net in case the clamp is ever raised.
    let ss_shift = shift_to_bits(k, 8);
    if ss_shift > 31 {
        bail!(
            "matmul k={k}: the output quantization needs a {ss_shift}-bit shift, \
              which does not fit the 5-bit uop shift field"
        );
    }
    let m_t = (m.min(cfg.pe_rows))
        .min(cfg.a_slice_depth())
        .min(cfg.c_slice_depth());
    if m_t == 0 {
        bail!("matmul m={m}: no tile depth available (pe_rows/slice depths are 0)");
    }
    Ok(MatMulTiles {
        m_t,
        m_tiles: m.div_ceil(m_t),
        n_t: n,
        k_t: k,
    })
}

/// Offchip slot width of a C-store row (bytes): `chm * bus/8` with
/// `chm = ceil(pe_cols*32 / bus)`.
pub fn c_slot_bytes(cfg: &HwConfig) -> u32 {
    let bus = cfg.dma_bus_bits;
    (cfg.pe_cols * 32).div_ceil(bus).saturating_mul(bus / 8)
}

/// Offchip slot width of an A-store row (bytes): `chm_a * bus/8` with
/// `chm_a = ceil(pe_rows*8 / bus)`.
pub fn a_slot_bytes(cfg: &HwConfig) -> u32 {
    let bus = cfg.dma_bus_bits;
    (cfg.pe_rows * 8).div_ceil(bus).saturating_mul(bus / 8)
}

/// Whether an A-store slot is re-loadable into a bank: `into_w` for the
/// A→W re-pack (slot must fit the W bank's `phys_cols` slices), otherwise
/// for the A→A round trip (slot must fit `pe_rows` A slices).
pub fn a_slot_reloadable(cfg: &HwConfig, into_w: bool) -> bool {
    let slot = a_slot_bytes(cfg);
    if into_w {
        slot <= cfg.phys_cols()
    } else {
        slot <= cfg.pe_rows
    }
}

/// Tile fit for a `VEC_POST` region (m, n) of `kind` (doc §4.3/§5.2).
pub fn vec_fit(kind: VecKind, m: u32, n: u32, cfg: &HwConfig) -> Result<()> {
    if m == 0 || n == 0 {
        bail!(
            "vector op {:?}: region shape (m={m}, n={n}) must be positive",
            kind
        );
    }
    if m > u16::MAX as u32 || n > u16::MAX as u32 {
        bail!(
            "vector op {:?}: region shape (m={m}, n={n}) exceeds the 16-bit uop fields",
            kind
        );
    }
    let c_depth = cfg.c_slice_depth();
    let a_depth = cfg.a_slice_depth();
    let c_read = |m: u32, n: u32| -> Result<()> {
        if n > cfg.pe_cols {
            bail!(
                "vector op {:?}: region width n={n} exceeds pe_cols={} — the pipe \
                 reads the C row (pe_cols words wide)",
                kind,
                cfg.pe_cols
            );
        }
        if m > c_depth {
            bail!(
                "vector op {:?}: region rows m={m} exceed the C slice depth {c_depth}",
                kind
            );
        }
        Ok(())
    };
    let a_rw = |m: u32, n: u32| -> Result<()> {
        if n > cfg.pe_rows {
            bail!(
                "vector op {:?}: A-bank region width n={n} exceeds pe_rows={} \
                 (one A slice per column)",
                kind,
                cfg.pe_rows
            );
        }
        if m > a_depth {
            bail!(
                "vector op {:?}: A-bank region rows m={m} exceed the A slice depth {a_depth}",
                kind
            );
        }
        Ok(())
    };
    match kind {
        // C read -> A write (byte).
        VecKind::ScaleShift => {
            c_read(m, n)?;
            a_rw(m, n)?;
        }
        // C read (Int16 domain) -> C write (Int16 word).
        VecKind::Silu => c_read(m, n)?,
        // C read -> C write, two passes; the n*2^40 dividend is 50 bits.
        VecKind::RmsNorm => {
            c_read(m, n)?;
            if n >= 1 << 10 {
                bail!("RmsNorm: n={n} must be < 2^10 (the row-sum dividend n*2^40 is 50 bits)");
            }
        }
        // C read (Int32) -> A write (Int8 byte), three passes.
        VecKind::Softmax => {
            c_read(m, n)?;
            a_rw(m, n)?;
        }
        // (m,n) C read -> (n,m) C write.
        VecKind::Transpose => {
            c_read(m, n)?;
            if m > cfg.pe_cols {
                bail!(
                    "Transpose: output width m={m} exceeds pe_cols={} — the \
                     transposed region is (n, m) in the C bank",
                    cfg.pe_cols
                );
            }
            if n > c_depth {
                bail!("Transpose: output rows n={n} exceed the C slice depth {c_depth}");
            }
        }
        // gate from C (src), up + output in A (dst).
        VecKind::SwiGLU => {
            c_read(m, n)?;
            a_rw(m, n)?;
        }
        // A read (src) -> C write (dst), sign-extend only.
        VecKind::Extend => {
            a_rw(m, n)?;
            c_read(m, n)?;
        }
    }
    Ok(())
}

/// Tile fit for `FusedAttention{m, d, heads}` (doc §5.1/§5.2).
///
/// The per-head lowering (weight-sliced projections) produces matmuls
/// (m, d_h, k=d), (m, m, k=d_h) [S], (m, d_h, k=m) [O] and the accumulated
/// (m, d, k=d_h) [Y], plus the K^T A→W re-pack (A region d_h×m, stored in
/// the A-store slot and W-loaded).
pub fn attention_fit(m: u32, d: u32, heads: u32, cfg: &HwConfig) -> Result<()> {
    if d % heads != 0 {
        bail!("FusedAttention: d={d} must be divisible by heads={heads}");
    }
    let d_h = d / heads;
    if d > cfg.pe_rows {
        bail!(
            "FusedAttention: d={d} exceeds pe_rows={} — the QKV projections \
             reduce over k=d (one A slice per k element)",
            cfg.pe_rows
        );
    }
    if m > cfg.pe_rows {
        bail!(
            "FusedAttention: m={m} exceeds pe_rows={} — O = P·V reduces over k=m",
            cfg.pe_rows
        );
    }
    if m > cfg.pe_cols {
        bail!(
            "FusedAttention: m={m} exceeds pe_cols={} — the S/P regions are \
             m×m C regions (bank-wide rows)",
            cfg.pe_cols
        );
    }
    if d > cfg.pe_cols {
        bail!(
            "FusedAttention: d={d} exceeds pe_cols={} — the Y output is an \
             m×d C region (bank-wide rows)",
            cfg.pe_cols
        );
    }
    if d_h > cfg.pe_cols {
        bail!(
            "FusedAttention: d_h={d_h} exceeds pe_cols={} — the QKV output \
             width (bank-wide C rows)",
            cfg.pe_cols
        );
    }
    if d_h > cfg.pe_rows {
        bail!(
            "FusedAttention: d_h={d_h} exceeds pe_rows={} — the Q/K/V \
             quantized outputs (Int8) live in the A bank (one slice per column)",
            cfg.pe_rows
        );
    }
    let slot = a_slot_bytes(cfg);
    if slot > cfg.pe_rows || slot > cfg.phys_cols() {
        bail!(
            "FusedAttention: the A→W re-pack (K^T, V and the pass-B O8 \
             re-load) needs the A-store slot ({slot} bytes) to fit both the \
             A bank ({} slices) and the W bank ({} physical columns)",
            cfg.pe_rows,
            cfg.phys_cols()
        );
    }
    if m > cfg.w_slice_depth() {
        bail!(
            "FusedAttention: m={m} exceeds the W slice depth {} — the V8 \
             A→W re-pack W-loads `m` rows",
            cfg.w_slice_depth()
        );
    }
    if d > cfg.w_slice_depth() {
        bail!(
            "FusedAttention: d={d} exceeds the W slice depth {} — the QKV \
             per-head weight blocks W-load `d` rows",
            cfg.w_slice_depth()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> HwConfig {
        HwConfig {
            model: "m".into(),
            tech: "t".into(),
            pe_rows: 8,
            pe_cols: 8,
            precision: crate::Precision::Int8,
            weight_sram_kb: 32,
            act_sram_kb: 32,
            acc_sram_kb: 16,
            dma_bus_bits: 128,
            vector_lanes: 8,
            fifo_depth: 16,
            spare_pe_cols: 1,
            spare_sram_rows: 1,
            dse: Default::default(),
        }
    }

    #[test]
    fn matmul_tiling_fits_and_rejects() {
        let c = cfg();
        let t = matmul_tiles(16, 8, 8, &c).expect("fits");
        assert_eq!(t.m_t, 8);
        assert_eq!(t.m_tiles, 2);
        assert_eq!(t.n_t, 8);
        assert_eq!(t.k_t, 8);
        // tile = k_t + 2*m_t + pcols - 1 = 8 + 16 + 9 - 1 = 32
        assert_eq!(t.tile_cycles(&c), 32);

        assert!(matmul_tiles(8, 9, 8, &c).is_err(), "n > pe_cols");
        assert!(matmul_tiles(8, 8, 9, &c).is_err(), "k > pe_rows");
    }

    #[test]
    fn matmul_tiles_shift_bound() {
        // A config that can express a deep k (pe_rows=512, A-depth 512).
        // The 5-bit uop shift field holds 0..=31 and `shift_to_bits` clamps
        // to 31, so k is bounded by geometry here, not the shift field.
        let mut c = cfg();
        c.pe_rows = 512;
        c.act_sram_kb = 256; // A-depth = 256KiB*8 / (512*8) = 512
        assert!(
            matmul_tiles(8, 8, 256, &c).is_ok(),
            "k=256 -> 15-bit shift fits"
        );
        assert!(
            matmul_tiles(8, 8, 512, &c).is_ok(),
            "k=512 -> 16-bit shift now fits the 5-bit field"
        );
    }

    #[test]
    fn slots_and_reloadability() {
        let c = cfg(); // rows=8, cols=8, bus=128
        assert_eq!(c_slot_bytes(&c), 32); // chm=2 * 16
        assert_eq!(a_slot_bytes(&c), 16); // chm_a=1 * 16
                                          // 16 > 8 A slices and 16 > 9 W slices: not re-loadable at bus=128.
        assert!(!a_slot_reloadable(&c, false));
        assert!(!a_slot_reloadable(&c, true));
        let mut c2 = cfg();
        c2.dma_bus_bits = 64;
        assert_eq!(a_slot_bytes(&c2), 8); // chm_a=1 * 8
        assert!(a_slot_reloadable(&c2, false));
        assert!(a_slot_reloadable(&c2, true));
    }

    #[test]
    fn vec_fit_rules() {
        let c = cfg();
        assert!(vec_fit(VecKind::Softmax, 8, 8, &c).is_ok());
        assert!(vec_fit(VecKind::Softmax, 8, 16, &c).is_err(), "n > pe_cols");
        assert!(vec_fit(VecKind::RmsNorm, 8, 8, &c).is_ok());
        assert!(
            vec_fit(VecKind::Transpose, 16, 8, &c).is_err(),
            "out width m=16 > 8"
        );
        assert!(
            vec_fit(VecKind::ScaleShift, 8, 9, &c).is_err(),
            "n > pe_cols (C read)"
        );
        assert!(vec_fit(VecKind::Extend, 8, 8, &c).is_ok());

        // Wider config: exercise the Softmax A-write rule (n must fit the A
        // bank's pe_rows slices) and the RmsNorm n < 2^10 dividend rule.
        let mut w = cfg();
        w.pe_cols = 16;
        w.acc_sram_kb = 1024; // C depth for n=1024+ rows-of-cols
        assert!(vec_fit(VecKind::Softmax, 8, 8, &w).is_ok());
        assert!(
            vec_fit(VecKind::Softmax, 8, 16, &w).is_err(),
            "n=16 > pe_rows=8 (A write)"
        );
        w.pe_rows = 16;
        assert!(vec_fit(VecKind::Softmax, 8, 16, &w).is_ok());
        w.pe_cols = 2048;
        w.pe_rows = 2048;
        assert!(vec_fit(VecKind::RmsNorm, 8, 1024, &w).is_err(), "n >= 2^10");
        assert!(vec_fit(VecKind::RmsNorm, 8, 512, &w).is_ok());
    }

    #[test]
    fn attention_fit_rules() {
        // rows=8, cols=8, bus=64: m <= 8, d <= 8, slot 8 <= pcols 9.
        let mut c = cfg();
        c.dma_bus_bits = 64;
        assert!(attention_fit(8, 8, 2, &c).is_ok());
        assert!(attention_fit(8, 16, 2, &c).is_err(), "d=16 > pe_rows=8");
        assert!(attention_fit(16, 8, 2, &c).is_err(), "m=16 > pe_rows=8");
        // bus=128: slot 16 > pcols 9.
        assert!(attention_fit(8, 8, 2, &cfg()).is_err(), "slot > pcols");
    }
}
