//! Area and cycle models for the DSE sweep (doc §6).
//!
//! Tile fit is `k4core_ir::tiling` (shared with the compiler, so the two
//! cannot disagree about feasibility). This module adds the §6 area model
//! (µm²) and the per-layer cycle roofline. The cycle model scores each
//! layer's *standard lowering* (doc §5.1) as `max(compute, dma) + 2·nops` —
//! the same structure as the compiler's per-uop `est_cycles` (§5.2) without
//! running the scheduler (the DSE must not depend on `k4core-compiler`), and
//! without counting in-chip re-pack traffic (documented approximation).

use anyhow::Result;
use k4core_ir::microcode::{VecKind, VEC_DIV_STEPS, VEC_ISQ_STEPS, VEC_SMX_DIV_STEPS};
use k4core_ir::model::{LayerSpec, ModelGraph};
use k4core_ir::tiling::{attention_fit, matmul_tiles, vec_fit, MatMulTiles};
use k4core_ir::{HwConfig, Precision, TechSpec};

/// The model's array precision: the widest weight precision used
/// (Int8 > Int4 > Ternary); one precision mode per build.
pub fn model_precision(model: &ModelGraph) -> Precision {
    let rank = |p: Precision| match p {
        Precision::Int8 => 3,
        Precision::Int4 => 2,
        Precision::Ternary => 1,
    };
    let mut best = Precision::Ternary;
    for layer in &model.layers {
        let p = match layer {
            LayerSpec::MatMul { weight, .. }
            | LayerSpec::FusedAttention { weight, .. }
            | LayerSpec::SwiGLU { weight, .. } => *weight,
            LayerSpec::RmsNorm { .. } | LayerSpec::Softmax { .. } => continue,
        };
        if rank(p) > rank(best) {
            best = p;
        }
    }
    best
}

/// Area breakdown of one candidate in µm² (doc §6).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct AreaBreakdown {
    pub pe: f64,
    pub sram: f64,
    pub vec: f64,
    pub fifo: f64,
    pub router: f64,
    pub raw: f64,
    /// `raw / routing_utilization` — compared against the die budget.
    pub die: f64,
}

/// The §6 area model.
pub fn area(cfg: &HwConfig, tech: &TechSpec) -> AreaBreakdown {
    let rows = f64::from(cfg.pe_rows);
    let cols = f64::from(cfg.pe_cols);
    let sp = f64::from(cfg.spare_pe_cols);
    let pe = (rows * cols + rows * sp)
        * tech.pe_area(cfg.precision)
        * (1.0 + tech.spare_overhead_factor * sp / cols);

    // Bit rows across the three bank families (spare rows scale the macro).
    let total_rows = u64::from(cfg.pe_rows) * u64::from(cfg.a_slice_depth())
        + u64::from(cfg.phys_cols()) * u64::from(cfg.w_slice_depth())
        + u64::from(cfg.pe_cols) * u64::from(cfg.c_slice_depth());
    let spare_rows = (total_rows / 8).max(1);
    let sram = cfg.sram_total_bits() as f64
        * tech.sram_bit_area_um2()
        * (1.0 + spare_rows as f64 / total_rows.max(1) as f64);

    let vec = f64::from(cfg.vector_lanes) * tech.std_cell_area_um2 * 32.0;

    // One FIFO entry per stream: an A row (pe_rows bytes), a W row
    // (phys_cols weight bytes), a C row (pe_cols words).
    let fifo_bits = u64::from(cfg.fifo_depth)
        * (u64::from(cfg.pe_rows) * 8
            + u64::from(cfg.phys_cols()) * u64::from(cfg.precision.weight_bits())
            + u64::from(cfg.pe_cols) * 32);
    let fifo = fifo_bits as f64 * tech.sram_bit_area_um2();

    let router = rows * cols * 2.0 * tech.std_cell_area_um2 * 8.0;

    let raw = pe + sram + vec + fifo + router;
    let die = raw / tech.routing_utilization;
    AreaBreakdown {
        pe,
        sram,
        vec,
        fifo,
        router,
        raw,
        die,
    }
}

/// One layer's roofline row (doc §6).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct LayerRow {
    pub index: usize,
    pub kind: &'static str,
    pub shape: String,
    /// Compute/pipe busy cycles (§4.1/§4.3).
    pub compute: u64,
    /// Off-chip bytes moved by the layer.
    pub dma_bytes: u64,
    /// `max(ceil(bytes/(bus/8)), ceil(bytes/bw))`.
    pub dma_cycles: u64,
    /// The standard lowering's op count (program ops + one DMA per operand
    /// block).
    pub nops: u32,
    /// `max(compute, dma_cycles) + 2·nops`.
    pub cycles: u64,
}

fn chunks(n: u32, lanes: u32) -> u64 {
    u64::from((n + lanes.saturating_sub(1)) / lanes.max(1))
}

/// One Softmax row's pipe cycles (doc §4.3/§6): three chunk passes (row
/// max, exp-sum, normalize) plus the single 33-step division (the legacy
/// dead isqrt pass is gone). A wide region (`n > pe_cols`) runs the
/// per-row multi-strip protocol over `min(pe_cols, pe_rows)`-wide strips
/// (the pipe's A write has no column offset), so the strip count — not the
/// lane count — bounds the passes.
fn softmax_row_cycles(n: u32, cfg: &HwConfig, lanes: u32) -> u64 {
    let c = if n > cfg.pe_cols {
        chunks(n, cfg.pe_cols.min(cfg.pe_rows))
    } else {
        chunks(n, lanes)
    };
    3 * c + u64::from(VEC_SMX_DIV_STEPS)
}

/// Σ over every (m,n,k) sub-tile of `k_j + 2·m_j + pcols − 1` (the §4.1
/// full-width stream, exact last tile, no padding). The n width does not
/// change the sweep length, so the n-tiles multiply the work.
fn sum_tiles(m: u32, k: u32, t: &MatMulTiles, cfg: &HwConfig) -> u64 {
    let mut total = 0u64;
    for mi in 0..t.m_tiles {
        let m_j = m.saturating_sub(mi * t.m_t).min(t.m_t);
        for ki in 0..t.k_tiles {
            let k_j = k.saturating_sub(ki * t.k_t).min(t.k_t);
            total += u64::from(k_j) + 2 * u64::from(m_j) + u64::from(cfg.phys_cols()) - 1;
        }
    }
    total * u64::from(t.n_tiles)
}

/// The standard 3D matmul lowering's uop count: per (m,n,k) sub-tile an
/// A-load, W-load, and compute (the single C bank pair re-loads the A
/// sub-tile per n-tile and the W sub-tile per m-tile); per (m,n) strip an
/// output C-store when the matmul is the model output; plus the program
/// frame (SELF_TEST/HARVEST/HALT).
fn matmul_nops(t: &MatMulTiles, output: bool) -> u32 {
    let sub = t.m_tiles * t.n_tiles * t.k_tiles;
    3 * sub + if output { t.m_tiles * t.n_tiles } else { 0 } + 3
}

fn dma_cycles(bytes: u64, cfg: &HwConfig, tech: &TechSpec) -> u64 {
    if bytes == 0 {
        return 0;
    }
    let bus_bytes = u64::from(cfg.dma_bus_bits / 8).max(1);
    let bw = (bytes as f64 / tech.offchip_bytes_per_cycle().max(1e-9)).ceil() as u64;
    bytes.div_ceil(bus_bytes).max(bw)
}

/// Fit + score one layer for a candidate (doc §6). The `Err` is the tile-fit
/// rejection reason (the candidate is infeasible).
pub fn layer_row(
    index: usize,
    layer: &LayerSpec,
    cfg: &HwConfig,
    tech: &TechSpec,
) -> Result<LayerRow> {
    let lanes = cfg.vector_lanes;
    let row =
        |kind: &'static str, shape: String, compute: u64, dma_bytes: u64, nops: u32| -> LayerRow {
            let dma = dma_cycles(dma_bytes, cfg, tech);
            LayerRow {
                index,
                kind,
                shape,
                compute,
                dma_bytes,
                dma_cycles: dma,
                nops,
                cycles: compute.max(dma) + 2 * u64::from(nops),
            }
        };
    match layer {
        LayerSpec::MatMul { m, n, k, .. } => {
            let t = matmul_tiles(*m, *n, *k, cfg)?;
            let compute = sum_tiles(*m, *k, &t, cfg);
            // The 3D lowering reloads A per n-tile and W per m-tile; the
            // C output is counted unconditionally (documented approximation
            // — the scheduler stores it only for the model output).
            let bytes = u64::from(t.n_tiles) * u64::from(*m) * u64::from(*k)
                + u64::from(t.m_tiles) * u64::from(*k) * u64::from(*n)
                + 4 * u64::from(*m) * u64::from(*n);
            Ok(row(
                "MatMul",
                format!("{}x{}x{}", m, n, k),
                compute,
                bytes,
                matmul_nops(&t, true),
            ))
        }
        LayerSpec::SwiGLU { m, n, .. } => {
            let t = matmul_tiles(*m, *n, 2 * *n, cfg)?;
            vec_fit(VecKind::SwiGLU, *m, *n, cfg)?;
            // Gate and up matmul: same (m, n, 2n) shape, both A/W/compute
            // per sub-tile (A conservatively counted per matmul), plus the
            // SwiGLU pipe pass.
            let sub = t.m_tiles * t.n_tiles * t.k_tiles;
            let compute =
                2 * sum_tiles(*m, 2 * *n, &t, cfg) + u64::from(*m) * (3 * chunks(*n, lanes));
            let bytes = u64::from(*m) * 2 * u64::from(*n)
                + 2 * u64::from(2 * *n) * u64::from(*n)
                + u64::from(*m) * u64::from(*n);
            Ok(row(
                "SwiGLU",
                format!("{}x{}", m, n),
                compute,
                bytes,
                6 * sub + 3,
            ))
        }
        LayerSpec::RmsNorm { m, n } => {
            vec_fit(VecKind::RmsNorm, *m, *n, cfg)?;
            // Two chunk passes (accumulate the sum of squares, then scale)
            // plus the 54-bit division and the 32-step integer square root.
            // A wide region (n > pe_cols) runs the per-row multi-strip
            // protocol: the same two passes over `chunks(n, pe_cols)` strips
            // and one divider run per row. Off-chip C traffic is not counted
            // here (documented approximation — the producer matmul already
            // counts the C region output).
            let compute =
                u64::from(*m) * (2 * chunks(*n, lanes) + u64::from(VEC_DIV_STEPS + VEC_ISQ_STEPS));
            Ok(row("RmsNorm", format!("{}x{}", m, n), compute, 0, 2))
        }
        LayerSpec::Softmax { m, n } => {
            vec_fit(VecKind::Softmax, *m, *n, cfg)?;
            // Three chunk passes (row max, exp-sum, normalize) plus the
            // 33-step division (the legacy dead isqrt pass is gone). A wide
            // region (n > pe_cols) strips at min(pe_cols, pe_rows). Off-chip
            // traffic is not counted (documented approximation, as RmsNorm).
            let compute = u64::from(*m) * softmax_row_cycles(*n, cfg, lanes);
            Ok(row("Softmax", format!("{}x{}", m, n), compute, 0, 2))
        }
        LayerSpec::FusedAttention { m, d, heads, .. } => {
            attention_fit(*m, *d, *heads, cfg)?;
            let d_h = *d / heads;
            // The four matmul families (QKV, S, O, Y) each 3D-tile their own
            // shape (QKV k-tiles at k=d, O k-tiles at k=m).
            let tq = matmul_tiles(*m, d_h, *d, cfg)?; // QKV
            let ts = matmul_tiles(*m, *m, d_h, cfg)?; // S (k=d_h)
            let to = matmul_tiles(*m, d_h, *m, cfg)?; // O (k=m)
            let ty = matmul_tiles(*m, *d, d_h, cfg)?; // Y per head (k=d_h)
            let per_head = 3 * sum_tiles(*m, *d, &tq, cfg) // QKV (k=d)
                + 3 * u64::from(*m) * chunks(d_h, lanes) // SS q8/k8/v8
                + u64::from(*m) * chunks(d_h, lanes) // Extend (m,d_h)
                + u64::from(*m) * u64::from(d_h) // Transpose
                + u64::from(d_h) * chunks(*m, lanes) // SS(0) (d_h,m)
                + sum_tiles(*m, d_h, &ts, cfg) // S (k=d_h)
                + u64::from(*m) * softmax_row_cycles(*m, cfg, lanes) // Softmax (m x m scores)
                + sum_tiles(*m, *m, &to, cfg) // O (k=m)
                + u64::from(*m) * chunks(d_h, lanes) // SS o8
                + sum_tiles(*m, d_h, &ty, cfg); // Y (k=d_h)
            let compute = u64::from(*heads) * per_head + u64::from(*m) * chunks(*d, lanes); // final SS y8
                                                                                            // Wide Y (d > pe_cols) stages its (m,n) strips in a CSlot
                                                                                            // region: head 0 C-stores them and each later head C-loads the
                                                                                            // running sum before accumulating (one C DMA uop per strip each
                                                                                            // way) — (2·heads−1)·4·m·d extra bytes. A narrow Y accumulates
                                                                                            // in the C bank (no C traffic).
            let wide_y = *d > cfg.pe_cols;
            let y_c_bytes = if wide_y {
                (2 * u64::from(*heads) - 1) * u64::from(*m) * u64::from(*d) * 4
            } else {
                0
            };
            let bytes = u64::from(*m) * u64::from(*d)
                + 4 * u64::from(*d) * u64::from(*d)
                + 4 * u64::from(*m) * u64::from(*d)
                + y_c_bytes;
            // nops: the four matmul families (A/W/compute per sub-tile)
            // plus the vector ops and A->W re-pack DMAs, per head.
            let subs = tq.m_tiles * tq.n_tiles * tq.k_tiles
                + ts.m_tiles * ts.n_tiles * ts.k_tiles
                + to.m_tiles * to.n_tiles * to.k_tiles
                + ty.m_tiles * ty.n_tiles * ty.k_tiles;
            let y_c_nops = if wide_y {
                (2 * *heads - 1) * ty.m_tiles * ty.n_tiles
            } else {
                0
            };
            Ok(row(
                "FusedAttention",
                format!("m={} d={} h={}", m, d, heads),
                compute,
                bytes,
                *heads * (3 * subs + 11) + 3 + y_c_nops,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use k4core_ir::DseSummary;

    fn tech() -> TechSpec {
        TechSpec {
            name: "t".into(),
            max_die_area_mm2: 16.0,
            target_freq_mhz: 100.0,
            offchip_bw_gbps: 4.0,
            pe_area_um2: 120.0,
            pe_area_int4_um2: 45.0,
            pe_area_ternary_um2: 25.0,
            pe_energy_pj: 4.0,
            pe_energy_int4_pj: 1.5,
            pe_energy_ternary_pj: 0.8,
            sram_area_per_kib_um2: 3000.0,
            sram_access_energy_pj: 2.0,
            std_cell_area_um2: 2.0,
            offchip_byte_energy_pj: 5.0,
            routing_utilization: 0.7,
            spare_overhead_factor: 0.05,
        }
    }

    fn cfg(pe_rows: u32, pe_cols: u32, w: u32, a: u32, c: u32, bus: u32) -> HwConfig {
        HwConfig {
            model: "m".into(),
            tech: "t".into(),
            pe_rows,
            pe_cols,
            precision: Precision::Int8,
            weight_sram_kb: w,
            act_sram_kb: a,
            acc_sram_kb: c,
            dma_bus_bits: bus,
            vector_lanes: pe_cols,
            fifo_depth: 16,
            spare_pe_cols: (pe_cols / 8).max(1),
            spare_sram_rows: 1,
            dse: DseSummary::default(),
        }
    }

    #[test]
    fn area_hand_computed() {
        let t = tech();
        let c = cfg(8, 8, 16, 16, 16, 128);
        // pe: (64 + 8*1) * 120 * (1 + 0.05/8) = 8280
        // phys_cols = 9; w_depth = 16*8192/(9*8) = 1820; a_depth = 16*8192/(8*8) = 2048;
        // c_depth = 16*8192/(8*32) = 512.
        // total_rows = 8*2048 + 9*1820 + 8*512 = 16384 + 16380 + 4096 = 36860
        // spare_rows = 4607; sram = 393216 * (3000/8192) * (1 + 4607/36860)
        let ab = area(&c, &t);
        // pe: (64 + 8*1) * 120 * (1 + 0.05/8) = 8640 * 1.00625 = 8694
        assert!((ab.pe - 8694.0).abs() < 1e-9, "pe={}", ab.pe);
        let want_sram = 393_216.0 * (3000.0 / 8192.0) * (1.0 + 4607.0 / 36_860.0);
        assert!(
            (ab.sram - want_sram).abs() < 1e-6,
            "sram={} want {}",
            ab.sram,
            want_sram
        );
        assert!((ab.vec - 8.0 * 2.0 * 32.0).abs() < 1e-12);
        // fifo: 16 * (8*8 + 9*8 + 8*32) = 16 * (64+72+256) = 6272 bits
        assert!((ab.fifo - 6272.0 * (3000.0 / 8192.0)).abs() < 1e-9);
        assert!((ab.router - 8.0 * 8.0 * 2.0 * 2.0 * 8.0).abs() < 1e-9);
        let want_raw = ab.pe + ab.sram + ab.vec + ab.fifo + ab.router;
        assert!((ab.raw - want_raw).abs() < 1e-6);
        assert!((ab.die - want_raw / 0.7).abs() < 1e-6);
    }

    #[test]
    fn matmul_row_hand_computed() {
        let t = tech();
        // 8x8x8 on 8x8: m_t = min(8, 8, a_depth=2048, c_depth=512) = 8, one
        // tile. compute = 8 + 16 + 9 - 1 = 32.
        let c = cfg(8, 8, 16, 16, 16, 128);
        let r = layer_row(
            0,
            &LayerSpec::MatMul {
                m: 8,
                n: 8,
                k: 8,
                weight: Precision::Int8,
                act: Precision::Int8,
            },
            &c,
            &t,
        )
        .expect("fits");
        assert_eq!(r.compute, 32);
        assert_eq!(r.dma_bytes, 64 + 64 + 256); // 8*8 + 8*8 + 4*64
                                                // nops = 3·(m·n·k sub-tiles) + C store + program frame = 3 + 1 + 3.
        assert_eq!(r.nops, 7);
        // dma = max(384/16, ceil(384/5)) = max(24, 77) = 77
        assert_eq!(r.dma_cycles, 77);
        assert_eq!(r.cycles, 77 + 2 * 7);
    }

    #[test]
    fn rmsnorm_row_needs_c_depth() {
        let t = tech();
        // m=32 > c_depth(=512? no — 16KiB/8cols/32b = 512): fits.
        let ok = layer_row(
            0,
            &LayerSpec::RmsNorm { m: 32, n: 8 },
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        );
        assert!(ok.is_ok());
        // m=600 exceeds the C slice depth: infeasible with a reason.
        let bad = layer_row(
            0,
            &LayerSpec::RmsNorm { m: 600, n: 8 },
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        );
        assert!(bad.is_err());
    }

    #[test]
    fn attention_row_fits_and_rejects() {
        let t = tech();
        // m=32 > pe_rows=8: the P8/K^T8 A-store needs m A slices.
        let bad = layer_row(
            0,
            &LayerSpec::FusedAttention {
                m: 32,
                d: 64,
                heads: 4,
                weight: Precision::Int8,
                act: Precision::Int8,
            },
            &cfg(8, 8, 64, 64, 64, 512),
            &t,
        );
        assert!(bad.is_err());
        let ok = layer_row(
            0,
            &LayerSpec::FusedAttention {
                m: 32,
                d: 64,
                heads: 4,
                weight: Precision::Int8,
                act: Precision::Int8,
            },
            &cfg(64, 64, 64, 64, 64, 512),
            &t,
        );
        assert!(ok.is_ok());
        let r = ok.expect("fits");
        // 64x64 / 64 KiB: phys_cols = 72; every family single-tiles
        // (c_depth = 256 >= k = d = 64), so subs = 4 and
        // nops = heads·(3·subs + 11) + 3 = 4·23 + 3.
        assert_eq!(r.nops, 4 * 23 + 3);
        // per head: 3·(64+64+71) [QKV] + 3·32 [SS qkv] + 32 [Extend]
        //          + 32·16 [Transpose] + 16 [SS(0)] + (16+64+71) [S]
        //          + 32·(3+33) [Softmax] + (32+64+71) [O] + 32 [SS o8]
        //          + (16+64+71) [Y] = 2906.
        assert_eq!(r.compute, 4 * 2906 + 32);
        assert_eq!(r.dma_bytes, 32 * 64 + 4 * 64 * 64 + 4 * 32 * 64);
        // dma = max(26624/32, ceil(26624/5)) = max(832, 5325) = 5325.
        assert_eq!(r.dma_cycles, 5325);
        assert_eq!(r.cycles, 4 * 2906 + 32 + 2 * (4 * 23 + 3));

        // A small array: m=8, d=8, heads=2 (d_h=4) single-tiles on 8x8.
        let small = layer_row(
            0,
            &LayerSpec::FusedAttention {
                m: 8,
                d: 8,
                heads: 2,
                weight: Precision::Int8,
                act: Precision::Int8,
            },
            &cfg(8, 8, 64, 64, 64, 512),
            &t,
        );
        assert!(small.is_ok());
        // Wide Y (d=16 > pe_cols=8): feasible since the per-head Y matmuls
        // (m, d, k=d_h) n-tile, staging (m,n) strips in the CSlot region
        // (head 0 C-stores, later heads C-load the running sum).
        let wide = layer_row(
            0,
            &LayerSpec::FusedAttention {
                m: 8,
                d: 16,
                heads: 2,
                weight: Precision::Int8,
                act: Precision::Int8,
            },
            &cfg(8, 8, 64, 64, 64, 512),
            &t,
        )
        .expect("wide Y tiles");
        // 8x8 / 512-bit bus / 64 KiB: phys_cols = 9, c_depth = 2048.
        // QKV tiles (m=8, n=d_h=8, k=d=16): k-tiles 2 -> subs = 2+1+1+2 = 6
        // (S and O single-tile; Y (m, d, k=d_h) n-tiles 2).
        // nops = heads·(3·subs + 11) + 3 + (2·heads−1)·ty_subtiles
        //      = 2·29 + 3 + 3·2 = 67.
        assert_eq!(wide.nops, 67);
        // per head: 3·(32+32) [QKV k-tiles] + 3·8 [SS qkv] + 8 [Extend]
        //          + 64 [Transpose] + 8 [SS(0)] + 32 [S]
        //          + 8·(3+33) [Softmax] + 32 [O] + 8 [SS o8] + 2·32 [Y]
        //          = 720.
        assert_eq!(wide.compute, 2 * 720 + 8 * 2);
        // bytes = A 8·16 + W 4·16·16 + C 4·8·16 + wide-Y strips
        //         (2·heads−1)·4·8·16 = 128 + 1024 + 512 + 1536.
        assert_eq!(wide.dma_bytes, 3200);
        // dma = max(3200/64, ceil(3200/5)) = max(50, 640) = 640.
        assert_eq!(wide.dma_cycles, 640);
        assert_eq!(wide.cycles, 2 * 720 + 16 + 2 * 67);
    }

    #[test]
    fn model_precision_picks_widest() {
        let g = ModelGraph {
            name: "g".into(),
            seed: 1,
            layers: vec![
                LayerSpec::MatMul {
                    m: 8,
                    n: 8,
                    k: 8,
                    weight: Precision::Ternary,
                    act: Precision::Int8,
                },
                LayerSpec::RmsNorm { m: 8, n: 8 },
                LayerSpec::SwiGLU {
                    m: 8,
                    n: 4,
                    weight: Precision::Int8,
                    act: Precision::Int8,
                },
            ],
        };
        assert_eq!(model_precision(&g), Precision::Int8);
    }
}
