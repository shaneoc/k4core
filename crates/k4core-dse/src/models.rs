//! Area and cycle models for the DSE sweep (doc §6).
//!
//! Tile fit is `k4core_ir::tiling` (shared with the compiler, so the two
//! cannot disagree about feasibility). This module adds the §6 area model
//! (µm²) and the per-layer cycle roofline. The cycle model scores each
//! layer's *standard lowering* (doc §5.1) as `max(compute, dma) + 2·nops` —
//! the same structure as the compiler's per-uop `est_cycles` (§5.2) without
//! running the scheduler (the DSE must not depend on `k4core-compiler`), and
//! without counting in-chip re-pack traffic (documented approximation).

use anyhow::{Result, ensure};
use k4core_ir::microcode::{VEC_DIV_STEPS, VEC_ISQ_STEPS, VEC_SMX_DIV_STEPS, VecKind};
use k4core_ir::model::{LayerSpec, ModelGraph};
use k4core_ir::tiling::{MatMulTiles, attention_fit, matmul_tiles, vec_fit};
use k4core_ir::{HwConfig, Precision, TechSpec, packed_row_bytes};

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
            | LayerSpec::GatedDeltaNet { weight, .. }
            | LayerSpec::SwiGLU { weight, .. }
            | LayerSpec::Relu2FFN { weight, .. } => *weight,
            LayerSpec::RmsNorm { .. }
            | LayerSpec::L2Norm { .. }
            | LayerSpec::Softmax { .. }
            | LayerSpec::RoPE { .. }
            | LayerSpec::ResidualSave { .. }
            | LayerSpec::ResidualAdd { .. } => continue,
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
    // (phys_cols weight elements at the array's weight width), a C row
    // (pe_cols words).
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

/// Fit + score one layer for a candidate (doc §6). `in_shape` is the
/// layer's running input shape (rows, cols) — shape-preserving layers
/// (residuals) carry no shape of their own and report it here. The `Err`
/// is the tile-fit rejection reason (the candidate is infeasible).
pub fn layer_row(
    index: usize,
    layer: &LayerSpec,
    in_shape: (u32, u32),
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
        LayerSpec::MatMul {
            m, n, k, weight, ..
        } => {
            let t = matmul_tiles(*m, *n, *k, cfg)?;
            let compute = sum_tiles(*m, *k, &t, cfg);
            // The 3D lowering reloads A per n-tile and W per m-tile; the
            // C output is counted unconditionally (documented approximation
            // — the scheduler stores it only for the model output). The W
            // rows are bit-packed at the layer's weight precision.
            let bytes = u64::from(t.n_tiles) * u64::from(*m) * u64::from(*k)
                + u64::from(t.m_tiles) * u64::from(*k) * u64::from(packed_row_bytes(*n, *weight))
                + 4 * u64::from(*m) * u64::from(*n);
            Ok(row(
                "MatMul",
                format!("{}x{}x{}", m, n, k),
                compute,
                bytes,
                matmul_nops(&t, true),
            ))
        }
        LayerSpec::SwiGLU { m, n, weight, .. } => {
            let t = matmul_tiles(*m, *n, 2 * *n, cfg)?;
            vec_fit(VecKind::SwiGLU, *m, *n, cfg)?;
            // Gate and up matmul: same (m, n, 2n) shape, both A/W/compute
            // per sub-tile (A conservatively counted per matmul), plus the
            // SwiGLU pipe pass.
            let sub = t.m_tiles * t.n_tiles * t.k_tiles;
            let compute =
                2 * sum_tiles(*m, 2 * *n, &t, cfg) + u64::from(*m) * (3 * chunks(*n, lanes));
            let bytes = u64::from(*m) * 2 * u64::from(*n)
                + 2 * u64::from(2 * *n) * u64::from(packed_row_bytes(*n, *weight))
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
        LayerSpec::L2Norm { m, n } => {
            vec_fit(VecKind::L2Norm, *m, *n, cfg)?;
            // Identical cycle structure to RmsNorm (two chunk passes plus
            // the 54-bit division and the 32-step integer square root —
            // the L2Norm dividend 2^40 still takes the 54-bit divider); a
            // wide region (n > pe_cols) runs the same per-row multi-strip
            // protocol. Off-chip C traffic is not counted here (documented
            // approximation, as RmsNorm).
            let compute =
                u64::from(*m) * (2 * chunks(*n, lanes) + u64::from(VEC_DIV_STEPS + VEC_ISQ_STEPS));
            Ok(row("L2Norm", format!("{}x{}", m, n), compute, 0, 2))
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
        LayerSpec::FusedAttention {
            m,
            d,
            heads,
            kv_heads,
            rope_dim,
            weight,
            ..
        } => {
            attention_fit(*m, *d, *heads, cfg)?;
            if rope_dim.is_some() {
                // Inline RoPE rotates each (m, d_h) head region in the A
                // bank (Q per head, K per KV group).
                vec_fit(VecKind::RoPE, *m, *d / *heads, cfg)?;
            }
            let d_h = *d / heads;
            let kv_heads = kv_heads.unwrap_or(*heads);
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
            // GQA: K/V are projected once per KV group (kv_heads of them),
            // so the (heads - kv_heads) group followers skip the K/V
            // matmuls, the K^T re-pack chain, and the K/V quantization.
            // With kv_heads == heads the delta vanishes (the legacy form).
            let kv_delta_compute = 2 * sum_tiles(*m, *d, &tq, cfg) // K + V (k=d)
                + 3 * u64::from(*m) * chunks(d_h, lanes) // SS k8, SS v8, Extend
                + u64::from(*m) * u64::from(d_h) // Transpose
                + u64::from(d_h) * chunks(*m, lanes); // SS(0) (d_h,m)
            // K+V unit cost in the nops model: the K/V sub-tile uops plus
            // the re-pack/quant ops (SS k8, SS v8, Extend, Transpose,
            // SS ktr, the ktr8/v8 A-stores + W-loads).
            let kvu = 2 * (tq.m_tiles * tq.n_tiles * tq.k_tiles) + 8;
            let mut compute = u64::from(*heads) * per_head
                - u64::from(heads - kv_heads) * kv_delta_compute
                + u64::from(*m) * chunks(*d, lanes); // final SS y8
            // Inline RoPE: one (m, d_h) pipe pass per Q head and per K
            // group (in place on the A bank: no off-chip traffic).
            let mut nops_extra = 0u32;
            if rope_dim.is_some() {
                compute += u64::from(heads + kv_heads) * u64::from(*m) * chunks(d_h, lanes);
                nops_extra = heads + kv_heads;
            }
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
            let kv_d = u64::from(kv_heads * d_h);
            // Wq/Wo full (d x d each), Wk/Wv grouped (d x kv_d each), at the
            // layer's packed weight width. (The S/O/Y matmuls consume A->W
            // re-packs, counted in the A/Q/Y terms below.)
            let w_bytes = 2
                * u64::from(*d)
                * (u64::from(packed_row_bytes(*d, *weight))
                    + u64::from(packed_row_bytes(kv_heads * d_h, *weight)));
            let bytes = u64::from(*m) * u64::from(*d)
                + w_bytes
                + 2 * u64::from(*m) * (u64::from(*d) + kv_d) // Q/Y per head, K/V per group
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
                format!("m={} d={} h={} kv={}", m, d, heads, kv_heads),
                compute,
                bytes,
                *heads * (3 * subs + 11) + 3 + y_c_nops + nops_extra - (heads - kv_heads) * kvu,
            ))
        }
        LayerSpec::GatedDeltaNet {
            m,
            d,
            heads,
            weight,
            ..
        } => {
            let d_h = *d / heads;
            // The loop body pins the d_h x d_h state in an A bank row range
            // and A-loads the v stream above it (doc §5.2): the A slice
            // must hold both (2*d_h rows).
            ensure!(
                2 * d_h <= cfg.a_slice_depth(),
                "GatedDeltaNet: 2*d_head ({}) exceeds the A slice depth ({}) — \
                 the state and the v stream load cannot co-locate",
                2 * d_h,
                cfg.a_slice_depth()
            );
            // Per head: the q/k/v projections (m, d_h, d) each.
            let tp = matmul_tiles(*m, d_h, *d, cfg)?;
            let proj = 3 * u64::from(*heads) * sum_tiles(*m, d_h, &tp, cfg);
            // The quantization/normalization chain per head: SS q8, SS k8,
            // Extend k8c, L2Norm (in place), SS k8n, SS v8 — six m x d_h
            // pipe passes plus the L2Norm row cost (a wide d_h runs the
            // per-strip protocol, as RmsNorm).
            vec_fit(VecKind::L2Norm, *m, d_h, cfg)?;
            let l2c = if d_h > cfg.pe_cols {
                chunks(d_h, cfg.pe_cols.min(cfg.pe_rows))
            } else {
                chunks(d_h, lanes)
            };
            let chain = u64::from(*heads)
                * u64::from(*m)
                * (5 * chunks(d_h, lanes) + 2 * l2c + u64::from(VEC_DIV_STEPS + VEC_ISQ_STEPS));
            // The per-step loop body per head (m steps): the pred
            // (d_h,1,d_h) and out (d_h,1,d_h) matmuls, the rank-1
            // (d_h,d_h,1) matmul, and the five d_h-wide pipe passes
            // (SS p8, Sub, SS corr8, Add, Extend, Scale, SS S, SS o8 —
            // the two (d_h x 1) passes at chunk 1).
            let tpred = matmul_tiles(d_h, 1, d_h, cfg)?;
            let tr1 = matmul_tiles(d_h, d_h, 1, cfg)?;
            let step = 2 * sum_tiles(d_h, 1, &tpred, cfg) // pred + out
                + sum_tiles(d_h, d_h, &tr1, cfg) // rank-1
                + 5 * u64::from(d_h) * chunks(d_h, lanes)
                + 3 * u64::from(d_h);
            let loopc = u64::from(*m) * u64::from(*heads) * step;
            // Pass B per head: Y += o8_h·Wo[:,h] (m, d, k=d_h).
            let tw = matmul_tiles(*m, *d, d_h, cfg)?;
            let wo = u64::from(*heads) * sum_tiles(*m, *d, &tw, cfg);
            let compute = proj + chain + loopc + wo + u64::from(*m) * chunks(*d, lanes);
            let bytes = 3 * u64::from(*heads) * u64::from(*m) * u64::from(*d) // A input, q/k/v per head
                + 4 * u64::from(*heads) * u64::from(*d)
                    * u64::from(packed_row_bytes(d_h, *weight)) // wq/wk/wv/wo (d x d_h each)
                + 5 * u64::from(*m) * u64::from(*d) // loop streams: v, k x2, q, o per step
                + u64::from(*m) * u64::from(*d); // final y8 output
            // nops per head: the three projection matmuls (A/W/compute per
            // sub-tile) + the six chain pipe uops + the loop prelude (the
            // three stream A-stores + the state zero A-load) + the rolled
            // body (5 DMAs + 3 computes + 8 vec = 16 uops per step) + the
            // LOOP_BEGIN/END frame + the pass-B matmul. Wide Y (d >
            // pe_cols) strip-stores the running sum: (2*heads-1) C DMA
            // uops over the (m,n) tiles, as FusedAttention.
            let psub = tp.m_tiles * tp.n_tiles * tp.k_tiles;
            let wsub = tw.m_tiles * tw.n_tiles * tw.k_tiles;
            let y_c_nops = if *d > cfg.pe_cols {
                (2 * *heads - 1) * tw.m_tiles * tw.n_tiles
            } else {
                0
            };
            Ok(row(
                "GatedDeltaNet",
                format!("m={} d={} h={}", m, d, heads),
                compute,
                bytes,
                *heads * (9 * psub + 6 + 4 + 16 * *m + 2 + 3 * wsub) + y_c_nops + 1,
            ))
        }
        LayerSpec::Relu2FFN {
            m, n, k, weight, ..
        } => {
            let tu = matmul_tiles(*m, *n, *k, cfg)?; // H = X·W_up (m,n,k)
            let td = matmul_tiles(*m, *k, *n, cfg)?; // Y = H·W_down (m,k,n)
            vec_fit(VecKind::Relu2, *m, *n, cfg)?;
            let sub_u = tu.m_tiles * tu.n_tiles * tu.k_tiles;
            let sub_d = td.m_tiles * td.n_tiles * td.k_tiles;
            let compute = sum_tiles(*m, *k, &tu, cfg)
                + sum_tiles(*m, *n, &td, cfg)
                + u64::from(*m) * chunks(*n, lanes); // Relu2 pass (SS/Extend ride along)
            let bytes = u64::from(*m) * u64::from(*k)
                // W_up (k×n) + W_down (n×k), packed at the layer's weight
                // width.
                + u64::from(*k) * u64::from(packed_row_bytes(*n, *weight))
                + u64::from(*n) * u64::from(packed_row_bytes(*k, *weight))
                + u64::from(*m) * u64::from(*k); // Y output
            Ok(row(
                "Relu2FFN",
                format!("{}x{}x{}", m, n, k),
                compute,
                bytes,
                3 * sub_u + 3 * sub_d + 5,
            ))
        }
        LayerSpec::RoPE { m, d, heads, .. } => {
            let d_h = *d / heads;
            vec_fit(VecKind::RoPE, *m, d_h, cfg)?;
            // One (m, d_h) A-bank pipe pass per head (in place: no
            // off-chip traffic).
            let compute = u64::from(*m) * chunks(*d, lanes);
            Ok(row(
                "RoPE",
                format!("{}x{} h={}", m, d, heads),
                compute,
                0,
                3 * heads,
            ))
        }
        LayerSpec::ResidualSave { slot } => {
            // Liveness is the scheduler's (lazy A-stores); the save
            // itself is free (at most a domain move).
            Ok(row(
                "ResidualSave",
                format!("{}x{} slot={}", in_shape.0, in_shape.1, slot),
                0,
                0,
                0,
            ))
        }
        LayerSpec::ResidualAdd { slot } => {
            let (m, n) = in_shape;
            vec_fit(VecKind::Add, m, n, cfg)?;
            // One two-bank A pipe pass (A-load both operands, add,
            // A-store the result); the operand traffic is the
            // approximation's usual blind spot (documented, as RmsNorm).
            let compute = u64::from(m) * chunks(n, lanes);
            Ok(row(
                "ResidualAdd",
                format!("{}x{} slot={}", m, n, slot),
                compute,
                0,
                3,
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
            (8, 8),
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
            (32, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        );
        assert!(ok.is_ok());
        // m=600 exceeds the C slice depth: infeasible with a reason.
        let bad = layer_row(
            0,
            &LayerSpec::RmsNorm { m: 600, n: 8 },
            (600, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        );
        assert!(bad.is_err());
    }

    #[test]
    fn l2norm_row_costs_like_rmsnorm() {
        let t = tech();
        // Same cycle structure as the RmsNorm row (two chunk passes +
        // 54-bit division + 32-step isqrt, per row) and the same C-depth
        // bound.
        let l2 = layer_row(
            0,
            &LayerSpec::L2Norm { m: 32, n: 8 },
            (32, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        )
        .expect("fits");
        let rms = layer_row(
            0,
            &LayerSpec::RmsNorm { m: 32, n: 8 },
            (32, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        )
        .expect("fits");
        assert_eq!(l2.cycles, rms.cycles);
        let bad = layer_row(
            0,
            &LayerSpec::L2Norm { m: 600, n: 8 },
            (600, 8),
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
                kv_heads: None,
                rope_dim: None,
            },
            (32, 64),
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
                kv_heads: None,
                rope_dim: None,
            },
            (32, 64),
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
                kv_heads: None,
                rope_dim: None,
            },
            (8, 8),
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
                kv_heads: None,
                rope_dim: None,
            },
            (8, 16),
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
    fn gqa_row_shares_kv_groups() {
        let t = tech();
        // m=32, d=64, heads=4, kv_heads=2 on the single-tile 64x64 config:
        // the two group followers skip the K/V projections (2·199), the K^T
        // re-pack chain (512 + 16) and the K/V quantization (96).
        let r = layer_row(
            0,
            &LayerSpec::FusedAttention {
                m: 32,
                d: 64,
                heads: 4,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads: Some(2),
                rope_dim: None,
            },
            (32, 64),
            &cfg(64, 64, 64, 64, 64, 512),
            &t,
        )
        .expect("fits");
        // compute = 4·2906 [per head] − 2·1022 [KV delta] + 32 [final SS].
        assert_eq!(r.compute, 4 * 2906 - 2 * 1022 + 32);
        // Wk/Wv (64x32 each) and K/V (32x32 each) shrink with kv_d = 32:
        // bytes = 32·64 + 2·64·96 + 2·32·96 = 20480.
        assert_eq!(r.dma_bytes, 20480);
        // nops = heads·(3·subs+11) + 3 − (heads−kv_heads)·(2·sub_tq+8)
        //      = 4·23 + 3 − 2·10 = 75.
        assert_eq!(r.nops, 75);
        // dma = max(20480/64, ceil(20480/5)) = max(320, 4096) = 4096.
        assert_eq!(r.dma_cycles, 4096);
        assert_eq!(r.cycles, r.compute.max(r.dma_cycles) + 2 * 75);
    }

    #[test]
    fn relu2ffn_row_hand_computed() {
        let t = tech();
        // Relu2FFN { m=8, n=16, k=8 } on 8x8: H = X·W_up (8,16,8) n-tiles 2
        // (n=16 > pe_cols=8); Y = H·W_down (8,8,16) single-tiles.
        let r = layer_row(
            0,
            &LayerSpec::Relu2FFN {
                m: 8,
                n: 16,
                k: 8,
                weight: Precision::Ternary,
                act: Precision::Int8,
            },
            (8, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        )
        .expect("fits");
        // compute = 32·2 [up, 1 m-k tile x2 n-tiles] + 32·2 [down, 2 k-tiles]
        //          + 16 [Relu2: 8 rows x 2 chunks] = 144.
        assert_eq!(r.compute, 144);
        // bytes = A 8·8 + W_up 8·packed_row_bytes(16, Ternary)=8·4 +
        //         W_down 16·packed_row_bytes(8, Ternary)=16·2 + Y 8·8 = 192
        // (the Ternary weights are bit-packed, 4 trits/byte).
        assert_eq!(r.dma_bytes, 192);
        // nops = 3·2 [up] + 3·2 [down] + 5 [SS/Extend/Relu2/SS] = 17.
        assert_eq!(r.nops, 17);
        // dma = max(192/16, ceil(192/5)) = max(12, 39) = 39.
        assert_eq!(r.dma_cycles, 39);
        assert_eq!(r.cycles, 144 + 2 * 17);
    }

    #[test]
    fn rope_and_residual_rows() {
        let t = tech();
        // Standalone RoPE (m=8, d=8, heads=2, partial rope_dim=4) on 8x8.
        let rope = layer_row(
            0,
            &LayerSpec::RoPE {
                m: 8,
                d: 8,
                heads: 2,
                rope_dim: 4,
                pos_offset: 3,
            },
            (8, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        )
        .expect("fits");
        // One (m, d_h) A-bank pipe pass per head (in place: no off-chip
        // traffic); the row cost is the full d width (both heads).
        assert_eq!(rope.compute, 8);
        assert_eq!(rope.dma_bytes, 0);
        assert_eq!(rope.nops, 3 * 2);
        assert_eq!(rope.cycles, 8 + 2 * 6);
        // ResidualAdd over the running (8, 8) shape: one two-bank A pass.
        let add = layer_row(
            1,
            &LayerSpec::ResidualAdd { slot: 0 },
            (8, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        )
        .expect("fits");
        assert_eq!(add.compute, 8);
        assert_eq!(add.dma_bytes, 0);
        assert_eq!(add.nops, 3);
        assert_eq!(add.cycles, 8 + 6);
        // ResidualSave is free (liveness is the scheduler's).
        let save = layer_row(
            0,
            &LayerSpec::ResidualSave { slot: 0 },
            (8, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        )
        .expect("fits");
        assert_eq!(
            (save.compute, save.dma_bytes, save.nops, save.cycles),
            (0, 0, 0, 0)
        );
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
