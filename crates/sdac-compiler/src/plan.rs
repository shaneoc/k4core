//! Off-chip tensor plan: the contiguous byte layout of every staged tensor
//! (doc §5.2). The golden fills input/weight regions from the RNG before
//! the run; the scheduler emits the DMA uops that move intermediates
//! through their regions. Layouts mirror the width-limited strided DMA
//! stores (doc §4.2):
//!
//! - `Dense`: row-major, `stride = cols` bytes/row for the byte-domain
//!   tensors (the model inputs) — and `stride = packed_row_bytes(cols,
//!   precision)` for the weight tensors, whose rows are bit-packed at the
//!   consuming matmul's weight precision (Int8 = 1 byte/element, Int4 =
//!   2/byte, Ternary = 4/byte; the strided DMA load reads sub-tiles of it,
//!   unpacking sub-byte elements on the fly);
//! - `ASlot`: one A-store row per region row — `stride` is the
//!   beat-padded row pitch (`ceil(cols/bbytes) * bbytes`): the A-store
//!   writes `cols` data bytes plus zero padding to the beat width
//!   (staged A8 intermediates; the padding bytes are never re-read as
//!   data);
//! - `CSlot`: one C-store row per region row, split into beat-aligned
//!   per-n-strip slots (`ceil(4*n_t/bbytes) * bbytes` each,
//!   `n_t = min(cols, pe_cols)`): the width-limited C-store writes one
//!   slot per n-strip (the C-domain final output and any wide C
//!   intermediate, `cols > pe_cols` — those are C-loaded back per strip
//!   by the strip-scheduled vector ops);
//! - `HeadSliced`: `heads` blocks of `block_rows` rows ×
//!   `packed_row_bytes(block_cols, precision)` bytes (per-head weight
//!   slices of FusedAttention; block `b_off/off_step`).

use anyhow::{Result, bail, ensure};

use sdac_ir::Precision;
use sdac_ir::{HwConfig, packed_row_bytes};

use crate::program::Program;

/// One off-chip region (4-byte-aligned `ext_addr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RegionLayout {
    /// Row-major; `stride` is the per-row byte pitch (packed for the
    /// weight tensors).
    Dense,
    /// A-store rows, beat-padded row pitch (the width-limited A-store
    /// writes `cols` bytes per row plus zero padding to the beat width).
    ASlot,
    /// C-store rows, beat-padded row pitch (the width-limited C-store
    /// writes `cols` words per row plus zero padding to the beat width).
    CSlot,
    /// Per-head weight blocks: `heads` blocks of `block_rows × block_cols`
    /// bytes, selected by the op's `b_off` (`block = b_off / off_step`).
    HeadSliced {
        heads: u32,
        block_rows: u32,
        block_cols: u32,
        off_step: u32,
    },
}

/// One off-chip region (4-byte-aligned `ext_addr`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Region {
    pub tensor: u32,
    pub ext_addr: u32,
    pub rows: u32,
    pub cols: u32,
    /// Off-chip bytes per row (the DMA `stride` field of the loads/stores).
    pub stride: u32,
    pub layout: RegionLayout,
}

/// Beat-padded width: round `bytes` up to a multiple of the off-chip beat
/// (`dma_bus_bits/8`). Stores write full zero-padded beats, so any store
/// row pitch and strip slot is beat-padded; loads of a tight layout simply
/// over-read and discard the beat tail.
pub fn beat_pad(cfg: &HwConfig, bytes: u32) -> u32 {
    let bb = cfg.dma_bus_bits / 8;
    bytes.div_ceil(bb) * bb
}

impl Region {
    /// Byte size of the region.
    pub fn size(&self) -> u32 {
        let blocks = match self.layout {
            RegionLayout::HeadSliced { heads, .. } => heads as u64,
            _ => 1,
        };
        (u64::from(self.rows) * u64::from(self.stride) * blocks) as u32
    }

    /// Byte offset of element `(r, c)` in the region: 1 byte/element for
    /// Dense/ASlot (tight rows), 4 bytes/element for CSlot, where columns
    /// beyond the first n-tile sit in beat-aligned per-strip slots (the
    /// width-limited C-store writes one beat-padded slot per n-strip).
    pub fn elem_off(&self, cfg: &HwConfig, r: u32, c: u32) -> u32 {
        match &self.layout {
            RegionLayout::CSlot => {
                let n_t = self.cols.min(cfg.pe_cols);
                let slot = beat_pad(cfg, n_t * 4);
                self.ext_addr + r * self.stride + (c / n_t) * slot + (c % n_t) * 4
            }
            _ => self.ext_addr + r * self.stride + c,
        }
    }

    /// The off-chip base of the weight block selected by the op's `b_off`.
    pub fn block_addr(&self, b_off: u32) -> u32 {
        match self.layout {
            RegionLayout::HeadSliced {
                block_rows,
                off_step,
                ..
            } => {
                let block = b_off / off_step;
                // The block pitch is the packed row stride (a Dense region's
                // `stride` is the per-row byte count for every layout).
                let off = block as u64 * u64::from(block_rows) * u64::from(self.stride);
                self.ext_addr + off as u32
            }
            _ => self.ext_addr,
        }
    }

    /// The W-load shape `(rows, cols)` for the block selected by `b_off`.
    pub fn w_load_shape(&self, _b_off: u32) -> (u32, u32) {
        match self.layout {
            RegionLayout::HeadSliced {
                block_rows,
                block_cols,
                ..
            } => (block_rows, block_cols),
            _ => (self.rows, self.cols),
        }
    }
}

/// The full plan: regions + the total off-chip footprint.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TensorPlan {
    pub regions: Vec<Region>,
    pub total_bytes: u32,
    /// The persistent KV/state front block: `[state_block_base,
    /// state_block_end)` covers exactly the persistent tensors' regions
    /// (contiguous, at the FRONT of `ext`). Empty — `base == end == 0` —
    /// for a single-pass plan with no persistent tensors. The golden
    /// write-guards cached runs to this range (doc §5.2).
    pub state_block_base: u32,
    pub state_block_end: u32,
}

impl TensorPlan {
    /// The region of `tensor`, when staged (weights, inputs, A8
    /// intermediates, and the C-domain output are).
    pub fn region(&self, tensor: u32) -> Option<&Region> {
        self.regions.iter().find(|r| r.tensor == tensor)
    }
}

/// Build the off-chip plan for `program` on `cfg` (doc §5.2).
///
/// Region assignment:
/// - the persistent KV/state tensors (a cached `lower_cached` program):
///   the contiguous FRONT block, in tensor-id order — step-invariant
///   `ext_addr`, sized only by `max_seq_len`/`d_h`/`heads`/`kv_heads`,
///   never by `m`; `[state_block_base, state_block_end)` records the
///   block for the golden write-guard;
/// - then, in tensor-id order (deterministic addresses):
///   - the model input: `Dense` (A-loaded per m-tile);
///   - every weight tensor: `Dense` for a single consumer, `HeadSliced` when
///     several matmuls consume head slices of it (FusedAttention);
///   - every other A8 tensor: `ASlot` (A-store eviction / A→W re-pack /
///     pass-B re-load / A8 final output);
///   - every C-domain tensor with `cols > pe_cols`, and the C-domain model
///     output: `CSlot` (strip-stored by the producer matmul, C-loaded per
///     strip by the strip-scheduled vector ops). The remaining C tensors
///     (live, `cols <= pe_cols`) never leave their C banks — there is no
///     region for them.
pub fn build_plan(program: &Program, cfg: &HwConfig) -> Result<TensorPlan> {
    let mut regions: Vec<Region> = Vec::new();
    let mut total: u64 = 0;
    let w_precisions = weight_precisions(program)?;
    let push = |regions: &mut Vec<Region>, total: &mut u64, region: Region| -> Result<()> {
        *total = (*total + 3) & !3;
        let mut r = region;
        r.ext_addr = *total as u32;
        *total += r.size() as u64;
        regions.push(r);
        Ok(())
    };

    // The persistent front block: the cached run's KV/state regions,
    // contiguous at the front of `ext` (A-store rows: beat-padded pitch).
    let state_block_base = total as u32;
    for t in &program.tensors {
        if !t.persistent {
            continue;
        }
        ensure!(
            t.domain == crate::program::Domain::A8,
            "persistent tensor `{}` must be an A8 tensor",
            t.name
        );
        ensure!(
            t.id != program.input() && t.id != program.output(),
            "persistent tensor `{}` cannot be the model input/output",
            t.name
        );
        push(
            &mut regions,
            &mut total,
            Region {
                tensor: t.id,
                ext_addr: 0,
                rows: t.rows,
                cols: t.cols,
                stride: beat_pad(cfg, t.cols),
                layout: RegionLayout::ASlot,
            },
        )?;
    }
    let state_block_end = ((total + 3) & !3) as u32;

    for t in &program.tensors {
        if t.persistent {
            continue;
        }
        let is_input = t.id == program.input();
        let is_output = t.id == program.output();
        match (is_input, t.domain, is_output) {
            (true, _, _) => {
                push(
                    &mut regions,
                    &mut total,
                    Region {
                        tensor: t.id,
                        ext_addr: 0,
                        rows: t.rows,
                        cols: t.cols,
                        stride: t.cols,
                        layout: RegionLayout::Dense,
                    },
                )?;
            }
            (false, crate::program::Domain::W, _) => {
                let layout = weight_layout(program, t.id);
                // The off-chip weight packing: a matmul-consumed weight is
                // bit-packed at its precision's width (Int8 = 1 byte,
                // Int4 = 2/byte, Ternary = 4/byte per row); a W tensor with
                // no matmul consumer (the Conv1D weight rows, always Int8)
                // keeps the raw byte layout.
                let precision = w_precisions.get(t.id as usize).copied().unwrap_or_default();
                let (rows, cols) = match layout {
                    RegionLayout::HeadSliced {
                        block_rows,
                        block_cols,
                        ..
                    } => (block_rows, block_cols),
                    _ => (t.rows, t.cols),
                };
                push(
                    &mut regions,
                    &mut total,
                    Region {
                        tensor: t.id,
                        ext_addr: 0,
                        rows,
                        cols: t.cols,
                        stride: packed_row_bytes(cols, precision),
                        layout,
                    },
                )?;
            }
            (false, crate::program::Domain::A8, _) => {
                // The width-limited A-store writes `cols` bytes per row plus
                // zero padding to the beat: the row pitch is beat-padded.
                push(
                    &mut regions,
                    &mut total,
                    Region {
                        tensor: t.id,
                        ext_addr: 0,
                        rows: t.rows,
                        cols: t.cols,
                        stride: beat_pad(cfg, t.cols),
                        layout: RegionLayout::ASlot,
                    },
                )?;
            }
            (false, crate::program::Domain::C, is_output) => {
                // Wide C tensors (cols > pe_cols) cannot live bank-wide: the
                // C bank holds pe_cols words per row. The C-domain model
                // output always stages (even when narrow); the wide
                // intermediates stage so the strip-scheduled vector ops can
                // C-load them per strip.
                if !is_output && t.cols <= cfg.pe_cols {
                    // Narrow live C: bank-only, no region.
                } else {
                    // The C-store writes one beat-padded slot per n-strip
                    // (n_t = min(cols, pe_cols) words), so the row pitch is
                    // the sum of the strip slots (all full-width but the
                    // last).
                    let n_t = t.cols.min(cfg.pe_cols);
                    let n_tiles = t.cols.div_ceil(n_t);
                    let last = t.cols - (n_tiles - 1) * n_t;
                    push(
                        &mut regions,
                        &mut total,
                        Region {
                            tensor: t.id,
                            ext_addr: 0,
                            rows: t.rows,
                            cols: t.cols,
                            stride: (n_tiles - 1) * beat_pad(cfg, n_t * 4)
                                + beat_pad(cfg, last * 4),
                            layout: RegionLayout::CSlot,
                        },
                    )?;
                }
            }
        }
    }

    // The regions are laid out sequentially by `push` (disjoint, aligned
    // bases); the overlap guard catches a layout bug where two regions
    // would share bytes.
    for (i, a) in regions.iter().enumerate() {
        for b in regions[i + 1..].iter() {
            let (a0, a1) = (a.ext_addr, a.ext_addr + a.size());
            let (b0, b1) = (b.ext_addr, b.ext_addr + b.size());
            ensure!(
                a1 <= b0 || b1 <= a0,
                "plan: regions {} and {} overlap",
                a.tensor,
                b.tensor
            );
        }
    }
    Ok(TensorPlan {
        regions,
        total_bytes: total as u32,
        state_block_base,
        state_block_end,
    })
}

/// The layout of a weight tensor: `HeadSliced` when more than one matmul
/// consumes head slices of it (the FusedAttention per-head projections),
/// `Dense` otherwise.
fn weight_layout(program: &Program, id: u32) -> RegionLayout {
    let mut consumers: Vec<(u32, u32, u32)> = Vec::new(); // (b_off, k, n)
    for op in crate::program::flatten_ops(program.ops()) {
        if let crate::program::PrimOp::MatMul(mm) = op {
            if mm.b == id {
                consumers.push((mm.b_off, mm.k, mm.n));
            }
        }
    }
    if consumers.len() < 2 {
        return RegionLayout::Dense;
    }
    // All consumers at offset 0 would be a plain shared weight.
    let off_step = consumers
        .iter()
        .filter(|(off, _, _)| *off > 0)
        .map(|(off, _, _)| *off)
        .min()
        .unwrap_or(0);
    if off_step == 0 {
        return RegionLayout::Dense;
    }
    let (_, k, n) = consumers[0];
    RegionLayout::HeadSliced {
        heads: consumers.len() as u32,
        block_rows: k,
        block_cols: n,
        off_step,
    }
}

/// The off-chip packing precision of every weight tensor a matmul consumes,
/// indexed by tensor id (a W tensor no matmul consumes — the Conv1D weight
/// rows — is absent and keeps the raw Int8 byte layout). A tensor consumed
/// by two matmuls of different precision is a contradiction: the one
/// off-chip block could only hold one packing.
pub fn weight_precisions(program: &Program) -> Result<Vec<Precision>> {
    let mut out = vec![Precision::Int8; program.tensors.len()];
    for op in crate::program::flatten_ops(program.ops()) {
        if let crate::program::PrimOp::MatMul(mm) = op {
            let slot = out
                .get_mut(mm.b as usize)
                .ok_or_else(|| anyhow::anyhow!("weight tensor {} out of range", mm.b))?;
            if *slot != Precision::Int8 && *slot != mm.weight {
                bail!(
                    "weight tensor {}: consumed at both {} and {} precision — \
                     the off-chip block holds one packing",
                    mm.b,
                    slot.name(),
                    mm.weight.name()
                );
            }
            *slot = mm.weight;
        }
    }
    Ok(out)
}

/// The off-chip byte offset of column `col` within a packed weight row:
/// `col * weight_bits / 8`. The column must start on an element boundary
/// (a sub-tile whose column offset splits a packed byte would misalign the
/// DMA unpacker), so a non-multiple-of-the-packing width is an error.
pub fn packed_col_byte_off(col: u32, precision: Precision) -> Result<u32> {
    let bits = u64::from(col) * u64::from(precision.weight_bits());
    ensure!(
        bits % 8 == 0,
        "packed weight column {col} is not byte-aligned at {} bits/element",
        precision.weight_bits()
    );
    Ok((bits / 8) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::{Domain, PrimOp, Tensor};
    use sdac_ir::HwConfig;

    fn cfg() -> HwConfig {
        HwConfig {
            model: "plan-test".into(),
            tech: "t".into(),
            pe_rows: 8,
            pe_cols: 8,
            precision: Precision::Int8,
            weight_sram_kb: 1,
            act_sram_kb: 1,
            acc_sram_kb: 1,
            dma_bus_bits: 64,
            vector_lanes: 8,
            fifo_depth: 16,
            spare_pe_cols: 1,
            spare_sram_rows: 1,
            dse: Default::default(),
        }
    }

    /// input(0) + weight(1) + A8 output(2) + two persistent A8 regions
    /// (3: 16x8 KV-cache-shaped, 4: 8x8 state-shaped). Ops stay empty —
    /// the plan only walks the tensor table (and the matmul consumers for
    /// the weight layout).
    fn cached_program(persistent: bool) -> Program {
        let mut tensors = vec![
            Tensor::new(0, "x", 8, 8, 8, Domain::A8),
            Tensor::new(1, "w", 8, 8, 8, Domain::W),
            Tensor::new(2, "y", 8, 8, 8, Domain::A8),
        ];
        let mut kv = Tensor::new(3, "kv", 16, 8, 8, Domain::A8);
        let mut st = Tensor::new(4, "state", 8, 8, 8, Domain::A8);
        if persistent {
            kv = kv.with_persistent();
            st = st.with_persistent();
        }
        tensors.push(kv);
        tensors.push(st);
        Program::single("cached", 7, tensors, Vec::<PrimOp>::new(), 0, 2)
    }

    #[test]
    fn persistent_front_block() {
        let c = cfg();
        let p = cached_program(true);
        let plan = build_plan(&p, &c).expect("plans");
        // The two persistent regions (16x8 and 8x8, beat-padded 8-byte
        // rows) are the contiguous front block: [0, 128) and [128, 192).
        assert_eq!(plan.state_block_base, 0);
        assert_eq!(plan.state_block_end, 192);
        let kv = plan.region(3).expect("kv region");
        let st = plan.region(4).expect("state region");
        assert_eq!(kv.ext_addr, 0);
        assert_eq!(st.ext_addr, 128);
        assert_eq!(kv.stride, 8, "beat-padded 8-byte row");
        // Everything else sits behind the block, in tensor-id order.
        for id in [0u32, 1, 2] {
            let r = plan.region(id).expect("region");
            assert!(
                r.ext_addr >= plan.state_block_end,
                "tensor {id} at {} is inside the state block",
                r.ext_addr
            );
        }
        let x = plan.region(0).expect("input region");
        let w = plan.region(1).expect("weight region");
        let y = plan.region(2).expect("output region");
        assert_eq!(x.ext_addr, 192);
        assert_eq!(w.ext_addr, x.ext_addr + x.size());
        assert_eq!(y.ext_addr, w.ext_addr + w.size());
    }

    #[test]
    fn single_pass_plan_has_no_state_block() {
        let c = cfg();
        let p = cached_program(false);
        let plan = build_plan(&p, &c).expect("plans");
        assert_eq!(plan.state_block_base, 0);
        assert_eq!(plan.state_block_end, 0);
        // The input is the first region (ext_addr 0), as before the front
        // block existed.
        assert_eq!(plan.region(0).expect("input").ext_addr, 0);
    }

    #[test]
    fn persistent_must_be_a8() {
        let c = cfg();
        let mut p = cached_program(true);
        p.tensors[3].domain = Domain::C;
        let err = build_plan(&p, &c).expect_err("must bail").to_string();
        assert!(err.contains("must be an A8 tensor"), "{err}");
    }

    #[test]
    fn persistent_cannot_be_io() {
        let c = cfg();
        let mut p = cached_program(true);
        p.tensors[0].persistent = true; // the input
        let err = build_plan(&p, &c).expect_err("must bail").to_string();
        assert!(err.contains("cannot be the model input/output"), "{err}");
    }
}
