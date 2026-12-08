//! Off-chip tensor plan: the contiguous byte layout of every staged tensor
//! (doc §5.2). The golden fills input/weight regions from the RNG before
//! the run; the scheduler emits the DMA uops that move intermediates
//! through their regions. Layouts mirror the bank-wide DMA stores
//! (doc §4.2):
//!
//! - `Dense`: row-major, `stride = cols` bytes/row — model inputs and
//!   plain (single-consumer) weights;
//! - `ASlot`: one A-store row per region row — `stride = a_slot` bytes,
//!   the first `cols` bytes are data (staged A8 intermediates; the slot
//!   padding bytes are never re-read as data);
//! - `CSlot`: one C-store row per region row — `stride = c_slot` bytes,
//!   the first `4*cols` bytes are data (the C-domain final output);
//! - `HeadSliced`: `heads` blocks of `block_rows × block_cols` bytes
//!   (per-head weight slices of FusedAttention; block `b_off/off_step`).

use anyhow::{bail, Result};

use k4core_ir::tiling::{a_slot_bytes, c_slot_bytes};
use k4core_ir::HwConfig;

use crate::program::Program;

/// One off-chip region (4-byte-aligned `ext_addr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionLayout {
    /// Row-major, `stride = cols` bytes/row.
    Dense,
    /// A-store rows, `stride = a_slot(cfg)` bytes/row.
    ASlot,
    /// C-store rows, `stride = c_slot(cfg)` bytes/row.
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Region {
    pub tensor: u32,
    pub ext_addr: u32,
    pub rows: u32,
    pub cols: u32,
    /// Bytes per row (the DMA `cols` field of the loads/stores).
    pub stride: u32,
    pub layout: RegionLayout,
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

    /// The off-chip base of the weight block selected by the op's `b_off`.
    pub fn block_addr(&self, b_off: u32) -> u32 {
        match self.layout {
            RegionLayout::HeadSliced {
                block_rows,
                block_cols,
                off_step,
                ..
            } => {
                let block = b_off / off_step;
                let off = block as u64 * u64::from(block_rows) * u64::from(block_cols);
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorPlan {
    pub regions: Vec<Region>,
    pub total_bytes: u32,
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
/// Region assignment, in tensor-id order (deterministic addresses):
/// - the model input: `Dense` (A-loaded per m-tile);
/// - every weight tensor: `Dense` for a single consumer, `HeadSliced` when
///   several matmuls consume head slices of it (FusedAttention);
/// - every other A8 tensor: `ASlot` (A-store eviction / A→W re-pack /
///   pass-B re-load / A8 final output);
/// - the final output, when C-domain: `CSlot`.
pub fn build_plan(program: &Program, cfg: &HwConfig) -> Result<TensorPlan> {
    let slot_a = a_slot_bytes(cfg);
    let slot_c = c_slot_bytes(cfg);
    let mut regions: Vec<Region> = Vec::new();
    let mut total: u64 = 0;
    let push = |regions: &mut Vec<Region>, total: &mut u64, region: Region| -> Result<()> {
        *total = (*total + 3) & !3;
        let mut r = region;
        r.ext_addr = *total as u32;
        *total += r.size() as u64;
        regions.push(r);
        Ok(())
    };

    for t in &program.tensors {
        let is_input = t.id == program.input;
        let is_output = t.id == program.output;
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
                let (rows, stride) = match layout {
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
                        stride,
                        layout,
                    },
                )?;
            }
            (false, crate::program::Domain::A8, _) => {
                push(
                    &mut regions,
                    &mut total,
                    Region {
                        tensor: t.id,
                        ext_addr: 0,
                        rows: t.rows,
                        cols: t.cols,
                        stride: slot_a,
                        layout: RegionLayout::ASlot,
                    },
                )?;
            }
            (false, crate::program::Domain::C, true) => {
                push(
                    &mut regions,
                    &mut total,
                    Region {
                        tensor: t.id,
                        ext_addr: 0,
                        rows: t.rows,
                        cols: t.cols,
                        stride: slot_c,
                        layout: RegionLayout::CSlot,
                    },
                )?;
            }
            // C intermediates never leave the C banks (there is no C load).
            (false, crate::program::Domain::C, false) => {}
        }
    }

    if regions
        .iter()
        .any(|r| r.ext_addr == 0 && r.tensor != program.input)
    {
        bail!("plan: overlapping region base 0");
    }
    Ok(TensorPlan {
        regions,
        total_bytes: total as u32,
    })
}

/// The layout of a weight tensor: `HeadSliced` when more than one matmul
/// consumes head slices of it (the FusedAttention per-head projections),
/// `Dense` otherwise.
fn weight_layout(program: &Program, id: u32) -> RegionLayout {
    let mut consumers: Vec<(u32, u32, u32)> = Vec::new(); // (b_off, k, n)
    for op in &program.ops {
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
