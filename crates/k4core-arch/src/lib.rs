//! k4core-arch — the NPU microarchitecture.
//!
//! Builds the full NPU as a [`k4core_hdl`] hardware DAG and composes it into
//! a single `Context` whose top module is `npu_top` (see
//! `docs/architecture.md` §4):
//!
//! - [`pe`]: the per-precision multiply-accumulate element.
//! - [`core`]: `npu_core` — the PE array, banks, DMA, and vector pipe.
//! - [`seq`]: `uop_seq` — the microcode sequencer (ROM, PC, launch).
//! - [`selftest`]: MBIST, the PE test, and harvest (`col_map`/`col_inv`).
//! - [`top`]: `npu_top` — the composition of the three.
//! - [`harness`]: the Rust off-chip harness used by the CLI and tests.

#[cfg(test)]
mod e2e;

pub mod core;
pub mod geom;
pub mod harness;
pub mod pe;
pub mod selftest;
pub mod seq;
pub mod top;
pub mod util;

pub use geom::tile_cycles;
pub use harness::{Harness, SimStats};
pub use top::{build_npu, TOP};
