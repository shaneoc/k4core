//! `k4core-compiler` — the `ModelGraph` -> microcode compiler (doc §5):
//!
//! - [`lowering`] maps the model graph to a [`Program`] — a flat list of
//!   primitive ops (matmul + vector-post) over named tensors, including
//!   every pure data movement (ScaleShift/Extend) as an explicit op;
//! - [`plan`] lays every staged tensor out in contiguous off-chip regions;
//! - [`scheduler`] places the program on the banks and emits the
//!   boot-loadable uop list (a [`Schedule`]);
//! - [`golden`] interprets the program bit-exactly and stages the off-chip
//!   memory, so a harness run can be checked end-to-end.
//!
//! All four walk the same [`Program`], so they cannot disagree about the
//! dataflow.

use anyhow::Result;
use k4core_ir::HwConfig;
use k4core_ir::ModelGraph;

pub mod golden;
pub mod lowering;
pub mod plan;
pub mod program;
pub mod scheduler;

pub use golden::{fill_ext, run as golden_run, run_all as golden_run_all, weight_draw};
pub use lowering::lower;
pub use plan::{build_plan, Region, RegionLayout, TensorPlan};
pub use program::{Domain, MatMul, PrimOp, Program, Tensor, VecOp, NO_TENSOR};
pub use scheduler::{est_cycles, schedule, Schedule};

/// The compiler entry points (doc §5): graph -> Program -> Schedule.
pub struct Compiler;

impl Compiler {
    /// Lower a model graph to a `Program` (doc §5.1).
    pub fn lower(graph: &ModelGraph) -> Result<Program> {
        lowering::lower(graph)
    }

    /// Plan + schedule a program on a concrete configuration (doc §5.2).
    /// Returns the off-chip plan (region addresses) and the uop schedule;
    /// `Schedule::verify` runs inside, so a returned schedule is legal.
    pub fn schedule(program: &Program, cfg: &HwConfig) -> Result<(TensorPlan, Schedule)> {
        let plan = build_plan(program, cfg)?;
        let sched = scheduler::schedule(program, &plan, cfg)?;
        Ok((plan, sched))
    }
}
