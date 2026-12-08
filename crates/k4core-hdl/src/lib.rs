//! k4core-hdl — word-level hardware DAG: one description, two backends.
//!
//! - [`ir`]: the DAG IR (`Context` / `Module` / `Node` / `Src`).
//! - [`build`]: fluent builder API with width-checked ops.
//! - [`sv`]: SystemVerilog emitter (targets Verilator `-Wall` clean) + the
//!   behavioral `k4core_sram_1rw` / `k4core_stream_fifo` primitives.
//! - [`sim`]: [`CycleSim`], the cycle-accurate Rust simulator over the same
//!   IR.
//! - [`cosim`]: C++ driver generation for `verilator --cc --exe` co-simulation.
//! - [`word`]: fixed-width bit vectors.

pub mod build;
pub mod cosim;
pub mod ir;
pub mod sim;
pub mod sv;
pub mod word;

pub use build::{addr_bits, FifoHandle, InstanceHandle, ModuleBuilder, RegHandle, SramHandle};
pub use cosim::CosimSpec;
pub use ir::{
    Context, FifoWires, Module, Node, Op, Port, SramWires, Src, SIG_FIFO_IN_READY,
    SIG_FIFO_OUT_DATA, SIG_FIFO_OUT_VALID, SIG_OUT,
};
pub use sim::CycleSim;
pub use sv::{emit_all_sv, emit_module_sv, emit_sv, emit_sv_map, SRAM_1RW_SV, STREAM_FIFO_SV};
pub use word::{chunks_for, width_mask, Word};
