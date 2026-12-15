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

pub use build::{FifoHandle, InstanceHandle, ModuleBuilder, RegHandle, SramHandle, addr_bits};
pub use cosim::CosimSpec;
pub use ir::{
    Context, FifoWires, Module, Node, Op, Port, SIG_FIFO_IN_READY, SIG_FIFO_OUT_DATA,
    SIG_FIFO_OUT_VALID, SIG_OUT, SramWires, Src,
};
pub use sim::CycleSim;
pub use sv::{SRAM_1RW_SV, STREAM_FIFO_SV, emit_all_sv, emit_module_sv, emit_sv, emit_sv_map};
pub use word::{Word, chunks_for, width_mask};
