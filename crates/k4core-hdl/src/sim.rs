//! `CycleSim`: evaluates the hardware DAG cycle-by-cycle in pure Rust.
//!
//! Protocol (one [`CycleSim::step`] = one clock cycle):
//! 1. **Combinational settle** — DFS through the instance hierarchy, in node
//!    topological order within each module.
//! 2. **Async reset** — where `rst_n` is low, Regs take their reset value,
//!    FIFOs empty, and SRAM `rdata` clears (mirrors the `negedge rst_n`
//!    sensitivity in the RTL). If any instance entered reset, the
//!    combinational network is re-settled.
//! 3. **Clock edge** — Regs latch (skipped while in reset), SRAMs apply the
//!    1-cycle read then the write, FIFOs push/pop per the valid/ready
//!    handshake (push and pop may happen in the same cycle).
//!
//! Registered module boundaries guarantee that a parent only sees stable
//! child outputs — the same values a Verilator testbench samples after the
//! positive edge.
//!
//! # Compiled plan
//!
//! The DAG is compiled once at construction into a [`Program`]: a flat list
//! of `Copy` instructions per instance over a preallocated arena. Every
//! signal read is a pre-resolved arena slot ([`SrcRef`]); register, SRAM
//! `rdata`, and FIFO output state is *mirrored* into the arena at the start
//! of each settle, so every instruction source read is a uniform arena read
//! (no per-read cloning or slicing allocation). The clock edge is a two-phase
//! plan/apply over preallocated plan arrays: the plan reads the settled
//! arena (which stays frozen until the apply phase finishes), so register
//! updates remain atomic across nodes and instances exactly like the
//! concurrent `always_ff` evaluation they model. `step` performs no heap
//! allocation.
//!
//! # Backends
//!
//! With the `jit` feature (default-on), the settle and edge hot paths can
//! run as Cranelift-compiled native code instead of the interpreter loop
//! (see [`sim::jit`]): `CycleSim::new` picks the backend from
//! `K4CORE_SIM_BACKEND` (`auto` default — JIT when the host is supported
//! and the compile succeeds, interpreter otherwise; `jit`/`interp` force).
//! [`CycleSim::backend`] reports what is actually running, and the two
//! backends are bit-identical by construction: the JIT translates the same
//! compiled plan instruction-by-instruction, falling back to
//! [`exec_instr`] for shapes it does not inline. Because the JIT context
//! holds raw pointers into [`State`], `CycleSim` is `!Send`/`!Sync` when
//! the JIT is active.

use crate::ir::{
    Context, Module, Node, Op, Src, SIG_FIFO_IN_READY, SIG_FIFO_OUT_DATA, SIG_FIFO_OUT_VALID,
    SIG_OUT, SIG_SRAM_MBIST_RDATA, SIG_SRAM_RDATA_COMB,
};
use crate::word::{chunks_for, width_mask, Word};
use anyhow::{bail, ensure, Result};
use std::collections::BTreeMap;

#[cfg(feature = "jit")]
mod jit;

// ---- compiled program (immutable after `CycleSim::new`) ----

/// Sentinel arena offset ("no slot").
const NONE: u32 = u32::MAX;

/// A pre-resolved reference to an arena slot: the full signal lives at
/// `arena[off .. off + chunks_for(w)]`; the value read is bits `[lo, hi)`.
/// `#[repr(C)]` so the JIT backend can embed these in its FFI plan arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
struct SrcRef {
    off: u32,
    /// Full signal width in bits (bounds the slot).
    w: u32,
    lo: u32,
    hi: u32,
}

impl SrcRef {
    const DUMMY: SrcRef = SrcRef {
        off: 0,
        w: 0,
        lo: 0,
        hi: 0,
    };

    /// Number of 64-bit chunks the `[lo, hi)` slice occupies.
    fn chunks(self) -> usize {
        chunks_for(self.hi.saturating_sub(self.lo).max(1))
    }
}

/// One compiled instruction. `Copy` — the interpreter walks a flat slice.
#[derive(Debug, Clone, Copy)]
enum Instr {
    /// Evaluate an `Op` node: slice the (up to 3) inputs into the work
    /// buffers and evaluate into the node's arena slot.
    Op {
        op: Op,
        width: u32,
        out: u32,
        n_in: u8,
        in0: SrcRef,
        in1: SrcRef,
        in2: SrcRef,
    },
    /// Combinational ROM lookup: `out = data[index]` (OOB index reads 0).
    Rom {
        data_off: u32,
        data_len: u32,
        width: u32,
        out: u32,
        idx: SrcRef,
    },
    /// Materialize the zero-latency SRAM read `mem[raddr]` into the node's
    /// comb-read slot (OOB address reads zeros). Inserted only when some
    /// node reads `SIG_SRAM_RDATA_COMB` of this SRAM; sits at the SRAM's
    /// topological position (after `raddr` settles, before its consumers).
    SramComb {
        mem_base: u32,
        stride: u32,
        rows: u32,
        raddr: SrcRef,
        out: u32,
    },
    /// Drive the child instance's input ports from the parent's signals,
    /// then run the child's instruction stream.
    Inst {
        child: u32,
        conns_off: u32,
        conns_len: u32,
    },
}

/// One resolved instance connection: write the parent signal into the
/// child's input-port arena slot (widths match — the builder enforces).
#[derive(Debug, Clone, Copy)]
struct Conn {
    dst: u32,
    /// Destination chunk count (the child port width in 64-bit chunks) —
    /// the JIT needs it without the per-instance port-width tables.
    n: u32,
    sr: SrcRef,
}

/// One per-settle state mirror item: copy (or compute) a state-derived
/// value into its arena slot before the instructions run.
#[derive(Debug, Clone, Copy)]
enum MirrorItem {
    Regs {
        st: u32,
        ar: u32,
        len: u32,
    },
    Rdata {
        st: u32,
        ar: u32,
        len: u32,
    },
    FifoReady {
        f: usize,
        depth: u32,
        ar: u32,
    },
    FifoValid {
        f: usize,
        ar: u32,
    },
    FifoData {
        f: usize,
        ring_base: u32,
        stride: u32,
        ar: u32,
        len: u32,
    },
}

/// Per-Reg edge metadata (plan/apply + reset).
#[derive(Debug, Clone, Copy)]
struct RegMeta {
    inst: usize,
    /// State region (persistent register value).
    st: u32,
    len: u32,
    /// DUT input, read from the (frozen) arena at apply time.
    input: SrcRef,
    en: Option<SrcRef>,
    reset_off: u32,
}

/// Per-SRAM edge metadata.
#[derive(Debug, Clone, Copy)]
struct SramMeta {
    inst: usize,
    rdata_off: u32,
    rdata_len: u32,
    mem_base: u32,
    stride: u32,
    rows: u32,
    wen: SrcRef,
    waddr: SrcRef,
    wdata: SrcRef,
    ren: SrcRef,
    raddr: SrcRef,
    mbist_en: SrcRef,
    mbist_wen: SrcRef,
    mbist_waddr: SrcRef,
    mbist_wdata: SrcRef,
    mbist_raddr: SrcRef,
}

/// Per-FIFO edge metadata.
#[derive(Debug, Clone, Copy)]
struct FifoMeta {
    inst: usize,
    depth: u32,
    in_valid: SrcRef,
    out_ready: SrcRef,
    in_data: SrcRef,
    ring_base: u32,
    stride: u32,
}

/// How a top output port resolves into [`State`] (post-edge). `Context::check`
/// guarantees every output is driven by a registered boundary, followed
/// through any number of instance boundaries.
#[derive(Debug, Clone, Copy)]
enum OutSrc {
    Reg {
        st: u32,
        len: u32,
    },
    Rdata {
        st: u32,
        len: u32,
    },
    FifoReady {
        f: usize,
        depth: u32,
    },
    FifoValid {
        f: usize,
    },
    FifoData {
        f: usize,
        ring_base: u32,
        stride: u32,
    },
}

/// Per-instance compiled data.
#[derive(Debug)]
struct InstProg {
    /// Instructions in topological node order.
    stream: Vec<Instr>,
    /// Arena slot holding this instance's `rst_n` level; `NONE` = the module
    /// has no reset port (never in reset).
    rst_slot: u32,
    /// Regs cleared by async reset: (state off, reset-values off, len).
    resets: Vec<(u32, u32, u32)>,
    /// SRAM `rdata` registers cleared by async reset: (state off, len).
    rdata_clears: Vec<(u32, u32)>,
    /// FIFO indices whose ring empties on async reset.
    fifo_clears: Vec<usize>,
}

/// The immutable compiled program + arena/state layout.
#[derive(Debug)]
struct Program {
    top: String,
    top_idx: usize,
    in_names: Vec<String>,
    in_widths: Vec<u32>,
    /// Top input arena slots (written directly by `set_input`).
    in_slots: Vec<u32>,
    in_idx: BTreeMap<String, u32>,
    out_names: Vec<String>,
    out_widths: Vec<u32>,
    out_srcs: Vec<OutSrc>,
    out_idx: BTreeMap<String, u32>,
    insts: Vec<InstProg>,
    /// Per-settle mirror items (all instances, flat).
    mirror: Vec<MirrorItem>,
    regs: Vec<RegMeta>,
    srams: Vec<SramMeta>,
    fifos: Vec<FifoMeta>,
    conns: Vec<Conn>,
    rom_data: Vec<u64>,
    reset_vals: Vec<u64>,
    /// Const pre-fill: (arena slot, const_data off, len).
    const_fill: Vec<(u32, u32, u32)>,
    const_data: Vec<u64>,
    arena_len: u32,
    regs_len: u32,
    rdata_len: u32,
    mem_len: u32,
    fifo_data_len: u32,
    /// Scratch sizing: widest signal seen (in 64-bit chunks).
    max_chunks: usize,
}

// ---- mutable state ----

/// Resolved SRAM edge action (plan phase → apply phase).
/// `#[repr(C)]` + fixed-width flags so the JIT backend can share the
/// plan arrays across the FFI boundary.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct SramPlan {
    ren: u64,
    raddr: u64,
    wen: u64,
    waddr: u64,
    /// Write data — an arena slot; the arena is frozen between plan and
    /// apply, so no copy is needed here.
    wdata: SrcRef,
}

/// Resolved FIFO edge action (`#[repr(C)]`, see [`SramPlan`]).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct FifoPlan {
    pop: u64,
    push: u64,
    /// Push data — an arena slot (frozen until apply).
    data: SrcRef,
}

/// All mutable simulator state (arena + persistent state + plans + scratch).
/// Everything is preallocated at construction; `step` never allocates.
#[derive(Debug)]
struct State {
    /// Flat arena: combinational outputs, state mirrors, port slots.
    arena: Vec<u64>,
    /// Persistent register values (flat, per-`RegMeta`).
    regs: Vec<u64>,
    /// Persistent SRAM `rdata` registers (flat, per-`SramMeta`).
    rdata: Vec<u64>,
    /// Persistent SRAM memories (flat rows of `stride` chunks).
    mem: Vec<u64>,
    /// Persistent FIFO rings (flat, `depth * stride` per FIFO).
    fifo_data: Vec<u64>,
    fifo_head: Vec<u32>,
    fifo_count: Vec<u32>,
    /// `rst_n` level per instance (1 = not in reset), refreshed after each
    /// settle. `u64` (not `bool`) so the JIT can pass it across FFI.
    rst_level: Vec<u64>,
    /// Regs whose enable was high at plan time (0/1 `u64`, as for
    /// `rst_level`).
    reg_dirty: Vec<u64>,
    sram_plan: Vec<SramPlan>,
    fifo_plan: Vec<FifoPlan>,
    /// Per-instruction-slot input scratch (op inputs are sliced here).
    work0: Vec<u64>,
    work1: Vec<u64>,
    work2: Vec<u64>,
    /// `mul` magnitude scratch.
    mag: Vec<u64>,
    /// `mul` accumulator scratch.
    acc: Vec<u128>,
}

impl State {
    fn new(p: &Program) -> State {
        let mc = p.max_chunks;
        let mut st = State {
            arena: vec![0; p.arena_len as usize],
            regs: vec![0; p.regs_len as usize],
            rdata: vec![0; p.rdata_len as usize],
            mem: vec![0; p.mem_len as usize],
            fifo_data: vec![0; p.fifo_data_len as usize],
            fifo_head: vec![0; p.fifos.len()],
            fifo_count: vec![0; p.fifos.len()],
            rst_level: vec![1; p.insts.len()],
            reg_dirty: vec![0; p.regs.len()],
            sram_plan: vec![
                SramPlan {
                    ren: 0,
                    raddr: 0,
                    wen: 0,
                    waddr: 0,
                    wdata: SrcRef::DUMMY,
                };
                p.srams.len()
            ],
            fifo_plan: vec![
                FifoPlan {
                    pop: 0,
                    push: 0,
                    data: SrcRef::DUMMY,
                };
                p.fifos.len()
            ],
            work0: vec![0; mc],
            work1: vec![0; mc],
            work2: vec![0; mc],
            mag: vec![0; 2 * mc + 2],
            acc: vec![0u128; 2 * mc + 2],
        };
        // Registers start at their reset values (async reset is asserted
        // before the first edge, and `output` may be read before any step).
        for m in &p.regs {
            let (s, l, r) = (m.st as usize, m.len as usize, m.reset_off as usize);
            st.regs[s..s + l].copy_from_slice(&p.reset_vals[r..r + l]);
        }
        st
    }
}

// ---- public simulator ----

/// Which execution backend a [`CycleSim`] runs on.
///
/// `Auto` (the default, and what `K4CORE_SIM_BACKEND` unset selects) uses
/// the Cranelift JIT when the `jit` feature is compiled in *and* the host
/// is supported *and* the JIT compile succeeds — falling back silently to
/// the compiled-plan interpreter otherwise. `Jit` forces the JIT (a build
/// failure is an error); `Interp` forces the interpreter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SimBackend {
    /// JIT when available, interpreter otherwise (silent fallback).
    #[default]
    Auto,
    /// JIT only — `CycleSim::new_with_backend` errors if it cannot build.
    Jit,
    /// Compiled-plan interpreter only.
    Interp,
}

impl SimBackend {
    /// Read `K4CORE_SIM_BACKEND` (`jit` / `interp` / `auto`; unset = `Auto`).
    pub fn from_env() -> Result<Self> {
        match std::env::var("K4CORE_SIM_BACKEND").ok().as_deref() {
            None | Some("") | Some("auto") => Ok(Self::Auto),
            Some("jit") => Ok(Self::Jit),
            Some("interp") => Ok(Self::Interp),
            Some(other) => {
                bail!("invalid K4CORE_SIM_BACKEND `{other}` (expected `jit`, `interp`, or `auto`)")
            }
        }
    }

    /// The backend as requested (may differ from [`CycleSim::backend`] when
    /// `Auto` fell back).
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Jit => "jit",
            Self::Interp => "interp",
        }
    }
}

/// Cycle-accurate simulator over a built [`Context`].
///
/// With the `jit` feature (default-on), the combinational-settle and
/// clock-edge hot paths run as Cranelift-compiled native code when the
/// backend resolves to the JIT ([`CycleSim::backend`] reports which one is
/// active). Because the JIT context holds raw pointers into the simulator
/// state, `CycleSim` is `!Send`/`!Sync` in that configuration.
pub struct CycleSim {
    prog: Program,
    st: State,
    /// The compiled JIT, when the `jit` feature is on and the build
    /// succeeded (always `Some` for [`SimBackend::Jit`]).
    #[cfg(feature = "jit")]
    jit: Option<jit::Jit>,
}

impl CycleSim {
    /// Build a simulator for the given top module, with the backend
    /// selected by `K4CORE_SIM_BACKEND` (default: [`SimBackend::Auto`]).
    /// The context must pass [`Context::check`].
    pub fn new(ctx: &Context, top: &str) -> Result<Self> {
        Self::new_with_backend(ctx, top, SimBackend::from_env()?)
    }

    /// Build a simulator with an explicit backend. [`SimBackend::Auto`]
    /// falls back to the interpreter silently when the JIT cannot be
    /// built; [`SimBackend::Jit`] propagates the error.
    pub fn new_with_backend(ctx: &Context, top: &str, backend: SimBackend) -> Result<Self> {
        ctx.check()?;
        #[cfg(not(feature = "jit"))]
        if backend == SimBackend::Jit {
            bail!("`jit` backend requested but k4core-hdl was built without the `jit` feature");
        }
        let prog = compile(ctx, top)?;
        let mut st = State::new(&prog);
        // Const nodes are pre-initialized once (no per-cycle work).
        for &(slot, off, len) in &prog.const_fill {
            let (s, o, l) = (slot as usize, off as usize, len as usize);
            st.arena[s..s + l].copy_from_slice(&prog.const_data[o..o + l]);
        }
        #[cfg(feature = "jit")]
        let jit = match backend {
            SimBackend::Jit => Some(jit::Jit::build(&prog)?),
            SimBackend::Auto => jit::Jit::build(&prog).ok(),
            SimBackend::Interp => None,
        };
        Ok(CycleSim {
            prog,
            st,
            #[cfg(feature = "jit")]
            jit,
        })
    }

    /// The backend actually in use: [`SimBackend::Jit`] only when the JIT
    /// compiled, otherwise [`SimBackend::Interp`].
    pub fn backend(&self) -> SimBackend {
        #[cfg(feature = "jit")]
        if self.jit.is_some() {
            return SimBackend::Jit;
        }
        SimBackend::Interp
    }

    /// [`CycleSim::backend`] as a string (`"jit"` / `"interp"`).
    pub fn backend_name(&self) -> &'static str {
        self.backend().name()
    }

    pub fn top(&self) -> &str {
        &self.prog.top
    }

    /// Top input ports as (name, width).
    pub fn input_ports(&self) -> Vec<(String, u32)> {
        self.prog
            .in_names
            .iter()
            .zip(self.prog.in_widths.iter())
            .map(|(n, w)| (n.clone(), *w))
            .collect()
    }

    /// Top output ports as (name, width).
    pub fn output_ports(&self) -> Vec<(String, u32)> {
        self.prog
            .out_names
            .iter()
            .zip(self.prog.out_widths.iter())
            .map(|(n, w)| (n.clone(), *w))
            .collect()
    }

    /// Set a top primary input (truncated / zero-extended to the port width).
    pub fn set_input(&mut self, name: &str, value: &Word) -> Result<()> {
        let i = *self
            .prog
            .in_idx
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("no top input `{name}`"))? as usize;
        let off = self.prog.in_slots[i] as usize;
        let n = chunks_for(self.prog.in_widths[i]);
        let slot = &mut self.st.arena[off..off + n];
        slot.fill(0);
        let k = n.min(value.chunks.len());
        slot[..k].copy_from_slice(&value.chunks[..k]);
        Ok(())
    }

    /// Set a top primary input from a u64 (masked to the port width).
    pub fn set_input_u64(&mut self, name: &str, value: u64) -> Result<()> {
        let i = *self
            .prog
            .in_idx
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("no top input `{name}`"))? as usize;
        let off = self.prog.in_slots[i] as usize;
        let n = chunks_for(self.prog.in_widths[i]);
        self.st.arena[off] = value & width_mask(self.prog.in_widths[i]);
        for c in self.st.arena[off + 1..off + n].iter_mut() {
            *c = 0;
        }
        Ok(())
    }

    /// Read a top output (registered, full width). `None` for unknown names.
    pub fn output(&self, name: &str) -> Option<Word> {
        let i = *self.prog.out_idx.get(name)? as usize;
        let chunks = match self.prog.out_srcs[i] {
            OutSrc::Reg { st, len } => {
                self.st.regs[st as usize..st as usize + len as usize].to_vec()
            }
            OutSrc::Rdata { st, len } => {
                self.st.rdata[st as usize..st as usize + len as usize].to_vec()
            }
            OutSrc::FifoReady { f, depth } => vec![u64::from(self.st.fifo_count[f] < depth)],
            OutSrc::FifoValid { f } => vec![u64::from(self.st.fifo_count[f] > 0)],
            OutSrc::FifoData {
                f,
                ring_base,
                stride,
            } => {
                if self.st.fifo_count[f] == 0 {
                    vec![0; stride as usize]
                } else {
                    let h = self.st.fifo_head[f] as usize;
                    let b = ring_base as usize + h * stride as usize;
                    self.st.fifo_data[b..b + stride as usize].to_vec()
                }
            }
        };
        Some(Word {
            chunks,
            width: self.prog.out_widths[i],
        })
    }

    /// Advance one clock cycle (see the module docs for the phase order).
    pub fn step(&mut self) {
        #[cfg(feature = "jit")]
        if let Some(j) = self.jit.as_mut() {
            // Refresh the FFI context pointers (the Vec heap buffers are
            // stable, but this stays correct across `CycleSim` moves),
            // then run the same phase order as the interpreter: settle and
            // edge are native code; the mirror/reset handling stays in Rust.
            j.sync(&self.prog, &mut self.st);
            mirror(&self.prog, &mut self.st);
            let run = j.run_top();
            run(&mut j.ctx);
            rst_levels(&self.prog, &mut self.st);
            if apply_reset(&self.prog, &mut self.st) {
                mirror(&self.prog, &mut self.st);
                let run = j.run_top();
                run(&mut j.ctx);
                rst_levels(&self.prog, &mut self.st);
            }
            let edge = j.edge();
            edge(&mut j.ctx);
            return;
        }
        self.step_interp();
    }

    /// One clock cycle on the compiled-plan interpreter.
    fn step_interp(&mut self) {
        // Combinational settle (state mirrored into the arena first).
        mirror(&self.prog, &mut self.st);
        run_inst(&self.prog, &mut self.st, self.prog.top_idx);
        // Async reset: instances with `rst_n` low clear their state; if any
        // did, the network settles again (and the edge reset levels are the
        // post-re-settle ones).
        rst_levels(&self.prog, &mut self.st);
        if apply_reset(&self.prog, &mut self.st) {
            mirror(&self.prog, &mut self.st);
            run_inst(&self.prog, &mut self.st, self.prog.top_idx);
            rst_levels(&self.prog, &mut self.st);
        }
        // Clock edge: two-phase plan/apply over the frozen arena.
        edge(&self.prog, &mut self.st);
    }
}

// ---- runtime phases ----

/// Mirror state-derived values (regs, SRAM `rdata`, FIFO outputs) into the
/// arena so every instruction source read is a uniform arena read.
fn mirror(prog: &Program, st: &mut State) {
    for m in &prog.mirror {
        match *m {
            MirrorItem::Regs { st: s, ar, len } => {
                let (s, ar, len) = (s as usize, ar as usize, len as usize);
                st.arena[ar..ar + len].copy_from_slice(&st.regs[s..s + len]);
            }
            MirrorItem::Rdata { st: s, ar, len } => {
                let (s, ar, len) = (s as usize, ar as usize, len as usize);
                st.arena[ar..ar + len].copy_from_slice(&st.rdata[s..s + len]);
            }
            MirrorItem::FifoReady { f, depth, ar } => {
                st.arena[ar as usize] = u64::from(st.fifo_count[f] < depth);
            }
            MirrorItem::FifoValid { f, ar } => {
                st.arena[ar as usize] = u64::from(st.fifo_count[f] > 0);
            }
            MirrorItem::FifoData {
                f,
                ring_base,
                stride,
                ar,
                len,
            } => {
                let (ar, len) = (ar as usize, len as usize);
                if st.fifo_count[f] == 0 {
                    st.arena[ar..ar + len].fill(0);
                } else {
                    let b = ring_base as usize + st.fifo_head[f] as usize * stride as usize;
                    st.arena[ar..ar + len].copy_from_slice(&st.fifo_data[b..b + len]);
                }
            }
        }
    }
}

/// Run one instance's instruction stream (recursing into child instances).
fn run_inst(prog: &Program, st: &mut State, inst: usize) {
    for pos in 0..prog.insts[inst].stream.len() {
        exec_instr(prog, st, inst, pos);
    }
}

/// Execute a single compiled instruction — the unit the JIT falls back to
/// for instructions it does not inline (see `sim::jit`).
fn exec_instr(prog: &Program, st: &mut State, inst: usize, pos: usize) {
    let ins = prog.insts[inst].stream[pos];
    match ins {
        Instr::Op {
            op,
            width,
            out,
            n_in,
            in0,
            in1,
            in2,
        } => {
            // Unrolled (no loop): the input slices stored in `arr` stay
            // borrowed across iterations otherwise, which conflicts with
            // the mutable work-buffer writes on the next pass.
            let mut arr: [&[u64]; 3] = [&[], &[], &[]];
            if n_in >= 1 {
                let sr = in0;
                let n = sr.chunks();
                let cw = chunks_for(sr.w);
                let o = sr.off as usize;
                slice_into(&mut st.work0[..n], &st.arena[o..o + cw], sr.lo, sr.hi);
                arr[0] = &st.work0[..n];
            }
            if n_in >= 2 {
                let sr = in1;
                let n = sr.chunks();
                let cw = chunks_for(sr.w);
                let o = sr.off as usize;
                slice_into(&mut st.work1[..n], &st.arena[o..o + cw], sr.lo, sr.hi);
                arr[1] = &st.work1[..n];
            }
            if n_in >= 3 {
                let sr = in2;
                let n = sr.chunks();
                let cw = chunks_for(sr.w);
                let o = sr.off as usize;
                slice_into(&mut st.work2[..n], &st.arena[o..o + cw], sr.lo, sr.hi);
                arr[2] = &st.work2[..n];
            }
            let o = out as usize;
            eval_op(
                op,
                width,
                &mut st.arena[o..o + chunks_for(width)],
                &arr[..n_in as usize],
                &mut st.mag,
                &mut st.acc,
            );
        }
        Instr::Rom {
            data_off,
            data_len,
            width,
            out,
            idx,
        } => {
            let i = first_chunk_at(&st.arena, idx);
            let entry = if i < u64::from(data_len) {
                prog.rom_data[data_off as usize + i as usize]
            } else {
                0
            };
            let o = out as usize;
            let n = chunks_for(width);
            let dst = &mut st.arena[o..o + n];
            dst.fill(0);
            if n > 0 {
                dst[0] = entry;
            }
        }
        Instr::SramComb {
            mem_base,
            stride,
            rows,
            raddr,
            out,
        } => {
            let addr = first_chunk_at(&st.arena, raddr);
            let n = stride as usize;
            let o = out as usize;
            let dst = &mut st.arena[o..o + n];
            if addr < u64::from(rows) {
                let b = mem_base as usize + addr as usize * n;
                dst.copy_from_slice(&st.mem[b..b + n]);
            } else {
                dst.fill(0);
            }
        }
        Instr::Inst {
            child,
            conns_off,
            conns_len,
        } => {
            for c in prog.conns[conns_off as usize..conns_off as usize + conns_len as usize].iter()
            {
                conn_write(&mut st.arena, c.dst as usize, c.n as usize, c.sr);
            }
            run_inst(prog, st, child as usize);
        }
    }
}

/// Refresh the per-instance `rst_n` levels (true = not in reset) from the
/// settled arena. Call after every settle; the edge uses the latest values.
fn rst_levels(prog: &Program, st: &mut State) {
    for (i, ip) in prog.insts.iter().enumerate() {
        st.rst_level[i] = if ip.rst_slot == NONE {
            1
        } else {
            u64::from(st.arena[ip.rst_slot as usize] != 0)
        };
    }
}

/// Apply async reset to every instance whose `rst_n` is low. Returns true
/// if any state was cleared (the comb network must settle again).
fn apply_reset(prog: &Program, st: &mut State) -> bool {
    let mut any = false;
    for (i, ip) in prog.insts.iter().enumerate() {
        if st.rst_level[i] != 0 {
            continue;
        }
        any = true;
        for &(soff, roff, len) in &ip.resets {
            let (s, r, l) = (soff as usize, roff as usize, len as usize);
            st.regs[s..s + l].copy_from_slice(&prog.reset_vals[r..r + l]);
        }
        for &(off, len) in &ip.rdata_clears {
            let (o, l) = (off as usize, len as usize);
            st.rdata[o..o + l].fill(0);
        }
        for &f in &ip.fifo_clears {
            st.fifo_head[f] = 0;
            st.fifo_count[f] = 0;
        }
    }
    any
}

/// Apply the clock edge to every instance.
///
/// Two-phase: all edge actions are resolved from the pre-edge state first
/// (like the concurrent `always_ff` evaluation in RTL), then applied. The
/// arena is frozen between the phases, so register inputs read pre-edge
/// values and updates stay atomic across nodes and instances.
fn edge(prog: &Program, st: &mut State) {
    // ---- plan phase (pre-edge state) ----
    for (ri, m) in prog.regs.iter().enumerate() {
        let en = match m.en {
            Some(sr) => first_chunk_at(&st.arena, sr) != 0,
            None => true,
        };
        st.reg_dirty[ri] = u64::from(en);
    }
    for (si, m) in prog.srams.iter().enumerate() {
        let mbist = first_chunk_at(&st.arena, m.mbist_en) != 0;
        let (ren, raddr, wen, waddr, wdata) = if mbist {
            (
                true,
                first_chunk_at(&st.arena, m.mbist_raddr),
                first_chunk_at(&st.arena, m.mbist_wen) != 0,
                first_chunk_at(&st.arena, m.mbist_waddr),
                m.mbist_wdata,
            )
        } else {
            (
                first_chunk_at(&st.arena, m.ren) != 0,
                first_chunk_at(&st.arena, m.raddr),
                first_chunk_at(&st.arena, m.wen) != 0,
                first_chunk_at(&st.arena, m.waddr),
                m.wdata,
            )
        };
        st.sram_plan[si] = SramPlan {
            ren: u64::from(ren),
            raddr,
            wen: u64::from(wen),
            waddr,
            wdata,
        };
    }
    for (fi, m) in prog.fifos.iter().enumerate() {
        let in_valid = first_chunk_at(&st.arena, m.in_valid) != 0;
        let out_ready = first_chunk_at(&st.arena, m.out_ready) != 0;
        // in_ready is pre-edge occupancy (matches the RTL primitive)
        let count = st.fifo_count[fi];
        st.fifo_plan[fi] = FifoPlan {
            pop: u64::from(count > 0 && out_ready),
            push: u64::from(in_valid && count < m.depth),
            data: m.in_data,
        };
    }
    // ---- apply phase ----
    for (ri, m) in prog.regs.iter().enumerate() {
        let (s, l) = (m.st as usize, m.len as usize);
        if st.rst_level[m.inst] == 0 {
            let r = m.reset_off as usize;
            st.regs[s..s + l].copy_from_slice(&prog.reset_vals[r..r + l]);
        } else if st.reg_dirty[ri] != 0 {
            // Slice-aware: the input wire may be a (possibly unaligned)
            // bit range of a wider signal — exactly the bits the RTL
            // connection carries.
            let cw = chunks_for(m.input.w);
            let i = m.input.off as usize;
            slice_into(
                &mut st.regs[s..s + l],
                &st.arena[i..i + cw],
                m.input.lo,
                m.input.hi,
            );
        }
    }
    for (si, m) in prog.srams.iter().enumerate() {
        let p = st.sram_plan[si];
        let stride = m.stride as usize;
        let ro = m.rdata_off as usize;
        if st.rst_level[m.inst] == 0 {
            st.rdata[ro..ro + stride].fill(0);
            continue;
        }
        // read (old value) before write; an out-of-range address panics,
        // exactly like the old `mem[raddr]` indexing.
        if p.ren != 0 {
            assert!(
                p.raddr < u64::from(m.rows),
                "sram read address {} out of range ({} rows)",
                p.raddr,
                m.rows
            );
            let b = m.mem_base as usize + p.raddr as usize * stride;
            st.rdata[ro..ro + stride].copy_from_slice(&st.mem[b..b + stride]);
        }
        if p.wen != 0 {
            assert!(
                p.waddr < u64::from(m.rows),
                "sram write address {} out of range ({} rows)",
                p.waddr,
                m.rows
            );
            let b = m.mem_base as usize + p.waddr as usize * stride;
            let cw = chunks_for(p.wdata.w);
            let w = p.wdata.off as usize;
            // Slice-aware write data (the wire may be a bit range of a
            // wider signal); `slice_into` masks the top chunk to the wire
            // width, which is the `truncate(wdata, cols)` the old
            // interpreter applied.
            slice_into(
                &mut st.mem[b..b + stride],
                &st.arena[w..w + cw],
                p.wdata.lo,
                p.wdata.hi,
            );
        }
    }
    for (fi, m) in prog.fifos.iter().enumerate() {
        let p = st.fifo_plan[fi];
        if st.rst_level[m.inst] == 0 {
            st.fifo_head[fi] = 0;
            st.fifo_count[fi] = 0;
            continue;
        }
        if p.pop != 0 {
            st.fifo_head[fi] = (st.fifo_head[fi] + 1) % m.depth;
            st.fifo_count[fi] -= 1;
        }
        if p.push != 0 {
            let idx = (st.fifo_head[fi] + st.fifo_count[fi]) % m.depth;
            let slot = m.ring_base as usize + idx as usize * m.stride as usize;
            let cw = chunks_for(p.data.w);
            let src = &st.arena[p.data.off as usize..p.data.off as usize + cw];
            slice_into(
                &mut st.fifo_data[slot..slot + m.stride as usize],
                src,
                p.data.lo,
                p.data.hi,
            );
            st.fifo_count[fi] += 1;
        }
    }
}

// ---- arena access helpers ----

/// First chunk of the `[lo, hi)` slice of `sr` within `arena` — the value
/// `slice_chunks` would put in chunk 0 (enables, addresses, ROM index).
fn first_chunk(src: &[u64], lo: u32, hi: u32) -> u64 {
    let width = hi.saturating_sub(lo);
    if src.is_empty() || width == 0 {
        return 0;
    }
    let c0 = (lo / 64) as usize;
    let b0 = lo % 64;
    let mut v = src.get(c0).copied().unwrap_or(0) >> b0;
    if b0 != 0 {
        v |= src.get(c0 + 1).copied().unwrap_or(0) << (64 - b0);
    }
    if width < 64 {
        v &= width_mask(width);
    }
    v
}

fn first_chunk_at(arena: &[u64], sr: SrcRef) -> u64 {
    let cw = chunks_for(sr.w);
    let o = sr.off as usize;
    first_chunk(&arena[o..o + cw], sr.lo, sr.hi)
}

/// Extract bits `[lo, hi)` (hi exclusive) from `src` (the bounded full
/// signal slot) into `dst` (exactly `chunks_for(hi - lo)` chunks), with the
/// same semantics as the old `slice_chunks` (allocation-free).
fn slice_into(dst: &mut [u64], src: &[u64], lo: u32, hi: u32) {
    let width = hi.saturating_sub(lo);
    if src.is_empty() || width == 0 {
        dst.fill(0);
        return;
    }
    if lo % 64 == 0 && width % 64 == 0 {
        let c0 = (lo / 64) as usize;
        for (k, slot) in dst.iter_mut().enumerate() {
            *slot = src.get(c0 + k).copied().unwrap_or(0);
        }
        return;
    }
    for (k, slot) in dst.iter_mut().enumerate() {
        let s0 = lo + k as u32 * 64;
        let c0 = (s0 / 64) as usize;
        let b0 = s0 % 64;
        let mut v = src.get(c0).copied().unwrap_or(0) >> b0;
        if b0 != 0 {
            v |= src.get(c0 + 1).copied().unwrap_or(0) << (64 - b0);
        }
        let remain = width - k as u32 * 64;
        if remain < 64 {
            v &= width_mask(remain);
        }
        *slot = v;
    }
}

/// Write one instance connection: slice the parent signal (arena slot `sr`)
/// into the child's input-port slot. Element-wise indexed access keeps the
/// arena borrow simple (dst and src slots never overlap).
fn conn_write(ar: &mut [u64], dst: usize, n: usize, sr: SrcRef) {
    let width = sr.hi.saturating_sub(sr.lo);
    if width == 0 {
        ar[dst..dst + n].fill(0);
        return;
    }
    let cw = chunks_for(sr.w);
    let s = sr.off as usize;
    let lo = sr.lo;
    if lo % 64 == 0 && width % 64 == 0 {
        let c0 = (lo / 64) as usize;
        for k in 0..n {
            let c = c0 + k;
            ar[dst + k] = if c < cw { ar[s + c] } else { 0 };
        }
    } else {
        for k in 0..n {
            let s0 = lo + k as u32 * 64;
            let c0 = (s0 / 64) as usize;
            let b0 = s0 % 64;
            let mut v = if c0 < cw { ar[s + c0] } else { 0 } >> b0;
            if b0 != 0 {
                let up = if c0 + 1 < cw { ar[s + c0 + 1] } else { 0 };
                v |= up << (64 - b0);
            }
            let remain = width - k as u32 * 64;
            if remain < 64 {
                v &= width_mask(remain);
            }
            ar[dst + k] = v;
        }
    }
}

// ---- compilation ----

/// Per-node arena slot map (compiler-internal).
#[derive(Debug, Clone, Copy)]
struct NodeSlots {
    /// Op/Const/Rom combinational output slot.
    comb: u32,
    /// Reg mirror slot.
    reg: u32,
    /// SRAM `rdata` mirror slot.
    rdata: u32,
    /// SRAM comb-read slot.
    scomb: u32,
    /// FIFO mirror slots.
    fready: u32,
    fvalid: u32,
    fdata: u32,
    /// Instance -> child instance index.
    child: u32,
    /// Reg -> state region offset.
    reg_st: u32,
    /// Reg -> index into the global reg meta list.
    reg_m: u32,
    /// Sram/Fifo -> index into the global meta lists.
    sram_m: u32,
    fifo_m: u32,
    /// Rom -> (data off, len) in the flat ROM data.
    rom_off: u32,
    rom_len: u32,
}

impl NodeSlots {
    const NONE_SLOT: NodeSlots = NodeSlots {
        comb: NONE,
        reg: NONE,
        rdata: NONE,
        scomb: NONE,
        fready: NONE,
        fvalid: NONE,
        fdata: NONE,
        child: NONE,
        reg_st: NONE,
        reg_m: NONE,
        sram_m: NONE,
        fifo_m: NONE,
        rom_off: NONE,
        rom_len: NONE,
    };
}

/// Compile-time state: slot allocation + the program accumulators.
#[derive(Debug, Default)]
struct Compiler {
    arena_len: u32,
    insts: Vec<InstProg>,
    /// [inst][port id] -> arena slot.
    in_slots: Vec<Vec<u32>>,
    /// [inst][port id] -> width.
    in_widths: Vec<Vec<u32>>,
    /// [inst][node id] -> slot map.
    slots: Vec<Vec<NodeSlots>>,
    /// Widest signal seen (bits) — sizes the scratch buffers.
    maxw: u32,
    zero_slot: u32,
    mirror: Vec<MirrorItem>,
    regs: Vec<RegMeta>,
    srams: Vec<SramMeta>,
    fifos: Vec<FifoMeta>,
    conns: Vec<Conn>,
    rom_data: Vec<u64>,
    reset_vals: Vec<u64>,
    const_fill: Vec<(u32, u32, u32)>,
    const_data: Vec<u64>,
    regs_len: u32,
    rdata_len: u32,
    mem_len: u32,
    fifo_data_len: u32,
}

impl Compiler {
    fn alloc(&mut self, n: u32) -> u32 {
        let off = self.arena_len;
        self.arena_len += n;
        off
    }

    fn track(&mut self, w: u32) {
        self.maxw = self.maxw.max(w);
    }

    /// Resolve a `Src` to its arena slot + slice (following instance
    /// boundaries through the child's registered output drivers).
    fn resolve(&self, ctx: &Context, m: &Module, inst: usize, src: Src) -> Result<SrcRef> {
        match src {
            Src::Port { id, lo, hi } => Ok(SrcRef {
                off: self.in_slots[inst][id as usize],
                w: self.in_widths[inst][id as usize],
                lo,
                hi,
            }),
            Src::Node { id, sig, lo, hi } => {
                let sl = self.slots[inst][id as usize];
                let node = m.node(id);
                let r = match node {
                    Node::Op { .. } | Node::Const { .. } | Node::Rom { .. } => SrcRef {
                        off: sl.comb,
                        w: node.width(),
                        lo,
                        hi,
                    },
                    Node::Reg { .. } => SrcRef {
                        off: sl.reg,
                        w: node.width(),
                        lo,
                        hi,
                    },
                    Node::Sram1Rw { cols, .. } => {
                        let off = match sig {
                            SIG_OUT | SIG_SRAM_MBIST_RDATA => sl.rdata,
                            SIG_SRAM_RDATA_COMB => sl.scomb,
                            _ => self.zero_slot,
                        };
                        SrcRef {
                            off,
                            w: if off == self.zero_slot { 0 } else { *cols },
                            lo,
                            hi,
                        }
                    }
                    Node::StreamFifo { width, .. } => {
                        let (off, w) = match sig {
                            SIG_FIFO_IN_READY => (sl.fready, 1),
                            SIG_FIFO_OUT_VALID => (sl.fvalid, 1),
                            SIG_FIFO_OUT_DATA => (sl.fdata, *width),
                            _ => (self.zero_slot, 0),
                        };
                        SrcRef { off, w, lo, hi }
                    }
                    Node::Instance { child, .. } => {
                        let cm = ctx.require(child)?;
                        let d = *cm
                            .out_driver_vec()
                            .get(sig as usize)
                            .ok_or_else(|| anyhow::anyhow!("instance output port {sig} missing"))?;
                        return self.resolve(ctx, cm, sl.child as usize, d);
                    }
                };
                Ok(r)
            }
        }
    }

    /// Resolve a top output driver to its [`State`] region (post-edge read).
    /// `Context::check` guarantees a registered driver at every level.
    fn resolve_out(&self, ctx: &Context, m: &Module, inst: usize, src: Src) -> Result<OutSrc> {
        let Src::Node { id, sig, .. } = src else {
            bail!("output driver must be a node signal");
        };
        let sl = self.slots[inst][id as usize];
        match m.node(id) {
            Node::Reg { .. } if sig == SIG_OUT => Ok(OutSrc::Reg {
                st: sl.reg_st,
                len: chunks_for(m.node(id).width()) as u32,
            }),
            Node::Sram1Rw { .. } if matches!(sig, SIG_OUT | SIG_SRAM_MBIST_RDATA) => {
                let sm = &self.srams[sl.sram_m as usize];
                Ok(OutSrc::Rdata {
                    st: sm.rdata_off,
                    len: sm.rdata_len,
                })
            }
            Node::StreamFifo { .. } => {
                let fm = self.fifos[sl.fifo_m as usize];
                match sig {
                    SIG_FIFO_IN_READY => Ok(OutSrc::FifoReady {
                        f: sl.fifo_m as usize,
                        depth: fm.depth,
                    }),
                    SIG_FIFO_OUT_VALID => Ok(OutSrc::FifoValid {
                        f: sl.fifo_m as usize,
                    }),
                    SIG_FIFO_OUT_DATA => Ok(OutSrc::FifoData {
                        f: sl.fifo_m as usize,
                        ring_base: fm.ring_base,
                        stride: fm.stride,
                    }),
                    _ => bail!("unknown FIFO output signal {sig}"),
                }
            }
            Node::Instance { child, .. } => {
                let cm = ctx.require(child)?;
                let d = *cm
                    .out_driver_vec()
                    .get(sig as usize)
                    .ok_or_else(|| anyhow::anyhow!("instance output port {sig} missing"))?;
                self.resolve_out(ctx, cm, sl.child as usize, d)
            }
            _ => bail!("output must be driven by a registered boundary"),
        }
    }

    /// Build the instance tree for `module` (recursively): allocate slots,
    /// record edge metadata, mirror items, and compile the instruction
    /// stream. Children are built (and fully compiled) before the parent's
    /// stream, so instance-output references resolve.
    fn build_inst(&mut self, ctx: &Context, module: &str) -> Result<usize> {
        let m = ctx.require(module)?;
        // `node_order` needs `&mut Module`; compute it on a one-time clone.
        let order: Vec<u32> = {
            let mut mm = m.clone();
            mm.node_order()?.clone()
        };
        let here = self.insts.len();
        self.insts.push(InstProg {
            stream: Vec::new(),
            rst_slot: NONE,
            resets: Vec::new(),
            rdata_clears: Vec::new(),
            fifo_clears: Vec::new(),
        });
        self.in_slots.push(vec![NONE; m.inputs.len()]);
        self.in_widths
            .push(m.inputs.iter().map(|p| p.width).collect());
        self.slots.push(vec![NodeSlots::NONE_SLOT; m.nodes.len()]);

        // -- pass A: port slots, node slots, edge metadata, child recursion
        for (pid, p) in m.inputs.iter().enumerate() {
            let off = self.alloc(chunks_for(p.width) as u32);
            self.in_slots[here][pid] = off;
            self.track(p.width);
        }
        // Which SRAM nodes have `rdata_comb` consumers (they need a
        // SramComb instruction; the slot is allocated unconditionally).
        let mut comb_users = vec![false; m.nodes.len()];
        for node in &m.nodes {
            each_src(node, &mut |s| {
                if let Src::Node { id, sig, .. } = s {
                    if sig == SIG_SRAM_RDATA_COMB && (id as usize) < comb_users.len() {
                        comb_users[id as usize] = true;
                    }
                }
            });
        }
        for (node_id, node) in m.nodes.iter().enumerate() {
            match node {
                Node::Const { width, value, .. } => {
                    let n = chunks_for((*width).max(1));
                    let slot = self.alloc(n as u32);
                    let len = value.chunks.len().min(n);
                    let off = self.const_data.len();
                    self.const_data.extend_from_slice(&value.chunks[..len]);
                    self.const_fill.push((slot, off as u32, len as u32));
                    self.slots[here][node_id].comb = slot;
                    self.track(*width);
                }
                Node::Op { width, .. } => {
                    let slot = self.alloc(chunks_for((*width).max(1)) as u32);
                    self.slots[here][node_id].comb = slot;
                    self.track(*width);
                }
                Node::Rom { width, data, .. } => {
                    let n = chunks_for((*width).max(1));
                    let slot = self.alloc(n as u32);
                    let sl = &mut self.slots[here][node_id];
                    sl.comb = slot;
                    sl.rom_off = self.rom_data.len() as u32;
                    sl.rom_len = data.len() as u32;
                    self.rom_data.extend_from_slice(data);
                    self.track(*width);
                }
                Node::Reg { width, reset, .. } => {
                    let n = chunks_for(*width);
                    ensure!(
                        reset.chunks.len() == n,
                        "reg `{}`: reset value has {} chunks, expected {} for width {width}",
                        node.name(),
                        reset.chunks.len(),
                        n
                    );
                    let slot = self.alloc(n as u32);
                    let st_off = self.regs_len;
                    self.regs_len += n as u32;
                    let reset_off = self.reset_vals.len();
                    self.reset_vals.extend_from_slice(&reset.chunks);
                    // Wire SrcRefs are resolved in pass B: an RMW helper may
                    // wire `input` to a node created *after* this one.
                    let reg_idx = self.regs.len();
                    self.regs.push(RegMeta {
                        inst: here,
                        st: st_off,
                        len: n as u32,
                        input: SrcRef::DUMMY,
                        en: None,
                        reset_off: reset_off as u32,
                    });
                    let sl = &mut self.slots[here][node_id];
                    sl.reg = slot;
                    sl.reg_st = st_off;
                    sl.reg_m = reg_idx as u32;
                    self.mirror.push(MirrorItem::Regs {
                        st: st_off,
                        ar: slot,
                        len: n as u32,
                    });
                    self.insts[here]
                        .resets
                        .push((st_off, reset_off as u32, n as u32));
                    self.track(*width);
                }
                Node::Sram1Rw { rows, cols, .. } => {
                    let stride = chunks_for(*cols);
                    let rdata_slot = self.alloc(stride as u32);
                    let scomb_slot = self.alloc(stride as u32);
                    let st_off = self.rdata_len;
                    self.rdata_len += stride as u32;
                    let mem_base = self.mem_len;
                    let mem_add = u64::from(*rows) * stride as u64;
                    ensure!(
                        mem_add <= u32::MAX as u64
                            && self.mem_len as u64 + mem_add <= u32::MAX as u64,
                        "sram `{}`: memory too large for the flat arena",
                        node.name()
                    );
                    self.mem_len += mem_add as u32;
                    // Wire SrcRefs are resolved in pass B (an RMW helper may
                    // wire `wdata` to a node created after this one).
                    let sm_idx = self.srams.len();
                    self.srams.push(SramMeta {
                        inst: here,
                        rdata_off: st_off,
                        rdata_len: stride as u32,
                        mem_base,
                        stride: stride as u32,
                        rows: *rows,
                        wen: SrcRef::DUMMY,
                        waddr: SrcRef::DUMMY,
                        wdata: SrcRef::DUMMY,
                        ren: SrcRef::DUMMY,
                        raddr: SrcRef::DUMMY,
                        mbist_en: SrcRef::DUMMY,
                        mbist_wen: SrcRef::DUMMY,
                        mbist_waddr: SrcRef::DUMMY,
                        mbist_wdata: SrcRef::DUMMY,
                        mbist_raddr: SrcRef::DUMMY,
                    });
                    let sl = &mut self.slots[here][node_id];
                    sl.rdata = rdata_slot;
                    sl.scomb = scomb_slot;
                    sl.sram_m = sm_idx as u32;
                    self.mirror.push(MirrorItem::Rdata {
                        st: st_off,
                        ar: rdata_slot,
                        len: stride as u32,
                    });
                    self.insts[here].rdata_clears.push((st_off, stride as u32));
                    self.track(*cols);
                }
                Node::StreamFifo { depth, width, .. } => {
                    let stride = chunks_for(*width);
                    let fready = self.alloc(1);
                    let fvalid = self.alloc(1);
                    let fdata = self.alloc(stride as u32);
                    let ring_base = self.fifo_data_len;
                    let ring_add = u64::from(*depth) * stride as u64;
                    ensure!(
                        ring_add <= u32::MAX as u64
                            && self.fifo_data_len as u64 + ring_add <= u32::MAX as u64,
                        "fifo `{}`: ring too large for the flat arena",
                        node.name()
                    );
                    self.fifo_data_len += ring_add as u32;
                    // Wire SrcRefs are resolved in pass B.
                    let f = self.fifos.len();
                    self.fifos.push(FifoMeta {
                        inst: here,
                        depth: *depth,
                        in_valid: SrcRef::DUMMY,
                        out_ready: SrcRef::DUMMY,
                        in_data: SrcRef::DUMMY,
                        ring_base,
                        stride: stride as u32,
                    });
                    let sl = &mut self.slots[here][node_id];
                    sl.fready = fready;
                    sl.fvalid = fvalid;
                    sl.fdata = fdata;
                    sl.fifo_m = f as u32;
                    self.mirror.push(MirrorItem::FifoReady {
                        f,
                        depth: *depth,
                        ar: fready,
                    });
                    self.mirror.push(MirrorItem::FifoValid { f, ar: fvalid });
                    self.mirror.push(MirrorItem::FifoData {
                        f,
                        ring_base,
                        stride: stride as u32,
                        ar: fdata,
                        len: stride as u32,
                    });
                    self.insts[here].fifo_clears.push(f);
                    self.track(*width);
                }
                Node::Instance { child, .. } => {
                    let cinst = self.build_inst(ctx, child)?;
                    self.slots[here][node_id].child = cinst as u32;
                }
            }
        }

        // `rst_n` level: this instance's input-port slot (the top instance's
        // is written by `set_input`, a child's by the parent's connection).
        self.insts[here].rst_slot = m
            .input_id("rst_n")
            .map_or(NONE, |id| self.in_slots[here][id as usize]);

        // -- pass B: the instruction stream (topological order)
        let mut stream = Vec::with_capacity(order.len());
        for &node_id in order.iter() {
            let node = &m.nodes[node_id as usize];
            let sl = self.slots[here][node_id as usize];
            match node {
                Node::Op {
                    op, width, inputs, ..
                } => {
                    ensure!(
                        inputs.len() <= 3,
                        "op `{}`: at most 3 inputs are supported",
                        node.name()
                    );
                    let mut refs = [SrcRef::DUMMY; 3];
                    for (k, s) in inputs.iter().enumerate() {
                        refs[k] = self.resolve(ctx, m, here, *s)?;
                    }
                    stream.push(Instr::Op {
                        op: *op,
                        width: *width,
                        out: sl.comb,
                        n_in: inputs.len() as u8,
                        in0: refs[0],
                        in1: refs[1],
                        in2: refs[2],
                    });
                }
                Node::Rom { width, index, .. } => {
                    let idx = self.resolve(ctx, m, here, *index)?;
                    stream.push(Instr::Rom {
                        data_off: sl.rom_off,
                        data_len: sl.rom_len,
                        width: *width,
                        out: sl.comb,
                        idx,
                    });
                }
                Node::Sram1Rw { rows, wires, .. } => {
                    // Resolve every edge wire now: pass A deferred them
                    // because an RMW helper may wire `wdata` to a node
                    // created after the SRAM.
                    let wen = self.resolve(ctx, m, here, wires.wen)?;
                    let waddr = self.resolve(ctx, m, here, wires.waddr)?;
                    let wdata = self.resolve(ctx, m, here, wires.wdata)?;
                    let ren = self.resolve(ctx, m, here, wires.ren)?;
                    let raddr = self.resolve(ctx, m, here, wires.raddr)?;
                    let mbist_en = self.resolve(ctx, m, here, wires.mbist_en)?;
                    let mbist_wen = self.resolve(ctx, m, here, wires.mbist_wen)?;
                    let mbist_waddr = self.resolve(ctx, m, here, wires.mbist_waddr)?;
                    let mbist_wdata = self.resolve(ctx, m, here, wires.mbist_wdata)?;
                    let mbist_raddr = self.resolve(ctx, m, here, wires.mbist_raddr)?;
                    let sm = &mut self.srams[sl.sram_m as usize];
                    sm.wen = wen;
                    sm.waddr = waddr;
                    sm.wdata = wdata;
                    sm.ren = ren;
                    sm.raddr = raddr;
                    sm.mbist_en = mbist_en;
                    sm.mbist_wen = mbist_wen;
                    sm.mbist_waddr = mbist_waddr;
                    sm.mbist_wdata = mbist_wdata;
                    sm.mbist_raddr = mbist_raddr;
                    if comb_users[node_id as usize] {
                        stream.push(Instr::SramComb {
                            mem_base: sm.mem_base,
                            stride: sm.stride,
                            rows: *rows,
                            raddr,
                            out: sl.scomb,
                        });
                    }
                }
                Node::Reg { input, enable, .. } => {
                    let input_sr = self.resolve(ctx, m, here, *input)?;
                    let en_sr = match enable {
                        Some(e) => Some(self.resolve(ctx, m, here, *e)?),
                        None => None,
                    };
                    let rm = &mut self.regs[sl.reg_m as usize];
                    rm.input = input_sr;
                    rm.en = en_sr;
                }
                Node::StreamFifo { wires, .. } => {
                    let iv = self.resolve(ctx, m, here, wires.in_valid)?;
                    let orr = self.resolve(ctx, m, here, wires.out_ready)?;
                    let idata = self.resolve(ctx, m, here, wires.in_data)?;
                    let fm = &mut self.fifos[sl.fifo_m as usize];
                    fm.in_valid = iv;
                    fm.out_ready = orr;
                    fm.in_data = idata;
                }
                Node::Instance { child, conns, .. } => {
                    let cm = ctx.require(child)?;
                    let cinst = sl.child as usize;
                    let off = self.conns.len() as u32;
                    for (port, src) in conns {
                        let pid = cm.input_id(port).ok_or_else(|| {
                            anyhow::anyhow!("child `{child}` has no input port `{port}`")
                        })?;
                        let sr = self.resolve(ctx, m, here, *src)?;
                        let dst = self.in_slots[cinst][pid as usize];
                        let n = chunks_for(cm.inputs[pid as usize].width);
                        self.conns.push(Conn {
                            dst,
                            n: n as u32,
                            sr,
                        });
                    }
                    stream.push(Instr::Inst {
                        child: sl.child,
                        conns_off: off,
                        conns_len: self.conns.len() as u32 - off,
                    });
                }
                Node::Const { .. } => {}
            }
        }
        self.insts[here].stream = stream;
        Ok(here)
    }
}

/// Visit every `Src` of a node (for the comb-read consumer pre-scan).
fn each_src(node: &Node, f: &mut impl FnMut(Src)) {
    match node {
        Node::Const { .. } => {}
        Node::Op { inputs, .. } => inputs.iter().copied().for_each(f),
        Node::Reg { input, enable, .. } => {
            f(*input);
            if let Some(e) = enable {
                f(*e);
            }
        }
        Node::Sram1Rw { wires, .. } => {
            for s in [
                wires.wen,
                wires.waddr,
                wires.wdata,
                wires.ren,
                wires.raddr,
                wires.mbist_en,
                wires.mbist_wen,
                wires.mbist_waddr,
                wires.mbist_wdata,
                wires.mbist_raddr,
            ] {
                f(s);
            }
        }
        Node::StreamFifo { wires, .. } => {
            f(wires.in_valid);
            f(wires.in_data);
            f(wires.out_ready);
        }
        Node::Instance { conns, .. } => conns.iter().for_each(|(_, s)| f(*s)),
        Node::Rom { index, .. } => f(*index),
    }
}

/// Compile the instance hierarchy rooted at `top` into a [`Program`].
fn compile(ctx: &Context, top: &str) -> Result<Program> {
    let mut c = Compiler::default();
    c.zero_slot = c.alloc(1);
    let top_idx = c.build_inst(ctx, top)?;
    let m = ctx.require(top)?;
    let in_names: Vec<String> = m.inputs.iter().map(|p| p.name.clone()).collect();
    let in_widths: Vec<u32> = m.inputs.iter().map(|p| p.width).collect();
    let in_slots = c.in_slots[top_idx].clone();
    let mut in_idx = BTreeMap::new();
    for (i, n) in in_names.iter().enumerate() {
        in_idx.insert(n.clone(), i as u32);
    }
    let mut out_names = Vec::new();
    let mut out_widths = Vec::new();
    let mut out_srcs = Vec::new();
    let mut out_idx = BTreeMap::new();
    for (i, p) in m.outputs.iter().enumerate() {
        out_names.push(p.name.clone());
        out_widths.push(p.width);
        out_idx.insert(p.name.clone(), i as u32);
        let d = *m.output_driver(i as u32);
        out_srcs.push(c.resolve_out(ctx, m, top_idx, d)?);
    }
    Ok(Program {
        top: top.into(),
        top_idx,
        in_names,
        in_widths,
        in_slots,
        in_idx,
        out_names,
        out_widths,
        out_srcs,
        out_idx,
        insts: std::mem::take(&mut c.insts),
        mirror: std::mem::take(&mut c.mirror),
        regs: std::mem::take(&mut c.regs),
        srams: std::mem::take(&mut c.srams),
        fifos: std::mem::take(&mut c.fifos),
        conns: std::mem::take(&mut c.conns),
        rom_data: std::mem::take(&mut c.rom_data),
        reset_vals: std::mem::take(&mut c.reset_vals),
        const_fill: std::mem::take(&mut c.const_fill),
        const_data: std::mem::take(&mut c.const_data),
        // One pad chunk past the last slot: the JIT's unaligned slice
        // loads may read one chunk past a slot end (the interpreter's
        // `slice::get` yields 0 there; those bits are always masked away
        // afterwards — see `sim::jit`), and the pad keeps the raw read
        // inside the allocation.
        arena_len: c.arena_len + 1,
        regs_len: c.regs_len,
        rdata_len: c.rdata_len,
        mem_len: c.mem_len,
        fifo_data_len: c.fifo_data_len,
        max_chunks: (((c.maxw + 63) / 64).max(1)) as usize,
    })
}

// ---- op evaluation (in place; `mul` uses the preallocated scratch) ----

fn mask_top(out: &mut [u64], width: u32) {
    let rem = width % 64;
    if rem != 0 {
        if let Some(last) = out.last_mut() {
            *last &= width_mask(rem);
        }
    }
}

fn signed_negative(v: &[u64], width: u32) -> bool {
    let sb = width - 1;
    (v.get((sb / 64) as usize).copied().unwrap_or(0) >> (sb % 64)) & 1 != 0
}

fn negate_inplace(v: &mut [u64], width: u32) {
    // Two's-complement negation: -x = !x + 1, schoolbook carry across the
    // 64-bit chunks. `!(*c)` inverts the *chunk* (64 bits), which is then
    // zero-extended for the add — inverting the u128 would set the upper
    // half and overflow on a zero chunk.
    let mut carry: u128 = 1;
    for c in v.iter_mut() {
        let s = (!(*c)) as u128 + carry;
        *c = s as u64;
        carry = s >> 64;
    }
    mask_top(v, width);
}

fn add_sub(out: &mut [u64], a: &[u64], b: &[u64], width: u32, sub: bool) {
    // For `sub`, `carry` is a borrow-in (1 = borrow). The two's-complement
    // trick `av + !bv + 1` would overflow u128 for wide chunks, so compute
    // the per-chunk difference directly.
    let mut carry: u128 = 0;
    for (i, slot) in out.iter_mut().enumerate() {
        let av = a.get(i).copied().unwrap_or(0) as u128;
        let bv = b.get(i).copied().unwrap_or(0) as u128;
        if sub {
            let br = if av >= bv + carry {
                let s = av - bv - carry;
                *slot = s as u64;
                0u128
            } else {
                // (bv + carry) - av is in 1..=2^64, so this cannot underflow.
                let s = (1u128 << 64) - ((bv + carry) - av);
                *slot = s as u64;
                1u128
            };
            carry = br;
        } else {
            let s = av + bv + carry;
            *slot = s as u64;
            carry = s >> 64;
        }
    }
    mask_top(out, width);
}

/// Copy `v` into `dst`, negated in place if it is negative at `width`
/// (the magnitude of a signed operand; positive operands copy unchanged).
fn magnitude_into(v: &[u64], width: u32, dst: &mut [u64]) {
    dst[..v.len()].copy_from_slice(v);
    if signed_negative(v, width) {
        negate_inplace(&mut dst[..v.len()], width);
    }
}

fn mul(
    out: &mut [u64],
    a: &[u64],
    b: &[u64],
    width: u32,
    signed: bool,
    mag: &mut [u64],
    acc: &mut [u128],
) {
    let la = a.len();
    let lb = b.len();
    let a_neg = signed && signed_negative(a, width);
    let b_neg = signed && signed_negative(b, width);
    // Magnitudes: borrowed from the inputs when non-negative, otherwise
    // computed into disjoint halves of the scratch.
    let (sa, sb) = mag.split_at_mut(la);
    if a_neg {
        magnitude_into(a, width, &mut sa[..la]);
    }
    if b_neg {
        magnitude_into(b, width, &mut sb[..lb]);
    }
    let ma: &[u64] = if a_neg { &sa[..la] } else { a };
    let mb: &[u64] = if b_neg { &sb[..lb] } else { b };
    let al = la + lb;
    acc[..al].fill(0);
    // Schoolbook accumulation with the carry normalized after every product.
    // A plain `acc[i + j] += a * b` defers all carry propagation, so two large
    // partial products landing on the same slot can exceed `u128` and abort
    // (reachable for any multi-chunk operand, e.g. a 128-bit multiply). Here
    // every slot stays `< 2^64` and the running carry `< 2^64`, so
    // `slot + product + carry <= 2^128 - 1` and never overflows. The result is
    // the identical product a deferred-carry schoolbook multiply produces.
    for (i, &av) in ma.iter().enumerate() {
        if av == 0 {
            continue;
        }
        let mut carry: u128 = 0;
        for (j, &bv) in mb.iter().enumerate() {
            let idx = i + j;
            let cur = acc[idx] + (av as u128) * (bv as u128) + carry;
            acc[idx] = cur as u64 as u128;
            carry = cur >> 64;
        }
        let mut k = i + lb;
        while carry != 0 && k < acc.len() {
            let cur = acc[k] + carry;
            acc[k] = cur as u64 as u128;
            carry = cur >> 64;
            k += 1;
        }
    }
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = acc.get(i).copied().unwrap_or(0) as u64;
    }
    if (a_neg ^ b_neg) && out.iter().any(|&c| c != 0) {
        negate_inplace(out, width);
    }
    mask_top(out, width);
}

fn cmp_lt(a: &[u64], b: &[u64], width: u32, signed: bool) -> bool {
    if signed {
        let an = signed_negative(a, width);
        let bn = signed_negative(b, width);
        if an != bn {
            return an; // negative < positive
        }
    }
    let n = a.len().max(b.len());
    for i in (0..n).rev() {
        let av = a.get(i).copied().unwrap_or(0);
        let bv = b.get(i).copied().unwrap_or(0);
        if av != bv {
            return av < bv;
        }
    }
    false
}

fn shift_logical(out: &mut [u64], v: &[u64], width: u32, amount: u64, left: bool) {
    let amt = amount.min(width as u64);
    let word = (amt / 64) as usize;
    let bit = (amt % 64) as u32;
    out.fill(0);
    for (i, slot) in out.iter_mut().enumerate() {
        if left {
            // Result chunk i = old bits [64*i-amt, 64*i-amt+64): the low part
            // is v[i-word] shifted up; the top `bit` bits spill down from
            // v[i-word-1].
            if i >= word {
                let src = i - word;
                let mut val = v[src] << bit;
                if bit != 0 && src > 0 {
                    val |= v[src - 1] >> (64 - bit);
                }
                *slot = val;
            }
        } else {
            // Result chunk i = old bits [64*i+amt, 64*i+amt+64): the low part
            // is v[i+word] shifted down; the top `bit` bits spill down from
            // v[i+word+1].
            let src = i + word;
            if src < v.len() {
                let mut val = v[src] >> bit;
                if bit != 0 && src + 1 < v.len() {
                    val |= v[src + 1] << (64 - bit);
                }
                *slot = val;
            }
        }
    }
    mask_top(out, width);
}

fn shift_arith(out: &mut [u64], v: &[u64], width: u32, amount: u64) {
    let amt = amount.min(width as u64);
    let word = (amt / 64) as usize;
    let bit = (amt % 64) as u32;
    let neg = signed_negative(v, width);
    for (i, slot) in out.iter_mut().enumerate() {
        let lo_bit = i as u32 * 64;
        let mut val = 0u64;
        let src = i + word;
        if src < v.len() {
            val = v[src] >> bit;
            if bit != 0 && src + 1 < v.len() {
                val |= v[src + 1] << (64 - bit);
            }
        }
        if neg {
            // sign-fill the bits above the shifted data in this chunk
            let data_hi = (width - amt as u32).saturating_sub(lo_bit).min(64);
            if data_hi < 64 {
                val |= if data_hi == 0 {
                    u64::MAX
                } else {
                    !((1u64 << data_hi) - 1)
                };
            }
        }
        *slot = val;
    }
    mask_top(out, width);
}

fn binwise<F: Fn(u64, u64) -> u64>(out: &mut [u64], a: &[u64], b: &[u64], w: u32, f: F) {
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = f(
            a.get(i).copied().unwrap_or(0),
            b.get(i).copied().unwrap_or(0),
        );
    }
    mask_top(out, w);
}

fn eval_op(op: Op, width: u32, out: &mut [u64], ins: &[&[u64]], mag: &mut [u64], acc: &mut [u128]) {
    let w = width;
    match op {
        Op::Add { .. } => add_sub(out, ins[0], ins[1], w, false),
        Op::Sub { .. } => add_sub(out, ins[0], ins[1], w, true),
        Op::Mul { signed } => mul(out, ins[0], ins[1], w, signed, mag, acc),
        Op::And => binwise(out, ins[0], ins[1], w, |x, y| x & y),
        Op::Or => binwise(out, ins[0], ins[1], w, |x, y| x | y),
        Op::Xor => binwise(out, ins[0], ins[1], w, |x, y| x ^ y),
        Op::Not => {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = !ins[0].get(i).copied().unwrap_or(0);
            }
            mask_top(out, w);
        }
        Op::Mux => {
            let sel = ins[0].first().copied().unwrap_or(0) & 1;
            let src = if sel != 0 { ins[1] } else { ins[2] };
            for (slot, c) in out.iter_mut().zip(src.iter()) {
                *slot = *c;
            }
            mask_top(out, w);
        }
        Op::Eq { .. } => {
            let n = ins[0].len().max(ins[1].len());
            let mut eq = true;
            for i in 0..n {
                if ins[0].get(i).copied().unwrap_or(0) != ins[1].get(i).copied().unwrap_or(0) {
                    eq = false;
                    break;
                }
            }
            out[0] = u64::from(eq);
        }
        Op::Lt { signed, ow } => {
            out[0] = u64::from(cmp_lt(ins[0], ins[1], ow, signed));
        }
        Op::Shl => shift_logical(out, ins[0], w, ins[1].first().copied().unwrap_or(0), true),
        Op::Shr => shift_logical(out, ins[0], w, ins[1].first().copied().unwrap_or(0), false),
        Op::Ashr => shift_arith(out, ins[0], w, ins[1].first().copied().unwrap_or(0)),
        Op::SignExt { from } => {
            let neg = signed_negative(ins[0], from);
            for (i, slot) in out.iter_mut().enumerate() {
                let lo_bit = i as u32 * 64;
                let mut v = if i < ins[0].len() { ins[0][i] } else { 0 };
                if neg {
                    // set bits [from, width) within this chunk
                    let fc = from.saturating_sub(lo_bit);
                    let wc = width.saturating_sub(lo_bit);
                    if fc < wc && fc < 64 {
                        let m = if fc == 0 {
                            width_mask(wc.min(64))
                        } else {
                            !((1u64 << fc) - 1) & width_mask(wc.min(64))
                        };
                        v |= m;
                    }
                }
                *slot = v;
            }
            mask_top(out, w);
        }
        Op::ZeroExt { .. } => {
            out.fill(0);
            for (slot, c) in out.iter_mut().zip(ins[0].iter()) {
                *slot = *c;
            }
            mask_top(out, w);
        }
        Op::BitSlice { lo, hi } => {
            slice_into(out, ins[0], lo, hi);
        }
        Op::Neg => {
            out.copy_from_slice(ins[0]);
            if out.len() > ins[0].len() {
                for c in out[ins[0].len()..].iter_mut() {
                    *c = 0;
                }
            }
            negate_inplace(out, w);
        }
        Op::Abs => {
            if signed_negative(ins[0], w) {
                out.copy_from_slice(ins[0]);
                if out.len() > ins[0].len() {
                    for c in out[ins[0].len()..].iter_mut() {
                        *c = 0;
                    }
                }
                negate_inplace(out, w);
            } else {
                for (slot, c) in out.iter_mut().zip(ins[0].iter()) {
                    *slot = *c;
                }
                mask_top(out, w);
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Context, FifoWires, SramWires};
    use crate::word::Word;
    use k4core_ir::rng::XorShift64;
    use std::collections::VecDeque;

    // ---- designs ----

    fn fifo_top() -> Context {
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("fifo_top");
            b.input("clk", 1).expect("clk");
            b.input("rst_n", 1).expect("rst");
            let in_valid = b.input("in_valid", 1).expect("in_valid");
            let in_data = b.input("in_data", 16).expect("in_data");
            let out_ready = b.input("out_ready", 1).expect("out_ready");
            let o_valid = b.output("out_valid", 1).expect("out_valid");
            let o_data = b.output("out_data", 16).expect("out_data");
            let f = b
                .fifo(
                    "u_fifo",
                    4,
                    16,
                    FifoWires {
                        in_valid,
                        in_data,
                        out_ready,
                    },
                )
                .expect("fifo");
            b.drive_output(o_valid, &f.out_valid()).expect("drive");
            b.drive_output(o_data, &f.out_data()).expect("drive");
        }
        ctx
    }

    fn reg_top() -> Context {
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("reg_top");
            b.input("clk", 1).expect("clk");
            b.input("rst_n", 1).expect("rst");
            let x = b.input("x", 8).expect("x");
            let en = b.input("en", 1).expect("en");
            let o = b.output("o", 8).expect("o");
            let oe = b.output("oe", 8).expect("oe");
            let r = b.reg("r", &x, Word::from_u64(0x5A, 8), None).expect("reg");
            let re = b
                .reg("re", &x, Word::from_u64(0xA5, 8), Some(&en))
                .expect("reg");
            b.drive_output(o, &r).expect("drive");
            b.drive_output(oe, &re).expect("drive");
        }
        ctx
    }

    fn sram_top() -> Context {
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("sram_top");
            b.input("clk", 1).expect("clk");
            b.input("rst_n", 1).expect("rst");
            let wen = b.input("wen", 1).expect("wen");
            let waddr = b.input("waddr", 3).expect("waddr");
            let wdata = b.input("wdata", 8).expect("wdata");
            let ren = b.input("ren", 1).expect("ren");
            let raddr = b.input("raddr", 3).expect("raddr");
            let mbe = b.input("mbist_en", 1).expect("mbist_en");
            let mbw = b.input("mbist_wen", 1).expect("mbist_wen");
            let mbwa = b.input("mbist_waddr", 3).expect("mbist_waddr");
            let mbwd = b.input("mbist_wdata", 8).expect("mbist_wdata");
            let mbra = b.input("mbist_raddr", 3).expect("mbist_raddr");
            let ordata = b.output("rdata", 8).expect("rdata");
            let omb = b.output("mbist_rdata", 8).expect("mbist_rdata");
            let h = b
                .sram1rw(
                    "u_sram",
                    8,
                    8,
                    SramWires {
                        wen,
                        waddr,
                        wdata,
                        ren,
                        raddr,
                        mbist_en: mbe,
                        mbist_wen: mbw,
                        mbist_waddr: mbwa,
                        mbist_wdata: mbwd,
                        mbist_raddr: mbra,
                    },
                )
                .expect("sram");
            b.drive_output(ordata, &h.rdata()).expect("drive");
            b.drive_output(omb, &h.mbist_rdata()).expect("drive");
        }
        ctx
    }

    fn step_in(sim: &mut CycleSim, rst: u64, rest: &[(&str, u64)]) {
        sim.set_input_u64("rst_n", rst).expect("rst");
        for (n, v) in rest {
            sim.set_input_u64(n, *v).expect("input");
        }
        sim.step();
    }

    // ---- tests ----

    #[test]
    fn fifo_backpressure_vs_reference() {
        let ctx = fifo_top();
        let mut sim = CycleSim::new(&ctx, "fifo_top").expect("sim");
        let mut rng = XorShift64::new(0xC05E_1D15);
        let mut ref_q: VecDeque<u64> = VecDeque::new();
        let depth = 4usize;
        let mut pushes = 0u64;
        let mut pops = 0u64;
        for c in 0..1024 {
            let iv = u64::from(rng.next_u64() & 3 != 0);
            let od = u64::from(rng.next_u64() & 7 != 0);
            let data = rng.next_u64() & 0xFFFF;
            step_in(
                &mut sim,
                1,
                &[("in_valid", iv), ("in_data", data), ("out_ready", od)],
            );
            // reference: pop, then push — with PRE-edge occupancy for the push
            let in_ready = ref_q.len() < depth;
            if od == 1 && !ref_q.is_empty() {
                ref_q.pop_front();
                pops += 1;
            }
            if iv == 1 && in_ready {
                ref_q.push_back(data);
                pushes += 1;
            }
            let v = sim.output("out_valid").expect("v").as_u64();
            let d = sim.output("out_data").expect("d").as_u64();
            assert_eq!(
                v,
                u64::from(!ref_q.is_empty()),
                "out_valid @ {c}: sim {v} ref {}",
                u64::from(!ref_q.is_empty())
            );
            assert_eq!(
                d,
                ref_q.front().copied().unwrap_or(0),
                "out_data @ {c}: sim {d:#06x} ref {:#06x}",
                ref_q.front().copied().unwrap_or(0)
            );
        }
        assert_eq!(
            pushes.saturating_sub(pops),
            ref_q.len() as u64,
            "mass balance"
        );
    }

    #[test]
    fn reg_reset_and_enable() {
        let ctx = reg_top();
        let mut sim = CycleSim::new(&ctx, "reg_top").expect("sim");
        for _ in 0..2 {
            step_in(&mut sim, 0, &[("x", 0x11), ("en", 1)]);
            assert_eq!(sim.output("o").expect("o").as_u64(), 0x5A, "reset holds");
            assert_eq!(sim.output("oe").expect("oe").as_u64(), 0xA5, "reset holds");
        }
        step_in(&mut sim, 1, &[("x", 0x3C), ("en", 1)]);
        assert_eq!(sim.output("o").expect("o").as_u64(), 0x3C, "latches x");
        assert_eq!(sim.output("oe").expect("oe").as_u64(), 0x3C, "latches x");
        step_in(&mut sim, 1, &[("x", 0x77), ("en", 0)]);
        assert_eq!(
            sim.output("o").expect("o").as_u64(),
            0x77,
            "un-enabled reg latches"
        );
        assert_eq!(
            sim.output("oe").expect("oe").as_u64(),
            0x3C,
            "enabled reg holds"
        );
        // async reset mid-run
        step_in(&mut sim, 0, &[("x", 0x77), ("en", 1)]);
        assert_eq!(sim.output("o").expect("o").as_u64(), 0x5A, "async reset");
        assert_eq!(sim.output("oe").expect("oe").as_u64(), 0xA5, "async reset");
    }

    #[test]
    fn sram_read_write_collision_and_mbist() {
        let ctx = sram_top();
        let mut sim = CycleSim::new(&ctx, "sram_top").expect("sim");
        // assert reset
        step_in(
            &mut sim,
            0,
            &[
                ("wen", 0),
                ("waddr", 0),
                ("wdata", 0),
                ("ren", 0),
                ("raddr", 0),
                ("mbist_en", 0),
                ("mbist_wen", 0),
                ("mbist_waddr", 0),
                ("mbist_wdata", 0),
                ("mbist_raddr", 0),
            ],
        );
        // write 0xAB to addr 3, same-cycle read of addr 3 -> rdata is PRE-write (0)
        step_in(
            &mut sim,
            1,
            &[
                ("wen", 1),
                ("waddr", 3),
                ("wdata", 0xAB),
                ("ren", 1),
                ("raddr", 3),
                ("mbist_en", 0),
                ("mbist_wen", 0),
                ("mbist_waddr", 0),
                ("mbist_wdata", 0),
                ("mbist_raddr", 0),
            ],
        );
        assert_eq!(
            sim.output("rdata").expect("rdata").as_u64(),
            0,
            "pre-write read"
        );
        // next cycle read addr 3 -> 0xAB
        step_in(
            &mut sim,
            1,
            &[
                ("wen", 0),
                ("waddr", 3),
                ("wdata", 0),
                ("ren", 1),
                ("raddr", 3),
                ("mbist_en", 0),
                ("mbist_wen", 0),
                ("mbist_waddr", 0),
                ("mbist_wdata", 0),
                ("mbist_raddr", 0),
            ],
        );
        assert_eq!(
            sim.output("rdata").expect("rdata").as_u64(),
            0xAB,
            "reads back written value"
        );
        // MBIST: normal ports also active — they must be overridden.
        // mbist writes 0x77 to addr 5, reads addr 5 (old value 0); normal
        // write of 0x11 to addr 1 must NOT happen.
        step_in(
            &mut sim,
            1,
            &[
                ("wen", 1),
                ("waddr", 1),
                ("wdata", 0x11),
                ("ren", 1),
                ("raddr", 1),
                ("mbist_en", 1),
                ("mbist_wen", 1),
                ("mbist_waddr", 5),
                ("mbist_wdata", 0x77),
                ("mbist_raddr", 5),
            ],
        );
        assert_eq!(
            sim.output("mbist_rdata").expect("mb").as_u64(),
            0,
            "mbist pre-write read"
        );
        // second MBIST cycle: read addr 5 -> 0x77. Note: rdata and
        // mbist_rdata are the SAME registered signal in the primitive, so the
        // normal rdata port also shows the MBIST read.
        step_in(
            &mut sim,
            1,
            &[
                ("wen", 0),
                ("waddr", 0),
                ("wdata", 0),
                ("ren", 1),
                ("raddr", 1),
                ("mbist_en", 1),
                ("mbist_wen", 0),
                ("mbist_waddr", 0),
                ("mbist_wdata", 0),
                ("mbist_raddr", 5),
            ],
        );
        assert_eq!(
            sim.output("mbist_rdata").expect("mb").as_u64(),
            0x77,
            "mbist readback"
        );
        assert_eq!(
            sim.output("rdata").expect("rdata").as_u64(),
            0x77,
            "shared rdata_q shows mbist read"
        );
        // back in normal mode: read addr 1 -> still 0 (the 0x11 write was
        // blocked while MBIST was active).
        step_in(
            &mut sim,
            1,
            &[
                ("wen", 0),
                ("waddr", 0),
                ("wdata", 0),
                ("ren", 1),
                ("raddr", 1),
                ("mbist_en", 0),
                ("mbist_wen", 0),
                ("mbist_waddr", 0),
                ("mbist_wdata", 0),
                ("mbist_raddr", 0),
            ],
        );
        assert_eq!(
            sim.output("rdata").expect("rdata").as_u64(),
            0,
            "normal write was overridden by MBIST"
        );
    }

    #[test]
    fn edge_wires_use_slice_semantics() {
        // Reg inputs and SRAM wdata wired to unaligned bit ranges of wider
        // signals must latch/write exactly those bits — every edge wire
        // resolves with slice semantics (the RTL connection carries the
        // same slice).
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("slice_top");
            b.input("clk", 1).expect("clk");
            b.input("rst_n", 1).expect("rst");
            let wide = b.input("wide", 128).expect("wide");
            let wen = b.input("wen", 1).expect("wen");
            let waddr = b.input("waddr", 4).expect("waddr");
            let ren = b.input("ren", 1).expect("ren");
            let raddr = b.input("raddr", 4).expect("raddr");
            let o_reg = b.output("o_reg", 64).expect("o_reg");
            let o_data = b.output("o_data", 64).expect("o_data");
            let z1 = b.const_("z1", Word::from_u64(0, 1)).expect("z1");
            let z4 = b.const_("z4", Word::from_u64(0, 4)).expect("z4");
            let z64 = b.const_("z64", Word::from_u64(0, 64)).expect("z64");
            let Src::Port { id, .. } = wide else {
                panic!("input port src expected")
            };
            // Unaligned 64-bit slices of the 128-bit `wide` input.
            let reg_in = Src::Port { id, lo: 32, hi: 96 };
            let sram_wdata = Src::Port { id, lo: 16, hi: 80 };
            let r = b
                .reg("r", &reg_in, Word::from_u64(0, 64), None)
                .expect("reg");
            b.drive_output(o_reg, &r).expect("drive");
            let h = b
                .sram1rw(
                    "u_sram",
                    16,
                    64,
                    SramWires {
                        wen,
                        waddr,
                        wdata: sram_wdata,
                        ren,
                        raddr,
                        mbist_en: z1,
                        mbist_wen: z1,
                        mbist_waddr: z4,
                        mbist_wdata: z64,
                        mbist_raddr: z4,
                    },
                )
                .expect("sram");
            b.drive_output(o_data, &h.rdata()).expect("drive");
        }
        let mut sim = CycleSim::new(&ctx, "slice_top").expect("sim");
        // wide chunks: c0 = 0x1111_2222_3333_4444, c1 = 0x5555_6666_7777_8888
        let wide = Word {
            chunks: vec![0x1111_2222_3333_4444, 0x5555_6666_7777_8888],
            width: 128,
        };
        // bits [32, 96) of wide: (c0 >> 32) | (c1 << 32)
        let exp_reg = 0x7777_8888_1111_2222u64;
        // bits [16, 80) of wide: (c0 >> 16) | (c1 << 48)
        let exp_wdata = 0x8888_1111_2222_3333u64;
        sim.set_input("rst_n", &Word::from_u64(1, 1)).expect("rst");
        sim.set_input("wide", &wide).expect("wide");
        sim.set_input("wen", &Word::from_u64(1, 1)).expect("wen");
        sim.set_input("waddr", &Word::from_u64(3, 4))
            .expect("waddr");
        sim.step(); // edge: reg latches the slice, sram writes row 3
        assert_eq!(
            sim.output("o_reg").expect("o_reg").as_u64(),
            exp_reg,
            "reg latched bits [32,96) of `wide`"
        );
        sim.set_input("wen", &Word::from_u64(0, 1)).expect("wen");
        sim.set_input("ren", &Word::from_u64(1, 1)).expect("ren");
        sim.set_input("raddr", &Word::from_u64(3, 4))
            .expect("raddr");
        sim.step(); // edge: registered read of row 3
        assert_eq!(
            sim.output("o_data").expect("o_data").as_u64(),
            exp_wdata,
            "sram row 3 holds the [16,80) slice written last edge"
        );
    }

    #[test]
    fn reg_feedback_atomicity() {
        // acc_q2 <= acc_q2 + acc_q + x style chaining: in one edge every reg
        // latches PRE-edge values (two chained regs must not chain-update).
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("acc_top");
            b.input("clk", 1).expect("clk");
            b.input("rst_n", 1).expect("rst");
            let x = b.input("x", 8).expect("x");
            let o1 = b.output("o1", 8).expect("o1");
            let o2 = b.output("o2", 8).expect("o2");
            let s = b.add("nxt", &x, &x).expect("nxt");
            let r1 = b.reg("r1", &s, Word::from_u64(0, 8), None).expect("r1");
            let r2 = b.reg("r2", &r1, Word::from_u64(0, 8), None).expect("r2");
            b.drive_output(o1, &r1).expect("d1");
            b.drive_output(o2, &r2).expect("d2");
        }
        let mut sim = CycleSim::new(&ctx, "acc_top").expect("sim");
        step_in(&mut sim, 0, &[("x", 5)]);
        assert_eq!(sim.output("o1").expect("o1").as_u64(), 0, "reset");
        assert_eq!(sim.output("o2").expect("o2").as_u64(), 0, "reset");
        // cycle 1: r1 = 10, r2 = r1_pre = 0
        step_in(&mut sim, 1, &[("x", 5)]);
        assert_eq!(sim.output("o1").expect("o1").as_u64(), 10, "r1");
        assert_eq!(
            sim.output("o2").expect("o2").as_u64(),
            0,
            "r2 latched pre-edge r1"
        );
        // cycle 2: r1 = 10, r2 = 10
        step_in(&mut sim, 1, &[("x", 5)]);
        assert_eq!(
            sim.output("o1").expect("o1").as_u64(),
            10,
            "r1 holds (nxt = x+x)"
        );
        assert_eq!(sim.output("o2").expect("o2").as_u64(), 10, "r2");
    }

    #[test]
    fn signed_lt_uses_operand_width() {
        // Regression: the sign bit of a signed comparison must come from the
        // operand width, not the 1-bit output width of the Lt node.
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("slt_top");
            b.input("clk", 1).expect("clk");
            b.input("rst_n", 1).expect("rst");
            let a = b.input("a", 32).expect("a");
            let bb = b.input("b", 32).expect("b");
            let l1 = b.lt("l1", &a, &bb).expect("l1");
            let l2 = b.lt("l2", &bb, &a).expect("l2");
            let l3 = b.lt_u("l3", &a, &bb).expect("l3");
            let r1 = b.reg("r1", &l1, Word::from_u64(0, 1), None).expect("r1");
            let r2 = b.reg("r2", &l2, Word::from_u64(0, 1), None).expect("r2");
            let r3 = b.reg("r3", &l3, Word::from_u64(0, 1), None).expect("r3");
            let o1 = b.output("o1", 1).expect("o1");
            let o2 = b.output("o2", 1).expect("o2");
            let o3 = b.output("o3", 1).expect("o3");
            b.drive_output(o1, &r1).expect("o1");
            b.drive_output(o2, &r2).expect("o2");
            b.drive_output(o3, &r3).expect("o3");
        }
        let mut sim = CycleSim::new(&ctx, "slt_top").expect("sim");
        // 50 vs -128 (both odd/even mix to defeat a bit-0 sign guess)
        step_in(&mut sim, 1, &[("a", 50), ("b", 0xFFFF_FFFFu64 - 127)]);
        assert_eq!(sim.output("o1").expect("o1").as_u64(), 0, "50 < -128");
        assert_eq!(sim.output("o2").expect("o2").as_u64(), 1, "-128 < 50");
        assert_eq!(sim.output("o3").expect("o3").as_u64(), 1, "unsigned");
        // 127 vs 50: o1 = a<b (127<50 = 0), o2 = b<a (50<127 = 1)
        step_in(&mut sim, 1, &[("a", 127), ("b", 50)]);
        assert_eq!(
            sim.output("o1").expect("o1").as_u64(),
            0,
            "127 < 50 is false"
        );
        assert_eq!(
            sim.output("o2").expect("o2").as_u64(),
            1,
            "50 < 127 is true"
        );
    }

    #[test]
    fn arith_signed_ops() {
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("arith_top");
            b.input("clk", 1).expect("clk");
            b.input("rst_n", 1).expect("rst");
            let a = b.input("a", 16).expect("a");
            let bb = b.input("b", 16).expect("b");
            let sa = b.sign_ext("sa", &a, 32).expect("sa");
            let sb = b.sign_ext("sb", &bb, 32).expect("sb");
            let m = b.mul("m", &sa, &sb).expect("m");
            let s = b.add("s", &a, &bb).expect("s");
            let c4 = b.const_("c4", Word::from_u64(4, 16)).expect("c4");
            let sh = b.ashr("sh", &a, &c4).expect("sh");
            let ab = b.abs("ab", &a).expect("ab");
            let ng = b.neg("ng", &a).expect("ng");
            let lt = b.lt("lt", &a, &bb).expect("lt");
            let eq = b.eq("eq", &a, &bb).expect("eq");
            let o_m = b.output("o_m", 32).expect("o_m");
            let o_s = b.output("o_s", 16).expect("o_s");
            let o_sh = b.output("o_sh", 16).expect("o_sh");
            let o_ab = b.output("o_ab", 16).expect("o_ab");
            let o_ng = b.output("o_ng", 16).expect("o_ng");
            let o_lt = b.output("o_lt", 1).expect("o_lt");
            let o_eq = b.output("o_eq", 1).expect("o_eq");
            let rm = b.reg("rm", &m, Word::from_u64(0, 32), None).expect("rm");
            let rs = b.reg("rs", &s, Word::from_u64(0, 16), None).expect("rs");
            let rsh = b.reg("rsh", &sh, Word::from_u64(0, 16), None).expect("rsh");
            let rab = b.reg("rab", &ab, Word::from_u64(0, 16), None).expect("rab");
            let rng = b.reg("rng", &ng, Word::from_u64(0, 16), None).expect("rng");
            let rlt = b.reg("rlt", &lt, Word::from_u64(0, 1), None).expect("rlt");
            let req = b.reg("req", &eq, Word::from_u64(0, 1), None).expect("req");
            b.drive_output(o_m, &rm).expect("d");
            b.drive_output(o_s, &rs).expect("d");
            b.drive_output(o_sh, &rsh).expect("d");
            b.drive_output(o_ab, &rab).expect("d");
            b.drive_output(o_ng, &rng).expect("d");
            b.drive_output(o_lt, &rlt).expect("d");
            b.drive_output(o_eq, &req).expect("d");
        }
        let mut sim = CycleSim::new(&ctx, "arith_top").expect("sim");
        let ai = -12_345i32;
        let bi = 678i32;
        let av = (ai as i16) as u16 as u64;
        let bv = (bi as i16) as u16 as u64;
        step_in(&mut sim, 1, &[("a", av), ("b", bv)]);
        let m32 = (ai * bi) as u32 as u64;
        let s16 = (ai + bi) as i16 as u16 as u64;
        let sh = (ai >> 4) as i16 as u16 as u64;
        let ab = ai.wrapping_abs() as i16 as u16 as u64;
        let ng = ai.wrapping_neg() as i16 as u16 as u64;
        assert_eq!(sim.output("o_m").expect("m").as_u64(), m32, "signed mul");
        assert_eq!(
            sim.output("o_s").expect("s").as_u64(),
            s16,
            "signed add wrap"
        );
        assert_eq!(sim.output("o_sh").expect("sh").as_u64(), sh, "ashr");
        assert_eq!(sim.output("o_ab").expect("ab").as_u64(), ab, "abs");
        assert_eq!(sim.output("o_ng").expect("ng").as_u64(), ng, "neg");
        assert_eq!(
            sim.output("o_lt").expect("lt").as_u64(),
            u64::from(ai < bi),
            "signed lt"
        );
        assert_eq!(
            sim.output("o_eq").expect("eq").as_u64(),
            u64::from(ai == bi),
            "eq"
        );
        // negative operand pair through the sign-extension + signed mul path
        step_in(&mut sim, 1, &[("a", 0xFFFF), ("b", 2)]);
        let m32b = (-2i32) as u32 as u64;
        assert_eq!(
            sim.output("o_m").expect("m").as_u64(),
            m32b,
            "signed mul negative"
        );
    }

    #[test]
    fn neg_zero_and_wide_chunks() {
        // Regression: `neg(0)` used to overflow (the u128 invert set the upper
        // half), and cross-chunk negation carried a bogus value.
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("neg_top");
            b.input("clk", 1).expect("clk");
            b.input("rst_n", 1).expect("rst");
            let a8 = b.input("a8", 8).expect("a8");
            let a128 = b.input("a128", 128).expect("a128");
            let n8 = b.neg("n8", &a8).expect("n8");
            let a8abs = b.abs("a8abs", &a8).expect("a8abs");
            let n128 = b.neg("n128", &a128).expect("n128");
            let o_n8 = b.output("o_n8", 8).expect("o_n8");
            let o_a8 = b.output("o_a8", 8).expect("o_a8");
            let o_n128 = b.output("o_n128", 128).expect("o_n128");
            let rn8 = b.reg("rn8", &n8, Word::from_u64(0, 8), None).expect("rn8");
            let ra8 = b
                .reg("ra8", &a8abs, Word::from_u64(0, 8), None)
                .expect("ra8");
            let rn128 = b
                .reg("rn128", &n128, Word::from_u64(0, 128), None)
                .expect("rn128");
            b.drive_output(o_n8, &rn8).expect("d");
            b.drive_output(o_a8, &ra8).expect("d");
            b.drive_output(o_n128, &rn128).expect("d");
        }
        let mut sim = CycleSim::new(&ctx, "neg_top").expect("sim");
        // neg(0) / abs(0) must be 0 and must not overflow
        step_in(&mut sim, 1, &[("a8", 0), ("a128", 0)]);
        assert_eq!(sim.output("o_n8").expect("n8").as_u64(), 0, "neg(0)");
        assert_eq!(sim.output("o_a8").expect("a8").as_u64(), 0, "abs(0)");
        assert!(sim.output("o_n128").expect("n128").is_zero(), "neg(0) wide");
        // 8-bit: neg(3) = -3, abs(-3) = 3
        step_in(&mut sim, 1, &[("a8", 3), ("a128", 0)]);
        assert_eq!(
            sim.output("o_n8").expect("n8").as_u64(),
            (-3i8) as u8 as u64,
            "neg(3)"
        );
        step_in(&mut sim, 1, &[("a8", 0xFD), ("a128", 0)]);
        assert_eq!(sim.output("o_a8").expect("a8").as_u64(), 3, "abs(-3)");
        // 128-bit: low chunk non-zero, high zero — exercises the carry into
        // the upper chunk (the old code overflowed here).
        let low: u64 = 0x0123_4567_89AB_CDEF;
        let mut w128 = Word::new(128);
        w128.chunks[0] = low;
        w128.chunks[1] = 0;
        sim.set_input("a128", &w128).expect("set");
        sim.set_input_u64("a8", 0).expect("set");
        sim.step();
        let expected = (low as u128).wrapping_neg();
        let out = sim.output("o_n128").expect("n128");
        let got: u128 = ((out.chunks[1] as u128) << 64) | (out.chunks[0] as u128);
        assert_eq!(got, expected, "neg wide (cross-chunk carry)");
    }

    #[test]
    fn instance_hierarchy_and_child_reset() {
        let mut ctx = Context::new();
        {
            let mut c = ctx.build("inc");
            c.input("clk", 1).expect("clk");
            c.input("rst_n", 1).expect("rst");
            let x = c.input("x", 8).expect("x");
            let o = c.output("o", 8).expect("o");
            let one = c.const_("one", Word::from_u64(1, 8)).expect("one");
            let s = c.add("s", &x, &one).expect("s");
            let r = c.reg("r", &s, Word::from_u64(0, 8), None).expect("r");
            c.drive_output(o, &r).expect("o");
        }
        {
            let mut b = ctx.build("top");
            let clk = b.input("clk", 1).expect("clk");
            let rst = b.input("rst_n", 1).expect("rst");
            let x = b.input("x", 8).expect("x");
            let o = b.output("o", 8).expect("o");
            let u = b
                .instance("u0", "inc", &[("clk", clk), ("rst_n", rst), ("x", x)])
                .expect("u0");
            b.drive_output(o, &u.out("o").expect("child o")).expect("o");
        }
        let mut sim = CycleSim::new(&ctx, "top").expect("sim");
        step_in(&mut sim, 0, &[("x", 5)]);
        assert_eq!(sim.output("o").expect("o").as_u64(), 0, "child reset value");
        step_in(&mut sim, 1, &[("x", 5)]);
        assert_eq!(sim.output("o").expect("o").as_u64(), 6, "x+1");
        step_in(&mut sim, 1, &[("x", 250)]);
        assert_eq!(sim.output("o").expect("o").as_u64(), 251, "250+1");
        step_in(&mut sim, 1, &[("x", 251)]);
        assert_eq!(sim.output("o").expect("o").as_u64(), 252, "251+1");
        // async reset reaches the child through the parent's pin drive
        step_in(&mut sim, 0, &[("x", 1)]);
        assert_eq!(sim.output("o").expect("o").as_u64(), 0, "child async reset");
    }

    #[test]
    fn sram_rmw_feedback() {
        // wdata = rdata + x: state feedback through the SRAM must not be
        // reported as a combinational loop. Realistic drain timing: read in
        // one cycle, add+write in the next (the adder sees the registered
        // rdata, so ren and wen are pipelined, not simultaneous).
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("rmw_top");
            b.input("clk", 1).expect("clk");
            b.input("rst_n", 1).expect("rst");
            let ren = b.input("ren", 1).expect("ren");
            let wen = b.input("wen", 1).expect("wen");
            let x = b.input("x", 8).expect("x");
            let o = b.output("o", 8).expect("o");
            let z1 = b.const_("z1", Word::from_u64(0, 1)).expect("z1");
            let z2 = b.const_("z2", Word::from_u64(0, 2)).expect("z2");
            let z8 = b.const_("z8", Word::from_u64(0, 8)).expect("z8");
            let (h, _wdata) = b
                .sram1rw_rmw_add(
                    "u_sram",
                    4,
                    8,
                    &x,
                    SramWires {
                        wen,
                        waddr: z2,
                        wdata: x, // overwritten by the RMW adder
                        ren,
                        raddr: z2,
                        mbist_en: z1,
                        mbist_wen: z1,
                        mbist_waddr: z2,
                        mbist_wdata: z8,
                        mbist_raddr: z2,
                    },
                )
                .expect("rmw sram");
            b.drive_output(o, &h.rdata()).expect("o");
        }
        let mut sim = CycleSim::new(&ctx, "rmw_top").expect("sim (no false loop)");
        step_in(&mut sim, 0, &[("ren", 0), ("wen", 0), ("x", 0)]);
        assert_eq!(sim.output("o").expect("o").as_u64(), 0, "reset");
        // read
        step_in(&mut sim, 1, &[("ren", 1), ("wen", 0), ("x", 7)]);
        assert_eq!(sim.output("o").expect("o").as_u64(), 0, "read empty mem");
        // write back 0 + 7
        step_in(&mut sim, 1, &[("ren", 0), ("wen", 1), ("x", 7)]);
        assert_eq!(
            sim.output("o").expect("o").as_u64(),
            0,
            "rdata holds (no read)"
        );
        // read -> 7
        step_in(&mut sim, 1, &[("ren", 1), ("wen", 0), ("x", 7)]);
        assert_eq!(sim.output("o").expect("o").as_u64(), 7, "one accumulation");
        // write back 7 + 7
        step_in(&mut sim, 1, &[("ren", 0), ("wen", 1), ("x", 7)]);
        assert_eq!(sim.output("o").expect("o").as_u64(), 7, "rdata holds");
        // read -> 14
        step_in(&mut sim, 1, &[("ren", 1), ("wen", 0), ("x", 7)]);
        assert_eq!(
            sim.output("o").expect("o").as_u64(),
            14,
            "two accumulations"
        );
    }

    #[test]
    fn sram_rmw_feedback_mux() {
        // wdata = sel ? x : (rdata + x): the `zero_acc` overwrite branch
        // must replace, not accumulate.
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("rmwm_top");
            b.input("clk", 1).expect("clk");
            b.input("rst_n", 1).expect("rst");
            let ren = b.input("ren", 1).expect("ren");
            let wen = b.input("wen", 1).expect("wen");
            let sel = b.input("sel", 1).expect("sel");
            let x = b.input("x", 8).expect("x");
            let o = b.output("o", 8).expect("o");
            let z1 = b.const_("z1", Word::from_u64(0, 1)).expect("z1");
            let z2 = b.const_("z2", Word::from_u64(0, 2)).expect("z2");
            let z8 = b.const_("z8", Word::from_u64(0, 8)).expect("z8");
            let h = b
                .sram1rw_rmw_add_mux(
                    "u_sram",
                    4,
                    8,
                    &sel,
                    &x,
                    SramWires {
                        wen,
                        waddr: z2,
                        wdata: x, // overwritten by the RMW mux
                        ren,
                        raddr: z2,
                        mbist_en: z1,
                        mbist_wen: z1,
                        mbist_waddr: z2,
                        mbist_wdata: z8,
                        mbist_raddr: z2,
                    },
                )
                .expect("rmw sram");
            b.drive_output(o, &h.rdata()).expect("o");
        }
        let mut sim = CycleSim::new(&ctx, "rmwm_top").expect("sim");
        step_in(&mut sim, 0, &[("ren", 0), ("wen", 0), ("sel", 0), ("x", 0)]);
        // accumulate: read (->0), write 0+7
        step_in(&mut sim, 1, &[("ren", 1), ("wen", 0), ("sel", 0), ("x", 7)]);
        step_in(&mut sim, 1, &[("ren", 0), ("wen", 1), ("sel", 0), ("x", 7)]);
        // read -> 7
        step_in(&mut sim, 1, &[("ren", 1), ("wen", 0), ("sel", 0), ("x", 0)]);
        assert_eq!(sim.output("o").expect("o").as_u64(), 7, "accumulated");
        // overwrite: read (->7), write sel=1 x=3 (not 7+3)
        step_in(&mut sim, 1, &[("ren", 0), ("wen", 1), ("sel", 1), ("x", 3)]);
        step_in(&mut sim, 1, &[("ren", 1), ("wen", 0), ("sel", 0), ("x", 0)]);
        assert_eq!(sim.output("o").expect("o").as_u64(), 3, "overwritten");
    }

    fn rom_top() -> Context {
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("rom_top");
            b.input("clk", 1).expect("clk");
            b.input("rst_n", 1).expect("rst");
            let idx = b.input("idx", 3).expect("idx");
            let wen = b.input("wen", 1).expect("wen");
            let waddr = b.input("waddr", 3).expect("waddr");
            let wdata = b.input("wdata", 16).expect("wdata");
            let ren = b.input("ren", 1).expect("ren");
            let raddr = b.input("raddr", 3).expect("raddr");
            let o_rom = b.output("o_rom", 16).expect("o_rom");
            let o_comb = b.output("o_comb", 16).expect("o_comb");
            let o_reg = b.output("o_reg", 16).expect("o_reg");
            let z1 = b.const_("z1", Word::from_u64(0, 1)).expect("z1");
            let z3 = b.const_("z3", Word::from_u64(0, 3)).expect("z3");
            let z16 = b.const_("z16", Word::from_u64(0, 16)).expect("z16");
            let lut = b
                .rom("lut", 16, &[0, 3, 1, 4, 1, 5, 9, 2], &idx)
                .expect("lut");
            let h = b
                .sram1rw(
                    "u_mem",
                    8,
                    16,
                    SramWires {
                        wen,
                        waddr,
                        wdata,
                        ren,
                        raddr,
                        mbist_en: z1,
                        mbist_wen: z1,
                        mbist_waddr: z3,
                        mbist_wdata: z16,
                        mbist_raddr: z3,
                    },
                )
                .expect("mem");
            let r_rom = b
                .reg("r_rom", &lut, Word::from_u64(0, 16), None)
                .expect("r_rom");
            let r_comb = b
                .reg("r_comb", &h.rdata_comb(), Word::from_u64(0, 16), None)
                .expect("r_comb");
            let r_reg = b
                .reg("r_reg", &h.rdata(), Word::from_u64(0, 16), None)
                .expect("r_reg");
            b.drive_output(o_rom, &r_rom).expect("o_rom");
            b.drive_output(o_comb, &r_comb).expect("o_comb");
            b.drive_output(o_reg, &r_reg).expect("o_reg");
        }
        ctx
    }

    #[test]
    fn rom_lookup_and_sram_comb_read() {
        let ctx = rom_top();
        let mut sim = CycleSim::new(&ctx, "rom_top").expect("sim");
        let step = |sim: &mut CycleSim, idx: u64, wen: u64, waddr: u64, wdata: u64, raddr: u64| {
            step_in(
                sim,
                1,
                &[
                    ("idx", idx),
                    ("wen", wen),
                    ("waddr", waddr),
                    ("wdata", wdata),
                    ("ren", 1),
                    ("raddr", raddr),
                ],
            );
        };
        step_in(&mut sim, 0, &[]); // reset
                                   // write mem[5] = 0xABCD; the comb read still sees the pre-write 0
        step(&mut sim, 2, 1, 5, 0xABCD, 5);
        assert_eq!(sim.output("o_rom").expect("o").as_u64(), 1, "lut[2]");
        assert_eq!(
            sim.output("o_comb").expect("o").as_u64(),
            0,
            "comb read: pre-write value"
        );
        assert_eq!(
            sim.output("o_reg").expect("o").as_u64(),
            0,
            "registered read"
        );
        // after the edge the memory holds 0xABCD: the comb read is zero-latency,
        // the registered read is one cycle behind
        step(&mut sim, 4, 0, 0, 0, 5);
        assert_eq!(sim.output("o_rom").expect("o").as_u64(), 1, "lut[4]");
        assert_eq!(
            sim.output("o_comb").expect("o").as_u64(),
            0xABCD,
            "comb read: post-write value, zero latency"
        );
        assert_eq!(
            sim.output("o_reg").expect("o").as_u64(),
            0,
            "registered read latched the pre-write value"
        );
        // registered read catches up on the next read
        step(&mut sim, 7, 0, 0, 0, 5);
        assert_eq!(sim.output("o_rom").expect("o").as_u64(), 2, "lut[7]");
        assert_eq!(
            sim.output("o_comb").expect("o").as_u64(),
            0xABCD,
            "comb read"
        );
        assert_eq!(
            sim.output("o_reg").expect("o").as_u64(),
            0xABCD,
            "registered read one cycle behind"
        );
    }

    #[test]
    fn comb_read_rejected_as_output_driver() {
        // The comb read is not a registered boundary: driving a port with it
        // must fail Context::check.
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("comb_out");
            b.input("clk", 1).expect("clk");
            b.input("rst_n", 1).expect("rst");
            let raddr = b.input("raddr", 3).expect("raddr");
            let o = b.output("o", 16).expect("o");
            let z1 = b.const_("z1", Word::from_u64(0, 1)).expect("z1");
            let z3 = b.const_("z3", Word::from_u64(0, 3)).expect("z3");
            let z16 = b.const_("z16", Word::from_u64(0, 16)).expect("z16");
            let h = b
                .sram1rw(
                    "u_mem",
                    8,
                    16,
                    SramWires {
                        wen: z1,
                        waddr: z3,
                        wdata: z16,
                        ren: z1,
                        raddr,
                        mbist_en: z1,
                        mbist_wen: z1,
                        mbist_waddr: z3,
                        mbist_wdata: z16,
                        mbist_raddr: z3,
                    },
                )
                .expect("mem");
            b.drive_output(o, &h.rdata_comb()).expect("drive");
        }
        assert!(
            ctx.check().is_err(),
            "comb read must not drive an output port"
        );
    }

    #[test]
    fn rom_builder_validates_entry_count() {
        let mut ctx = Context::new();
        let mut b = ctx.build("rom_bad");
        b.input("clk", 1).expect("clk");
        b.input("rst_n", 1).expect("rst");
        let idx = b.input("idx", 3).expect("idx");
        assert!(
            b.rom("lut", 8, &[0, 1, 2], &idx).is_err(),
            "wrong entry count"
        );
        assert!(b.rom("lut", 0, &[0], &idx).is_err(), "zero width");
    }

    /// Wide (multi-chunk) shifts must carry bits across the 64-bit chunk
    /// boundary in the right direction (regression: spill terms used the
    /// wrong neighboring chunk).
    #[test]
    fn wide_shifts_cross_chunks() {
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("wshift_top");
            b.input("clk", 1).expect("clk");
            b.input("rst_n", 1).expect("rst");
            let a = b.input("a", 128).expect("a");
            let c8 = b.const_("c8", Word::from_u64(8, 8)).expect("c8");
            let c16 = b.const_("c16", Word::from_u64(16, 8)).expect("c16");
            let c72 = b.const_("c72", Word::from_u64(72, 8)).expect("c72");
            let l = b.shl("l", &a, &c16).expect("l");
            let r = b.shr("r", &a, &c8).expect("r");
            let s = b.ashr("s", &a, &c8).expect("s");
            let r72 = b.shr("r72", &a, &c72).expect("r72");
            let ol = b.output("o_l", 128).expect("o_l");
            let or_ = b.output("o_r", 128).expect("o_r");
            let os = b.output("o_s", 128).expect("o_s");
            let o72 = b.output("o_r72", 128).expect("o_r72");
            let rl = b.reg("rl", &l, Word::from_u64(0, 128), None).expect("rl");
            let rr = b.reg("rr", &r, Word::from_u64(0, 128), None).expect("rr");
            let rs = b.reg("rs", &s, Word::from_u64(0, 128), None).expect("rs");
            let rr72 = b
                .reg("rr72", &r72, Word::from_u64(0, 128), None)
                .expect("rr72");
            b.drive_output(ol, &rl).expect("d");
            b.drive_output(or_, &rr).expect("d");
            b.drive_output(os, &rs).expect("d");
            b.drive_output(o72, &rr72).expect("d");
        }
        let mut sim = CycleSim::new(&ctx, "wshift_top").expect("sim");
        let set128 = |sim: &mut CycleSim, lo: u64, hi: u64| {
            let mut w = Word::new(128);
            w.chunks[0] = lo;
            w.chunks[1] = hi;
            sim.set_input("a", &w).expect("a");
            sim.set_input_u64("rst_n", 1).expect("rst");
            sim.step();
        };
        let get128 = |sim: &CycleSim, n: &str| -> (u64, u64) {
            let w = sim.output(n).expect(n);
            (w.chunks[0], w.chunks[1])
        };

        // shl 16: bit 63 must spill into bit 79 of the upper chunk.
        set128(&mut sim, 0x8000_0000_0000_0001, 0);
        let au = 0x8000_0000_0000_0001u128;
        let lu = au << 16;
        assert_eq!(
            get128(&sim, "o_l"),
            (lu as u64, (lu >> 64) as u64),
            "shl16 cross"
        );

        // shr 8: byte 8 (upper chunk low byte) must land in byte 7 of the
        // lower chunk.
        let (lo, hi) = (0x0505_0505_0505_0505u64, 0xFF_FF_FF_FF_FF_FF_FF_FFu64);
        set128(&mut sim, lo, hi);
        let au = (u128::from(hi) << 64) | u128::from(lo);
        let ru = au >> 8;
        assert_eq!(
            get128(&sim, "o_r"),
            (ru as u64, (ru >> 64) as u64),
            "shr8 cross"
        );

        // ashr 8 of a negative value: sign-filled, cross-chunk data intact.
        let (lo, hi) = (0x8000_0000_0000_0001u64, 0xFF_FF_FF_FF_FF_FF_FF_FFu64);
        set128(&mut sim, lo, hi);
        let ai = (i128::from(hi as i64) << 64) | i128::from(lo as i64);
        let si = ai >> 8;
        assert_eq!(
            get128(&sim, "o_s"),
            (si as u64, (si >> 64) as u64),
            "ashr8 cross"
        );

        // shr 72 (word + bit offset): only the top 56 bits survive.
        let (lo, hi) = (0x0102_0304_0506_0708u64, 0x090A_0B0C_0D0E_0F10u64);
        set128(&mut sim, lo, hi);
        let au = (u128::from(hi) << 64) | u128::from(lo);
        let ru = au >> 72;
        assert_eq!(
            get128(&sim, "o_r72"),
            (ru as u64, (ru >> 64) as u64),
            "shr72"
        );
    }

    // ---- JIT vs interpreter differential (jit feature) ----

    /// A design that exercises every op shape the JIT inlines plus the
    /// shapes it routes to the interpreter fallback (the 128-bit multiply
    /// is multi-chunk, so `route_op` sends it through `k4core_jit_exec`).
    #[cfg(feature = "jit")]
    fn kitchen_sink() -> Context {
        let mut ctx = Context::new();
        // Child: 32-bit accumulator register (hierarchy + child reset).
        {
            let mut c = ctx.build("ks_child");
            c.input("clk", 1).expect("clk");
            c.input("rst_n", 1).expect("rst");
            let x = c.input("x", 32).expect("x");
            let o = c.output("acc", 32).expect("acc");
            let r = c.reg("cr", &x, Word::from_u64(0, 32), None).expect("reg");
            c.drive_output(o, &r).expect("drive");
        }
        {
            let mut b = ctx.build("ks_top");
            let clk = b.input("clk", 1).expect("clk");
            let rst = b.input("rst_n", 1).expect("rst");
            let a = b.input("a", 128).expect("a");
            let c = b.input("c", 128).expect("c");
            let amt = b.input("amt", 8).expect("amt");
            let sel = b.input("sel", 1).expect("sel");
            let en = b.input("en", 1).expect("en");
            let iv = b.input("in_valid", 1).expect("in_valid");
            let od = b.input("out_ready", 1).expect("out_ready");
            let fd = b.input("fdata", 16).expect("fdata");
            let wren = b.input("wren", 1).expect("wren");
            let waddr = b.input("waddr", 4).expect("waddr");
            let wdata = b.input("wdata", 16).expect("wdata");
            let ren = b.input("ren", 1).expect("ren");
            let raddr = b.input("raddr", 4).expect("raddr");
            let mbe = b.input("mb_en", 1).expect("mb_en");
            let mbw = b.input("mb_wen", 1).expect("mb_wen");
            let mbwa = b.input("mb_waddr", 4).expect("mb_waddr");
            let mbwd = b.input("mb_wdata", 16).expect("mb_wdata");
            let mbra = b.input("mb_raddr", 4).expect("mb_raddr");
            let ridx = b.input("ridx", 4).expect("ridx");

            let outs = [
                ("o_sum", 128),
                ("o_diff", 128),
                ("o_prod", 128),
                ("o_prod64", 64),
                ("o_shl", 128),
                ("o_ashr", 128),
                ("o_neg", 128),
                ("o_abs", 128),
                ("o_lt", 1),
                ("o_ltu", 1),
                ("o_eq", 1),
                ("o_mux", 128),
                ("o_sext", 64),
                ("o_zext", 64),
                ("o_slice", 64),
                ("o_rom", 8),
                ("o_rdata", 16),
                ("o_mbrd", 16),
                ("o_fv", 1),
                ("o_fd", 16),
                ("o_child", 32),
                ("o_ra", 128),
                ("o_re", 32),
                ("o_and", 128),
                ("o_or", 128),
                ("o_xor", 128),
                ("o_not", 128),
                ("o_shr", 128),
                ("o_mul_s", 128),
                ("o_mul_s64", 64),
            ];
            let mut oid = Vec::with_capacity(outs.len());
            for (n, w) in outs {
                oid.push((n, b.output(n, w).expect("output")));
            }

            let a_lo = b.slice("a_lo", &a, 0, 64).expect("slice");
            let c_lo = b.slice("c_lo", &c, 0, 64).expect("slice");
            let a32 = b.slice("a32", &a, 0, 32).expect("slice");
            let a8 = b.slice("a8", &a, 0, 8).expect("slice");

            let sum = b.add_u("sum", &a, &c).expect("add");
            let diff = b.sub_u("diff", &a, &c).expect("sub");
            let prod = b.mul_u("prod", &a, &c).expect("mul");
            let prod64 = b.mul_u("prod64", &a_lo, &c_lo).expect("mul");
            let shl = b.shl("shl", &a, &amt).expect("shl");
            let ashr = b.ashr("ashr", &a, &amt).expect("ashr");
            let neg = b.neg("neg", &a).expect("neg");
            let abs = b.abs("abs", &a).expect("abs");
            let lt = b.lt("lt", &a_lo, &c_lo).expect("lt");
            let ltu = b.lt_u("ltu", &a_lo, &c_lo).expect("ltu");
            let eq = b.eq("eq", &a, &c).expect("eq");
            let mux = b.mux("mux", &sel, &a, &c).expect("mux");
            let sext = b.sign_ext("sext", &a8, 64).expect("sext");
            let zext = b.zero_ext("zext", &a8, 64).expect("zext");
            let sl = b.slice("sl", &a, 20, 84).expect("slice");
            let sum32 = b.slice("sum32", &sum, 0, 32).expect("slice");

            // Bitwise ops + logical right shift + signed multiplies. The
            // differential below is the only coverage for `Xor` in the repo
            // (the NPU never emits one); the signed multiplies exercise the
            // interpreter's magnitude path through both routes the JIT takes
            // for `Mul`: single-chunk inline (64-bit) and multi-chunk
            // fallback (128-bit). `amt` ranges past 128, pinning the
            // shift-clamp semantics (amt >= width => zero) across backends.
            // `n_` prefixes: `and`/`or`/`xor`/`not` are reserved SV keywords.
            let and = b.and_("n_and", &a, &c).expect("and");
            let or = b.or_("n_or", &a, &c).expect("or");
            let xor = b.xor("n_xor", &a, &c).expect("xor");
            let not = b.not_("n_not", &a).expect("not");
            let shr = b.shr("n_shr", &a, &amt).expect("shr");
            let mul_s = b.mul("mul_s", &a, &c).expect("mul signed");
            let mul_s64 = b.mul("mul_s64", &a_lo, &c_lo).expect("mul signed 64");

            let rom_data: Vec<u64> = (0..16u64).map(|i| i * 7 + 3).collect();
            let rom = b.rom("lut", 8, &rom_data, &ridx).expect("rom");

            let s = b
                .sram1rw(
                    "u_sram",
                    16,
                    16,
                    SramWires {
                        wen: wren,
                        waddr,
                        wdata,
                        ren,
                        raddr,
                        mbist_en: mbe,
                        mbist_wen: mbw,
                        mbist_waddr: mbwa,
                        mbist_wdata: mbwd,
                        mbist_raddr: mbra,
                    },
                )
                .expect("sram");

            let f = b
                .fifo(
                    "u_fifo",
                    4,
                    16,
                    FifoWires {
                        in_valid: iv,
                        in_data: fd,
                        out_ready: od,
                    },
                )
                .expect("fifo");

            let u = b
                .instance(
                    "u_child",
                    "ks_child",
                    &[("clk", clk), ("rst_n", rst), ("x", a32)],
                )
                .expect("child");

            // Every combinational op result is captured in a register before
            // driving a top-level output: the IR requires outputs to be driven
            // by a registered boundary (Reg / SRAM rdata / FIFO). SRAM rdata,
            // mbist rdata, the FIFO outputs, and the child instance output are
            // already registered boundaries and are driven directly.
            let r_sum = b
                .reg("r_sum", &sum, Word::from_u64(0, 128), None)
                .expect("reg");
            let r_diff = b
                .reg("r_diff", &diff, Word::from_u64(0, 128), None)
                .expect("reg");
            let r_prod = b
                .reg("r_prod", &prod, Word::from_u64(0, 128), None)
                .expect("reg");
            let r_prod64 = b
                .reg("r_prod64", &prod64, Word::from_u64(0, 64), None)
                .expect("reg");
            let r_shl = b
                .reg("r_shl", &shl, Word::from_u64(0, 128), None)
                .expect("reg");
            let r_ashr = b
                .reg("r_ashr", &ashr, Word::from_u64(0, 128), None)
                .expect("reg");
            let r_neg = b
                .reg("r_neg", &neg, Word::from_u64(0, 128), None)
                .expect("reg");
            let r_abs = b
                .reg("r_abs", &abs, Word::from_u64(0, 128), None)
                .expect("reg");
            let r_lt = b.reg("r_lt", &lt, Word::from_u64(0, 1), None).expect("reg");
            let r_ltu = b
                .reg("r_ltu", &ltu, Word::from_u64(0, 1), None)
                .expect("reg");
            let r_eq = b.reg("r_eq", &eq, Word::from_u64(0, 1), None).expect("reg");
            let r_mux = b
                .reg("r_mux", &mux, Word::from_u64(0, 128), None)
                .expect("reg");
            let r_sext = b
                .reg("r_sext", &sext, Word::from_u64(0, 64), None)
                .expect("reg");
            let r_zext = b
                .reg("r_zext", &zext, Word::from_u64(0, 64), None)
                .expect("reg");
            let r_sl = b
                .reg("r_sl", &sl, Word::from_u64(0, 64), None)
                .expect("reg");
            let r_rom = b
                .reg("r_rom", &rom, Word::from_u64(0, 8), None)
                .expect("reg");
            let r_and = b
                .reg("r_and", &and, Word::from_u64(0, 128), None)
                .expect("reg");
            let r_or = b
                .reg("r_or", &or, Word::from_u64(0, 128), None)
                .expect("reg");
            let r_xor = b
                .reg("r_xor", &xor, Word::from_u64(0, 128), None)
                .expect("reg");
            let r_not = b
                .reg("r_not", &not, Word::from_u64(0, 128), None)
                .expect("reg");
            let r_shr = b
                .reg("r_shr", &shr, Word::from_u64(0, 128), None)
                .expect("reg");
            let r_mul_s = b
                .reg("r_mul_s", &mul_s, Word::from_u64(0, 128), None)
                .expect("reg");
            let r_mul_s64 = b
                .reg("r_mul_s64", &mul_s64, Word::from_u64(0, 64), None)
                .expect("reg");

            let ra = b
                .reg("ra", &sum, Word::from_u64(0, 128), None)
                .expect("reg");
            let re = b
                .reg("re", &sum32, Word::from_u64(0, 32), Some(&en))
                .expect("reg");

            let s_rdata = s.rdata();
            let s_mbrd = s.mbist_rdata();
            let f_ov = f.out_valid();
            let f_od = f.out_data();
            let child_acc = u.out("acc").expect("child acc");
            let drivers = [
                &r_sum, &r_diff, &r_prod, &r_prod64, &r_shl, &r_ashr, &r_neg, &r_abs, &r_lt,
                &r_ltu, &r_eq, &r_mux, &r_sext, &r_zext, &r_sl, &r_rom, &s_rdata, &s_mbrd, &f_ov,
                &f_od, &child_acc, &ra, &re, &r_and, &r_or, &r_xor, &r_not, &r_shr, &r_mul_s,
                &r_mul_s64,
            ];
            for ((n, o), d) in oid.iter().zip(drivers) {
                b.drive_output(*o, d)
                    .unwrap_or_else(|e| panic!("drive {n}: {e}"));
            }
        }
        ctx
    }

    /// Run the kitchen-sink design on the JIT, the interpreter, and `Auto`
    /// in lockstep over identical randomized inputs (including a reset
    /// phase) and require bit-identical outputs every cycle. Also pins the
    /// backend selection: `Jit`/`Interp` report what they were given, and
    /// `Auto` must actually engage the JIT (not silently fall back).
    #[cfg(feature = "jit")]
    #[test]
    fn jit_matches_interp_differential() {
        fn drive(sim: &mut CycleSim, wa: &Word, wc: &Word, inputs: &[(&str, u64)]) {
            sim.set_input("a", wa).expect("a");
            sim.set_input("c", wc).expect("c");
            for (n, v) in inputs {
                sim.set_input_u64(n, *v).expect("input");
            }
            sim.step();
        }

        let ctx = kitchen_sink();
        let mut jp = CycleSim::new_with_backend(&ctx, "ks_top", SimBackend::Jit).expect("jit sim");
        let mut ip =
            CycleSim::new_with_backend(&ctx, "ks_top", SimBackend::Interp).expect("interp sim");
        let mut ap =
            CycleSim::new_with_backend(&ctx, "ks_top", SimBackend::Auto).expect("auto sim");
        assert_eq!(jp.backend(), SimBackend::Jit);
        assert_eq!(ip.backend(), SimBackend::Interp);
        assert_eq!(ap.backend(), SimBackend::Jit, "Auto must engage the JIT");
        assert_eq!(jp.backend_name(), "jit");

        const OUTS: [&str; 30] = [
            "o_sum",
            "o_diff",
            "o_prod",
            "o_prod64",
            "o_shl",
            "o_ashr",
            "o_neg",
            "o_abs",
            "o_lt",
            "o_ltu",
            "o_eq",
            "o_mux",
            "o_sext",
            "o_zext",
            "o_slice",
            "o_rom",
            "o_rdata",
            "o_mbrd",
            "o_fv",
            "o_fd",
            "o_child",
            "o_ra",
            "o_re",
            "o_and",
            "o_or",
            "o_xor",
            "o_not",
            "o_shr",
            "o_mul_s",
            "o_mul_s64",
        ];

        let mut rng = XorShift64::new(0x0000_C0FF_EE00_D00D);
        for cyc in 0..600u64 {
            let rst = if cyc < 6 { 0u64 } else { 1u64 };
            let mut wa = Word::new(128);
            wa.chunks[0] = rng.next_u64();
            wa.chunks[1] = rng.next_u64();
            let mut wc = Word::new(128);
            wc.chunks[0] = rng.next_u64();
            wc.chunks[1] = rng.next_u64();
            let inputs = [
                ("rst_n", rst),
                ("amt", rng.next_u64() & 0xFF),
                ("sel", rng.next_u64() & 1),
                ("en", rng.next_u64() & 1),
                ("in_valid", rng.next_u64() & 1),
                ("out_ready", rng.next_u64() & 1),
                ("fdata", rng.next_u64() & 0xFFFF),
                ("wren", rng.next_u64() & 1),
                ("waddr", rng.next_u64() & 0xF),
                ("wdata", rng.next_u64() & 0xFFFF),
                ("ren", rng.next_u64() & 1),
                ("raddr", rng.next_u64() & 0xF),
                ("mb_en", rng.next_u64() & 1),
                ("mb_wen", rng.next_u64() & 1),
                ("mb_waddr", rng.next_u64() & 0xF),
                ("mb_wdata", rng.next_u64() & 0xFFFF),
                ("mb_raddr", rng.next_u64() & 0xF),
                ("ridx", rng.next_u64() & 0xF),
            ];
            drive(&mut jp, &wa, &wc, &inputs);
            drive(&mut ip, &wa, &wc, &inputs);
            drive(&mut ap, &wa, &wc, &inputs);
            for name in OUTS {
                let wj = jp.output(name).expect(name);
                let wi = ip.output(name).expect(name);
                let wau = ap.output(name).expect(name);
                assert_eq!(wj, wi, "cycle {cyc}: {name} jit != interp");
                assert_eq!(wj, wau, "cycle {cyc}: {name} jit != auto");
            }
        }
    }
}
