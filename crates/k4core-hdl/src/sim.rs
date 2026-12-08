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
//! positive edge. All module structure (node lists, topological orders,
//! instance links) is resolved once at construction, so the hot path only
//! touches precomputed vectors.

use crate::ir::{
    Context, Node, Op, Src, SIG_FIFO_IN_READY, SIG_FIFO_OUT_DATA, SIG_FIFO_OUT_VALID, SIG_OUT,
    SIG_SRAM_MBIST_RDATA, SIG_SRAM_RDATA_COMB,
};
use crate::word::{chunks_for, width_mask, Word};
use anyhow::{bail, Result};
use std::collections::BTreeMap;

/// Per-node SRAM state (dense: empty for non-SRAM nodes).
#[derive(Debug, Default)]
struct SramState {
    mem: Vec<Vec<u64>>,
    rdata: Vec<u64>,
}

/// Per-node FIFO state (dense: empty for non-FIFO nodes).
#[derive(Debug, Default)]
struct FifoState {
    q: Vec<Vec<u64>>,
    /// Wire snapshots resolved during the combinational phase.
    in_valid: bool,
    in_data: Vec<u64>,
    out_ready: bool,
}

/// Edge actions resolved from the pre-edge state (dense per node).
#[derive(Debug, Clone)]
struct EdgePlan {
    /// New value for Reg nodes (None = hold); applied unless in reset.
    reg_new: Vec<Option<Vec<u64>>>,
    /// (ren, raddr, wen, waddr, wdata) for SRAM nodes.
    sram_act: Vec<(bool, u64, bool, u64, Vec<u64>)>,
    /// (pop, push, data) for FIFO nodes.
    fifo_act: Vec<(bool, bool, Vec<u64>)>,
}

/// How an instance's `rst_n` input is driven.
#[derive(Debug, Clone, Copy)]
enum RstDrive {
    /// No reset port (pure-comb module): never in reset.
    None,
    /// Top instance: from the simulator's primary inputs (port id).
    Top(u32),
    /// Child instance: driven by a parent's combinational logic.
    Parent { pinst: usize, pnode: u32, port: u32 },
}

/// One module instance (structure precomputed, state dense per node).
#[derive(Debug)]
struct Inst {
    /// Topological node order for this module.
    order: Vec<u32>,
    /// Cloned nodes (hot path never touches the `Context`).
    nodes: Vec<Node>,
    /// Per child input port id: (parent instance, parent node) that drives it
    /// (unused for the top instance).
    port_src: Vec<(usize, usize)>,
    /// Combinational outputs per node.
    comb: Vec<Vec<u64>>,
    /// Register values per node (Reg nodes only; empty otherwise).
    regs: Vec<Vec<u64>>,
    /// Reset values per node (parallel to `regs`).
    resets: Vec<Vec<u64>>,
    srams: Vec<SramState>,
    fifos: Vec<FifoState>,
    /// For Instance nodes: index of the child instance.
    inst_child: Vec<Option<usize>>,
    /// For Instance nodes: the child's output drivers (child coordinates).
    child_out_drivers: Vec<Vec<Src>>,
    /// For Instance nodes: driving values, indexed by child input port id.
    child_drv: Vec<Vec<Vec<u64>>>,
    /// For Instance nodes: resolved (port id, src) connections.
    child_conns: Vec<Vec<(u32, Src)>>,
    rst: RstDrive,
}

/// Cycle-accurate simulator over a built [`Context`].
pub struct CycleSim {
    top: String,
    insts: Vec<Inst>,
    top_idx: usize,
    /// Top primary input chunks, indexed by port id.
    top_inputs: Vec<Vec<u64>>,
    top_input_names: Vec<String>,
    top_input_idx: BTreeMap<String, u32>,
    top_input_widths: Vec<u32>,
    top_output_names: Vec<String>,
    top_out_idx: BTreeMap<String, u32>,
    top_out_drivers: Vec<Src>,
    top_out_widths: Vec<u32>,
}

impl CycleSim {
    /// Build a simulator for the given top module. The context must pass
    /// [`Context::check`].
    pub fn new(ctx: &Context, top: &str) -> Result<Self> {
        ctx.check()?;
        let top_mod = ctx.require(top)?;
        let mut insts = Vec::new();
        let top_idx = build_inst(ctx, top, None, &mut insts)?;

        let mut top_inputs = Vec::new();
        let mut top_input_names = Vec::new();
        let mut top_input_idx = BTreeMap::new();
        let mut top_input_widths = Vec::new();
        for (i, p) in top_mod.inputs.iter().enumerate() {
            top_inputs.push(vec![0; chunks_for(p.width)]);
            top_input_names.push(p.name.clone());
            top_input_idx.insert(p.name.clone(), i as u32);
            top_input_widths.push(p.width);
        }
        let mut top_output_names = Vec::new();
        let mut top_out_idx = BTreeMap::new();
        let mut top_out_drivers = Vec::new();
        let mut top_out_widths = Vec::new();
        for (i, p) in top_mod.outputs.iter().enumerate() {
            top_output_names.push(p.name.clone());
            top_out_idx.insert(p.name.clone(), i as u32);
            top_out_drivers.push(*top_mod.output_driver(i as u32));
            top_out_widths.push(p.width);
        }

        Ok(CycleSim {
            top: top.into(),
            insts,
            top_idx,
            top_inputs,
            top_input_names,
            top_input_idx,
            top_input_widths,
            top_output_names,
            top_out_idx,
            top_out_drivers,
            top_out_widths,
        })
    }

    pub fn top(&self) -> &str {
        &self.top
    }

    /// Top input ports as (name, width).
    pub fn input_ports(&self) -> Vec<(String, u32)> {
        self.top_input_widths
            .iter()
            .enumerate()
            .map(|(i, w)| (self.top_input_names[i].clone(), *w))
            .collect()
    }

    /// Top output ports as (name, width).
    pub fn output_ports(&self) -> Vec<(String, u32)> {
        self.top_out_widths
            .iter()
            .enumerate()
            .map(|(i, w)| (self.top_output_names[i].clone(), *w))
            .collect()
    }

    /// Set a top primary input (truncated / zero-extended to the port width).
    pub fn set_input(&mut self, name: &str, value: &Word) -> Result<()> {
        let i = *self
            .top_input_idx
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("no top input `{name}`"))?;
        let entry = &mut self.top_inputs[i as usize];
        for c in entry.iter_mut() {
            *c = 0;
        }
        let n = entry.len().min(value.chunks.len());
        entry[..n].copy_from_slice(&value.chunks[..n]);
        Ok(())
    }

    /// Set a top primary input from a u64 (masked to the port width).
    pub fn set_input_u64(&mut self, name: &str, value: u64) -> Result<()> {
        let i = *self
            .top_input_idx
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("no top input `{name}`"))?;
        let entry = &mut self.top_inputs[i as usize];
        entry[0] = value & width_mask(self.top_input_widths[i as usize]);
        for c in entry[1..].iter_mut() {
            *c = 0;
        }
        Ok(())
    }

    /// Read a top output (registered, full width). `None` for unknown names.
    pub fn output(&self, name: &str) -> Option<Word> {
        let i = *self.top_out_idx.get(name)? as usize;
        let chunks = self.sig_full(self.top_idx, &self.top_out_drivers[i]);
        Some(Word {
            chunks,
            width: self.top_out_widths[i],
        })
    }

    /// Advance one clock cycle (see the module docs for the phase order).
    pub fn step(&mut self) {
        self.eval_comb(self.top_idx);
        if self.apply_reset() {
            self.eval_comb(self.top_idx);
        }
        self.edge();
    }

    // ---- internals ----

    /// Evaluate the combinational network of one instance (and its children).
    fn eval_comb(&mut self, inst: usize) {
        let order = self.insts[inst].order.clone();
        for node_id in order {
            match &self.insts[inst].nodes[node_id as usize] {
                Node::Op {
                    op, width, inputs, ..
                } => {
                    let op = *op;
                    let width = *width;
                    let inputs: Vec<Src> = inputs.clone();
                    let ins: Vec<Vec<u64>> = inputs.iter().map(|s| self.slice(inst, *s)).collect();
                    let out = &mut self.insts[inst].comb[node_id as usize];
                    eval_op(op, width, out, &ins);
                }
                Node::Const { value, .. } => {
                    let value = value.clone();
                    let out = &mut self.insts[inst].comb[node_id as usize];
                    let n = out.len().min(value.chunks.len());
                    out[..n].copy_from_slice(&value.chunks[..n]);
                }
                Node::Rom { data, index, .. } => {
                    // Combinational: mem-less lookup, evaluated in topo order
                    // (the index is settled before this node).
                    let index = *index;
                    let idx = self.slice(inst, index).first().copied().unwrap_or(0);
                    let entry = data.get(idx as usize).copied().unwrap_or(0);
                    let out = &mut self.insts[inst].comb[node_id as usize];
                    for c in out.iter_mut() {
                        *c = 0;
                    }
                    if !out.is_empty() {
                        out[0] = entry;
                    }
                }
                Node::StreamFifo { wires, .. } => {
                    let wires = *wires;
                    let in_valid = self
                        .slice(inst, wires.in_valid)
                        .first()
                        .copied()
                        .unwrap_or(0)
                        != 0;
                    let out_ready = self
                        .slice(inst, wires.out_ready)
                        .first()
                        .copied()
                        .unwrap_or(0)
                        != 0;
                    let in_data = self.slice(inst, wires.in_data);
                    let f = &mut self.insts[inst].fifos[node_id as usize];
                    f.in_valid = in_valid;
                    f.out_ready = out_ready;
                    f.in_data = in_data;
                }
                Node::Instance { .. } => {
                    let conns = self.insts[inst].child_conns[node_id as usize].clone();
                    let cinst = match self.insts[inst].inst_child[node_id as usize] {
                        Some(c) => c,
                        // unreachable for a checked context
                        None => return,
                    };
                    for (pid, src) in &conns {
                        let val = self.slice(inst, *src);
                        self.insts[inst].child_drv[node_id as usize][*pid as usize] = val;
                    }
                    self.eval_comb(cinst);
                }
                Node::Reg { .. } | Node::Sram1Rw { .. } => {}
            }
        }
    }

    /// Apply async reset to every instance whose `rst_n` is low.
    /// Returns true if any state was cleared (the comb network must settle again).
    fn apply_reset(&mut self) -> bool {
        let mut any = false;
        for inst in 0..self.insts.len() {
            if !self.rst_level(inst) {
                any = true;
                let i = &mut self.insts[inst];
                for node_id in 0..i.nodes.len() {
                    if !i.resets[node_id].is_empty() {
                        i.regs[node_id].clone_from(&i.resets[node_id]);
                    }
                    if !i.srams[node_id].rdata.is_empty() {
                        i.srams[node_id].rdata.fill(0);
                    }
                    if !i.fifos[node_id].q.is_empty() {
                        i.fifos[node_id].q.clear();
                    }
                }
            }
        }
        any
    }

    /// Apply the clock edge to every instance.
    ///
    /// Two-phase: all edge actions are resolved from the pre-edge state first
    /// (like the concurrent `always_ff` evaluation in RTL), then applied.
    /// This keeps register updates atomic across nodes and instances.
    fn edge(&mut self) {
        let mut plans: Vec<EdgePlan> = Vec::with_capacity(self.insts.len());
        for inst in 0..self.insts.len() {
            plans.push(self.plan_edge(inst));
        }
        for (inst, plan) in (0..self.insts.len()).zip(plans.iter()) {
            self.apply_edge(inst, plan.clone());
        }
    }

    /// Resolve every edge action for one instance from the pre-edge state.
    fn plan_edge(&self, inst: usize) -> EdgePlan {
        let n = self.insts[inst].nodes.len();
        let mut plan = EdgePlan {
            reg_new: vec![None; n],
            sram_act: vec![(false, 0, false, 0, Vec::new()); n],
            fifo_act: vec![(false, false, Vec::new()); n],
        };
        for node_id in 0..n as u32 {
            match &self.insts[inst].nodes[node_id as usize] {
                Node::Reg { input, enable, .. } => {
                    let en = match *enable {
                        Some(e) => self.slice(inst, e).first().copied().unwrap_or(0) != 0,
                        None => true,
                    };
                    if en {
                        let input = *input;
                        plan.reg_new[node_id as usize] = Some(self.slice(inst, input));
                    }
                }
                Node::Sram1Rw { wires, .. } => {
                    let wires = *wires;
                    let wen = self.slice(inst, wires.wen).first().copied().unwrap_or(0) != 0;
                    let ren = self.slice(inst, wires.ren).first().copied().unwrap_or(0) != 0;
                    let mbist_en = self
                        .slice(inst, wires.mbist_en)
                        .first()
                        .copied()
                        .unwrap_or(0)
                        != 0;
                    let act = if mbist_en {
                        (
                            true,
                            self.addr_of(inst, wires.mbist_raddr),
                            self.slice(inst, wires.mbist_wen)
                                .first()
                                .copied()
                                .unwrap_or(0)
                                != 0,
                            self.addr_of(inst, wires.mbist_waddr),
                            self.slice(inst, wires.mbist_wdata),
                        )
                    } else {
                        (
                            ren,
                            self.addr_of(inst, wires.raddr),
                            wen,
                            self.addr_of(inst, wires.waddr),
                            self.slice(inst, wires.wdata),
                        )
                    };
                    plan.sram_act[node_id as usize] = act;
                }
                Node::StreamFifo { depth, .. } => {
                    let depth = *depth;
                    let f = &self.insts[inst].fifos[node_id as usize];
                    // in_ready is pre-edge occupancy (matches the RTL primitive)
                    let in_ready = f.q.len() < depth as usize;
                    let push = f.in_valid && in_ready;
                    let pop = !f.q.is_empty() && f.out_ready;
                    plan.fifo_act[node_id as usize] = (pop, push, f.in_data.clone());
                }
                Node::Op { .. } | Node::Const { .. } | Node::Rom { .. } | Node::Instance { .. } => {
                }
            }
        }
        plan
    }

    /// Apply a resolved edge plan to one instance.
    fn apply_edge(&mut self, inst: usize, plan: EdgePlan) {
        let rst = self.rst_level(inst);
        let i = &mut self.insts[inst];
        for node_id in 0..i.nodes.len() as u32 {
            match &i.nodes[node_id as usize] {
                Node::Reg { .. } => {
                    if !rst {
                        i.regs[node_id as usize].clone_from(&i.resets[node_id as usize]);
                    } else if let Some(v) = &plan.reg_new[node_id as usize] {
                        i.regs[node_id as usize].clone_from(v);
                    }
                }
                Node::Sram1Rw { cols, .. } => {
                    let cols = *cols;
                    let (ren_e, raddr, wen_e, waddr, wdata) =
                        plan.sram_act[node_id as usize].clone();
                    let s = &mut i.srams[node_id as usize];
                    if !rst {
                        s.rdata.fill(0);
                    } else {
                        // read (old value) before write
                        if ren_e {
                            s.rdata.clone_from(&s.mem[raddr as usize]);
                        }
                        if wen_e {
                            s.mem[waddr as usize] = truncate(wdata, cols);
                        }
                    }
                }
                Node::StreamFifo { .. } => {
                    let (pop, push, data) = plan.fifo_act[node_id as usize].clone();
                    let f = &mut i.fifos[node_id as usize];
                    if !rst {
                        f.q.clear();
                    } else {
                        if pop {
                            f.q.remove(0);
                        }
                        if push {
                            f.q.push(data);
                        }
                    }
                }
                Node::Op { .. } | Node::Const { .. } | Node::Rom { .. } | Node::Instance { .. } => {
                }
            }
        }
    }

    fn rst_level(&self, inst: usize) -> bool {
        match self.insts[inst].rst {
            RstDrive::None => true,
            RstDrive::Top(id) => self.top_inputs[id as usize].first().copied().unwrap_or(0) != 0,
            RstDrive::Parent { pinst, pnode, port } => {
                self.insts[pinst].child_drv[pnode as usize]
                    .get(port as usize)
                    .and_then(|v| v.first())
                    .copied()
                    .unwrap_or(0)
                    != 0
            }
        }
    }

    /// Full-width value of a signal (no slice).
    fn sig_full(&self, inst: usize, src: &Src) -> Vec<u64> {
        match src {
            Src::Port { id, .. } => {
                if inst == self.top_idx {
                    self.top_inputs[*id as usize].clone()
                } else {
                    let (pinst, pnode) = self.insts[inst].port_src[*id as usize];
                    self.insts[pinst].child_drv[pnode][*id as usize].clone()
                }
            }
            Src::Node { id, sig, .. } => self.node_sig_full(inst, *id, *sig),
        }
    }

    fn node_sig_full(&self, inst: usize, node: u32, sig: u32) -> Vec<u64> {
        let i = &self.insts[inst];
        match &i.nodes[node as usize] {
            Node::Op { .. } | Node::Const { .. } | Node::Rom { .. } => {
                i.comb[node as usize].clone()
            }
            Node::Reg { .. } => i.regs[node as usize].clone(),
            Node::Sram1Rw { wires, .. } => {
                let s = &i.srams[node as usize];
                match sig {
                    SIG_OUT | SIG_SRAM_MBIST_RDATA => s.rdata.clone(),
                    // Zero-latency read of the (pre-edge) memory contents.
                    // The caller must keep `raddr` within range, exactly like
                    // the registered read.
                    SIG_SRAM_RDATA_COMB => {
                        let addr = self.addr_of(inst, wires.raddr) as usize;
                        s.mem.get(addr).cloned().unwrap_or_default()
                    }
                    _ => Vec::new(),
                }
            }
            Node::StreamFifo { depth, width, .. } => {
                let f = &i.fifos[node as usize];
                match sig {
                    SIG_FIFO_IN_READY => vec![u64::from(f.q.len() < *depth as usize)],
                    SIG_FIFO_OUT_VALID => vec![u64::from(!f.q.is_empty())],
                    SIG_FIFO_OUT_DATA => {
                        f.q.first()
                            .cloned()
                            .unwrap_or_else(|| vec![0; chunks_for(*width)])
                    }
                    _ => Vec::new(),
                }
            }
            Node::Instance { .. } => {
                let cinst = match i.inst_child[node as usize] {
                    Some(c) => c,
                    // unreachable for a checked context
                    None => return Vec::new(),
                };
                let drivers = &i.child_out_drivers[node as usize];
                let driver = &drivers[sig as usize];
                self.sig_full(cinst, driver)
            }
        }
    }

    /// Sliced value of a Src.
    fn slice(&self, inst: usize, src: Src) -> Vec<u64> {
        let full = self.sig_full(inst, &src);
        slice_chunks(&full, src.lo(), src.hi())
    }

    fn addr_of(&self, inst: usize, src: Src) -> u64 {
        self.slice(inst, src).first().copied().unwrap_or(0)
    }
}

/// Build the instance tree for `module` (recursively), appending to `insts`.
/// The instance's own slot is reserved up front so that child instances can
/// reference their parent by index while recursion is in flight.
fn build_inst(
    ctx: &Context,
    module: &str,
    parent: Option<(usize, u32)>,
    insts: &mut Vec<Inst>,
) -> Result<usize> {
    let m = ctx.require(module)?;
    let mut mm = m.clone();
    let order = mm.node_order()?.to_vec();
    let n = m.nodes.len();

    let here = insts.len();
    insts.push(Inst {
        order: Vec::new(),
        nodes: Vec::new(),
        port_src: Vec::new(),
        comb: Vec::new(),
        regs: Vec::new(),
        resets: Vec::new(),
        srams: Vec::new(),
        fifos: Vec::new(),
        inst_child: Vec::new(),
        child_out_drivers: Vec::new(),
        child_drv: Vec::new(),
        child_conns: Vec::new(),
        rst: RstDrive::None,
    });

    let mut inst = Inst {
        order,
        nodes: m.nodes.clone(),
        port_src: vec![(usize::MAX, usize::MAX); m.inputs.len()],
        comb: Vec::with_capacity(n),
        regs: Vec::with_capacity(n),
        resets: Vec::with_capacity(n),
        srams: Vec::with_capacity(n),
        fifos: Vec::with_capacity(n),
        inst_child: Vec::with_capacity(n),
        child_out_drivers: Vec::with_capacity(n),
        child_drv: Vec::with_capacity(n),
        child_conns: Vec::with_capacity(n),
        rst: RstDrive::None,
    };

    for (node_id, node) in m.nodes.iter().enumerate() {
        let w = node.width();
        inst.comb.push(vec![0; chunks_for(w.max(1))]);
        inst.regs.push(match node {
            Node::Reg { reset, .. } => reset.chunks.clone(),
            _ => Vec::new(),
        });
        inst.resets.push(match node {
            Node::Reg { reset, .. } => reset.chunks.clone(),
            _ => Vec::new(),
        });
        inst.srams.push(match node {
            Node::Sram1Rw { rows, cols, .. } => SramState {
                mem: vec![vec![0; chunks_for(*cols)]; *rows as usize],
                rdata: vec![0; chunks_for(*cols)],
            },
            _ => SramState::default(),
        });
        inst.fifos.push(match node {
            Node::StreamFifo { width, .. } => FifoState {
                q: Vec::new(),
                in_valid: false,
                in_data: vec![0; chunks_for(*width)],
                out_ready: false,
            },
            _ => FifoState::default(),
        });
        match node {
            Node::Instance { child, conns, .. } => {
                let cm = ctx.require(child)?;
                let cinst = build_inst(ctx, child, Some((here, node_id as u32)), insts)?;
                inst.inst_child.push(Some(cinst));
                inst.child_out_drivers.push(cm.out_driver_vec().to_vec());
                let mut drv = Vec::with_capacity(cm.inputs.len());
                for p in &cm.inputs {
                    drv.push(vec![0; chunks_for(p.width)]);
                }
                inst.child_drv.push(drv);
                let mut resolved = Vec::with_capacity(conns.len());
                for (port, src) in conns {
                    let pid = match cm.input_id(port) {
                        Some(id) => id,
                        None => bail!("child `{child}` has no input port `{port}`"),
                    };
                    resolved.push((pid, *src));
                }
                inst.child_conns.push(resolved);
            }
            _ => {
                inst.inst_child.push(None);
                inst.child_out_drivers.push(Vec::new());
                inst.child_drv.push(Vec::new());
                inst.child_conns.push(Vec::new());
            }
        }
    }

    if let Some((pinst, pnode)) = parent {
        for ps in inst.port_src.iter_mut() {
            *ps = (pinst, pnode as usize);
        }
    }

    inst.rst = match (parent, m.input_id("rst_n")) {
        (None, Some(id)) => RstDrive::Top(id),
        (None, None) => RstDrive::None,
        (Some((pinst, pnode)), Some(port)) => RstDrive::Parent { pinst, pnode, port },
        (Some(_), None) => RstDrive::None,
    };

    insts[here] = inst;
    Ok(here)
}

fn truncate(mut v: Vec<u64>, width: u32) -> Vec<u64> {
    let n = chunks_for(width);
    if v.len() < n {
        v.resize(n, 0);
    }
    let rem = width % 64;
    if rem != 0 {
        v[n - 1] &= (1u64 << rem) - 1;
    }
    v
}

/// Extract bits `[lo, hi)` (hi exclusive) from a chunk vector.
fn slice_chunks(full: &[u64], lo: u32, hi: u32) -> Vec<u64> {
    let width = hi.saturating_sub(lo);
    let n = chunks_for(width.max(1));
    let mut out = vec![0u64; n];
    if full.is_empty() || width == 0 {
        return out;
    }
    for k in 0..n as u32 {
        let s0 = lo + k * 64;
        let c0 = (s0 / 64) as usize;
        let b0 = s0 % 64;
        let mut v = full.get(c0).copied().unwrap_or(0) >> b0;
        if b0 != 0 {
            v |= full.get(c0 + 1).copied().unwrap_or(0) << (64 - b0);
        }
        let remain = width - k * 64;
        if remain < 64 {
            v &= width_mask(remain);
        }
        out[k as usize] = v;
    }
    out
}

// ---- op evaluation (in place; only `mul` allocates scratch products) ----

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

fn magnitude(v: &[u64], width: u32) -> (Vec<u64>, bool) {
    if signed_negative(v, width) {
        let mut m = v.to_vec();
        negate_inplace(&mut m, width);
        (m, true)
    } else {
        (v.to_vec(), false)
    }
}

fn mul(out: &mut [u64], a: &[u64], b: &[u64], width: u32, signed: bool) {
    let (mag_a, a_neg) = if signed {
        magnitude(a, width)
    } else {
        (a.to_vec(), false)
    };
    let (mag_b, b_neg) = if signed {
        magnitude(b, width)
    } else {
        (b.to_vec(), false)
    };
    let mut acc = vec![0u128; mag_a.len() + mag_b.len()];
    for (i, &av) in mag_a.iter().enumerate() {
        if av == 0 {
            continue;
        }
        for (j, &bv) in mag_b.iter().enumerate() {
            if bv != 0 {
                acc[i + j] += (av as u128) * (bv as u128);
            }
        }
    }
    for i in 0..acc.len().saturating_sub(1) {
        acc[i + 1] += acc[i] >> 64;
        acc[i] &= u64::MAX as u128;
    }
    let mut prod = vec![0u64; chunks_for(width)];
    for (i, c) in acc.iter().enumerate().take(prod.len()) {
        prod[i] = *c as u64;
    }
    if (a_neg ^ b_neg) && prod.iter().any(|&c| c != 0) {
        negate_inplace(&mut prod, width);
    }
    out.copy_from_slice(&prod);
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

fn eval_op(op: Op, width: u32, out: &mut [u64], ins: &[Vec<u64>]) {
    let w = width;
    match op {
        Op::Add { .. } => add_sub(out, &ins[0], &ins[1], w, false),
        Op::Sub { .. } => add_sub(out, &ins[0], &ins[1], w, true),
        Op::Mul { signed } => mul(out, &ins[0], &ins[1], w, signed),
        Op::And => binwise(out, &ins[0], &ins[1], w, |x, y| x & y),
        Op::Or => binwise(out, &ins[0], &ins[1], w, |x, y| x | y),
        Op::Xor => binwise(out, &ins[0], &ins[1], w, |x, y| x ^ y),
        Op::Not => {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = !ins[0].get(i).copied().unwrap_or(0);
            }
            mask_top(out, w);
        }
        Op::Mux => {
            let sel = ins[0].first().copied().unwrap_or(0) & 1;
            let src = if sel != 0 { &ins[1] } else { &ins[2] };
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
            out[0] = u64::from(cmp_lt(&ins[0], &ins[1], ow, signed));
        }
        Op::Shl => shift_logical(out, &ins[0], w, ins[1].first().copied().unwrap_or(0), true),
        Op::Shr => shift_logical(out, &ins[0], w, ins[1].first().copied().unwrap_or(0), false),
        Op::Ashr => shift_arith(out, &ins[0], w, ins[1].first().copied().unwrap_or(0)),
        Op::SignExt { from } => {
            let neg = signed_negative(&ins[0], from);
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
            out.copy_from_slice(&slice_chunks(&ins[0], lo, hi));
        }
        Op::Neg => {
            out.copy_from_slice(&ins[0]);
            if out.len() > ins[0].len() {
                for c in out[ins[0].len()..].iter_mut() {
                    *c = 0;
                }
            }
            negate_inplace(out, w);
        }
        Op::Abs => {
            if signed_negative(&ins[0], w) {
                out.copy_from_slice(&ins[0]);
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
}
