//! Hardware DAG IR: `Context` of `Module`s, `Node`s, and `Src` references.
//!
//! Word-level (bus-width) netlist. Both backends (`emit_sv`, `CycleSim`)
//! consume this IR — there is exactly one description of the hardware.
//!
//! Conventions (enforced by the builder):
//! - All slices/widths are exact; ops check operand widths.
//! - Registered module boundaries: every output port is driven by a `Reg`,
//!   a `Sram1Rw` rdata, or a `StreamFifo` output signal.
//! - Modules with a `clk` port also have `rst_n` (active-low, async).
//! - `Sram1Rw`: 1-cycle registered read; MBIST hooks override the normal
//!   ports when `mbist_en` (see `k4core_sram_1rw` primitive).
//! - `StreamFifo`: valid/ready handshake, power-of-two depth.

use anyhow::{Result, anyhow, bail, ensure};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::word::Word;

/// A named, width-carrying reference to a signal.
///
/// `hi` is exclusive. For `Node`, `sig` selects the signal:
/// - `SIG_OUT` (0): the primary output of an Op/Reg/Const node, the rdata of
///   an Sram1Rw, or (for an Instance) the child's output port at that index.
/// - `SIG_FIFO_IN_READY` (1), `SIG_FIFO_OUT_VALID` (2), `SIG_FIFO_OUT_DATA` (3):
///   StreamFifo signals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Src {
    Port { id: u32, lo: u32, hi: u32 },
    Node { id: u32, sig: u32, lo: u32, hi: u32 },
}

pub const SIG_OUT: u32 = 0;
pub const SIG_FIFO_IN_READY: u32 = 1;
pub const SIG_FIFO_OUT_VALID: u32 = 2;
pub const SIG_FIFO_OUT_DATA: u32 = 3;
pub const SIG_SRAM_MBIST_RDATA: u32 = 4;
/// Combinational (zero-latency) read data of an `Sram1Rw` (`mem[raddr]`,
/// pre-write value). Not a registered boundary — never drive a port with it.
/// The array feed and the vector-pipe bank reads use it so the tile-cycle
/// formulas hold without a fill bubble.
pub const SIG_SRAM_RDATA_COMB: u32 = 5;

impl Src {
    pub fn width(self) -> u32 {
        match self {
            Src::Port { lo, hi, .. } | Src::Node { lo, hi, .. } => hi - lo,
        }
    }

    pub fn lo(self) -> u32 {
        match self {
            Src::Port { lo, .. } | Src::Node { lo, .. } => lo,
        }
    }

    pub fn hi(self) -> u32 {
        match self {
            Src::Port { hi, .. } | Src::Node { hi, .. } => hi,
        }
    }

    /// A 1-bit slice at `lo`.
    pub fn bit(self, lo: u32) -> Src {
        match self {
            Src::Port { id, .. } => Src::Port { id, lo, hi: lo + 1 },
            Src::Node { id, sig, .. } => Src::Node {
                id,
                sig,
                lo,
                hi: lo + 1,
            },
        }
    }
}

/// Combinational operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Add {
        signed: bool,
    },
    Sub {
        signed: bool,
    },
    Mul {
        signed: bool,
    },
    And,
    Or,
    Xor,
    Not,
    /// `sel ? a : b` — inputs `[sel(1), a, b]`.
    Mux,
    /// 1-bit output. `ow` is the (equal) operand width — the sign bit of a
    /// signed comparison lives at `ow - 1`, not at the 1-bit output width.
    Eq {
        ow: u32,
    },
    /// 1-bit output. `ow` is the (equal) operand width.
    Lt {
        signed: bool,
        ow: u32,
    },
    /// Logical (zero-fill) shifts; amount is the second input.
    Shl,
    Shr,
    /// Arithmetic (sign-fill) right shift; amount is the second input.
    Ashr,
    /// Sign-extend input (width `from`) to the node width.
    SignExt {
        from: u32,
    },
    /// Zero-extend input (width `from`) to the node width.
    ZeroExt {
        from: u32,
    },
    /// Extract input bits `[lo, hi)`.
    BitSlice {
        lo: u32,
        hi: u32,
    },
    Neg,
    /// `abs` via signed compare + negate.
    Abs,
}

/// Input wiring for an `Sram1Rw` node.
#[derive(Debug, Clone, Copy)]
pub struct SramWires {
    pub wen: Src,
    pub waddr: Src,
    pub wdata: Src,
    pub ren: Src,
    pub raddr: Src,
    pub mbist_en: Src,
    pub mbist_wen: Src,
    pub mbist_waddr: Src,
    pub mbist_wdata: Src,
    pub mbist_raddr: Src,
}

/// Input wiring for a `StreamFifo` node.
#[derive(Debug, Clone, Copy)]
pub struct FifoWires {
    pub in_valid: Src,
    pub in_data: Src,
    pub out_ready: Src,
}

/// One node in a module. Node id = index in `Module::nodes`.
#[derive(Debug, Clone)]
pub enum Node {
    Const {
        name: String,
        width: u32,
        value: Word,
    },
    Op {
        name: String,
        op: Op,
        width: u32,
        inputs: Vec<Src>,
    },
    Reg {
        name: String,
        width: u32,
        input: Src,
        reset: Word,
        enable: Option<Src>,
    },
    Sram1Rw {
        name: String,
        rows: u32,
        cols: u32,
        wires: SramWires,
    },
    StreamFifo {
        name: String,
        depth: u32,
        width: u32,
        wires: FifoWires,
    },
    Instance {
        name: String,
        child: String,
        /// (child input port name, driving src)
        conns: Vec<(String, Src)>,
    },
    /// A read-only lookup table: `data[index]` (combinational).
    ///
    /// `data.len()` must be `2^index.width()`; every entry is `width` bits
    /// (truncated). The SV emitter inlines it as a `localparam` array
    /// constant, so a Rom is zero-cost in the DAG (one comb node) and a
    /// constant in the simulator.
    Rom {
        name: String,
        width: u32,
        data: Vec<u64>,
        index: Src,
    },
}

impl Node {
    pub fn name(&self) -> &str {
        match self {
            Node::Const { name, .. }
            | Node::Op { name, .. }
            | Node::Reg { name, .. }
            | Node::Sram1Rw { name, .. }
            | Node::StreamFifo { name, .. }
            | Node::Instance { name, .. }
            | Node::Rom { name, .. } => name,
        }
    }

    /// Output signal width (SIG_OUT).
    pub fn width(&self) -> u32 {
        match self {
            Node::Const { width, .. } | Node::Op { width, .. } | Node::Reg { width, .. } => *width,
            Node::Sram1Rw { cols, .. } => *cols,
            Node::StreamFifo { width, .. } => *width,
            Node::Rom { width, .. } => *width,
            Node::Instance { .. } => 0,
        }
    }

    /// Width of a named signal of this node (`SIG_FIFO_*` for FIFOs, 0 otherwise).
    pub fn sig_width(&self, sig: u32) -> u32 {
        match self {
            Node::Const { width, .. } | Node::Op { width, .. } | Node::Reg { width, .. } => {
                match sig {
                    SIG_OUT => *width,
                    _ => 0,
                }
            }
            Node::Sram1Rw { cols, .. } => match sig {
                SIG_OUT | SIG_SRAM_MBIST_RDATA | SIG_SRAM_RDATA_COMB => *cols,
                _ => 0,
            },
            Node::StreamFifo { width, .. } => match sig {
                SIG_FIFO_IN_READY | SIG_FIFO_OUT_VALID => 1,
                SIG_FIFO_OUT_DATA => *width,
                _ => 0,
            },
            Node::Rom { width, .. } => match sig {
                SIG_OUT => *width,
                _ => 0,
            },
            Node::Instance { .. } => 0,
        }
    }

    /// Combinational dependencies (for the topological sort).
    ///
    /// Only nodes whose values are read during the *combinational* phase
    /// count. Most Reg/SRAM/FIFO wires are sampled at the clock edge (after
    /// the network has settled) and their state outputs are leaves of the
    /// combinational DAG — counting them would report false loops for
    /// register/memory feedback (e.g. a drain RMW: `wdata = rdata + x`).
    /// Two exceptions, both read during the comb phase:
    /// - `Sram1Rw::raddr`: the zero-latency `rdata_comb` reads it on demand,
    ///   so consumers of `rdata_comb` must evaluate after the address is
    ///   settled. An `raddr` derived from `rdata_comb` is a genuine comb
    ///   loop (rejected); address feedback must use the registered `rdata`.
    /// - `StreamFifo` wires: the push/pop plan and the `in_data` snapshot
    ///   are resolved during the comb phase.
    pub fn dep_nodes(&self) -> Vec<u32> {
        let mut out = Vec::new();
        let mut push = |s: &Src| match s {
            Src::Node { id, .. } => out.push(*id),
            Src::Port { .. } => {}
        };
        match self {
            Node::Const { .. } => {}
            Node::Op { inputs, .. } => inputs.iter().for_each(push),
            Node::Reg { .. } => {}
            Node::Sram1Rw { wires, .. } => {
                push(&wires.raddr);
            }
            Node::StreamFifo { wires, .. } => {
                push(&wires.in_valid);
                push(&wires.in_data);
                push(&wires.out_ready);
            }
            Node::Rom { index, .. } => {
                // The comb read follows the index (like an Op input). Note the
                // registered `rdata` / `rdata_comb` outputs of a Sram1Rw still
                // count as state-derived leaves.
                push(index);
            }
            Node::Instance { conns, .. } => {
                for (_, s) in conns {
                    push(s);
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct Port {
    pub name: String,
    pub width: u32,
}

#[derive(Debug, Clone)]
pub struct Module {
    pub name: String,
    pub(crate) inputs: Vec<Port>,
    pub(crate) outputs: Vec<Port>,
    /// Driver for each output port (parallel to `outputs`).
    pub(crate) out_driver: Vec<Src>,
    pub nodes: Vec<Node>,
    pub(crate) names: HashSet<String>,
    pub(crate) in_idx: HashMap<String, u32>,
    pub(crate) out_idx: HashMap<String, u32>,
    pub(crate) node_idx: HashMap<String, u32>,
    /// Cached topological node order.
    pub(crate) node_order: Option<Vec<u32>>,
}

impl Module {
    pub(crate) fn new(name: &str) -> Self {
        Module {
            name: name.into(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            out_driver: Vec::new(),
            nodes: Vec::new(),
            names: HashSet::new(),
            in_idx: HashMap::new(),
            out_idx: HashMap::new(),
            node_idx: HashMap::new(),
            node_order: None,
        }
    }

    // ---- names ----

    /// SystemVerilog keywords that must never be used as signal names.
    /// The full list (structural + gate/primitive + type keywords): the
    /// gate keywords in particular (`and`, `or`, `not`, `xor`, `buf`, ...)
    /// are easy to collide with — an emitted `logic and;` is a syntax
    /// error, so the builder rejects the name instead of emitting broken
    /// RTL that only fails later at the Verilator lint gate.
    const SV_KEYWORDS: &'static [&'static str] = &[
        "accept_on",
        "alias",
        "always",
        "always_comb",
        "always_ff",
        "always_latch",
        "and",
        "assert",
        "assign",
        "assume",
        "automatic",
        "before",
        "begin",
        "bins",
        "binsof",
        "bit",
        "break",
        "buf",
        "bufif0",
        "bufif1",
        "byte",
        "case",
        "casex",
        "casez",
        "cell",
        "chandle",
        "class",
        "clocking",
        "cmos",
        "config",
        "const",
        "constraint",
        "context",
        "continue",
        "cover",
        "covergroup",
        "coverpoint",
        "cross",
        "deassign",
        "default",
        "defparam",
        "design",
        "disable",
        "dist",
        "do",
        "edge",
        "else",
        "end",
        "endcase",
        "endclass",
        "endclocking",
        "endconfig",
        "endfor",
        "endfunction",
        "endgenerate",
        "endgroup",
        "endinterface",
        "endmodule",
        "endpackage",
        "endprimitive",
        "endprogram",
        "endproperty",
        "endspecify",
        "endsequence",
        "endtable",
        "endtask",
        "endwhile",
        "enum",
        "event",
        "eventually",
        "expect",
        "export",
        "extends",
        "extern",
        "final",
        "first_match",
        "for",
        "force",
        "foreach",
        "forever",
        "fork",
        "forkjoin",
        "function",
        "generate",
        "genvar",
        "highz0",
        "highz1",
        "if",
        "iff",
        "ifnone",
        "ignore_bins",
        "implements",
        "import",
        "incdir",
        "include",
        "initial",
        "inout",
        "input",
        "inside",
        "instance",
        "int",
        "integer",
        "interface",
        "intersect",
        "join",
        "join_any",
        "join_none",
        "large",
        "let",
        "liblist",
        "library",
        "local",
        "localparam",
        "logic",
        "longint",
        "macromodule",
        "matches",
        "medium",
        "modport",
        "module",
        "nand",
        "negedge",
        "nexttime",
        "nmos",
        "nor",
        "not",
        "notif0",
        "notif1",
        "null",
        "or",
        "output",
        "packed",
        "parameter",
        "pmos",
        "posedge",
        "primitive",
        "priority",
        "program",
        "property",
        "protected",
        "pull0",
        "pull1",
        "pulldown",
        "pullup",
        "rand",
        "randc",
        "randcase",
        "randsequence",
        "rcmos",
        "real",
        "realtime",
        "ref",
        "reg",
        "release",
        "repeat",
        "restrict",
        "return",
        "rnmos",
        "rpmos",
        "rtran",
        "rtranif0",
        "rtranif1",
        "scalared",
        "sequence",
        "shortint",
        "shortreal",
        "signed",
        "small",
        "solve",
        "specify",
        "specparam",
        "static",
        "string",
        "strong",
        "strong0",
        "strong1",
        "struct",
        "super",
        "supply0",
        "supply1",
        "table",
        "tagged",
        "task",
        "this",
        "throughout",
        "time",
        "timeprecision",
        "timeunit",
        "tran",
        "tranif0",
        "tranif1",
        "tri",
        "tri0",
        "tri1",
        "triand",
        "trior",
        "trireg",
        "type",
        "typedef",
        "union",
        "unique",
        "unique0",
        "unsigned",
        "until",
        "until_with",
        "untyped",
        "uwire",
        "var",
        "vectored",
        "virtual",
        "void",
        "wait",
        "wait_order",
        "wand",
        "weak",
        "weak0",
        "weak1",
        "while",
        "wildcard",
        "wire",
        "within",
        "wor",
        "xnor",
        "xor",
    ];

    fn is_taken(&self, name: &str) -> bool {
        self.names.contains(name)
    }

    pub fn take_name(&mut self, name: &str) -> Result<()> {
        ensure!(
            Self::SV_KEYWORDS.iter().all(|k| *k != name),
            "module {}: `{name}` is a reserved SystemVerilog keyword",
            self.name
        );
        ensure!(
            !self.is_taken(name),
            "module {}: duplicate name `{name}`",
            self.name
        );
        self.names.insert(name.into());
        Ok(())
    }

    // ---- ports ----

    pub fn input_ports(&self) -> &[Port] {
        &self.inputs
    }

    pub fn output_ports(&self) -> &[Port] {
        &self.outputs
    }

    pub fn input_id(&self, name: &str) -> Option<u32> {
        self.in_idx.get(name).copied()
    }

    pub fn output_id(&self, name: &str) -> Option<u32> {
        self.out_idx.get(name).copied()
    }

    pub fn input_width(&self, id: u32) -> u32 {
        self.inputs[id as usize].width
    }

    pub fn output_width(&self, id: u32) -> u32 {
        self.outputs[id as usize].width
    }

    pub fn output_driver(&self, id: u32) -> &Src {
        &self.out_driver[id as usize]
    }

    /// Output drivers as a slice (checked access).
    pub fn out_driver_vec(&self) -> &[Src] {
        &self.out_driver
    }

    // ---- nodes ----

    pub fn node(&self, id: u32) -> &Node {
        &self.nodes[id as usize]
    }

    pub fn node_by_name(&self, name: &str) -> Option<u32> {
        self.node_idx.get(name).copied()
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Width of a Src (validates against the target signal).
    pub fn src_width(&self, src: &Src) -> u32 {
        src.width()
    }

    /// Full width of the signal a Src points into.
    pub fn src_signal_width(&self, src: &Src) -> u32 {
        match src {
            Src::Port { id, .. } => self.input_width(*id),
            Src::Node { id, sig, .. } => self.node(*id).sig_width(*sig),
        }
    }

    /// Topological order of nodes (Kahn). Cached.
    ///
    /// Instance nodes never order after other nodes' *instance* drivers:
    /// every signal crossing an instance boundary is state-derived
    /// (Reg/SRAM/FIFO) inside the child — `Context::check` enforces the
    /// registered-boundary rule on all module outputs — so reading a
    /// sibling instance's output does not require that instance's comb
    /// network to have settled in this pass. This is what makes registered
    /// inter-instance feedback (core <-> sequencer status/launch) legal.
    pub fn node_order(&mut self) -> Result<&Vec<u32>> {
        if self.node_order.is_none() {
            let n = self.nodes.len();
            let is_inst = |i: usize| matches!(self.nodes[i], Node::Instance { .. });
            let mut indeg = vec![0u32; n];
            let mut dependents: Vec<Vec<u32>> = vec![Vec::new(); n];
            for (i, node) in self.nodes.iter().enumerate() {
                let deps: BTreeSet<u32> = node
                    .dep_nodes()
                    .into_iter()
                    .filter(|&d| !is_inst(d as usize))
                    .collect();
                for d in deps {
                    ensure!(
                        (d as usize) < n,
                        "module {}: node `{}` references missing node {d}",
                        self.name,
                        node.name()
                    );
                    ensure!(
                        d as usize != i,
                        "module {}: node `{}` references itself",
                        self.name,
                        node.name()
                    );
                    dependents[d as usize].push(i as u32);
                    indeg[i] += 1;
                }
            }
            let mut queue: Vec<u32> = (0..n as u32).filter(|&i| indeg[i as usize] == 0).collect();
            let mut order = Vec::with_capacity(n);
            while let Some(id) = queue.pop() {
                order.push(id);
                for &dep in &dependents[id as usize] {
                    indeg[dep as usize] -= 1;
                    if indeg[dep as usize] == 0 {
                        queue.push(dep);
                    }
                }
            }
            ensure!(
                order.len() == n,
                "module {}: combinational loop detected",
                self.name
            );
            self.node_order = Some(order);
        }
        self.node_order.as_ref().ok_or_else(|| {
            anyhow!(
                "module {}: combinational loop or order not computed",
                self.name
            )
        })
    }
}

/// A collection of modules forming an acyclic instance hierarchy.
#[derive(Debug, Default, Clone)]
pub struct Context {
    modules: BTreeMap<String, Module>,
}

impl Context {
    pub fn new() -> Self {
        Context {
            modules: BTreeMap::new(),
        }
    }

    /// Create (or get) a module.
    pub fn module(&mut self, name: &str) -> &mut Module {
        self.modules
            .entry(name.into())
            .or_insert_with(|| Module::new(name))
    }

    pub fn get(&self, name: &str) -> Option<&Module> {
        self.modules.get(name)
    }

    pub fn require(&self, name: &str) -> Result<&Module> {
        self.get(name)
            .ok_or_else(|| anyhow::anyhow!("module `{name}` not defined"))
    }

    pub fn names(&self) -> Vec<String> {
        self.modules.keys().cloned().collect()
    }

    /// Dependency order of modules: children before parents.
    pub fn module_order(&self) -> Result<Vec<String>> {
        let mut state: BTreeMap<String, u8> =
            self.modules.keys().map(|k| (k.clone(), 0u8)).collect();
        let mut order = Vec::new();
        for name in self.modules.keys().cloned().collect::<Vec<_>>() {
            Self::visit_module(self, &name, &mut state, &mut order)?;
        }
        Ok(order)
    }

    fn visit_module(
        &self,
        name: &str,
        state: &mut BTreeMap<String, u8>,
        order: &mut Vec<String>,
    ) -> Result<()> {
        match state.get(name).copied().unwrap_or(0) {
            0 => {}
            1 => bail!("module hierarchy cycle at `{name}`"),
            2 => return Ok(()),
            _ => unreachable!(),
        }
        state.insert(name.into(), 1);
        if let Some(m) = self.modules.get(name) {
            for node in &m.nodes {
                if let Node::Instance { child, .. } = node {
                    self.require(child)?;
                    Self::visit_module(self, child, state, order)?;
                }
            }
        }
        state.insert(name.into(), 2);
        order.push(name.into());
        Ok(())
    }

    /// Final structural checks (called by emitters/sim before use).
    pub fn check(&self) -> Result<()> {
        for m in self.modules.values() {
            // clk implies rst_n, and clk is 1 bit
            let clk = m.input_ports().iter().find(|p| p.name == "clk");
            let has_rst = m.input_ports().iter().any(|p| p.name == "rst_n");
            if let Some(c) = clk {
                ensure!(c.width == 1, "module {}: `clk` must be 1 bit", m.name);
                ensure!(has_rst, "module {}: has `clk` but no `rst_n`", m.name);
            }
            // stateful nodes need a clock domain
            let stateful = m.nodes.iter().any(|n| {
                matches!(
                    n,
                    Node::Reg { .. } | Node::Sram1Rw { .. } | Node::StreamFifo { .. }
                )
            });
            if stateful {
                ensure!(
                    clk.is_some(),
                    "module {}: has state but no `clk` port",
                    m.name
                );
            }
            // instance children must exist
            for node in &m.nodes {
                if let Node::Instance { child, .. } = node {
                    ensure!(
                        self.modules.contains_key(child),
                        "module {}: instance `{}` references undefined module `{child}`",
                        m.name,
                        node.name()
                    );
                }
            }
            // every output has a registered driver
            for (i, _port) in m.output_ports().iter().enumerate() {
                let d = m.output_driver(i as u32);
                ensure!(
                    self.is_registered_driver(m, d),
                    "module {}: output `{}` must be driven by a Reg/SRAM/FIFO (registered boundary)",
                    m.name,
                    m.output_ports()[i].name
                );
            }
            // node order resolves (catches loops)
            // (needs &mut; done lazily by consumers instead)
        }
        Ok(())
    }

    /// Whether `src` is a state-derived (registered) signal, following
    /// instance hierarchies (a child's output is registered by the child's
    /// own boundary).
    fn is_registered_driver(&self, m: &Module, src: &Src) -> bool {
        let (mut cur, mut s) = (m, src);
        loop {
            match s {
                Src::Node { id, sig, .. } => match cur.node(*id) {
                    Node::Reg { .. } => return *sig == SIG_OUT,
                    Node::Sram1Rw { .. } => return matches!(*sig, SIG_OUT | SIG_SRAM_MBIST_RDATA),
                    Node::StreamFifo { .. } => {
                        return matches!(
                            *sig,
                            SIG_FIFO_IN_READY | SIG_FIFO_OUT_VALID | SIG_FIFO_OUT_DATA
                        );
                    }
                    Node::Instance { child, .. } => {
                        let Some(cm) = self.modules.get(child) else {
                            return false;
                        };
                        // `sig` indexes the child's output ports
                        let Some(d) = cm.out_driver_vec().get(*sig as usize) else {
                            return false;
                        };
                        (cur, s) = (cm, d);
                    }
                    _ => return false,
                },
                _ => return false,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn src_slices() {
        let p = Src::Port {
            id: 0,
            lo: 4,
            hi: 12,
        };
        assert_eq!(p.width(), 8);
        assert_eq!(p.lo(), 4);
        assert_eq!(p.hi(), 12);
        let b = p.bit(6);
        assert_eq!(b.width(), 1);
        assert_eq!(b.lo(), 6);
        assert_eq!(b.hi(), 7);
    }

    #[test]
    fn duplicate_and_keyword_names_rejected() {
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("t");
            let a = b.input("a", 8).expect("port");
            assert!(b.input("a", 8).is_ok(), "re-adding a port returns it");
            // Correct op arity throughout: `op()` validates arity before
            // the name, so a wrong-arity call would pass these assertions
            // for the wrong reason.
            assert!(b.op("a", Op::Not, 8, &[a]).is_err(), "duplicate node name");
            assert!(b.input("wire", 8).is_err(), "SV keyword");
            let e = b
                .op("logic", Op::Not, 8, &[a])
                .expect_err("SV keyword (node) must be rejected");
            assert!(
                e.to_string().contains("reserved SystemVerilog keyword"),
                "wrong error: {e}"
            );
            // Gate/primitive keywords: the bitwise-op node names collide
            // with these (an emitted `logic and;` is a syntax error).
            for kw in ["and", "or", "not", "xor", "nand", "nor", "xnor", "buf"] {
                let e = b
                    .op(kw, Op::Not, 8, &[a])
                    .expect_err(&format!("SV keyword `{kw}` must be rejected"));
                assert!(
                    e.to_string().contains("reserved SystemVerilog keyword"),
                    "`{kw}`: wrong error: {e}"
                );
            }
            // Type/structural keywords added to the list.
            for kw in ["bit", "int", "edge", "time", "include", "untyped"] {
                assert!(b.input(kw, 8).is_err(), "SV keyword `{kw}`");
            }
        }
    }

    #[test]
    fn check_registered_boundary() {
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("t");
            let clk = b.input("clk", 1).expect("clk");
            let _rst = b.input("rst_n", 1).expect("rst");
            let x = b.input("x", 8).expect("x");
            let o = b.output("o", 8).expect("o");
            // combinational driver -> must fail
            let n = b.op("n", Op::Not, 8, &[x]).expect("op");
            b.drive_output(o, &n).expect("drive");
            // clk must be used by something stateful? (clk port, no state: ok)
            let _ = clk;
        }
        assert!(ctx.check().is_err(), "combinational output driver rejected");

        let mut ctx = Context::new();
        {
            let mut b = ctx.build("t");
            let _clk = b.input("clk", 1).expect("clk");
            let _rst = b.input("rst_n", 1).expect("rst");
            let x = b.input("x", 8).expect("x");
            let o = b.output("o", 8).expect("o");
            let r = b.reg("r", &x, Word::from_u64(0, 8), None).expect("reg");
            b.drive_output(o, &r).expect("drive");
        }
        assert!(ctx.check().is_ok(), "registered driver accepted");
    }

    #[test]
    fn check_clk_rst_pairing() {
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("t");
            b.input("clk", 1).expect("clk");
            // no rst_n
        }
        assert!(ctx.check().is_err(), "clk without rst_n rejected");

        let mut ctx = Context::new();
        {
            let mut b = ctx.build("t");
            let x = b.input("x", 8).expect("x");
            // stateful node without clk
            b.reg("r", &x, Word::from_u64(0, 8), None).expect("reg");
        }
        assert!(ctx.check().is_err(), "state without clk rejected");

        let mut ctx = Context::new();
        {
            let mut b = ctx.build("t");
            let _c = b.input("clk", 2).expect("clk");
            let _r = b.input("rst_n", 1).expect("rst");
        }
        assert!(ctx.check().is_err(), "wide clk rejected");
    }

    #[test]
    fn instance_child_must_exist() {
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("t");
            let _c = b.input("clk", 1).expect("clk");
            let _r = b.input("rst_n", 1).expect("rst");
            assert!(b.instance("u0", "nope", &[]).is_err(), "undefined child");
        }
        assert!(ctx.check().is_ok(), "no nodes -> check passes");
    }

    #[test]
    fn module_order_children_first() {
        let mut ctx = Context::new();
        {
            let mut c = ctx.build("child");
            let _clk = c.input("clk", 1).expect("clk");
            let _rst = c.input("rst_n", 1).expect("rst");
            let x = c.input("x", 8).expect("x");
            let o = c.output("o", 8).expect("o");
            let r = c.reg("r", &x, Word::from_u64(0, 8), None).expect("reg");
            c.drive_output(o, &r).expect("drive");
        }
        {
            let mut b = ctx.build("parent");
            let clk = b.input("clk", 1).expect("clk");
            let rst = b.input("rst_n", 1).expect("rst");
            let x = b.input("x", 8).expect("x");
            let o = b.output("o", 8).expect("o");
            let u = b
                .instance("u0", "child", &[("clk", clk), ("rst_n", rst), ("x", x)])
                .expect("instance");
            let d = u.out("o").expect("child out");
            b.drive_output(o, &d).expect("drive");
        }
        let order = ctx.module_order().expect("order");
        assert_eq!(order, vec!["child".to_string(), "parent".to_string()]);
    }
}
