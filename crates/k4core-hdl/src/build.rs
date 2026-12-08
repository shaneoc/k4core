//! Builder API: fluent node creation on `Module` plus lightweight handles for
//! memory/FIFO/instance nodes.

use crate::ir::{
    Context, FifoWires, Module, Node, Op, SramWires, Src, SIG_FIFO_IN_READY, SIG_FIFO_OUT_DATA,
    SIG_FIFO_OUT_VALID, SIG_OUT, SIG_SRAM_MBIST_RDATA, SIG_SRAM_RDATA_COMB,
};
use crate::word::{width_mask, Word};
use anyhow::{bail, ensure, Result};
use std::collections::{BTreeMap, BTreeSet};

/// Handle to an instantiated `Sram1Rw` node.
#[derive(Debug, Clone, Copy)]
pub struct SramHandle {
    pub node: u32,
    pub rows: u32,
    pub cols: u32,
}

impl SramHandle {
    /// Full-width read data (1-cycle latency, see IR notes).
    pub fn rdata(self) -> Src {
        Src::Node {
            id: self.node,
            sig: SIG_OUT,
            lo: 0,
            hi: self.cols,
        }
    }

    pub fn rdata_slice(self, lo: u32, hi: u32) -> Src {
        Src::Node {
            id: self.node,
            sig: SIG_OUT,
            lo,
            hi,
        }
    }

    /// MBIST read data (1-cycle registered; equals `rdata` in the primitive).
    pub fn mbist_rdata(self) -> Src {
        Src::Node {
            id: self.node,
            sig: SIG_SRAM_MBIST_RDATA,
            lo: 0,
            hi: self.cols,
        }
    }

    /// Combinational read data (`mem[raddr]`, zero latency, pre-write value).
    /// Internal feeds only — never a registered module boundary.
    pub fn rdata_comb(self) -> Src {
        Src::Node {
            id: self.node,
            sig: SIG_SRAM_RDATA_COMB,
            lo: 0,
            hi: self.cols,
        }
    }

    pub fn rdata_comb_slice(self, lo: u32, hi: u32) -> Src {
        Src::Node {
            id: self.node,
            sig: SIG_SRAM_RDATA_COMB,
            lo,
            hi,
        }
    }
}

/// Handle to an instantiated `StreamFifo` node.
#[derive(Debug, Clone, Copy)]
pub struct FifoHandle {
    pub node: u32,
    pub depth: u32,
    pub width: u32,
}

impl FifoHandle {
    pub fn in_ready(self) -> Src {
        Src::Node {
            id: self.node,
            sig: SIG_FIFO_IN_READY,
            lo: 0,
            hi: 1,
        }
    }

    pub fn out_valid(self) -> Src {
        Src::Node {
            id: self.node,
            sig: SIG_FIFO_OUT_VALID,
            lo: 0,
            hi: 1,
        }
    }

    pub fn out_data(self) -> Src {
        Src::Node {
            id: self.node,
            sig: SIG_FIFO_OUT_DATA,
            lo: 0,
            hi: self.width,
        }
    }

    pub fn out_data_slice(self, lo: u32, hi: u32) -> Src {
        Src::Node {
            id: self.node,
            sig: SIG_FIFO_OUT_DATA,
            lo,
            hi,
        }
    }
}

/// Handle to an instantiated child module.
#[derive(Debug, Clone)]
pub struct InstanceHandle {
    pub node: u32,
    child_outputs: BTreeMap<String, (u32, u32)>, // name -> (port_id, width)
}

impl InstanceHandle {
    pub fn out(&self, name: &str) -> Result<Src> {
        let (id, width) = self
            .child_outputs
            .get(name)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("child has no output port `{name}`"))?;
        Ok(Src::Node {
            id: self.node,
            sig: id,
            lo: 0,
            hi: width,
        })
    }

    pub fn out_slice(&self, name: &str, lo: u32, hi: u32) -> Result<Src> {
        let (id, width) = self
            .child_outputs
            .get(name)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("child has no output port `{name}`"))?;
        ensure!(hi <= width, "slice {lo}..{hi} beyond port width {width}");
        Ok(Src::Node {
            id: self.node,
            sig: id,
            lo,
            hi,
        })
    }
}

/// A register under construction (placeholder input). For coupled FSM
/// next-state logic: create every state register with `reg_new`, compute the
/// next-state signals (reading [`out`](RegHandle::out)), then patch each
/// with `reg_finish`.
#[derive(Debug, Clone, Copy)]
pub struct RegHandle {
    pub node: u32,
    pub width: u32,
}

impl RegHandle {
    /// The register's output signal (valid once `reg_finish` has patched the
    /// input; combinational consumers settle in the same eval pass).
    pub fn out(self) -> Src {
        Src::Node {
            id: self.node,
            sig: SIG_OUT,
            lo: 0,
            hi: self.width,
        }
    }
}

impl Context {
    /// Convenience: build a module, returning a `ModuleBuilder`.
    pub fn build(&mut self, name: &str) -> ModuleBuilder<'_> {
        ModuleBuilder {
            ctx: self,
            name: name.into(),
        }
    }
}

/// Borrowed builder over one module, with access to the `Context` (needed to
/// resolve child-module ports during instantiation).
pub struct ModuleBuilder<'a> {
    ctx: &'a mut Context,
    name: String,
}

macro_rules! binop {
    ($fn:ident, $op:expr) => {
        pub fn $fn(&mut self, name: &str, a: &Src, b: &Src) -> Result<Src> {
            let w = a.width();
            ensure!(
                w == b.width(),
                "{} `{name}`: operand width mismatch ({} vs {})",
                stringify!($fn),
                w,
                b.width()
            );
            self.op(name, $op, w, &[*a, *b])
        }
    };
}

impl ModuleBuilder<'_> {
    fn mod_(&mut self) -> &mut Module {
        self.ctx.module(&self.name)
    }

    pub fn module_name(&self) -> &str {
        &self.name
    }

    // ---- ports ----

    pub fn input(&mut self, name: &str, width: u32) -> Result<Src> {
        let m = self.mod_();
        if let Some(id) = m.input_id(name) {
            let w = m.input_width(id);
            return Ok(Src::Port { id, lo: 0, hi: w });
        }
        m.take_name(name)?;
        let id = m.inputs.len() as u32;
        m.inputs.push(crate::ir::Port {
            name: name.into(),
            width,
        });
        m.in_idx.insert(name.into(), id);
        m.node_order = None;
        Ok(Src::Port {
            id,
            lo: 0,
            hi: width,
        })
    }

    pub fn output(&mut self, name: &str, width: u32) -> Result<u32> {
        let m = self.mod_();
        if let Some(id) = m.output_id(name) {
            return Ok(id);
        }
        m.take_name(name)?;
        let id = m.outputs.len() as u32;
        m.outputs.push(crate::ir::Port {
            name: name.into(),
            width,
        });
        m.out_idx.insert(name.into(), id);
        // driver is assigned later via `drive_output`
        m.out_driver.push(Src::Port {
            id: 0,
            lo: 0,
            hi: 0,
        });
        m.node_order = None;
        Ok(id)
    }

    /// Assign the registered driver for an output port.
    pub fn drive_output(&mut self, out_id: u32, src: &Src) -> Result<()> {
        let m = self.mod_();
        ensure!(
            (out_id as usize) < m.outputs.len(),
            "output id {out_id} out of range"
        );
        let width = m.outputs[out_id as usize].width;
        ensure!(
            src.width() == width,
            "driver width {} != output width {width}",
            src.width()
        );
        m.out_driver[out_id as usize] = *src;
        Ok(())
    }

    // ---- node creation ----

    pub fn const_(&mut self, name: &str, value: Word) -> Result<Src> {
        let width = value.width();
        let m = self.mod_();
        m.take_name(name)?;
        let id = m.nodes.len() as u32;
        m.nodes.push(Node::Const {
            name: name.into(),
            width,
            value,
        });
        m.node_idx.insert(name.into(), id);
        m.node_order = None;
        Ok(Src::Node {
            id,
            sig: SIG_OUT,
            lo: 0,
            hi: width,
        })
    }

    /// A read-only lookup table `data[index]` (combinational).
    ///
    /// `data.len()` must be `2^index.width()`. Each entry is truncated to
    /// `width` bits. Emitted as a `localparam` array + `assign` in SV.
    pub fn rom(&mut self, name: &str, width: u32, data: &[u64], index: &Src) -> Result<Src> {
        ensure!(width >= 1, "rom `{name}` width must be >= 1");
        ensure!(
            width <= 64,
            "rom `{name}` width must be <= 64 (one entry per u64)"
        );
        let iw = index.width();
        ensure!(
            (1..=32).contains(&iw),
            "rom `{name}` index width must be 1..=32"
        );
        let expected = 1u64 << iw;
        ensure!(
            data.len() as u64 == expected,
            "rom `{name}`: {} entries for a {iw}-bit index (need {expected})",
            data.len()
        );
        let m = self.mod_();
        m.take_name(name)?;
        let id = m.nodes.len() as u32;
        let mask = width_mask(width);
        let data: Vec<u64> = data.iter().map(|&v| v & mask).collect();
        m.nodes.push(Node::Rom {
            name: name.into(),
            width,
            data,
            index: *index,
        });
        m.node_idx.insert(name.into(), id);
        m.node_order = None;
        Ok(Src::Node {
            id,
            sig: SIG_OUT,
            lo: 0,
            hi: width,
        })
    }

    /// Generic combinational op with operand width validation.
    pub fn op(&mut self, name: &str, op: Op, width: u32, inputs: &[Src]) -> Result<Src> {
        let m = self.mod_();
        validate_op(m, op, width, inputs)?;
        m.take_name(name)?;
        let id = m.nodes.len() as u32;
        m.nodes.push(Node::Op {
            name: name.into(),
            op,
            width,
            inputs: inputs.to_vec(),
        });
        m.node_idx.insert(name.into(), id);
        m.node_order = None;
        Ok(Src::Node {
            id,
            sig: SIG_OUT,
            lo: 0,
            hi: width,
        })
    }

    // convenience combinational ops
    binop!(add, Op::Add { signed: true });
    binop!(sub, Op::Sub { signed: true });
    binop!(add_u, Op::Add { signed: false });
    binop!(sub_u, Op::Sub { signed: false });
    binop!(mul, Op::Mul { signed: true });
    binop!(mul_u, Op::Mul { signed: false });
    binop!(and_, Op::And);
    binop!(or_, Op::Or);
    binop!(xor, Op::Xor);

    pub fn eq(&mut self, name: &str, a: &Src, b: &Src) -> Result<Src> {
        ensure!(a.width() == b.width(), "eq: operand width mismatch");
        self.op(name, Op::Eq { ow: a.width() }, 1, &[*a, *b])
    }

    pub fn lt(&mut self, name: &str, a: &Src, b: &Src) -> Result<Src> {
        ensure!(a.width() == b.width(), "lt: operand width mismatch");
        self.op(
            name,
            Op::Lt {
                signed: true,
                ow: a.width(),
            },
            1,
            &[*a, *b],
        )
    }

    pub fn lt_u(&mut self, name: &str, a: &Src, b: &Src) -> Result<Src> {
        ensure!(a.width() == b.width(), "lt_u: operand width mismatch");
        self.op(
            name,
            Op::Lt {
                signed: false,
                ow: a.width(),
            },
            1,
            &[*a, *b],
        )
    }

    pub fn shl(&mut self, name: &str, a: &Src, b: &Src) -> Result<Src> {
        ensure!(b.width() <= 64, "shl: amount must be <= 64 bits");
        self.op(name, Op::Shl, a.width(), &[*a, *b])
    }

    pub fn shr(&mut self, name: &str, a: &Src, b: &Src) -> Result<Src> {
        ensure!(b.width() <= 64, "shr: amount must be <= 64 bits");
        self.op(name, Op::Shr, a.width(), &[*a, *b])
    }

    pub fn ashr(&mut self, name: &str, a: &Src, b: &Src) -> Result<Src> {
        ensure!(b.width() <= 64, "ashr: amount must be <= 64 bits");
        self.op(name, Op::Ashr, a.width(), &[*a, *b])
    }

    pub fn not_(&mut self, name: &str, a: &Src) -> Result<Src> {
        self.op(name, Op::Not, a.width(), &[*a])
    }

    pub fn neg(&mut self, name: &str, a: &Src) -> Result<Src> {
        self.op(name, Op::Neg, a.width(), &[*a])
    }

    pub fn abs(&mut self, name: &str, a: &Src) -> Result<Src> {
        self.op(name, Op::Abs, a.width(), &[*a])
    }

    /// `sel ? a : b` — sel must be 1 bit.
    pub fn mux(&mut self, name: &str, sel: &Src, a: &Src, b: &Src) -> Result<Src> {
        ensure!(sel.width() == 1, "mux select must be 1 bit");
        ensure!(a.width() == b.width(), "mux arm width mismatch");
        self.op(name, Op::Mux, a.width(), &[*sel, *a, *b])
    }

    pub fn sign_ext(&mut self, name: &str, a: &Src, to: u32) -> Result<Src> {
        ensure!(to > a.width(), "sign_ext target must be wider");
        self.op(name, Op::SignExt { from: a.width() }, to, &[*a])
    }

    pub fn zero_ext(&mut self, name: &str, a: &Src, to: u32) -> Result<Src> {
        ensure!(to > a.width(), "zero_ext target must be wider");
        self.op(name, Op::ZeroExt { from: a.width() }, to, &[*a])
    }

    pub fn slice(&mut self, name: &str, a: &Src, lo: u32, hi: u32) -> Result<Src> {
        ensure!(hi > lo, "empty slice");
        ensure!(hi <= a.width(), "slice hi {hi} beyond width {}", a.width());
        self.op(name, Op::BitSlice { lo, hi }, hi - lo, &[*a])
    }

    // ---- stateful nodes ----

    pub fn reg(
        &mut self,
        name: &str,
        input: &Src,
        reset: Word,
        enable: Option<&Src>,
    ) -> Result<Src> {
        let width = input.width();
        ensure!(
            reset.width() == width,
            "reg reset width {} != input width {width}",
            reset.width()
        );
        if let Some(e) = enable {
            ensure!(e.width() == 1, "reg enable must be 1 bit");
        }
        let m = self.mod_();
        m.take_name(name)?;
        let id = m.nodes.len() as u32;
        m.nodes.push(Node::Reg {
            name: name.into(),
            width,
            input: *input,
            reset,
            enable: enable.copied(),
        });
        m.node_idx.insert(name.into(), id);
        m.node_order = None;
        Ok(Src::Node {
            id,
            sig: SIG_OUT,
            lo: 0,
            hi: width,
        })
    }

    pub fn sram1rw(
        &mut self,
        name: &str,
        rows: u32,
        cols: u32,
        wires: SramWires,
    ) -> Result<SramHandle> {
        let m = self.mod_();
        let abits = addr_bits(rows);
        for (s, w) in [
            (wires.wen, 1u32),
            (wires.waddr, abits),
            (wires.wdata, cols),
            (wires.ren, 1),
            (wires.raddr, abits),
            (wires.mbist_en, 1),
            (wires.mbist_wen, 1),
            (wires.mbist_waddr, abits),
            (wires.mbist_wdata, cols),
            (wires.mbist_raddr, abits),
        ] {
            ensure!(
                s.width() == w,
                "sram `{name}` wire width {} != {w}",
                s.width()
            );
        }
        m.take_name(name)?;
        let id = m.nodes.len() as u32;
        m.nodes.push(Node::Sram1Rw {
            name: name.into(),
            rows,
            cols,
            wires,
        });
        m.node_idx.insert(name.into(), id);
        m.node_order = None;
        Ok(SramHandle {
            node: id,
            rows,
            cols,
        })
    }

    /// Like [`sram1rw_rmw_add`](Self::sram1rw_rmw_add) but with an overwrite
    /// select: `wdata = sel ? add : (rdata + add)` — the drain-accumulation
    /// pattern plus the `zero_acc` first-tile overwrite.
    pub fn sram1rw_rmw_add_mux(
        &mut self,
        name: &str,
        rows: u32,
        cols: u32,
        sel: &Src,
        add: &Src,
        wires: SramWires,
    ) -> Result<SramHandle> {
        let m = self.mod_();
        let abits = addr_bits(rows);
        for (s, w) in [
            (wires.wen, 1u32),
            (wires.waddr, abits),
            (wires.ren, 1),
            (wires.raddr, abits),
            (wires.mbist_en, 1),
            (wires.mbist_wen, 1),
            (wires.mbist_waddr, abits),
            (wires.mbist_wdata, cols),
            (wires.mbist_raddr, abits),
        ] {
            ensure!(
                s.width() == w,
                "sram `{name}` wire width {} != {w}",
                s.width()
            );
        }
        ensure!(sel.width() == 1, "sram `{name}` rmw sel must be 1 bit");
        ensure!(
            add.width() == cols,
            "rmw add width {} != {cols}",
            add.width()
        );
        m.take_name(name)?;
        let add_name = format!("{name}_rmw_add");
        m.take_name(&add_name)?;
        let mux_name = format!("{name}_rmw_mux");
        m.take_name(&mux_name)?;

        // 1) SRAM node (wdata patched in step 4).
        let sram_id = m.nodes.len() as u32;
        m.nodes.push(Node::Sram1Rw {
            name: name.into(),
            rows,
            cols,
            wires,
        });
        m.node_idx.insert(name.into(), sram_id);
        // 2) feedback adder: rdata + add.
        let rdata = Src::Node {
            id: sram_id,
            sig: SIG_OUT,
            lo: 0,
            hi: cols,
        };
        let add_id = m.nodes.len() as u32;
        m.node_idx.insert(add_name.clone(), add_id);
        m.nodes.push(Node::Op {
            name: add_name,
            op: Op::Add { signed: false },
            width: cols,
            inputs: vec![rdata, *add],
        });
        // 3) overwrite mux: sel ? add : (rdata + add).
        let add_src = Src::Node {
            id: add_id,
            sig: SIG_OUT,
            lo: 0,
            hi: cols,
        };
        let mux_id = m.nodes.len() as u32;
        m.node_idx.insert(mux_name.clone(), mux_id);
        m.nodes.push(Node::Op {
            name: mux_name,
            op: Op::Mux,
            width: cols,
            inputs: vec![*sel, *add, add_src],
        });
        // 4) wire the mux into wdata.
        let wdata_src = Src::Node {
            id: mux_id,
            sig: SIG_OUT,
            lo: 0,
            hi: cols,
        };
        m.nodes[sram_id as usize] = Node::Sram1Rw {
            name: name.into(),
            rows,
            cols,
            wires: SramWires {
                wdata: wdata_src,
                ..wires
            },
        };
        m.node_order = None;
        Ok(SramHandle {
            node: sram_id,
            rows,
            cols,
        })
    }

    /// An SRAM whose `wdata` is `rdata + add` (read-modify-write adder — the
    /// drain-accumulation pattern). Creates the SRAM and its feedback adder
    /// atomically and returns (sram, wdata signal). Two's-complement addition
    /// is bit-identical signed or unsigned, so the add is emitted plain.
    pub fn sram1rw_rmw_add(
        &mut self,
        name: &str,
        rows: u32,
        cols: u32,
        add: &Src,
        wires: SramWires,
    ) -> Result<(SramHandle, Src)> {
        let m = self.mod_();
        let abits = addr_bits(rows);
        for (s, w) in [
            (wires.wen, 1u32),
            (wires.waddr, abits),
            (wires.ren, 1),
            (wires.raddr, abits),
            (wires.mbist_en, 1),
            (wires.mbist_wen, 1),
            (wires.mbist_waddr, abits),
            (wires.mbist_wdata, cols),
            (wires.mbist_raddr, abits),
        ] {
            ensure!(
                s.width() == w,
                "sram `{name}` wire width {} != {w}",
                s.width()
            );
        }
        ensure!(
            add.width() == cols,
            "rmw add width {} != {cols}",
            add.width()
        );
        m.take_name(name)?;
        let add_name = format!("{name}_rmw_add");
        m.take_name(&add_name)?;

        // 1) SRAM node (wdata patched in step 3).
        let sram_id = m.nodes.len() as u32;
        m.nodes.push(Node::Sram1Rw {
            name: name.into(),
            rows,
            cols,
            wires,
        });
        m.node_idx.insert(name.into(), sram_id);
        // 2) feedback adder: rdata + add.
        let rdata = Src::Node {
            id: sram_id,
            sig: SIG_OUT,
            lo: 0,
            hi: cols,
        };
        let add_id = m.nodes.len() as u32;
        m.node_idx.insert(add_name.clone(), add_id);
        m.nodes.push(Node::Op {
            name: add_name,
            op: Op::Add { signed: false },
            width: cols,
            inputs: vec![rdata, *add],
        });
        // 3) wire the adder into wdata.
        let add_src = Src::Node {
            id: add_id,
            sig: SIG_OUT,
            lo: 0,
            hi: cols,
        };
        m.nodes[sram_id as usize] = Node::Sram1Rw {
            name: name.into(),
            rows,
            cols,
            wires: SramWires {
                wdata: add_src,
                ..wires
            },
        };
        m.node_order = None;
        Ok((
            SramHandle {
                node: sram_id,
                rows,
                cols,
            },
            add_src,
        ))
    }

    pub fn fifo(
        &mut self,
        name: &str,
        depth: u32,
        width: u32,
        wires: FifoWires,
    ) -> Result<FifoHandle> {
        let m = self.mod_();
        ensure!(
            depth >= 2 && (depth & (depth - 1)) == 0,
            "fifo depth must be power of two >= 2"
        );
        ensure!(wires.in_valid.width() == 1, "fifo in_valid must be 1 bit");
        ensure!(
            wires.in_data.width() == width,
            "fifo in_data width mismatch"
        );
        ensure!(wires.out_ready.width() == 1, "fifo out_ready must be 1 bit");
        m.take_name(name)?;
        let id = m.nodes.len() as u32;
        m.nodes.push(Node::StreamFifo {
            name: name.into(),
            depth,
            width,
            wires,
        });
        m.node_idx.insert(name.into(), id);
        m.node_order = None;
        Ok(FifoHandle {
            node: id,
            depth,
            width,
        })
    }

    pub fn instance(
        &mut self,
        name: &str,
        child: &str,
        conns: &[(&str, Src)],
    ) -> Result<InstanceHandle> {
        let child_mod = self.ctx.require(child)?;
        // resolve child input port ids + widths for validation
        let in_widths: BTreeMap<&str, u32> = child_mod
            .input_ports()
            .iter()
            .map(|p| (p.name.as_str(), p.width))
            .collect();
        let mut connected: BTreeSet<&str> = BTreeSet::new();
        for (port, src) in conns {
            ensure!(
                connected.insert(*port),
                "instance `{name}`: port `{port}` connected twice"
            );
            let w = in_widths
                .get(*port)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("child `{child}` has no input port `{port}`"))?;
            ensure!(
                src.width() == w,
                "instance `{name}` port `{port}` width {} != {w}",
                src.width()
            );
        }
        // every child input port must be connected (dense pin connect in SV)
        for p in child_mod.input_ports() {
            ensure!(
                connected.contains(p.name.as_str()),
                "instance `{name}`: child port `{}` not connected",
                p.name
            );
        }
        let mut child_outputs = BTreeMap::new();
        for p in &child_mod.outputs {
            let Some(id) = child_mod.output_id(&p.name) else {
                bail!("child `{child}`: output port `{}` not found", p.name);
            };
            child_outputs.insert(p.name.clone(), (id, p.width));
        }
        let m = self.mod_();
        m.take_name(name)?;
        let id = m.nodes.len() as u32;
        m.nodes.push(Node::Instance {
            name: name.into(),
            child: child.into(),
            conns: conns.iter().map(|(p, s)| (p.to_string(), *s)).collect(),
        });
        m.node_idx.insert(name.into(), id);
        m.node_order = None;
        Ok(InstanceHandle {
            node: id,
            child_outputs,
        })
    }

    /// Replace the connection of one input port of an already-created
    /// instance. Used at the composition level to break reference cycles
    /// between sibling instances (create the instance with a placeholder
    /// connection, then reconnect once the real driver exists). The port
    /// must exist on the child and the width must match.
    pub fn reconnect(&mut self, inst_name: &str, port: &str, src: Src) -> Result<()> {
        let id = {
            let m = self.mod_();
            *m.node_idx
                .get(inst_name)
                .ok_or_else(|| anyhow::anyhow!("no node named `{inst_name}`"))?
        };
        let child = {
            let m = self.mod_();
            match &m.nodes[id as usize] {
                Node::Instance { child, .. } => child.clone(),
                _ => bail!("node `{inst_name}` is not an instance"),
            }
        };
        {
            let child_mod = self.ctx.require(&child)?;
            let w = child_mod
                .input_ports()
                .iter()
                .find(|p| p.name == port)
                .map(|p| p.width)
                .ok_or_else(|| anyhow::anyhow!("child `{child}` has no input port `{port}`"))?;
            ensure!(
                src.width() == w,
                "instance `{inst_name}` port `{port}` width {} != {w}",
                src.width()
            );
        }
        let m = self.mod_();
        let Node::Instance { conns, .. } = &mut m.nodes[id as usize] else {
            bail!("node `{inst_name}` is not an instance");
        };
        let entry = conns
            .iter_mut()
            .find(|(p, _)| p == port)
            .ok_or_else(|| anyhow::anyhow!("instance `{inst_name}` port `{port}` not connected"))?;
        entry.1 = src;
        m.node_order = None;
        Ok(())
    }

    /// Create a register with a placeholder input (see [`RegHandle`]).
    pub fn reg_new(&mut self, name: &str, reset: Word, enable: Option<Src>) -> Result<RegHandle> {
        let width = reset.width();
        if let Some(e) = enable {
            ensure!(e.width() == 1, "reg `{name}` enable must be 1 bit");
        }
        let m = self.mod_();
        m.take_name(name)?;
        let id = m.nodes.len() as u32;
        m.nodes.push(Node::Reg {
            name: name.into(),
            width,
            input: Src::Port {
                id: 0,
                lo: 0,
                hi: 0,
            },
            reset,
            enable,
        });
        m.node_idx.insert(name.into(), id);
        m.node_order = None;
        Ok(RegHandle { node: id, width })
    }

    /// Patch a `reg_new` register with its input signal.
    pub fn reg_finish(&mut self, h: RegHandle, input: &Src) -> Result<Src> {
        let m = self.mod_();
        let Node::Reg {
            name,
            width,
            reset,
            enable,
            ..
        } = m.nodes[h.node as usize].clone()
        else {
            bail!("reg_finish: node {} is not a Reg", h.node);
        };
        ensure!(
            input.width() == width,
            "reg `{name}` input width {} != {width}",
            input.width()
        );
        m.nodes[h.node as usize] = Node::Reg {
            name,
            width,
            input: *input,
            reset,
            enable,
        };
        m.node_order = None;
        Ok(h.out())
    }

    /// A register whose input is its own output + `add` (accumulator
    /// feedback). Creates the reg and its feedback adder atomically; returns
    /// the register's output signal.
    pub fn reg_rmw_add(&mut self, name: &str, add: &Src, reset: Word) -> Result<Src> {
        let width = add.width();
        ensure!(
            reset.width() == width,
            "reg `{name}` reset width {} != {width}",
            reset.width()
        );
        let m = self.mod_();
        m.take_name(name)?;
        let add_name = format!("{name}_nxt");
        m.take_name(&add_name)?;
        let reg_id = m.nodes.len() as u32;
        // placeholder input, patched after the adder exists
        let reset2 = reset.clone();
        m.nodes.push(Node::Reg {
            name: name.into(),
            width,
            input: Src::Port {
                id: 0,
                lo: 0,
                hi: 0,
            },
            reset: reset2,
            enable: None,
        });
        m.node_idx.insert(name.into(), reg_id);
        let reg_src = Src::Node {
            id: reg_id,
            sig: SIG_OUT,
            lo: 0,
            hi: width,
        };
        let add_id = m.nodes.len() as u32;
        m.node_idx.insert(add_name.clone(), add_id);
        m.nodes.push(Node::Op {
            name: add_name,
            op: Op::Add { signed: false },
            width,
            inputs: vec![reg_src, *add],
        });
        let add_src = Src::Node {
            id: add_id,
            sig: SIG_OUT,
            lo: 0,
            hi: width,
        };
        m.nodes[reg_id as usize] = Node::Reg {
            name: name.into(),
            width,
            input: add_src,
            reset,
            enable: None,
        };
        m.node_order = None;
        Ok(reg_src)
    }

    /// A gated read-modify-write register with a dominating clear:
    /// `acc <= clear ? reset : (en ? acc + add : acc)`.
    ///
    /// The PE accumulator uses this: `clear` zeros the grid at tile start,
    /// `en` is the staggered-wake/defect gate.
    pub fn reg_rmw_add_en_clear(
        &mut self,
        name: &str,
        add: &Src,
        en: &Src,
        clear: &Src,
        reset: Word,
    ) -> Result<Src> {
        let width = add.width();
        ensure!(
            reset.width() == width,
            "reg `{name}` reset width {} != input width {width}",
            reset.width()
        );
        ensure!(en.width() == 1, "reg `{name}` enable must be 1 bit");
        ensure!(clear.width() == 1, "reg `{name}` clear must be 1 bit");
        let m = self.mod_();
        m.take_name(name)?;
        let add_name = format!("{name}_nxt");
        m.take_name(&add_name)?;
        let reg_id = m.nodes.len() as u32;
        m.nodes.push(Node::Reg {
            name: name.into(),
            width,
            input: Src::Port {
                id: 0,
                lo: 0,
                hi: 0,
            },
            reset: reset.clone(),
            enable: None,
        });
        m.node_idx.insert(name.into(), reg_id);
        let reg_src = Src::Node {
            id: reg_id,
            sig: SIG_OUT,
            lo: 0,
            hi: width,
        };
        let add_id = m.nodes.len() as u32;
        m.node_idx.insert(add_name.clone(), add_id);
        m.nodes.push(Node::Op {
            name: add_name,
            op: Op::Add { signed: false },
            width,
            inputs: vec![reg_src, *add],
        });
        let add_src = Src::Node {
            id: add_id,
            sig: SIG_OUT,
            lo: 0,
            hi: width,
        };
        let hold_name = format!("{name}_hold");
        m.take_name(&hold_name)?;
        let hold_id = m.nodes.len() as u32;
        m.node_idx.insert(hold_name.clone(), hold_id);
        m.nodes.push(Node::Op {
            name: hold_name,
            op: Op::Mux,
            width,
            inputs: vec![*en, add_src, reg_src],
        });
        let hold_src = Src::Node {
            id: hold_id,
            sig: SIG_OUT,
            lo: 0,
            hi: width,
        };
        let rst_name = format!("{name}_rst");
        m.take_name(&rst_name)?;
        let rst_id = m.nodes.len() as u32;
        m.node_idx.insert(rst_name.clone(), rst_id);
        m.nodes.push(Node::Const {
            name: rst_name,
            width,
            value: reset.clone(),
        });
        let rst_src = Src::Node {
            id: rst_id,
            sig: SIG_OUT,
            lo: 0,
            hi: width,
        };
        let clr_name = format!("{name}_clr");
        m.take_name(&clr_name)?;
        let clr_id = m.nodes.len() as u32;
        m.node_idx.insert(clr_name.clone(), clr_id);
        m.nodes.push(Node::Op {
            name: clr_name,
            op: Op::Mux,
            width,
            inputs: vec![*clear, rst_src, hold_src],
        });
        let clr_src = Src::Node {
            id: clr_id,
            sig: SIG_OUT,
            lo: 0,
            hi: width,
        };
        m.nodes[reg_id as usize] = Node::Reg {
            name: name.into(),
            width,
            input: clr_src,
            reset,
            enable: None,
        };
        m.node_order = None;
        Ok(reg_src)
    }

    /// Like [`reg_rmw_add`](Self::reg_rmw_add) but gated: `acc <= en ? acc+add
    /// : acc`. With `reset` = 0 and `en` = `wake && !defect`, this is also the
    /// PE stuck-at-0 fault model (a disabled accumulator holds its reset value).
    pub fn reg_rmw_add_en(&mut self, name: &str, add: &Src, en: &Src, reset: Word) -> Result<Src> {
        let width = add.width();
        ensure!(
            reset.width() == width,
            "reg `{name}` reset width {} != {width}",
            reset.width()
        );
        ensure!(en.width() == 1, "reg `{name}` enable must be 1 bit");
        let m = self.mod_();
        m.take_name(name)?;
        let add_name = format!("{name}_nxt");
        m.take_name(&add_name)?;
        let reg_id = m.nodes.len() as u32;
        m.nodes.push(Node::Reg {
            name: name.into(),
            width,
            input: Src::Port {
                id: 0,
                lo: 0,
                hi: 0,
            },
            reset: reset.clone(),
            enable: Some(*en),
        });
        m.node_idx.insert(name.into(), reg_id);
        let reg_src = Src::Node {
            id: reg_id,
            sig: SIG_OUT,
            lo: 0,
            hi: width,
        };
        let add_id = m.nodes.len() as u32;
        m.node_idx.insert(add_name.clone(), add_id);
        m.nodes.push(Node::Op {
            name: add_name,
            op: Op::Add { signed: false },
            width,
            inputs: vec![reg_src, *add],
        });
        let add_src = Src::Node {
            id: add_id,
            sig: SIG_OUT,
            lo: 0,
            hi: width,
        };
        m.nodes[reg_id as usize] = Node::Reg {
            name: name.into(),
            width,
            input: add_src,
            reset,
            enable: Some(*en),
        };
        m.node_order = None;
        Ok(reg_src)
    }
}

/// Address width for `rows` entries.
pub fn addr_bits(rows: u32) -> u32 {
    if rows <= 1 {
        return 1;
    }
    32 - (rows - 1).leading_zeros()
}

/// Validate operand widths for a combinational op.
fn validate_op(m: &Module, op: Op, width: u32, inputs: &[Src]) -> Result<()> {
    let _ = m;
    match op {
        Op::Add { .. }
        | Op::Sub { .. }
        | Op::And
        | Op::Or
        | Op::Xor
        | Op::Not
        | Op::Neg
        | Op::Abs => {
            // Add/Sub/And/Or/Xor are binary; Not/Neg/Abs are unary.
            let expect = match op {
                Op::Not | Op::Neg | Op::Abs => inputs.len() == 1,
                _ => inputs.len() == 2,
            };
            ensure!(expect, "op {op:?} arity");
            for s in inputs {
                ensure!(
                    s.width() == width,
                    "op {op:?} operand width {} != {width}",
                    s.width()
                );
            }
        }
        Op::Mul { .. } => {
            ensure!(inputs.len() == 2, "mul arity");
            for s in inputs {
                ensure!(
                    s.width() == width,
                    "mul operand width {} != {width}",
                    s.width()
                );
            }
        }
        Op::Mux => {
            ensure!(inputs.len() == 3, "mux arity");
            ensure!(inputs[0].width() == 1, "mux sel must be 1 bit");
            ensure!(
                inputs[1].width() == width && inputs[2].width() == width,
                "mux arm width"
            );
        }
        Op::Eq { ow } | Op::Lt { ow, .. } => {
            ensure!(inputs.len() == 2, "compare arity");
            ensure!(width == 1, "compare output must be 1 bit");
            ensure!(
                inputs[0].width() == inputs[1].width(),
                "compare operand width mismatch"
            );
            ensure!(
                ow == inputs[0].width(),
                "compare ow {} != operand width",
                ow
            );
        }
        Op::Shl | Op::Shr | Op::Ashr => {
            ensure!(inputs.len() == 2, "shift arity");
            ensure!(
                inputs[0].width() == width,
                "shift value width {} != {width}",
                inputs[0].width()
            );
            ensure!(inputs[1].width() <= 64, "shift amount must be <= 64 bits");
        }
        Op::SignExt { from } | Op::ZeroExt { from } => {
            ensure!(inputs.len() == 1, "extend arity");
            ensure!(
                inputs[0].width() == from,
                "extend input width {} != {from}",
                inputs[0].width()
            );
            ensure!(width > from, "extend target must be wider");
        }
        Op::BitSlice { lo, hi } => {
            ensure!(inputs.len() == 1, "slice arity");
            ensure!(hi > lo, "empty slice");
            ensure!(hi <= inputs[0].width(), "slice beyond input width");
            ensure!(width == hi - lo, "slice output width mismatch");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::word::Word;

    fn top() -> Context {
        let mut ctx = Context::new();
        {
            let mut b = ctx.build("t");
            b.input("clk", 1).expect("clk");
            b.input("rst_n", 1).expect("rst");
        }
        ctx
    }

    #[test]
    fn op_width_validation() {
        let mut ctx = top();
        {
            let mut b = ctx.build("t");
            let x = b.input("x", 8).expect("x");
            let y = b.input("y", 16).expect("y");
            assert!(b.add("s", &x, &y).is_err(), "add: width mismatch");
            let n = b.not_("n", &x).expect("not");
            assert!(b.mux("m", &n, &n, &y).is_err(), "mux arm mismatch");
            let w = Word::from_u64(1, 8);
            let c = b.const_("c", w).expect("const");
            assert!(b.mux("m", &c, &x, &y).is_err(), "mux sel must be 1 bit");
            assert!(b.sign_ext("se", &x, 8).is_err(), "sign_ext must extend");
            assert!(b.sign_ext("se", &x, 16).is_ok());
            assert!(b.slice("sl", &x, 3, 3).is_err(), "empty slice");
            assert!(b.slice("sl2", &x, 0, 9).is_err(), "slice beyond width");
            assert!(b.slice("sl3", &x, 0, 8).is_ok(), "full-width slice is fine");
        }
    }

    #[test]
    fn fifo_depth_validation() {
        let mut ctx = top();
        {
            let mut b = ctx.build("t");
            let v = b.input("v", 1).expect("v");
            let d = b.input("d", 8).expect("d");
            let r = b.input("r", 1).expect("r");
            let wires = crate::ir::FifoWires {
                in_valid: v,
                in_data: d,
                out_ready: r,
            };
            assert!(b.fifo("f0", 1, 8, wires).is_err(), "depth 1");
            assert!(b.fifo("f1", 3, 8, wires).is_err(), "depth 3");
            assert!(b.fifo("f2", 4, 8, wires).is_ok(), "depth 4");
        }
    }

    #[test]
    fn sram_wire_validation() {
        let mut ctx = top();
        {
            let mut b = ctx.build("t");
            let one = b.input("p", 1).expect("p");
            let addr = b.input("a", 3).expect("a");
            let data = b.input("d", 8).expect("d");
            let wires = crate::ir::SramWires {
                wen: one,
                waddr: addr,
                wdata: data,
                ren: one,
                raddr: addr,
                mbist_en: one,
                mbist_wen: one,
                mbist_waddr: addr,
                mbist_wdata: data,
                mbist_raddr: addr,
            };
            let h = b.sram1rw("s0", 8, 8, wires).expect("sram");
            assert_eq!(h.rows, 8);
            assert_eq!(h.cols, 8);
            // wrong address width
            let bad = crate::ir::SramWires {
                waddr: data,
                ..wires
            };
            assert!(b.sram1rw("s1", 8, 8, bad).is_err(), "waddr width");
        }
    }

    #[test]
    fn instance_full_connectivity() {
        let mut ctx = Context::new();
        {
            let mut c = ctx.build("child");
            let clk = c.input("clk", 1).expect("clk");
            let rst = c.input("rst_n", 1).expect("rst");
            let x = c.input("x", 8).expect("x");
            let o = c.output("o", 8).expect("o");
            let r = c.reg("r", &x, Word::from_u64(7, 8), None).expect("reg");
            c.drive_output(o, &r).expect("drive");
            let _ = (clk, rst);
        }
        {
            let mut b = ctx.build("top");
            let clk = b.input("clk", 1).expect("clk");
            let rst = b.input("rst_n", 1).expect("rst");
            let x = b.input("x", 8).expect("x");
            // missing `rst_n`
            assert!(
                b.instance("bad1", "child", &[("clk", clk), ("x", x)])
                    .is_err(),
                "unconnected port"
            );
            // duplicated port
            assert!(
                b.instance(
                    "bad2",
                    "child",
                    &[("clk", clk), ("clk", clk), ("rst_n", rst), ("x", x)]
                )
                .is_err(),
                "duplicate port"
            );
            // wrong width
            let wide = b.input("wide", 16).expect("wide");
            assert!(
                b.instance(
                    "bad3",
                    "child",
                    &[("clk", clk), ("rst_n", rst), ("x", wide)]
                )
                .is_err(),
                "width mismatch"
            );
            // ok
            let u = b
                .instance("u0", "child", &[("clk", clk), ("rst_n", rst), ("x", x)])
                .expect("instance");
            assert!(u.out("nope").is_err(), "unknown child output");
            assert!(u.out_slice("o", 0, 9).is_err(), "slice beyond port");
            let o = u.out("o").expect("child out");
            assert_eq!(o.width(), 8);
            let o2 = u.out_slice("o", 3, 7).expect("child out slice");
            assert_eq!(o2.width(), 4);
        }
    }

    #[test]
    fn addr_bits_values() {
        assert_eq!(addr_bits(1), 1);
        assert_eq!(addr_bits(2), 1);
        assert_eq!(addr_bits(4), 2);
        assert_eq!(addr_bits(8), 3);
        assert_eq!(addr_bits(256), 8);
        assert_eq!(addr_bits(300), 9);
    }

    #[test]
    fn all_shift_and_unary_ops() {
        let mut ctx = top();
        {
            let mut b = ctx.build("t");
            let x = b.input("x", 16).expect("x");
            let amt = b.input("amt", 8).expect("amt");
            assert!(b.shl("s1", &x, &amt).is_ok());
            assert!(b.shr("s2", &x, &amt).is_ok());
            assert!(b.ashr("s3", &x, &amt).is_ok());
            let big = b.input("big", 65).expect("big");
            assert!(b.shl("s4", &x, &big).is_err(), "shift amount > 64");
            assert!(b.neg("n1", &x).is_ok());
            assert!(b.abs("a1", &x).is_ok());
            let z = b.input("z", 8).expect("z");
            assert!(b.zero_ext("ze", &z, 16).is_ok());
            assert!(b.zero_ext("ze2", &z, 8).is_err());
        }
    }
}
