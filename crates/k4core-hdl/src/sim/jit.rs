//! Cranelift JIT backend for [`CycleSim`] (the `jit` feature).
//!
//! The interpreter walks the compiled plan instruction by instruction. The
//! JIT compiles the *same* plan to native code instead: one
//! `extern "C" fn(*mut JitCtx)` per instance (the instance's whole
//! instruction stream, children called directly) plus one `k4_edge` for
//! the clock edge. Both mirror the interpreter's phase order exactly —
//! settle (DFS over the instance tree) then the two-phase plan/apply edge —
//! so the two backends are bit-identical by construction.
//!
//! # FFI contract
//!
//! Compiled code receives a single [`JitCtx`] pointer (`#[repr(C)]`, all
//! raw pointers into [`State`]/[`Program`], offsets baked in via
//! `offset_of!`). [`Jit::sync`] refreshes every pointer at the top of each
//! [`CycleSim::step`]. Plan arrays ([`SramPlan`]/[`FifoPlan`]) are
//! `#[repr(C)]` with fixed-width `u64` flags so generated code can
//! load/store them directly.
//!
//! Instructions the JIT does not inline (ops wider than 16 chunks,
//! multi-chunk multiplies, malformed slices — see [`route_op`]) call the
//! interpreter's [`exec_instr`] through the `k4core_jit_exec` symbol;
//! out-of-range registered SRAM addresses call `k4core_jit_oob`, which
//! prints the interpreter's message and aborts (compiled code cannot
//! unwind through the FFI boundary; no test depends on catching those
//! panics).
//!
//! # Safety of the generated memory accesses
//!
//! This module is the simulator's single `unsafe` boundary. The generated
//! loads/stores stay inside their allocations because:
//!
//! 1. **Slot loads are in-slot.** Every [`SrcRef`] read obeys
//!    `lo <= hi <= w` (enforced by [`check_meta`] for edge metadata and by
//!    [`route_op`] for instructions), so chunk indices derived from
//!    `[lo, hi)` stay inside the signal's `chunks_for(w)`-chunk slot.
//! 2. **Unaligned merge reads are masked.** A slice load at bit offset
//!    `b0 != 0` reads `src[c0 + 1]`, which may land exactly one chunk past
//!    the slot; the arena carries one pad chunk (see `compile`) so the
//!    read stays inside the allocation, and the top-chunk width mask
//!    always zeroes the garbage bits: `c0 + 1 == chunks_for(w)` with
//!    `b0 != 0` implies `w <= (c0 + 1) * 64`, hence
//!    `remain = hi - s0 <= w - s0 <= 64 - b0`, and the mask keeps only
//!    `remain` bits. `first_chunk_load` has no per-chunk mask, so it
//!    *skips* the one-past merge read instead (matching the interpreter's
//!    `slice::get(..).unwrap_or(0)` exactly).
//! 3. **Dynamic addresses are clamped or bounds-checked.** ROM indexes and
//!    SRAM comb-read addresses are `umin`-clamped with a `select` zeroing
//!    the out-of-range result; registered SRAM read/write addresses are
//!    range-checked in the generated code (aborting via `k4core_jit_oob`);
//!    FIFO ring indexes are masked to the (power-of-two) depth.
//! 4. **Fallback calls are sound.** `k4core_jit_exec` receives the live
//!    `Program`/`State` pointers from the same context and runs the very
//!    interpreter the `Interp` backend uses.

#![allow(unsafe_code)]

use super::*;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::immediates::Offset32;
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::{
    AbiParam, Block, FuncRef, Function, InstBuilder, MemFlags, TrapCode, UserFuncName, Value,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module, default_libcall_names};

/// Byte offset of a [`JitCtx`] field (baked into generated code;
/// `offset_of!` keeps it in sync with the layout).
macro_rules! ctx_off {
    ($f:ident) => {
        std::mem::offset_of!(JitCtx, $f) as i32
    };
}

/// The FFI context: one pointer per [`State`]/[`Program`] buffer the
/// compiled code touches. `#[repr(C)]`, fixed-width fields, offsets baked
/// into the generated code via [`ctx_off!`].
#[repr(C)]
pub(super) struct JitCtx {
    /// Flat chunk arena (combinational outputs, mirrors, port slots).
    arena: *mut u64,
    /// SRAM row memory.
    mem: *mut u64,
    /// Persistent register state (edge apply target).
    regs: *mut u64,
    /// Persistent SRAM `rdata` registers.
    rdata: *mut u64,
    /// Persistent FIFO rings.
    fifo_data: *mut u64,
    /// FIFO ring head indices (u32).
    fifo_head: *mut u32,
    /// FIFO occupancies (u32).
    fifo_count: *mut u32,
    /// Per-instance `rst_n` levels (0/1).
    rst_level: *mut u64,
    /// Per-reg enable flags at plan time (0/1).
    reg_dirty: *mut u64,
    /// Per-SRAM edge plan (plan phase -> apply phase).
    sram_plan: *const SramPlan,
    /// Per-FIFO edge plan.
    fifo_plan: *const FifoPlan,
    /// ROM constant data.
    rom_data: *const u64,
    /// Shift scratch (the interpreter's `work0`; sized `max_chunks`).
    work0: *mut u64,
    /// The compiled program (interpreter fallback only).
    prog: *const Program,
    /// The simulator state (interpreter fallback only).
    st: *mut State,
}

// ---- interpreter fallback symbols ----

/// Run one instruction through the interpreter (the JIT's fallback for
/// shapes it does not inline — see [`route_op`]). Baked call arguments:
/// the instruction's instance and position.
///
/// # Safety
/// Called only from compiled code with a valid [`JitCtx`] whose `prog` and
/// `st` pointers are live for the duration of the call (they point into
/// the `CycleSim` that owns the JIT).
extern "C" fn k4core_jit_exec(ctx: *mut JitCtx, inst: u32, pos: u32) {
    // SAFETY: see the module-level safety notes; `prog`/`st` are owned by
    // the `CycleSim` that built this JIT and outlive every compiled call.
    unsafe {
        let c = &*ctx;
        exec_instr(&*c.prog, &mut *c.st, inst as usize, pos as usize);
    }
}

/// Out-of-range registered SRAM address: print the interpreter's message
/// and abort — compiled code cannot unwind through the FFI boundary.
///
/// # Safety
/// Called only from compiled code with plain scalar arguments.
extern "C" fn k4core_jit_oob(kind: u32, addr: u64, rows: u64) {
    let what = if kind == 0 { "read" } else { "write" };
    eprintln!("sram {what} address {addr} out of range ({rows} rows)");
    std::process::abort()
}

// ---- the compiled JIT ----

/// A compiled JIT for one [`Program`].
pub(super) struct Jit {
    /// The FFI context (pointers refreshed by [`Jit::sync`]).
    pub(super) ctx: JitCtx,
    /// The JIT module — keeps the compiled code alive (dropping it frees
    /// the code buffers).
    _module: JITModule,
    /// Compiled top-instance entry (the same code as `k4_run_{top_idx}`).
    run_top_fn: extern "C" fn(*mut JitCtx),
    /// Compiled clock edge.
    edge_fn: extern "C" fn(*mut JitCtx),
}

impl Jit {
    /// Compiled top-instance entry point.
    pub(super) fn run_top(&self) -> extern "C" fn(*mut JitCtx) {
        self.run_top_fn
    }

    /// Compiled clock-edge entry point.
    pub(super) fn edge(&self) -> extern "C" fn(*mut JitCtx) {
        self.edge_fn
    }

    /// Refresh every context pointer (the Vec heap buffers are stable, but
    /// this stays correct across `CycleSim` moves).
    pub(super) fn sync(&mut self, prog: &Program, st: &mut State) {
        self.ctx.arena = st.arena.as_mut_ptr();
        self.ctx.mem = st.mem.as_mut_ptr();
        self.ctx.regs = st.regs.as_mut_ptr();
        self.ctx.rdata = st.rdata.as_mut_ptr();
        self.ctx.fifo_data = st.fifo_data.as_mut_ptr();
        self.ctx.fifo_head = st.fifo_head.as_mut_ptr();
        self.ctx.fifo_count = st.fifo_count.as_mut_ptr();
        self.ctx.rst_level = st.rst_level.as_mut_ptr();
        self.ctx.reg_dirty = st.reg_dirty.as_mut_ptr();
        self.ctx.sram_plan = st.sram_plan.as_ptr();
        self.ctx.fifo_plan = st.fifo_plan.as_ptr();
        self.ctx.rom_data = prog.rom_data.as_ptr();
        self.ctx.work0 = st.work0.as_mut_ptr();
        self.ctx.prog = prog;
        self.ctx.st = st;
    }

    /// Compile `prog` to native code.
    ///
    /// Returns `Err` when the host is not supported, the JIT compile
    /// fails, or the program carries metadata the JIT cannot represent
    /// ([`check_meta`]) — `SimBackend::Auto` treats any of those as a
    /// silent interpreter fallback.
    pub(super) fn build(prog: &Program) -> Result<Self> {
        // Probe host support *first*: `JITBuilder::new`/`with_isa` panic on
        // unsupported hosts, while `cranelift_native::builder` returns an
        // error (which becomes a fallback, not a crash).
        let isa_builder = cranelift_native::builder()
            .map_err(|e| anyhow::anyhow!("JIT host not supported: {e}"))?;
        let mut flag_builder = settings::builder();
        flag_builder
            .set("use_colocated_libcalls", "false")
            .map_err(|_| anyhow::anyhow!("JIT flag `use_colocated_libcalls` rejected"))?;
        flag_builder
            .set("is_pic", "false")
            .map_err(|_| anyhow::anyhow!("JIT flag `is_pic` rejected"))?;
        let isa = isa_builder
            .finish(settings::Flags::new(flag_builder))
            .map_err(|e| anyhow::anyhow!("JIT ISA setup failed: {e}"))?;
        let mut builder = JITBuilder::with_isa(isa, default_libcall_names());
        builder.symbol("k4core_jit_exec", k4core_jit_exec as *const u8);
        builder.symbol("k4core_jit_oob", k4core_jit_oob as *const u8);
        let mut module = JITModule::new(builder);

        check_meta(prog)?;

        // One function per instance + one edge function, all
        // `extern "C" fn(*mut JitCtx)`; instance calls are direct (the
        // module resolves them at finalize time).
        let sig = {
            let mut s = module.make_signature();
            s.params.push(AbiParam::new(types::I64));
            s
        };
        let mut fids = Vec::with_capacity(prog.insts.len());
        for i in 0..prog.insts.len() {
            let name = format!("k4_run_{i}");
            let fid = module
                .declare_function(&name, Linkage::Local, &sig)
                .map_err(|e| anyhow::anyhow!("declare `{name}`: {e}"))?;
            fids.push(fid);
        }
        let edge_fid = module
            .declare_function("k4_edge", Linkage::Local, &sig)
            .map_err(|e| anyhow::anyhow!("declare `k4_edge`: {e}"))?;

        // Interpreter-fallback imports (resolved from the symbol table).
        let mut exec_sig = module.make_signature();
        exec_sig.params.push(AbiParam::new(types::I64)); // ctx
        exec_sig.params.push(AbiParam::new(types::I32)); // inst
        exec_sig.params.push(AbiParam::new(types::I32)); // pos
        let exec_fid = module
            .declare_function("k4core_jit_exec", Linkage::Import, &exec_sig)
            .map_err(|e| anyhow::anyhow!("declare `k4core_jit_exec`: {e}"))?;
        let mut oob_sig = module.make_signature();
        oob_sig.params.push(AbiParam::new(types::I32)); // kind
        oob_sig.params.push(AbiParam::new(types::I64)); // addr
        oob_sig.params.push(AbiParam::new(types::I64)); // rows
        let oob_fid = module
            .declare_function("k4core_jit_oob", Linkage::Import, &oob_sig)
            .map_err(|e| anyhow::anyhow!("declare `k4core_jit_oob`: {e}"))?;

        // Define every instance function. (`CG` borrows the module mutably
        // for `declare_func_in_func`; it is created per function and
        // dropped before `define_function` re-borrows the module.)
        for (i, &fid) in fids.iter().enumerate() {
            let mut cctx = module.make_context();
            cctx.func =
                Function::with_name_signature(UserFuncName::user(0, fid.as_u32()), sig.clone());
            let mut fcx = FunctionBuilderContext::new();
            {
                let mut b = FunctionBuilder::new(&mut cctx.func, &mut fcx);
                let entry = b.create_block();
                b.switch_to_block(entry);
                b.append_block_params_for_function_params(entry);
                let ctx_val = b.block_params(entry)[0];
                let mut cg = CG {
                    prog,
                    module: &mut module,
                    fids: &fids,
                };
                cg.gen_instance(&mut b, i, ctx_val, exec_fid);
                b.ins().return_(&[]);
                b.seal_all_blocks();
                b.finalize();
            }
            module
                .define_function(fid, &mut cctx)
                .map_err(|e| anyhow::anyhow!("define `k4_run_{i}`: {e}"))?;
        }
        // Define the edge function.
        {
            let mut cctx = module.make_context();
            cctx.func = Function::with_name_signature(
                UserFuncName::user(0, edge_fid.as_u32()),
                sig.clone(),
            );
            let mut fcx = FunctionBuilderContext::new();
            {
                let mut b = FunctionBuilder::new(&mut cctx.func, &mut fcx);
                let entry = b.create_block();
                b.switch_to_block(entry);
                b.append_block_params_for_function_params(entry);
                let ctx_val = b.block_params(entry)[0];
                let mut cg = CG {
                    prog,
                    module: &mut module,
                    fids: &fids,
                };
                cg.gen_edge(&mut b, ctx_val, oob_fid);
                b.ins().return_(&[]);
                b.seal_all_blocks();
                b.finalize();
            }
            module
                .define_function(edge_fid, &mut cctx)
                .map_err(|e| anyhow::anyhow!("define `k4_edge`: {e}"))?;
        }

        // Link, then take the entry points.
        module
            .finalize_definitions()
            .map_err(|e| anyhow::anyhow!("JIT finalize: {e}"))?;
        let top_ptr = module.get_finalized_function(fids[prog.top_idx]);
        let edge_ptr = module.get_finalized_function(edge_fid);
        // SAFETY: both pointers are executable code compiled above with
        // signature `extern "C" fn(*mut JitCtx)` (`is_pic = false`, so
        // entries are direct, no PLT trampoline).
        let run_top_fn: extern "C" fn(*mut JitCtx) =
            unsafe { std::mem::transmute::<*const u8, extern "C" fn(*mut JitCtx)>(top_ptr) };
        let edge_fn: extern "C" fn(*mut JitCtx) =
            unsafe { std::mem::transmute::<*const u8, extern "C" fn(*mut JitCtx)>(edge_ptr) };

        Ok(Jit {
            ctx: JitCtx {
                arena: std::ptr::null_mut(),
                mem: std::ptr::null_mut(),
                regs: std::ptr::null_mut(),
                rdata: std::ptr::null_mut(),
                fifo_data: std::ptr::null_mut(),
                fifo_head: std::ptr::null_mut(),
                fifo_count: std::ptr::null_mut(),
                rst_level: std::ptr::null_mut(),
                reg_dirty: std::ptr::null_mut(),
                sram_plan: std::ptr::null(),
                fifo_plan: std::ptr::null(),
                rom_data: std::ptr::null(),
                work0: std::ptr::null_mut(),
                prog: std::ptr::null(),
                st: std::ptr::null_mut(),
            },
            _module: module,
            run_top_fn,
            edge_fn,
        })
    }
}

// ---- codegen ----

/// Per-function codegen state (the [`FunctionBuilder`] is passed per call).
///
/// Codegen discipline: `FunctionBuilder::ins` borrows the builder mutably,
/// so every operand is precomputed into a `let` before it is passed to an
/// `ins()` call — no nested `ins()` chains, no helper calls inside operand
/// positions.
struct CG<'a> {
    prog: &'a Program,
    module: &'a mut JITModule,
    fids: &'a [FuncId],
}

impl CG<'_> {
    // -- low-level helpers --

    fn i64c(&mut self, b: &mut FunctionBuilder, v: i64) -> Value {
        b.ins().iconst(types::I64, v)
    }

    fn i32c(&mut self, b: &mut FunctionBuilder, v: i32) -> Value {
        b.ins().iconst(types::I32, v as i64)
    }

    fn zero(&mut self, b: &mut FunctionBuilder) -> Value {
        self.i64c(b, 0)
    }

    fn one(&mut self, b: &mut FunctionBuilder) -> Value {
        self.i64c(b, 1)
    }

    /// `v != 0` as a 0/1 value (the interpreter's `!= 0` tests).
    fn ne01(&mut self, b: &mut FunctionBuilder, v: Value) -> Value {
        let z = self.zero(b);
        let ne = b.ins().icmp(IntCC::NotEqual, v, z);
        // `icmp` yields I8 (the scalar truthy type); widen to I64 so the
        // 0/1 result can feed `select` arms and arithmetic (which are I64).
        b.ins().uextend(types::I64, ne)
    }

    /// Load a `JitCtx` pointer field.
    fn ctx_load(&mut self, b: &mut FunctionBuilder, ctx_val: Value, off: i32) -> Value {
        b.ins()
            .load(types::I64, MemFlags::new(), ctx_val, Offset32::from(off))
    }

    /// Load a u64 at `base + off` (folding `off` into the instruction when
    /// it fits the 32-bit offset, else via `iadd_imm`).
    fn ld_at(&mut self, b: &mut FunctionBuilder, base: Value, off: i64) -> Value {
        match i32::try_from(off) {
            Ok(o) => b
                .ins()
                .load(types::I64, MemFlags::new(), base, Offset32::from(o)),
            Err(_) => {
                let p = b.ins().iadd_imm(base, off);
                b.ins()
                    .load(types::I64, MemFlags::new(), p, Offset32::from(0))
            }
        }
    }

    fn st_at(&mut self, b: &mut FunctionBuilder, base: Value, off: i64, val: Value) {
        match i32::try_from(off) {
            Ok(o) => {
                b.ins().store(MemFlags::new(), val, base, Offset32::from(o));
            }
            Err(_) => {
                let p = b.ins().iadd_imm(base, off);
                b.ins().store(MemFlags::new(), val, p, Offset32::from(0));
            }
        }
    }

    /// Load/store a u32 (FIFO head/count) at `base + off`.
    fn ld_i32(&mut self, b: &mut FunctionBuilder, base: Value, off: i64) -> Value {
        match i32::try_from(off) {
            Ok(o) => b
                .ins()
                .load(types::I32, MemFlags::new(), base, Offset32::from(o)),
            Err(_) => {
                let p = b.ins().iadd_imm(base, off);
                b.ins()
                    .load(types::I32, MemFlags::new(), p, Offset32::from(0))
            }
        }
    }

    fn st_i32(&mut self, b: &mut FunctionBuilder, base: Value, off: i64, val: Value) {
        match i32::try_from(off) {
            Ok(o) => {
                b.ins().store(MemFlags::new(), val, base, Offset32::from(o));
            }
            Err(_) => {
                let p = b.ins().iadd_imm(base, off);
                b.ins().store(MemFlags::new(), val, p, Offset32::from(0));
            }
        }
    }

    /// Load one arena chunk of the slot `sr` (full-signal slot base +
    /// `chunk`). In-slot by the `lo <= hi <= w` routing invariant.
    fn ld_slot(&mut self, b: &mut FunctionBuilder, arena: Value, sr: &SrcRef, chunk: u32) -> Value {
        let off = (sr.off as i64) * 8 + (chunk as i64) * 8;
        self.ld_at(b, arena, off)
    }

    /// Load the `[lo, hi)` slice of `sr` as `chunks_for(hi - lo)` values,
    /// exactly mirroring `slice_into` (the interpreter's slice extraction).
    ///
    /// The unaligned merge read may land one chunk past the slot; see the
    /// module-level safety notes (pad chunk + top-chunk mask).
    fn slice_load(&mut self, b: &mut FunctionBuilder, arena: Value, sr: &SrcRef) -> Vec<Value> {
        let width = sr.hi.saturating_sub(sr.lo);
        let n = chunks_for(width);
        let mut out = Vec::with_capacity(n);
        if width == 0 {
            return out;
        }
        if sr.lo % 64 == 0 && width % 64 == 0 {
            // Aligned: straight chunk copy (all in-slot).
            let c0 = sr.lo / 64;
            for k in 0..n {
                out.push(self.ld_slot(b, arena, sr, c0 + k as u32));
            }
            return out;
        }
        for k in 0..n {
            let s0 = sr.lo + (k as u32) * 64;
            let c0 = s0 / 64;
            let b0 = s0 % 64;
            let base = self.ld_slot(b, arena, sr, c0);
            let b0v = self.i64c(b, b0 as i64);
            let mut v = b.ins().ushr(base, b0v);
            if b0 != 0 {
                let up = self.ld_slot(b, arena, sr, c0 + 1);
                let sh = self.i64c(b, (64 - b0) as i64);
                let shifted = b.ins().ishl(up, sh);
                v = b.ins().bor(v, shifted);
            }
            let remain = width - (k as u32) * 64;
            if remain < 64 {
                let m = self.i64c(b, width_mask(remain) as i64);
                v = b.ins().band(v, m);
            }
            out.push(v);
        }
        out
    }

    /// `first_chunk_at` semantics: chunk 0 of the `[lo, hi)` slice as a
    /// single value (enables, addresses, ROM index).
    ///
    /// Unlike the slice loads (masked per chunk), the one-past merge read
    /// is *skipped* here — matching the interpreter's
    /// `slice::get(..).unwrap_or(0)` exactly.
    fn first_chunk_load(&mut self, b: &mut FunctionBuilder, arena: Value, sr: &SrcRef) -> Value {
        let width = sr.hi.saturating_sub(sr.lo);
        if width == 0 {
            return self.zero(b);
        }
        let c0 = sr.lo / 64;
        let b0 = sr.lo % 64;
        let cw = chunks_for(sr.w) as u32;
        let base = self.ld_slot(b, arena, sr, c0);
        let b0v = self.i64c(b, b0 as i64);
        let mut v = b.ins().ushr(base, b0v);
        if b0 != 0 && c0 + 1 < cw {
            let up = self.ld_slot(b, arena, sr, c0 + 1);
            let sh = self.i64c(b, (64 - b0) as i64);
            let shifted = b.ins().ishl(up, sh);
            v = b.ins().bor(v, shifted);
        }
        if width < 64 {
            let m = self.i64c(b, width_mask(width) as i64);
            v = b.ins().band(v, m);
        }
        v
    }

    /// Sign bit of `v` at bit position `sb` (the `signed_negative` test).
    fn sign_bit(&mut self, b: &mut FunctionBuilder, v: Value, sb: u32) -> Value {
        let sh = self.i64c(b, (sb % 64) as i64);
        let shifted = b.ins().ushr(v, sh);
        let one = self.one(b);
        b.ins().band(shifted, one)
    }

    /// Top-chunk width mask (the `mask_top` constant), if any.
    fn top_mask(&mut self, b: &mut FunctionBuilder, width: u32) -> Option<Value> {
        let rem = width % 64;
        if rem != 0 {
            Some(self.i64c(b, width_mask(rem) as i64))
        } else {
            None
        }
    }

    /// Store one op-result chunk, applying the top-chunk mask.
    #[allow(clippy::too_many_arguments)]
    fn st_res(
        &mut self,
        b: &mut FunctionBuilder,
        arena: Value,
        out: u32,
        k: usize,
        n: usize,
        width: u32,
        v: Value,
    ) {
        let mut v = v;
        if k + 1 == n {
            if let Some(m) = self.top_mask(b, width) {
                v = b.ins().band(v, m);
            }
        }
        self.st_at(b, arena, (out as i64 + k as i64) * 8, v);
    }

    /// Load `work0[idx]` (idx already clamped to `[0, n-1]`).
    fn ld_w0(&mut self, b: &mut FunctionBuilder, work0: Value, idx: Value) -> Value {
        let eight = self.i64c(b, 8);
        let scaled = b.ins().imul(idx, eight);
        let addr = b.ins().iadd(work0, scaled);
        b.ins()
            .load(types::I64, MemFlags::new(), addr, Offset32::from(0))
    }

    // -- fallback / abort calls --

    /// Call the interpreter for one instruction (`exec_instr`).
    fn call_fallback(
        &mut self,
        b: &mut FunctionBuilder,
        ctx_val: Value,
        exec_fid: FuncId,
        inst: usize,
        pos: usize,
    ) {
        let f: FuncRef = self.module.declare_func_in_func(exec_fid, b.func);
        let inst_v = self.i32c(b, inst as i32);
        let pos_v = self.i32c(b, pos as i32);
        b.ins().call(f, &[ctx_val, inst_v, pos_v]);
    }

    /// Out-of-range registered SRAM address: report + trap.
    fn call_oob(
        &mut self,
        b: &mut FunctionBuilder,
        oob_fid: FuncId,
        kind: i32,
        addr: Value,
        rows: u64,
    ) {
        let f: FuncRef = self.module.declare_func_in_func(oob_fid, b.func);
        let k = self.i32c(b, kind);
        let r = self.i64c(b, rows as i64);
        b.ins().call(f, &[k, addr, r]);
        b.ins().trap(TrapCode::HEAP_OUT_OF_BOUNDS);
    }

    // -- instruction streams --

    /// Generate one instance's whole instruction stream.
    fn gen_instance(
        &mut self,
        b: &mut FunctionBuilder,
        inst: usize,
        ctx_val: Value,
        exec_fid: FuncId,
    ) {
        let arena = self.ctx_load(b, ctx_val, ctx_off!(arena));
        for (pos, ins) in self.prog.insts[inst].stream.iter().enumerate() {
            self.gen_instr(b, ctx_val, arena, inst, pos, *ins, exec_fid);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gen_instr(
        &mut self,
        b: &mut FunctionBuilder,
        ctx_val: Value,
        arena: Value,
        inst: usize,
        pos: usize,
        ins: Instr,
        exec_fid: FuncId,
    ) {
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
                let ins_arr = [in0, in1, in2];
                if route_op(op, width, n_in, &ins_arr) {
                    self.call_fallback(b, ctx_val, exec_fid, inst, pos);
                } else {
                    self.gen_op(b, ctx_val, arena, op, width, out, n_in, &ins_arr);
                }
            }
            Instr::Rom {
                data_off,
                data_len,
                width,
                out,
                idx,
            } => {
                if chunks_for(width) > 16 || idx.lo >= idx.hi || idx.hi > idx.w {
                    self.call_fallback(b, ctx_val, exec_fid, inst, pos);
                    return;
                }
                self.gen_rom(b, ctx_val, arena, data_off, data_len, width, out, idx);
            }
            Instr::SramComb {
                mem_base,
                stride,
                rows,
                raddr,
                out,
            } => {
                if stride > 16 || raddr.lo >= raddr.hi || raddr.hi > raddr.w {
                    self.call_fallback(b, ctx_val, exec_fid, inst, pos);
                    return;
                }
                self.gen_scomb(b, ctx_val, arena, mem_base, stride, rows, raddr, out);
            }
            Instr::Inst {
                child,
                conns_off,
                conns_len,
            } => {
                let conns =
                    &self.prog.conns[conns_off as usize..conns_off as usize + conns_len as usize];
                if conns
                    .iter()
                    .any(|c| c.n > 16 || c.sr.lo >= c.sr.hi || c.sr.hi > c.sr.w)
                {
                    self.call_fallback(b, ctx_val, exec_fid, inst, pos);
                    return;
                }
                for c in conns {
                    let vals = self.slice_load(b, arena, &c.sr);
                    for (k, v) in vals.iter().enumerate() {
                        self.st_at(b, arena, (c.dst as i64 + k as i64) * 8, *v);
                    }
                }
                let f: FuncRef = self
                    .module
                    .declare_func_in_func(self.fids[child as usize], b.func);
                b.ins().call(f, &[ctx_val]);
            }
        }
    }

    // -- ops --

    // Multi-chunk codegen iterates chunk indices `0..n` directly: the bound is
    // the semantic chunk count (`chunks_for(width)`), not a slice length, and
    // SignExt/ZeroExt zero-fill past the input's own chunk count, so an
    // iterator rewrite would be wrong there.
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn gen_op(
        &mut self,
        b: &mut FunctionBuilder,
        ctx_val: Value,
        arena: Value,
        op: Op,
        width: u32,
        out: u32,
        n_in: u8,
        ins: &[SrcRef; 3],
    ) {
        let n = chunks_for(width);

        // Load the op inputs as slice values (routing guarantees the
        // shapes). BitSlice loads a composed SrcRef instead, so it skips
        // this.
        let iv: Vec<Vec<Value>> = if matches!(op, Op::BitSlice { .. }) {
            Vec::new()
        } else {
            (0..n_in as usize)
                .map(|j| self.slice_load(b, arena, &ins[j]))
                .collect()
        };

        match op {
            Op::Add { .. } | Op::Sub { .. } => {
                // Carry chains from primitives (cranelift 0.113 has no
                // x64 lowering for `uadd_overflow_cin`/`usub_overflow_bin`):
                // per chunk, `t = a ± b`, `s = t ± carry`, and the
                // carry-out is the OR of the two unsigned borrow/carry
                // tests (they are never both 1, and `s` is the wrapped
                // chunk sum — bit-identical to the interpreter's
                // `wrapping_add`/`wrapping_sub` chain).
                let sub = matches!(op, Op::Sub { .. });
                let (a, c) = (&iv[0], &iv[1]);
                let mut carry = self.zero(b);
                for k in 0..n {
                    let (s, cout) = if sub {
                        let t = b.ins().isub(a[k], c[k]);
                        let c1 = b.ins().icmp(IntCC::UnsignedLessThan, a[k], c[k]);
                        let s = b.ins().isub(t, carry);
                        let c2 = b.ins().icmp(IntCC::UnsignedLessThan, t, carry);
                        let cb = b.ins().bor(c1, c2);
                        let cout = b.ins().uextend(types::I64, cb);
                        (s, cout)
                    } else {
                        let t = b.ins().iadd(a[k], c[k]);
                        let c1 = b.ins().icmp(IntCC::UnsignedLessThan, t, a[k]);
                        let s = b.ins().iadd(t, carry);
                        let c2 = b.ins().icmp(IntCC::UnsignedLessThan, s, t);
                        let cb = b.ins().bor(c1, c2);
                        let cout = b.ins().uextend(types::I64, cb);
                        (s, cout)
                    };
                    self.st_res(b, arena, out, k, n, width, s);
                    carry = cout;
                }
            }
            Op::And | Op::Or | Op::Xor => {
                let (a, c) = (&iv[0], &iv[1]);
                for k in 0..n {
                    let v = match op {
                        Op::And => b.ins().band(a[k], c[k]),
                        Op::Or => b.ins().bor(a[k], c[k]),
                        _ => b.ins().bxor(a[k], c[k]),
                    };
                    self.st_res(b, arena, out, k, n, width, v);
                }
            }
            Op::Not => {
                let a = &iv[0];
                for k in 0..n {
                    let v = b.ins().bnot(a[k]);
                    self.st_res(b, arena, out, k, n, width, v);
                }
            }
            Op::Mux => {
                // sel = input chunk 0 (1 bit, already masked); arms are
                // `width`-wide.
                let sel = self.ne01(b, iv[0][0]);
                let (a, c) = (&iv[1], &iv[2]);
                for k in 0..n {
                    let v = b.ins().select(sel, a[k], c[k]);
                    self.st_res(b, arena, out, k, n, width, v);
                }
            }
            Op::Eq { .. } => {
                // AND-accumulate chunk equalities (all chunks equal).
                let (a, c) = (&iv[0], &iv[1]);
                let mut acc = self.one(b);
                for k in 0..a.len().max(c.len()) {
                    let eq8 = b.ins().icmp(IntCC::Equal, a[k], c[k]);
                    let eq = b.ins().uextend(types::I64, eq8);
                    acc = b.ins().band(acc, eq);
                }
                self.st_at(b, arena, out as i64 * 8, acc);
            }
            Op::Lt { signed, ow } => {
                // Unsigned: ascending chunks, later (higher) differences
                // overwrite — the highest differing chunk wins.
                let (a, c) = (&iv[0], &iv[1]);
                let mut acc = self.zero(b);
                for k in 0..a.len().max(c.len()) {
                    let ne = b.ins().icmp(IntCC::NotEqual, a[k], c[k]);
                    let lt8 = b.ins().icmp(IntCC::UnsignedLessThan, a[k], c[k]);
                    let lt = b.ins().uextend(types::I64, lt8);
                    acc = b.ins().select(ne, lt, acc);
                }
                if signed {
                    // Sign bits differ: the negative operand is smaller.
                    let sb = ow - 1;
                    let an = self.sign_bit(b, a[(sb / 64) as usize], sb);
                    let bn = self.sign_bit(b, c[(sb / 64) as usize], sb);
                    let ne = b.ins().icmp(IntCC::NotEqual, an, bn);
                    acc = b.ins().select(ne, an, acc);
                }
                self.st_at(b, arena, out as i64 * 8, acc);
            }
            Op::Shl | Op::Shr | Op::Ashr => {
                self.gen_shift(b, ctx_val, arena, op, width, out, &iv);
            }
            Op::SignExt { from } => {
                // Per-chunk sign-fill masks are compile-time constants
                // (the interpreter's formula, evaluated per chunk).
                let a = &iv[0];
                let in_n = a.len();
                let sign_chunk = ((from - 1) / 64) as usize;
                let neg = self.sign_bit(b, a[sign_chunk], from - 1);
                let neg_ne = self.ne01(b, neg);
                for k in 0..n {
                    let lo_bit = (k as u32) * 64;
                    let mut v = if k < in_n { a[k] } else { self.zero(b) };
                    let fc = from.saturating_sub(lo_bit);
                    let wc = width.saturating_sub(lo_bit);
                    if fc < wc && fc < 64 {
                        let m: u64 = if fc == 0 {
                            width_mask(wc.min(64))
                        } else {
                            !((1u64 << fc) - 1) & width_mask(wc.min(64))
                        };
                        if m != 0 {
                            let mv = self.i64c(b, m as i64);
                            let filled = b.ins().bor(v, mv);
                            v = b.ins().select(neg_ne, filled, v);
                        }
                    }
                    self.st_res(b, arena, out, k, n, width, v);
                }
            }
            Op::ZeroExt { .. } => {
                let a = &iv[0];
                let in_n = a.len();
                for k in 0..n {
                    let v = if k < in_n { a[k] } else { self.zero(b) };
                    self.st_res(b, arena, out, k, n, width, v);
                }
            }
            Op::BitSlice { lo, hi } => {
                // One composed-src slice load: the input slice range
                // composed into the full-signal slot. The builder
                // guarantees `hi <= input width`, so it is in-slot.
                let composed = SrcRef {
                    off: ins[0].off,
                    w: ins[0].w,
                    lo: ins[0].lo + lo,
                    hi: ins[0].lo + hi,
                };
                let vals = self.slice_load(b, arena, &composed);
                for (k, v) in vals.iter().enumerate() {
                    self.st_at(b, arena, (out as i64 + k as i64) * 8, *v);
                }
            }
            Op::Neg => {
                // -x = !x + 1: increment the complement with a carry chain
                // (chunk 0 seeded with +1; the addend is 0, so the
                // carry-out of each chunk is just `s <u !x`).
                let a = &iv[0];
                let mut carry = self.one(b);
                for k in 0..n {
                    let notv = b.ins().bnot(a[k]);
                    let s = b.ins().iadd(notv, carry);
                    let cout8 = b.ins().icmp(IntCC::UnsignedLessThan, s, notv);
                    let cout = b.ins().uextend(types::I64, cout8);
                    self.st_res(b, arena, out, k, n, width, s);
                    carry = cout;
                }
            }
            Op::Abs => {
                // Compute the negation (!x + 1 carry chain) unconditionally;
                // select per chunk on the sign bit (branch-free, mirrors
                // `abs` semantics).
                let a = &iv[0];
                let sb = width - 1;
                let neg = self.sign_bit(b, a[(sb / 64) as usize], sb);
                let neg_ne = self.ne01(b, neg);
                let mut carry = self.one(b);
                for k in 0..n {
                    let notv = b.ins().bnot(a[k]);
                    let s = b.ins().iadd(notv, carry);
                    let cout8 = b.ins().icmp(IntCC::UnsignedLessThan, s, notv);
                    carry = b.ins().uextend(types::I64, cout8);
                    let v = b.ins().select(neg_ne, s, a[k]);
                    self.st_res(b, arena, out, k, n, width, v);
                }
            }
            Op::Mul { .. } => {
                // Routing guarantees a single chunk here (n == 1).
                let a = iv[0][0];
                let c = iv[1][0];
                let sb = width - 1;
                let an = self.sign_bit(b, a, sb);
                let bn = self.sign_bit(b, c, sb);
                let an_ne = self.ne01(b, an);
                let bn_ne = self.ne01(b, bn);
                let zero = self.zero(b);
                // Magnitudes (two's-complement negate where negative; the
                // final width mask absorbs the 2^64-vs-2^width difference).
                let neg_a = b.ins().isub(zero, a);
                let ma = b.ins().select(an_ne, neg_a, a);
                let neg_c = b.ins().isub(zero, c);
                let mb = b.ins().select(bn_ne, neg_c, c);
                let p = b.ins().imul(ma, mb);
                let xor_ab = b.ins().bxor(an, bn);
                let sign_diff = b.ins().icmp(IntCC::NotEqual, xor_ab, zero);
                let neg_p = b.ins().isub(zero, p);
                let res = b.ins().select(sign_diff, neg_p, p);
                self.st_res(b, arena, out, 0, 1, width, res);
            }
        }
    }

    /// Shifts: materialize the value operand into `work0` so the runtime
    /// shift amount can index it (loads are clamped + `select`-gated to
    /// match the interpreter's bounds checks; the `>> (64 - bit)` merge
    /// term uses a `select`-gated effective shift to avoid shift-by-64).
    // Chunk-index iteration (`0..n`) is intentional here; see `gen_op`.
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn gen_shift(
        &mut self,
        b: &mut FunctionBuilder,
        ctx_val: Value,
        arena: Value,
        op: Op,
        width: u32,
        out: u32,
        iv: &[Vec<Value>],
    ) {
        let n = chunks_for(width);
        let work0 = self.ctx_load(b, ctx_val, ctx_off!(work0));
        let v = &iv[0];
        let amt = iv[1][0];
        // amt_eff = min(amount, width); word = amt_eff / 64; bit = amt_eff % 64.
        let width_c = self.i64c(b, width as i64);
        let amt_eff = b.ins().umin(amt, width_c);
        let six = self.i64c(b, 6);
        let word = b.ins().ushr(amt_eff, six);
        let m63 = self.i64c(b, 63);
        let bit = b.ins().band(amt_eff, m63);
        // The merge term shifts by `64 - bit` when `bit != 0`, else 0
        // (gated to zero anyway — keeps the shift amount in `[0, 63]`).
        let bit_ne = self.ne01(b, bit);
        let c64 = self.i64c(b, 64);
        let zero = self.zero(b);
        let inv_bit = b.ins().isub(c64, bit);
        let eff = b.ins().select(bit_ne, inv_bit, zero);
        // Materialize the value operand into work0 for runtime indexing.
        for k in 0..n {
            self.st_at(b, work0, (k as i64) * 8, v[k]);
        }
        let n_c = self.i64c(b, n as i64);
        let n_m1 = self.i64c(b, (n as i64) - 1);
        let one = self.one(b);
        let ash = matches!(op, Op::Ashr);
        let shl = matches!(op, Op::Shl);
        // ASHR sign bit (hoisted — loop-invariant).
        let neg_ne = if ash {
            let sb = width - 1;
            let neg = self.sign_bit(b, v[(sb / 64) as usize], sb);
            self.ne01(b, neg)
        } else {
            zero
        };
        for i in 0..n {
            let i_c = self.i64c(b, i as i64);
            let mut val;
            if shl {
                // Result chunk i = v[i - word] << bit, with the top `bit`
                // bits spilling down from v[i - word - 1].
                let src_raw = b.ins().isub(i_c, word);
                let valid = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, i_c, word);
                let src_c = b.ins().select(valid, src_raw, zero);
                let main = self.ld_w0(b, work0, src_c);
                let main_shl = b.ins().ishl(main, bit);
                val = b.ins().select(valid, main_shl, zero);
                // merge: bit != 0 && src > 0
                let src_pos = self.ne01(b, src_c);
                let srcm1 = b.ins().isub(src_c, one);
                let srcm1_c = b.ins().select(src_pos, srcm1, zero);
                let mload = self.ld_w0(b, work0, srcm1_c);
                let mshift = b.ins().ushr(mload, eff);
                let merge_gated = b.ins().select(src_pos, mshift, zero);
                let merge = b.ins().select(bit_ne, merge_gated, zero);
                val = b.ins().bor(val, merge);
            } else {
                // Result chunk i = v[i + word] >> bit, with the top `bit`
                // bits spilling down from v[i + word + 1].
                let src = b.ins().iadd(i_c, word);
                let valid = b.ins().icmp(IntCC::UnsignedLessThan, src, n_c);
                let src_c = b.ins().umin(src, n_m1);
                let main = self.ld_w0(b, work0, src_c);
                let main_shr = b.ins().ushr(main, bit);
                val = b.ins().select(valid, main_shr, zero);
                // merge: bit != 0 && src + 1 < n
                let srcp1 = b.ins().iadd(src, one);
                let valid_p = b.ins().icmp(IntCC::UnsignedLessThan, srcp1, n_c);
                let srcp1_c = b.ins().umin(srcp1, n_m1);
                let mload = self.ld_w0(b, work0, srcp1_c);
                let mshift = b.ins().ishl(mload, eff);
                let merge_gated = b.ins().select(valid_p, mshift, zero);
                let merge = b.ins().select(bit_ne, merge_gated, zero);
                val = b.ins().bor(val, merge);
                if ash {
                    // Sign-fill the bits above the shifted data in this
                    // chunk (interpreter: `data_hi < 64` gate).
                    let lo_bit = self.i64c(b, (i as i64) * 64);
                    let t1 = b.ins().isub(width_c, amt_eff);
                    let t = b.ins().isub(t1, lo_bit);
                    let t_neg = b.ins().icmp(IntCC::SignedLessThan, t, zero);
                    let t_clamped = b.ins().select(t_neg, zero, t);
                    let dh = b.ins().umin(t_clamped, c64);
                    let dh_lt = b.ins().icmp(IntCC::UnsignedLessThan, dh, c64);
                    // fill = !((1 << min(dh, 63)) - 1); dh == 0 gives all-ones.
                    let dh63 = b.ins().umin(dh, m63);
                    let one_sh = b.ins().ishl(one, dh63);
                    let minus_one = b.ins().isub(one_sh, one);
                    let mask = b.ins().bnot(minus_one);
                    let filled = b.ins().bor(val, mask);
                    let fill_applied = b.ins().select(dh_lt, filled, val);
                    val = b.ins().select(neg_ne, fill_applied, val);
                }
            }
            self.st_res(b, arena, out, i, n, width, val);
        }
    }

    // Codegen emitter: each argument is a distinct piece of the ROM instruction.
    #[allow(clippy::too_many_arguments)]
    fn gen_rom(
        &mut self,
        b: &mut FunctionBuilder,
        ctx_val: Value,
        arena: Value,
        data_off: u32,
        data_len: u32,
        width: u32,
        out: u32,
        idx: SrcRef,
    ) {
        let n = chunks_for(width);
        // Zero-fill the output slot (chunk 0 gets the entry).
        for k in 1..n {
            let z = self.zero(b);
            self.st_at(b, arena, (out as i64 + k as i64) * 8, z);
        }
        if data_len == 0 {
            let z = self.zero(b);
            self.st_at(b, arena, out as i64 * 8, z);
            return;
        }
        let rom = self.ctx_load(b, ctx_val, ctx_off!(rom_data));
        let i = self.first_chunk_load(b, arena, &idx);
        let len_c = self.i64c(b, data_len as i64);
        let valid = b.ins().icmp(IntCC::UnsignedLessThan, i, len_c);
        // Clamp the load index (OOB selects 0 below).
        let len_m1 = self.i64c(b, (data_len as i64) - 1);
        let idx_c = b.ins().umin(i, len_m1);
        let base = b.ins().iadd_imm(rom, (data_off as i64) * 8);
        let eight = self.i64c(b, 8);
        let scaled = b.ins().imul(idx_c, eight);
        let addr = b.ins().iadd(base, scaled);
        let entry = b
            .ins()
            .load(types::I64, MemFlags::new(), addr, Offset32::from(0));
        let z = self.zero(b);
        let v = b.ins().select(valid, entry, z);
        self.st_at(b, arena, out as i64 * 8, v);
    }

    // Codegen emitter: each argument is a distinct piece of the SRAM instruction.
    #[allow(clippy::too_many_arguments)]
    fn gen_scomb(
        &mut self,
        b: &mut FunctionBuilder,
        ctx_val: Value,
        arena: Value,
        mem_base: u32,
        stride: u32,
        rows: u32,
        raddr: SrcRef,
        out: u32,
    ) {
        let mem = self.ctx_load(b, ctx_val, ctx_off!(mem));
        let n = stride as usize;
        let addr = self.first_chunk_load(b, arena, &raddr);
        let rows_c = self.i64c(b, rows as i64);
        let valid = b.ins().icmp(IntCC::UnsignedLessThan, addr, rows_c);
        // Clamp the load row (OOB selects zeros below).
        let rows_m1 = self.i64c(b, (rows as i64) - 1);
        let addr_c = b.ins().umin(addr, rows_m1);
        let base = b.ins().iadd_imm(mem, (mem_base as i64) * 8);
        let stride8 = self.i64c(b, (stride as i64) * 8);
        let scaled = b.ins().imul(addr_c, stride8);
        let row = b.ins().iadd(base, scaled);
        let z = self.zero(b);
        for k in 0..n {
            let v = self.ld_at(b, row, (k as i64) * 8);
            let sel = b.ins().select(valid, v, z);
            self.st_at(b, arena, ((out + k as u32) as i64) * 8, sel);
        }
    }

    // -- clock edge --

    /// Generate the clock edge: the interpreter's two-phase plan/apply
    /// over the frozen arena (plan stores to the `reg_dirty`/`sram_plan`/
    /// `fifo_plan` arrays; apply loads them). No phis — nothing flows
    /// between blocks except through memory.
    // Chunk-index iteration (`0..m.len` / `0..m.stride`) is intentional; see
    // `gen_op`.
    #[allow(clippy::needless_range_loop)]
    fn gen_edge(&mut self, b: &mut FunctionBuilder, ctx_val: Value, oob_fid: FuncId) {
        let arena = self.ctx_load(b, ctx_val, ctx_off!(arena));
        let mem = self.ctx_load(b, ctx_val, ctx_off!(mem));
        let regs = self.ctx_load(b, ctx_val, ctx_off!(regs));
        let rdata = self.ctx_load(b, ctx_val, ctx_off!(rdata));
        let fifo_data = self.ctx_load(b, ctx_val, ctx_off!(fifo_data));
        let fifo_head = self.ctx_load(b, ctx_val, ctx_off!(fifo_head));
        let fifo_count = self.ctx_load(b, ctx_val, ctx_off!(fifo_count));
        let rst_level = self.ctx_load(b, ctx_val, ctx_off!(rst_level));
        let reg_dirty = self.ctx_load(b, ctx_val, ctx_off!(reg_dirty));
        let sram_plan = self.ctx_load(b, ctx_val, ctx_off!(sram_plan));
        let fifo_plan = self.ctx_load(b, ctx_val, ctx_off!(fifo_plan));
        let zero = self.zero(b);
        let sram_stride = std::mem::size_of::<SramPlan>() as i64;
        let fifo_stride = std::mem::size_of::<FifoPlan>() as i64;

        // ---- plan phase (pre-edge state; the arena stays frozen) ----
        for (ri, m) in self.prog.regs.iter().enumerate() {
            let dirty = match m.en {
                None => self.one(b),
                Some(sr) => {
                    let en = self.first_chunk_load(b, arena, &sr);
                    self.ne01(b, en)
                }
            };
            self.st_at(b, reg_dirty, (ri as i64) * 8, dirty);
        }
        for (si, m) in self.prog.srams.iter().enumerate() {
            let mb_en = self.first_chunk_load(b, arena, &m.mbist_en);
            let mb_ne = self.ne01(b, mb_en);
            let one = self.one(b);
            let ren_w = self.first_chunk_load(b, arena, &m.ren);
            let ren_ne = self.ne01(b, ren_w);
            let ren_v = b.ins().select(mb_ne, one, ren_ne);
            let mb_raddr = self.first_chunk_load(b, arena, &m.mbist_raddr);
            let raddr_w = self.first_chunk_load(b, arena, &m.raddr);
            let raddr_v = b.ins().select(mb_ne, mb_raddr, raddr_w);
            let mb_wen = self.first_chunk_load(b, arena, &m.mbist_wen);
            let mb_wen_ne = self.ne01(b, mb_wen);
            let wen_w = self.first_chunk_load(b, arena, &m.wen);
            let wen_ne = self.ne01(b, wen_w);
            let wen_v = b.ins().select(mb_ne, mb_wen_ne, wen_ne);
            let mb_waddr = self.first_chunk_load(b, arena, &m.mbist_waddr);
            let waddr_w = self.first_chunk_load(b, arena, &m.waddr);
            let waddr_v = b.ins().select(mb_ne, mb_waddr, waddr_w);
            let base = (si as i64) * sram_stride;
            let ren_off = base + std::mem::offset_of!(SramPlan, ren) as i64;
            self.st_at(b, sram_plan, ren_off, ren_v);
            let raddr_off = base + std::mem::offset_of!(SramPlan, raddr) as i64;
            self.st_at(b, sram_plan, raddr_off, raddr_v);
            let wen_off = base + std::mem::offset_of!(SramPlan, wen) as i64;
            self.st_at(b, sram_plan, wen_off, wen_v);
            let waddr_off = base + std::mem::offset_of!(SramPlan, waddr) as i64;
            self.st_at(b, sram_plan, waddr_off, waddr_v);
            // `wdata` is deliberately not stored: the apply phase
            // re-derives the mbist select from the frozen arena and uses
            // both baked SrcRefs, so the plan field is dead for the JIT.
        }
        for (fi, m) in self.prog.fifos.iter().enumerate() {
            let cnt_off = (fi as i64) * 4;
            let cnt = self.ld_i32(b, fifo_count, cnt_off);
            let cnt0 = self.i32c(b, 0);
            let cnt_gt0 = b.ins().icmp(IntCC::SignedGreaterThan, cnt, cnt0);
            let out_ready = self.first_chunk_load(b, arena, &m.out_ready);
            let out_ready_ne = self.ne01(b, out_ready);
            // pop = (count > 0) && out_ready; push = in_valid && count < depth.
            let pop_v = b.ins().select(cnt_gt0, out_ready_ne, zero);
            let depth_c = self.i32c(b, m.depth as i32);
            let cnt_lt = b.ins().icmp(IntCC::UnsignedLessThan, cnt, depth_c);
            let cnt_lt64 = b.ins().uextend(types::I64, cnt_lt);
            let in_valid = self.first_chunk_load(b, arena, &m.in_valid);
            let in_valid_ne = self.ne01(b, in_valid);
            let push_v = b.ins().select(in_valid_ne, cnt_lt64, zero);
            let base = (fi as i64) * fifo_stride;
            let pop_off = base + std::mem::offset_of!(FifoPlan, pop) as i64;
            self.st_at(b, fifo_plan, pop_off, pop_v);
            let push_off = base + std::mem::offset_of!(FifoPlan, push) as i64;
            self.st_at(b, fifo_plan, push_off, push_v);
            // `data` is deliberately not stored: the apply phase uses the
            // baked `in_data` SrcRef directly.
        }

        // ---- apply phase ----
        // Regs: straight-line per-chunk `select(rst, reset, select(dirty, in, old))`.
        // (These land in the caller's current block; the SRAM/FIFO sections
        // below terminate it with their first `brif`, or — when there are
        // none — `build` appends the `return` straight onto it.)
        for (ri, m) in self.prog.regs.iter().enumerate() {
            let rst_v = self.ld_at(b, rst_level, (m.inst as i64) * 8);
            let in_reset = b.ins().icmp(IntCC::Equal, rst_v, zero);
            let dirty_v = self.ld_at(b, reg_dirty, (ri as i64) * 8);
            let dirty_ne = self.ne01(b, dirty_v);
            let in_vals = self.slice_load(b, arena, &m.input);
            for k in 0..m.len as usize {
                let off = (m.st as i64 + k as i64) * 8;
                let old = self.ld_at(b, regs, off);
                let reset_c = self.i64c(b, self.prog.reset_vals[m.reset_off as usize + k] as i64);
                let latched = b.ins().select(dirty_ne, in_vals[k], old);
                let v = b.ins().select(in_reset, reset_c, latched);
                self.st_at(b, regs, off, v);
            }
        }

        // SRAMs: brif-blocked read-then-write with bounds-checked aborts.
        for (si, m) in self.prog.srams.iter().enumerate() {
            let next_blk: Block = b.create_block();
            let rst_blk: Block = b.create_block();
            let act_blk: Block = b.create_block();
            let rst_v = self.ld_at(b, rst_level, (m.inst as i64) * 8);
            let in_reset = b.ins().icmp(IntCC::Equal, rst_v, zero);
            b.ins().brif(in_reset, rst_blk, &[], act_blk, &[]);

            b.switch_to_block(rst_blk);
            for k in 0..m.stride as usize {
                let z = self.zero(b);
                self.st_at(b, rdata, ((m.rdata_off + k as u32) as i64) * 8, z);
            }
            b.ins().jump(next_blk, &[]);

            b.switch_to_block(act_blk);
            let plan_off = (si as i64) * sram_stride;
            let ren_off = plan_off + std::mem::offset_of!(SramPlan, ren) as i64;
            let ren_p = self.ld_at(b, sram_plan, ren_off);
            let raddr_off = plan_off + std::mem::offset_of!(SramPlan, raddr) as i64;
            let raddr_p = self.ld_at(b, sram_plan, raddr_off);
            let wen_off = plan_off + std::mem::offset_of!(SramPlan, wen) as i64;
            let wen_p = self.ld_at(b, sram_plan, wen_off);
            let waddr_off = plan_off + std::mem::offset_of!(SramPlan, waddr) as i64;
            let waddr_p = self.ld_at(b, sram_plan, waddr_off);
            let rows_c = self.i64c(b, m.rows as i64);
            let stride8 = self.i64c(b, (m.stride as i64) * 8);
            let mem_base_ptr = b.ins().iadd_imm(mem, (m.mem_base as i64) * 8);

            let ren_blk: Block = b.create_block();
            let wen_chk: Block = b.create_block();
            let ren_ne = self.ne01(b, ren_p);
            b.ins().brif(ren_ne, ren_blk, &[], wen_chk, &[]);

            b.switch_to_block(ren_blk);
            let raddr_lt = b.ins().icmp(IntCC::UnsignedLessThan, raddr_p, rows_c);
            let ok_blk: Block = b.create_block();
            let oob_blk: Block = b.create_block();
            b.ins().brif(raddr_lt, ok_blk, &[], oob_blk, &[]);

            b.switch_to_block(ok_blk);
            let row_scaled = b.ins().imul(raddr_p, stride8);
            let row = b.ins().iadd(mem_base_ptr, row_scaled);
            for k in 0..m.stride as usize {
                let v = self.ld_at(b, row, (k as i64) * 8);
                self.st_at(b, rdata, ((m.rdata_off + k as u32) as i64) * 8, v);
            }
            b.ins().jump(wen_chk, &[]);

            b.switch_to_block(oob_blk);
            self.call_oob(b, oob_fid, 0, raddr_p, m.rows as u64);

            b.switch_to_block(wen_chk);
            let wen_ne = self.ne01(b, wen_p);
            let wr_blk: Block = b.create_block();
            b.ins().brif(wen_ne, wr_blk, &[], next_blk, &[]);

            b.switch_to_block(wr_blk);
            let waddr_lt = b.ins().icmp(IntCC::UnsignedLessThan, waddr_p, rows_c);
            let wok_blk: Block = b.create_block();
            let woob_blk: Block = b.create_block();
            b.ins().brif(waddr_lt, wok_blk, &[], woob_blk, &[]);

            b.switch_to_block(wok_blk);
            // wdata: mbist re-derived from the frozen arena; both SrcRef
            // sets baked at build time.
            let mb_en = self.first_chunk_load(b, arena, &m.mbist_en);
            let mb_ne = self.ne01(b, mb_en);
            let nrm = self.slice_load(b, arena, &m.wdata);
            let mb = self.slice_load(b, arena, &m.mbist_wdata);
            let roww_scaled = b.ins().imul(waddr_p, stride8);
            let roww = b.ins().iadd(mem_base_ptr, roww_scaled);
            for k in 0..m.stride as usize {
                let v = b.ins().select(mb_ne, mb[k], nrm[k]);
                self.st_at(b, roww, (k as i64) * 8, v);
            }
            b.ins().jump(next_blk, &[]);

            b.switch_to_block(woob_blk);
            self.call_oob(b, oob_fid, 1, waddr_p, m.rows as u64);

            // Continue the next item from the merge block (the current
            // block here is the trap-terminated `woob_blk`).
            b.switch_to_block(next_blk);
        }

        // FIFOs: pop-then-push in one edge; head/count arithmetic in I32
        // (the store requires the exact field type); the ring index is
        // masked to the power-of-two depth.
        for (fi, m) in self.prog.fifos.iter().enumerate() {
            let next_blk: Block = b.create_block();
            let rst_blk: Block = b.create_block();
            let act_blk: Block = b.create_block();
            let rst_v = self.ld_at(b, rst_level, (m.inst as i64) * 8);
            let in_reset = b.ins().icmp(IntCC::Equal, rst_v, zero);
            b.ins().brif(in_reset, rst_blk, &[], act_blk, &[]);

            b.switch_to_block(rst_blk);
            let z32 = self.i32c(b, 0);
            let hc_off = (fi as i64) * 4;
            self.st_i32(b, fifo_head, hc_off, z32);
            self.st_i32(b, fifo_count, hc_off, z32);
            b.ins().jump(next_blk, &[]);

            b.switch_to_block(act_blk);
            let plan_off = (fi as i64) * fifo_stride;
            let pop_off = plan_off + std::mem::offset_of!(FifoPlan, pop) as i64;
            let pop_p = self.ld_at(b, fifo_plan, pop_off);
            let push_off = plan_off + std::mem::offset_of!(FifoPlan, push) as i64;
            let push_p = self.ld_at(b, fifo_plan, push_off);
            let mask32 = self.i32c(b, (m.depth - 1) as i32);
            let pop_ne = self.ne01(b, pop_p);
            let pop_blk: Block = b.create_block();
            let push_chk: Block = b.create_block();
            b.ins().brif(pop_ne, pop_blk, &[], push_chk, &[]);

            b.switch_to_block(pop_blk);
            let one32 = self.i32c(b, 1);
            let head32 = self.ld_i32(b, fifo_head, hc_off);
            let head_inc = b.ins().iadd(head32, one32);
            let nh = b.ins().band(head_inc, mask32);
            self.st_i32(b, fifo_head, hc_off, nh);
            let c32 = self.ld_i32(b, fifo_count, hc_off);
            let c_dec = b.ins().isub(c32, one32);
            self.st_i32(b, fifo_count, hc_off, c_dec);
            b.ins().jump(push_chk, &[]);

            b.switch_to_block(push_chk);
            let push_ne = self.ne01(b, push_p);
            let push_blk: Block = b.create_block();
            b.ins().brif(push_ne, push_blk, &[], next_blk, &[]);

            b.switch_to_block(push_blk);
            // Re-load head/count (pop may have updated them — no phis).
            let head32b = self.ld_i32(b, fifo_head, hc_off);
            let c32b = self.ld_i32(b, fifo_count, hc_off);
            let idx_sum = b.ins().iadd(head32b, c32b);
            let idx32 = b.ins().band(idx_sum, mask32);
            let idx64 = b.ins().uextend(types::I64, idx32);
            let stride8 = self.i64c(b, (m.stride as i64) * 8);
            let idx_scaled = b.ins().imul(idx64, stride8);
            let ring_base = b.ins().iadd_imm(fifo_data, (m.ring_base as i64) * 8);
            let slot = b.ins().iadd(ring_base, idx_scaled);
            let data_vals = self.slice_load(b, arena, &m.in_data);
            for k in 0..m.stride as usize {
                self.st_at(b, slot, (k as i64) * 8, data_vals[k]);
            }
            let one32b = self.i32c(b, 1);
            let c_inc = b.ins().iadd(c32b, one32b);
            self.st_i32(b, fifo_count, hc_off, c_inc);
            b.ins().jump(next_blk, &[]);

            // Continue the next item from the merge block.
            b.switch_to_block(next_blk);
        }
    }
}

/// Whether an `Op`/`Rom`/`SramComb`/`Inst` instruction must run through
/// the interpreter fallback: shapes the JIT does not inline (wide ops,
/// multi-chunk multiplies, malformed slices) or metadata it cannot trust.
fn route_op(op: Op, width: u32, n_in: u8, ins: &[SrcRef; 3]) -> bool {
    // Malformed/degenerate slices: the interpreter's `.get()`-based
    // zero-fill and `slice_into` masking have no JIT counterpart.
    for sr in &ins[..n_in as usize] {
        if sr.lo >= sr.hi || sr.hi > sr.w {
            return true;
        }
    }
    let n = chunks_for(width);
    match op {
        // Only the single-chunk `imul` path is JIT-compiled.
        Op::Mul { .. } => n >= 2,
        // Compare operands are `ow`-wide (the output is 1 bit).
        Op::Eq { ow } | Op::Lt { ow, .. } => chunks_for(ow) > 16,
        _ => n > 16,
    }
}

/// Metadata the JIT's generated code trusts (masking, clamping, slice
/// loads). Anything violated here makes `build` fail so `Auto` falls back.
fn check_meta(prog: &Program) -> Result<()> {
    let sr_ok = |sr: &SrcRef| sr.lo <= sr.hi && sr.hi <= sr.w;
    for m in &prog.regs {
        ensure!(sr_ok(&m.input), "reg input slice out of bounds");
        if let Some(e) = m.en {
            ensure!(sr_ok(&e), "reg enable slice out of bounds");
        }
        ensure!(
            chunks_for(m.input.hi.saturating_sub(m.input.lo)) == m.len as usize,
            "reg input width != reg length"
        );
    }
    for m in &prog.srams {
        for sr in [
            &m.wen,
            &m.waddr,
            &m.wdata,
            &m.ren,
            &m.raddr,
            &m.mbist_en,
            &m.mbist_wen,
            &m.mbist_waddr,
            &m.mbist_wdata,
            &m.mbist_raddr,
        ] {
            ensure!(sr_ok(sr), "sram wire slice out of bounds");
        }
        ensure!(m.rows >= 1, "sram with zero rows");
        let wd = chunks_for(m.wdata.hi.saturating_sub(m.wdata.lo));
        ensure!(wd == m.stride as usize, "sram wdata width != stride");
        let mwd = chunks_for(m.mbist_wdata.hi.saturating_sub(m.mbist_wdata.lo));
        ensure!(mwd == m.stride as usize, "sram mbist_wdata width != stride");
    }
    for m in &prog.fifos {
        for sr in [&m.in_valid, &m.out_ready, &m.in_data] {
            ensure!(sr_ok(sr), "fifo wire slice out of bounds");
        }
        ensure!(
            m.depth >= 2 && m.depth.is_power_of_two(),
            "fifo depth not a power of two >= 2"
        );
        let d = chunks_for(m.in_data.hi.saturating_sub(m.in_data.lo));
        ensure!(d == m.stride as usize, "fifo in_data width != stride");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A well-formed full-width source reference for width `w`.
    fn sr(w: u32) -> SrcRef {
        SrcRef {
            off: 0,
            w,
            lo: 0,
            hi: w,
        }
    }

    /// Every op shape the JIT inlines at single-chunk widths stays inline.
    /// A regression here would silently collapse the JIT to interpreter
    /// speed — results stay correct, throughput does not, so this routing
    /// contract is pinned directly.
    #[test]
    fn route_op_inlines_single_chunk_ops() {
        let s = sr(64);
        let ins = [s, s, s];
        let ops = [
            Op::Add { signed: false },
            Op::Add { signed: true },
            Op::Sub { signed: false },
            Op::Sub { signed: true },
            Op::Mul { signed: false },
            Op::Mul { signed: true },
            Op::And,
            Op::Or,
            Op::Xor,
            Op::Not,
            Op::Mux,
            Op::Eq { ow: 64 },
            Op::Lt {
                signed: false,
                ow: 64,
            },
            Op::Lt {
                signed: true,
                ow: 64,
            },
            Op::Shl,
            Op::Shr,
            Op::Ashr,
            Op::SignExt { from: 8 },
            Op::ZeroExt { from: 8 },
            Op::BitSlice { lo: 0, hi: 32 },
            Op::Neg,
            Op::Abs,
        ];
        for op in ops {
            assert!(!route_op(op, 64, 2, &ins), "{op:?} at 64 bits must inline");
        }
        // Narrow widths inline too (the output width, not the input width,
        // is what `Eq`/`Lt` key off — but 1-bit outputs never fall back).
        assert!(!route_op(Op::BitSlice { lo: 0, hi: 8 }, 8, 1, &ins));
    }

    /// Multi-chunk multiplies route to the interpreter fallback (the JIT
    /// only compiles the single-chunk `imul` path), signed or not.
    #[test]
    fn route_op_multi_chunk_mul_falls_back() {
        let s64 = sr(64);
        let ins64 = [s64, s64, s64];
        assert!(!route_op(Op::Mul { signed: true }, 64, 2, &ins64));
        assert!(!route_op(Op::Mul { signed: false }, 64, 2, &ins64));
        let s128 = sr(128);
        let ins128 = [s128, s128, s128];
        assert!(route_op(Op::Mul { signed: true }, 128, 2, &ins128));
        assert!(route_op(Op::Mul { signed: false }, 128, 2, &ins128));
    }

    /// Widths past 16 chunks (1024 bits) fall back for every non-mul op;
    /// exactly 16 chunks still inline. `Eq`/`Lt` key off the compare
    /// operand width (`ow`), not the 1-bit output width.
    #[test]
    fn route_op_width_threshold() {
        let wide = sr(1088); // 17 chunks
        let ins_wide = [wide, wide, wide];
        assert!(route_op(Op::Add { signed: false }, 1088, 2, &ins_wide));
        assert!(route_op(Op::Shr, 1088, 2, &ins_wide));
        assert!(route_op(Op::Eq { ow: 1088 }, 1, 2, &ins_wide));
        assert!(route_op(
            Op::Lt {
                signed: true,
                ow: 1088
            },
            1,
            2,
            &ins_wide
        ));
        let edge = sr(1024); // exactly 16 chunks
        let ins_edge = [edge, edge, edge];
        assert!(!route_op(Op::Add { signed: false }, 1024, 2, &ins_edge));
        assert!(!route_op(Op::Eq { ow: 1024 }, 1, 2, &ins_edge));
        // A wide `Eq` output slot with a normal `ow` stays inline.
        let s64 = sr(64);
        let ins64 = [s64, s64, s64];
        assert!(!route_op(Op::Eq { ow: 64 }, 1, 2, &ins64));
    }

    /// Degenerate slices (empty or out-of-bounds) in the *active* inputs
    /// force the fallback — the interpreter's zero-fill/masking has no
    /// JIT counterpart. Slots beyond `n_in` are never inspected.
    #[test]
    fn route_op_degenerate_slices_fall_back() {
        let ok = sr(64);
        let empty = SrcRef {
            off: 0,
            w: 64,
            lo: 8,
            hi: 8,
        };
        let oob = SrcRef {
            off: 0,
            w: 8,
            lo: 0,
            hi: 16,
        };
        for bad in [empty, oob] {
            let ins = [bad, ok, ok];
            assert!(route_op(Op::Add { signed: false }, 64, 2, &ins));
            assert!(route_op(Op::And, 64, 2, &ins));
            // Degenerate first input with n_in = 1 (Not) still falls back.
            assert!(route_op(Op::Not, 64, 1, &[bad, ok, ok]));
        }
        // Unused slots are not checked.
        let ins = [ok, ok, empty];
        assert!(!route_op(Op::Add { signed: false }, 64, 2, &ins));
        assert!(!route_op(Op::Not, 64, 1, &[ok, empty, oob]));
    }
}
