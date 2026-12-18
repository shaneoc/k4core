//! `npu_top`: composes `npu_core` + `uop_seq` + `selftest` into the
//! full NPU top module (see `docs/architecture.md` §4.6).
//!
//! The core's unit-control inputs are muxed between the sequencer
//! (COMPUTE_TILE uops) and the self-test (PE test launch) — the two are
//! mutually exclusive: the sequencer only launches a compute when the
//! self-test is idle (it holds all six banks while running), and the
//! self-test only launches its array test from its own FSM.
//!
//! The sibling connection graph has two reference cycles (core<->sequencer:
//! launch pulses vs. registered busy/mask status; sequencer<->self-test:
//! `st_go`/`st_mode` vs. `st_busy`), so instances are created with
//! placeholder connections and patched with
//! [`ModuleBuilder::reconnect`] once their drivers exist.

use anyhow::Result;
use sdac_hdl::build::{ModuleBuilder, addr_bits};
use sdac_hdl::word::Word;
use sdac_hdl::{Context, Src};
use sdac_ir::HwConfig;
use sdac_ir::microcode::UOP_BITS;
use std::collections::BTreeMap;

use crate::core::{CORE, build_core};
use crate::selftest::{SELFTEST, build_selftest};
use crate::seq::{SEQ, build_seq};

pub const TOP: &str = "npu_top";

/// Build the full NPU (`npu_top`) into `ctx`: core + sequencer +
/// self-test, wired per §4.6.
pub fn build_npu(ctx: &mut Context, cfg: &HwConfig, uop_count: u32) -> Result<()> {
    cfg.validate()?;
    build_core(ctx, cfg)?;
    build_seq(ctx, uop_count)?;
    build_selftest(ctx, cfg)?;

    let rows = cfg.pe_rows;
    let cols = cfg.pe_cols;
    let pcols = cfg.phys_cols();
    let cbw = addr_bits(pcols + 1);
    let ab_max = addr_bits(cfg.a_slice_depth())
        .max(addr_bits(cfg.w_slice_depth()))
        .max(addr_bits(cfg.c_slice_depth()));
    let bus = cfg.dma_bus_bits;

    let mut b = ctx.build(TOP);
    let clk = b.input("clk", 1)?;
    let rst_n = b.input("rst_n", 1)?;
    let dma_rdata = b.input("dma_rdata", bus)?;
    let uop_load_valid = b.input("uop_load_valid", 1)?;
    let uop_load_addr = b.input("uop_load_addr", 32)?;
    let uop_load_data = b.input("uop_load_data", UOP_BITS)?;
    let start = b.input("start", 1)?;
    // Subroutine entry point loaded on `start` from S_IDLE/S_HALT (doc §4.4).
    let start_pc = b.input("start_pc", 32)?;
    // Runtime sequence position of the first new token (doc §4.4): RoPE angle
    // base and the softmax KV-mask bound. Driven 0 for a single-pass run.
    let pos_offset = b.input("pos_offset", 16)?;
    let defect_inj = b.input("defect_inj", rows * pcols)?;

    let o_req_valid = b.output("dma_req_valid", 1)?;
    let o_req_addr = b.output("dma_req_addr", 32)?;
    let o_req_we = b.output("dma_req_we", 1)?;
    let o_req_data = b.output("dma_req_data", bus)?;
    let o_req_be = b.output("dma_req_be", bus / 8)?;
    let o_halt = b.output("halt", 1)?;
    let o_arr_busy = b.output("array_busy", 1)?;
    let o_dma_busy = b.output("dma_busy", 1)?;
    let o_vec_busy = b.output("vec_busy", 1)?;
    let o_st_fail = b.output("selftest_fail", 1)?;
    let o_defect_col = b.output("defect_col", pcols)?;
    let o_pc = b.output("uop_pc", 32)?;
    let o_macs = b.output("mac_count", 40)?;
    let o_srams = b.output("sram_count", 40)?;

    // ---- core (control inputs placeholder-connected for now) ----
    let mut ph: BTreeMap<u32, Src> = BTreeMap::new();
    let core_conns: Vec<(&str, Src)> = vec![
        ("clk", clk),
        ("rst_n", rst_n),
        ("dma_rdata", dma_rdata),
        ("defect_inj", defect_inj),
        ("arr_go", placeholder(&mut b, &mut ph, 1)?),
        ("arr_kt", placeholder(&mut b, &mut ph, 16)?),
        ("arr_mt", placeholder(&mut b, &mut ph, 8)?),
        ("arr_nt", placeholder(&mut b, &mut ph, 8)?),
        ("arr_zero", placeholder(&mut b, &mut ph, 1)?),
        ("arr_bank", placeholder(&mut b, &mut ph, 1)?),
        ("arr_pe_test", placeholder(&mut b, &mut ph, 1)?),
        ("vec_go", placeholder(&mut b, &mut ph, 1)?),
        ("vec_op", placeholder(&mut b, &mut ph, 4)?),
        ("vec_shift", placeholder(&mut b, &mut ph, 5)?),
        ("vec_m", placeholder(&mut b, &mut ph, 16)?),
        ("vec_n", placeholder(&mut b, &mut ph, 16)?),
        ("vec_dst", placeholder(&mut b, &mut ph, 3)?),
        ("vec_src", placeholder(&mut b, &mut ph, 3)?),
        ("vec_flags", placeholder(&mut b, &mut ph, 8)?),
        ("vec_kt", placeholder(&mut b, &mut ph, 16)?),
        ("vec_koff", placeholder(&mut b, &mut ph, 16)?),
        ("vec_pos", placeholder(&mut b, &mut ph, 32)?),
        ("dma_go", placeholder(&mut b, &mut ph, 1)?),
        ("dma_op", placeholder(&mut b, &mut ph, 1)?),
        ("dma_bank", placeholder(&mut b, &mut ph, 3)?),
        ("dma_ext", placeholder(&mut b, &mut ph, 32)?),
        ("dma_rows", placeholder(&mut b, &mut ph, 16)?),
        ("dma_cols", placeholder(&mut b, &mut ph, 16)?),
        ("dma_stride", placeholder(&mut b, &mut ph, 16)?),
        ("dma_pack", placeholder(&mut b, &mut ph, 2)?),
        // Bank row offsets (tenant co-location; doc §5.2).
        ("arr_rowoff", placeholder(&mut b, &mut ph, 16)?),
        ("vec_rowoff_a", placeholder(&mut b, &mut ph, 16)?),
        ("vec_rowoff_asrc", placeholder(&mut b, &mut ph, 16)?),
        ("vec_rowoff_c", placeholder(&mut b, &mut ph, 16)?),
        ("vec_scale_u", placeholder(&mut b, &mut ph, 8)?),
        ("dma_rowoff", placeholder(&mut b, &mut ph, 16)?),
        ("pos_offset", pos_offset),
        ("colinv", placeholder(&mut b, &mut ph, pcols * cbw)?),
        ("mb_en_a", placeholder(&mut b, &mut ph, 2 * rows)?),
        ("mb_en_w", placeholder(&mut b, &mut ph, 2 * pcols)?),
        ("mb_en_c", placeholder(&mut b, &mut ph, 2 * cols)?),
        ("mb_wen", placeholder(&mut b, &mut ph, 1)?),
        ("mb_waddr", placeholder(&mut b, &mut ph, ab_max)?),
        ("mb_wdata", placeholder(&mut b, &mut ph, 32)?),
        ("mb_raddr", placeholder(&mut b, &mut ph, ab_max)?),
        ("c_rd_en", placeholder(&mut b, &mut ph, 1)?),
        ("c_rd_bank", placeholder(&mut b, &mut ph, 1)?),
        (
            "c_rd_addr",
            placeholder(&mut b, &mut ph, addr_bits(cfg.c_slice_depth()))?,
        ),
    ];
    let icore = b.instance("core", CORE, &core_conns)?;

    // ---- self-test (status from the core; st_go/st_mode patched later) ----
    let ist_st_go = placeholder(&mut b, &mut ph, 1)?;
    let ist_st_mode = placeholder(&mut b, &mut ph, 1)?;
    let ist_conns: Vec<(&str, Src)> = vec![
        ("clk", clk),
        ("rst_n", rst_n),
        ("st_go", ist_st_go),
        ("st_mode", ist_st_mode),
        ("arr_busy", icore.out("arr_busy")?),
        ("mb_rdata_a", icore.out("mb_rdata_a")?),
        ("mb_rdata_w", icore.out("mb_rdata_w")?),
        ("mb_rdata_c", icore.out("mb_rdata_c")?),
        ("c_rd_data", icore.out("c_rd_data")?),
    ];
    let ist = b.instance("selftest", SELFTEST, &ist_conns)?;

    // ---- sequencer (status from the core + self-test) ----
    let iseq_st_busy = placeholder(&mut b, &mut ph, 1)?;
    let iseq_conns: Vec<(&str, Src)> = vec![
        ("clk", clk),
        ("rst_n", rst_n),
        ("start", start),
        ("start_pc", start_pc),
        ("pos_offset", pos_offset),
        ("uop_load_valid", uop_load_valid),
        ("uop_load_addr", uop_load_addr),
        ("uop_load_data", uop_load_data),
        ("arr_busy", icore.out("arr_busy")?),
        ("arr_mask", icore.out("arr_bank_mask")?),
        ("vec_busy", icore.out("vec_busy")?),
        ("vec_mask", icore.out("vec_bank_mask")?),
        ("dma_busy", icore.out("dma_busy")?),
        ("dma_mask", icore.out("dma_bank_mask")?),
        ("st_busy", iseq_st_busy),
    ];
    let iseq = b.instance("seq", SEQ, &iseq_conns)?;

    // ---- patch the cycle-crossing connections ----
    b.reconnect("selftest", "st_go", iseq.out("st_go")?)?;
    b.reconnect("selftest", "st_mode", iseq.out("st_mode")?)?;
    b.reconnect("seq", "st_busy", ist.out("st_busy")?)?;

    // Array control: mux between the two mutually-exclusive launchers.
    let st_arr_go = ist.out("arr_go")?;
    let seq_arr_go = iseq.out("arr_go")?;
    let arr_go = b.or_("top_arr_go", &seq_arr_go, &st_arr_go)?;
    let st_kt = ist.out("arr_kt")?;
    let st_mt = ist.out("arr_mt")?;
    let st_nt = ist.out("arr_nt")?;
    let st_zero = ist.out("arr_zero")?;
    let st_bank = ist.out("arr_bank")?;
    let seq_kt = iseq.out("arr_kt")?;
    let seq_mt = iseq.out("arr_mt")?;
    let seq_nt = iseq.out("arr_nt")?;
    let seq_zero = iseq.out("arr_zero")?;
    let seq_bank = iseq.out("arr_bank")?;
    let arr_kt = b.mux("top_arr_kt", &st_arr_go, &st_kt, &seq_kt)?;
    let arr_mt = b.mux("top_arr_mt", &st_arr_go, &st_mt, &seq_mt)?;
    let arr_nt = b.mux("top_arr_nt", &st_arr_go, &st_nt, &seq_nt)?;
    let arr_zero = b.mux("top_arr_zero", &st_arr_go, &st_zero, &seq_zero)?;
    let arr_bank = b.mux("top_arr_bank", &st_arr_go, &st_bank, &seq_bank)?;

    // arr_pe_test is an array-launch field, muxed by st_arr_go like the rest:
    // only the self-test's PE launch asserts it; a sequencer compute launch
    // must present 0. (The self-test's pet latch stays high after its PEW, so
    // without this mux a later compute would feed the all-1s PE-test pattern.)
    let z1 = b.const_("top_z1", Word::from_u64(0, 1))?;
    let st_pet = ist.out("arr_pe_test")?;
    let arr_pe_test = b.mux("top_arr_pet", &st_arr_go, &st_pet, &z1)?;
    // The self-test's array launch (PE test) never drains to C, so it
    // presents a 0 C row offset (the sequencer's compute carries the real
    // one), like the other arr_* fields.
    let z16 = b.const_("top_z16", Word::from_u64(0, 16))?;
    let seq_rowoff = iseq.out("arr_rowoff")?;
    let arr_rowoff = b.mux("top_arr_rowoff", &st_arr_go, &z16, &seq_rowoff)?;
    b.reconnect("core", "arr_go", arr_go)?;
    b.reconnect("core", "arr_kt", arr_kt)?;
    b.reconnect("core", "arr_mt", arr_mt)?;
    b.reconnect("core", "arr_nt", arr_nt)?;
    b.reconnect("core", "arr_zero", arr_zero)?;
    b.reconnect("core", "arr_bank", arr_bank)?;
    b.reconnect("core", "arr_pe_test", arr_pe_test)?;
    b.reconnect("core", "arr_rowoff", arr_rowoff)?;
    for p in [
        "vec_go",
        "vec_op",
        "vec_shift",
        "vec_m",
        "vec_n",
        "vec_dst",
        "vec_src",
        "vec_flags",
        "vec_kt",
        "vec_koff",
        "vec_pos",
        "vec_rowoff_a",
        "vec_rowoff_asrc",
        "vec_rowoff_c",
        "vec_scale_u",
        "dma_go",
        "dma_op",
        "dma_bank",
        "dma_ext",
        "dma_rows",
        "dma_cols",
        "dma_stride",
        "dma_pack",
        "dma_rowoff",
    ] {
        b.reconnect("core", p, iseq.out(p)?)?;
    }
    b.reconnect("core", "colinv", ist.out("colinv")?)?;
    for p in [
        "mb_en_a",
        "mb_en_w",
        "mb_en_c",
        "mb_wen",
        "mb_waddr",
        "mb_wdata",
        "mb_raddr",
        "c_rd_en",
        "c_rd_bank",
        "c_rd_addr",
    ] {
        b.reconnect("core", p, ist.out(p)?)?;
    }

    // ---- top outputs (all driven by registered instance boundaries) ----
    b.drive_output(o_req_valid, &icore.out("dma_req_valid")?)?;
    b.drive_output(o_req_addr, &icore.out("dma_req_addr")?)?;
    b.drive_output(o_req_we, &icore.out("dma_req_we")?)?;
    b.drive_output(o_req_data, &icore.out("dma_req_data")?)?;
    b.drive_output(o_req_be, &icore.out("dma_req_be")?)?;
    b.drive_output(o_halt, &iseq.out("halt")?)?;
    b.drive_output(o_arr_busy, &icore.out("arr_busy")?)?;
    b.drive_output(o_dma_busy, &icore.out("dma_busy")?)?;
    b.drive_output(o_vec_busy, &icore.out("vec_busy")?)?;
    b.drive_output(o_st_fail, &ist.out("selftest_fail")?)?;
    b.drive_output(o_defect_col, &ist.out("defect_col")?)?;
    b.drive_output(o_pc, &iseq.out("uop_pc")?)?;
    b.drive_output(o_macs, &icore.out("mac_count")?)?;
    b.drive_output(o_srams, &icore.out("sram_count")?)?;

    Ok(())
}

/// A shared placeholder constant of `w` bits (patched away via
/// `reconnect` before the module is used).
fn placeholder(b: &mut ModuleBuilder, cache: &mut BTreeMap<u32, Src>, w: u32) -> Result<Src> {
    if let Some(s) = cache.get(&w) {
        return Ok(*s);
    }
    let s = b.const_(&format!("ph_{w}"), Word::new(w))?;
    cache.insert(w, s);
    Ok(s)
}
