//! Self-test (MBIST + PE test) and harvest logic (`selftest` module).
//!
//! See `docs/architecture.md` §4.5.
//!
//! - **MBIST**: all slices of all three banks are tested in parallel on one
//!   shared row counter `r` (each bank only participates while
//!   `r < its_depth`). Four phases per row — write `P(r)`, read,
//!   write `~P(r)`, read — where `P(r)` is the row-parity checkerboard
//!   (`0xAA…` for even rows, `0x55…` for odd). The readback path is
//!   two registers deep (SRAM `rdata` + core latch), so the compare
//!   schedule is: at phase 1 of row `r` check `~P(r-1)`, at phase 3 of
//!   row `r` check `P(r)`, then one flush cycle (MBF0) checks
//!   `~P(r_last)` and the following PE-launch cycle (PEL) checks `~P(0)`.
//!   A-bank mismatches are fatal (`selftest_fail` — an
//!   activation-slice fault corrupts every column); W/C slice `(bank, jp)`
//!   mismatches mark physical column `jp` defective (`defect_col`).
//! - **PE test**: one `k_t=1, m_t=rows, n_t=cols` compute with the feed
//!   muxed to 1 (`arr_pe_test`); the drained C-tile must read back as
//!   all-1s through the `c_rd` port. A per-column mismatch marks that
//!   column defective.
//! - **HARVEST**: for each logical column `j`, `col_map[j]` is the first
//!   free spare if `defect_col[j]`, else `j`. `col_inv[jp]` inverts the map
//!   (`NONE = pcols` when unused) and is what the core's drain bypass muxes
//!   consume.

use anyhow::{ensure, Result};
use k4npu_hdl::build::{addr_bits, ModuleBuilder};
use k4npu_hdl::word::Word;
use k4npu_hdl::{Context, Src};
use k4npu_ir::HwConfig;

use crate::util::{bit, concat, onehot, slc};

pub const SELFTEST: &str = "selftest";

const S_IDLE: u64 = 0;
const S_MB: u64 = 1;
const S_MBF0: u64 = 2;
const S_PEL: u64 = 3;
const S_PEW: u64 = 4;
const S_PEC: u64 = 5;
const S_HARV: u64 = 6;

/// Fit `n` to `bits` (zero-extend or slice).
fn width_fit(b: &mut ModuleBuilder, base: &str, n: &Src, bits: u32) -> Result<Src> {
    match n.width() {
        w if w == bits => Ok(*n),
        w if w < bits => b.zero_ext(base, n, bits),
        _ => b.slice(base, n, 0, bits),
    }
}

/// Build the `selftest` module for `cfg`.
pub fn build_selftest(ctx: &mut Context, cfg: &HwConfig) -> Result<()> {
    let rows = cfg.pe_rows;
    let cols = cfg.pe_cols;
    let pcols = cfg.phys_cols();
    let wbits = cfg.precision.weight_bits();
    let a_depth = cfg.a_slice_depth();
    let w_depth = cfg.w_slice_depth();
    let c_depth = cfg.c_slice_depth();
    let ab_a = addr_bits(a_depth);
    let ab_w = addr_bits(w_depth);
    let ab_c = addr_bits(c_depth);
    let ab_max = ab_a.max(ab_w).max(ab_c);
    let cbw = addr_bits(pcols + 1);
    let max_depth = a_depth.max(w_depth).max(c_depth);
    let r_last = max_depth - 1;
    ensure!(rows < 256, "pe_rows must be < 256");

    let mut b = ctx.build(SELFTEST);
    let _clk = b.input("clk", 1)?;
    let _rst_n = b.input("rst_n", 1)?;
    let st_go = b.input("st_go", 1)?;
    let st_mode = b.input("st_mode", 1)?;
    let arr_busy = b.input("arr_busy", 1)?;
    let mb_rdata_a = b.input("mb_rdata_a", 2 * rows * 8)?;
    let mb_rdata_w = b.input("mb_rdata_w", 2 * pcols * wbits)?;
    let mb_rdata_c = b.input("mb_rdata_c", 2 * cols * 32)?;
    let c_rd_data = b.input("c_rd_data", cols * 32)?;

    let o_busy = b.output("st_busy", 1)?;
    let o_arr_go = b.output("arr_go", 1)?;
    let o_arr_kt = b.output("arr_kt", 16)?;
    let o_arr_mt = b.output("arr_mt", 8)?;
    let o_arr_nt = b.output("arr_nt", 8)?;
    let o_arr_zero = b.output("arr_zero", 1)?;
    let o_arr_bank = b.output("arr_bank", 1)?;
    let o_arr_pet = b.output("arr_pe_test", 1)?;
    let o_mb_en_a = b.output("mb_en_a", 2 * rows)?;
    let o_mb_en_w = b.output("mb_en_w", 2 * pcols)?;
    let o_mb_en_c = b.output("mb_en_c", 2 * cols)?;
    let o_mb_wen = b.output("mb_wen", 1)?;
    let o_mb_waddr = b.output("mb_waddr", ab_max)?;
    let o_mb_wdata = b.output("mb_wdata", 32)?;
    let o_mb_raddr = b.output("mb_raddr", ab_max)?;
    let o_crd_en = b.output("c_rd_en", 1)?;
    let o_crd_bank = b.output("c_rd_bank", 1)?;
    let o_crd_addr = b.output("c_rd_addr", ab_c)?;
    let o_colv = b.output("colinv", pcols * cbw)?;
    let o_def = b.output("defect_col", pcols)?;
    let o_fail = b.output("selftest_fail", 1)?;

    let z1 = b.const_("z1", Word::from_u64(0, 1))?;
    let one1 = b.const_("one1", Word::from_u64(1, 1))?;
    let z2 = b.const_("z2", Word::from_u64(0, 2))?;
    let one2 = b.const_("one2", Word::from_u64(1, 2))?;
    let z8 = b.const_("z8", Word::from_u64(0, 8))?;
    let one8 = b.const_("one8", Word::from_u64(1, 8))?;
    let z_ab = b.const_("z_ab", Word::new(ab_max))?;
    let one_ab = b.const_("one_ab", Word::from_u64(1, ab_max))?;
    let z_addr = b.const_("z_addr", Word::new(ab_c))?;
    let c0 = b.const_("st_0", Word::from_u64(S_IDLE, 3))?;
    let c1 = b.const_("st_1", Word::from_u64(S_MB, 3))?;
    let c2 = b.const_("st_2", Word::from_u64(S_MBF0, 3))?;
    let c3 = b.const_("st_3", Word::from_u64(S_PEL, 3))?;
    let c4 = b.const_("st_4", Word::from_u64(S_PEW, 3))?;
    let c5 = b.const_("st_5", Word::from_u64(S_PEC, 3))?;
    let c6 = b.const_("st_6", Word::from_u64(S_HARV, 3))?;
    let paa = b.const_("p_aa", Word::from_u64(0xAA, 8))?;
    let p55 = b.const_("p_55", Word::from_u64(0x55, 8))?;
    let one32 = b.const_("one32", Word::from_u64(1, 32))?;

    // ---- state / counters ----
    let h_state = b.reg_new("st_state", Word::from_u64(S_IDLE, 3), None)?;
    let h_r = b.reg_new("mb_r", Word::from_u64(0, ab_max), None)?;
    let h_p = b.reg_new("mb_p", Word::from_u64(0, 2), None)?;
    let h_i = b.reg_new("pec_i", Word::from_u64(0, 8), None)?;
    let h_sub = b.reg_new("pec_sub", Word::from_u64(0, 1), None)?;
    let state0 = h_state.out();
    let r0 = h_r.out();
    let p0 = h_p.out();
    let i0 = h_i.out();
    let sub0 = h_sub.out();

    let st_idle = onehot(&mut b, "x_s0", &state0, S_IDLE as u32)?;
    let st_mb = onehot(&mut b, "x_s1", &state0, S_MB as u32)?;
    let st_mbf0 = onehot(&mut b, "x_s2", &state0, S_MBF0 as u32)?;
    let st_pel = onehot(&mut b, "x_s3", &state0, S_PEL as u32)?;
    let st_pew = onehot(&mut b, "x_s4", &state0, S_PEW as u32)?;
    let st_pec = onehot(&mut b, "x_s5", &state0, S_PEC as u32)?;
    let st_hav = onehot(&mut b, "x_s6", &state0, S_HARV as u32)?;

    let p0_sel = onehot(&mut b, "mb_p0", &p0, 0)?;
    let p3_sel = onehot(&mut b, "mb_p3", &p0, 3)?;
    let sub_sel0 = onehot(&mut b, "pec_sub0", &sub0, 0)?;
    let sub_sel1 = onehot(&mut b, "pec_sub1", &sub0, 1)?;

    let mode0 = b.not_("st_mode0", &st_mode)?; // 0 = SELF_TEST, 1 = HARVEST
    let go0 = b.and_("go0", &st_go, &mode0)?;
    let mb_entry = b.and_("mb_entry", &st_idle, &go0)?;
    let go1 = b.and_("go1", &st_go, &st_mode)?;
    let hav_entry = b.and_("hav_entry", &st_idle, &go1)?;
    let arr_idle = b.not_("arr_idle", &arr_busy)?;

    // ---- MBIST next row/phase ----
    let r_last_c = b.const_("r_last_c", Word::from_u64(u64::from(r_last), ab_max))?;
    let r_last_e = b.eq("r_last_e", &r0, &r_last_c)?;
    let nrl = b.not_("nrl", &r_last_e)?;
    let mb_p3c = b.and_("mb_p3c", &st_mb, &p3_sel)?;
    let mb_end = b.and_("mb_end", &mb_p3c, &r_last_e)?;
    let nr = b.and_("nr", &p3_sel, &nrl)?;
    let mb_rinc = b.and_("mb_rinc", &st_mb, &nr)?;
    let nmp = b.not_("nmp", &p3_sel)?;
    let mb_pinc = b.and_("mb_pinc", &st_mb, &nmp)?;
    let r_inc = b.add_u("mb_r_inc", &r0, &one_ab)?;
    let r_n = b.mux("mb_r_n", &mb_rinc, &r_inc, &r0)?;
    let r_n2 = b.mux("mb_r_n2", &mb_entry, &z_ab, &r_n)?;
    let p_inc = b.add_u("mb_p_inc", &p0, &one2)?;
    let p_hold3 = b.mux("mb_p_t0", &mb_pinc, &p_inc, &p0)?;
    let p_n2 = b.mux("mb_p_t1", &mb_rinc, &z2, &p_hold3)?;
    let p_n3 = b.mux("mb_p_n", &mb_entry, &z2, &p_n2)?;

    // ---- MBIST drives (registered; enables/wdata track the *next*
    //      row/phase so they align with `r` one edge later) ----
    // The drives must be deasserted whenever the *next* state is not MB /
    // MBF0: in IDLE the counters sit at r=0, p=0, which would otherwise
    // write the checkerboard into the banks continuously.
    let not_mb_end = b.not_("not_mb_end", &mb_end)?;
    let nmb1 = b.and_("nmb1", &st_idle, &mb_entry)?;
    let nmb2 = b.and_("nmb2", &st_mb, &not_mb_end)?;
    let next_mb = b.or_("next_mb", &nmb1, &nmb2)?;
    let next_mbf = b.and_("next_mbf", &st_mb, &mb_end)?;
    let en_gate = b.or_("mb_en_gate", &next_mb, &next_mbf)?;

    // A slice depth can itself be a power of two (2^ab_max), which does
    // not fit in `ab_max` bits; the `r < depth` compares need one extra
    // bit (truncating it to 0 would silently disable that bank's MBIST).
    let ab_cmp = ab_max + 1;
    let a_depth_c = b.const_("ad_c", Word::from_u64(u64::from(a_depth), ab_cmp))?;
    let w_depth_c = b.const_("wd_c", Word::from_u64(u64::from(w_depth), ab_cmp))?;
    let c_depth_c = b.const_("cd_c", Word::from_u64(u64::from(c_depth), ab_cmp))?;
    let r_n2c = width_fit(&mut b, "r_n2c", &r_n2, ab_cmp)?;
    let r0c = width_fit(&mut b, "r0c", &r0, ab_cmp)?;
    let ones_a = b.const_("ones_a", Word::from_u64((1u64 << (2 * rows)) - 1, 2 * rows))?;
    let z_a = b.const_("z_a", Word::from_u64(0, 2 * rows))?;
    let ones_w = b.const_(
        "ones_w",
        Word::from_u64((1u64 << (2 * pcols)) - 1, 2 * pcols),
    )?;
    let z_w = b.const_("z_w", Word::from_u64(0, 2 * pcols))?;
    let ones_c = b.const_("ones_c", Word::from_u64((1u64 << (2 * cols)) - 1, 2 * cols))?;
    let z_c = b.const_("z_c", Word::from_u64(0, 2 * cols))?;
    let r_lt_ad = b.lt_u("r_lt_ad", &r_n2c, &a_depth_c)?;
    let r_lt_wd = b.lt_u("r_lt_wd", &r_n2c, &w_depth_c)?;
    let r_lt_cd = b.lt_u("r_lt_cd", &r_n2c, &c_depth_c)?;
    let en_a_t = b.mux("mb_en_a_t", &r_lt_ad, &ones_a, &z_a)?;
    let en_w_t = b.mux("mb_en_w_t", &r_lt_wd, &ones_w, &z_w)?;
    let en_c_t = b.mux("mb_en_c_t", &r_lt_cd, &ones_c, &z_c)?;
    let en_a_c = b.mux("mb_en_a_c", &en_gate, &en_a_t, &z_a)?;
    let en_w_c = b.mux("mb_en_w_c", &en_gate, &en_w_t, &z_w)?;
    let en_c_c = b.mux("mb_en_c_c", &en_gate, &en_c_t, &z_c)?;
    let mb_en_a_q = b.reg("mb_en_a_q", &en_a_c, Word::new(2 * rows), None)?;
    let mb_en_w_q = b.reg("mb_en_w_q", &en_w_c, Word::new(2 * pcols), None)?;
    let mb_en_c_q = b.reg("mb_en_c_q", &en_c_c, Word::new(2 * cols), None)?;

    // Write pattern for the edge armed by the next-phase decode. The row
    // differs per phase: the p0 write enters the *next* row (the counter
    // increments on exactly this transition, so `r` is stale there), while
    // the p2 write stays on the *current* row (`r_n2` would be 0 mid-row).
    let rpar_n = bit(&mut b, "rpar_n", &r_n2, 0)?;
    let p8_n = b.mux("mb_p8n", &rpar_n, &p55, &paa)?;
    let p32_n = concat(&mut b, "mb_p32n", &[p8_n, p8_n, p8_n, p8_n], 8)?;
    let rpar_c = bit(&mut b, "rpar_c", &r0, 0)?;
    let p8_c = b.mux("mb_p8c", &rpar_c, &p55, &paa)?;
    let p32_c = concat(&mut b, "mb_p32c", &[p8_c, p8_c, p8_c, p8_c], 8)?;
    let p32c_inv = b.not_("mb_p32ci", &p32_c)?;
    let p0n = onehot(&mut b, "mb_p0n", &p_n3, 0)?;
    let p2n = onehot(&mut b, "mb_p2n", &p_n3, 2)?;
    let wen_t = b.or_("mb_wen_t", &p0n, &p2n)?;
    let wen_n = b.and_("mb_wen_n", &wen_t, &next_mb)?;
    let wd2 = b.mux("mb_wdata_t", &p2n, &p32c_inv, &p32_n)?;
    let wdata_n = b.mux("mb_wdata_n", &p0n, &p32_n, &wd2)?;
    let mb_wen_q = b.reg("mb_wen_q", &wen_n, Word::from_u64(0, 1), None)?;
    let mb_wdata_q = b.reg("mb_wdata_q", &wdata_n, Word::new(32), None)?;

    // ---- MBIST compare (combinational; readback is 2 registers deep) ----
    // `mb_rdata_*` during cycle X holds the value read at E(X-2) (SRAM
    // `rdata_q` + the core re-latch), i.e. the PRE-write contents of the
    // addressed row two phases back. The schedule of checkable values is:
    //   (r,0): P(r-1)       (read at E(r-1,2), row r-1, pre-invert-write;
    //                        r >= 1)
    //   (r,1): <uninit>     (read at E(r-1,3) ... row r-1 is ~P(r-1) here,
    //                        but row r's own write has not landed yet — NOT
    //                        checked)
    //   (r,3): P(r)         (read at E(r,1), row r, no write that phase)
    //   MBF0: P(r_last)     (read at E(r_last,2), row r_last, pre-invert)
    //   PEL : ~P(r_last)    (read at E(r_last,3), row r_last post-invert;
    //                        `r` holds r_last — it does not wrap)
    let p1_sel = onehot(&mut b, "mb_p1", &p0, 1)?;
    let mbsel0 = b.and_("mbsel0", &st_mb, &p0_sel)?;
    let mbsel1 = b.and_("mbsel1", &st_mb, &p1_sel)?;
    let mbsel01 = b.or_("mbsel01", &mbsel0, &mbsel1)?;
    let chk_p3 = b.and_("chk_p3", &st_mb, &p3_sel)?;
    let chk_pel = st_pel;
    let r_dec = b.sub_u("mb_r_dec", &r0, &one_ab)?;
    let rowchk1 = b.mux("rowchk", &mbsel01, &r_dec, &r0)?;
    let rowchk = b.mux("rowchk2", &st_mbf0, &r_last_c, &rowchk1)?;
    // Inverted expectation at (r,1) [~P(r-1), read post-invert] and at PEL.
    let inv_sel = b.or_("inv_sel", &mbsel1, &chk_pel)?;
    let rowpar = bit(&mut b, "rowpar", &rowchk, 0)?;
    let p8_c = b.mux("row_p8", &rowpar, &p55, &paa)?;
    let p32_c = concat(&mut b, "row_p32", &[p8_c, p8_c, p8_c, p8_c], 8)?;
    let p32c_inv = b.not_("row_p32i", &p32_c)?;
    let exp32 = b.mux("exp32", &inv_sel, &p32c_inv, &p32_c)?;

    // Per-bank validity of the current check (row in that bank's depth).
    let r_is0 = onehot(&mut b, "r_is0", &r0, 0)?;
    let r_ge1 = b.not_("r_ge1", &r_is0)?;
    let r_gt_ad = b.lt_u("r_gt_ad", &a_depth_c, &r0c)?;
    let r_le_ad = b.not_("r_le_ad", &r_gt_ad)?;
    let r_gt_wd = b.lt_u("r_gt_wd", &w_depth_c, &r0c)?;
    let r_le_wd = b.not_("r_le_wd", &r_gt_wd)?;
    let r_gt_cd = b.lt_u("r_gt_cd", &c_depth_c, &r0c)?;
    let r_le_cd = b.not_("r_le_cd", &r_gt_cd)?;
    // Flush checks (MBF0/PEL) are valid only for the bank that ran the
    // final row (the deepest one).
    let flush_sel = b.or_("flush_sel", &st_mbf0, &chk_pel)?;
    // (r,0) and (r,1) both check row r-1 (r >= 1): P(r-1) pre-invert and
    // ~P(r-1) post-invert. (r,3) checks row r pre-invert.
    let ar1 = b.and_("ar1", &r_ge1, &r_le_ad)?;
    let a_p0 = b.and_("a_p0", &mbsel0, &ar1)?;
    let a_p1 = b.and_("a_p1", &mbsel1, &ar1)?;
    let r_lt_ad2 = b.lt_u("r_lt_ad2", &r0c, &a_depth_c)?;
    let a_p3 = b.and_("a_p3", &r_lt_ad2, &chk_p3)?;
    let a_flush = if a_depth == max_depth { flush_sel } else { z1 };
    let cha1 = b.or_("cha1", &a_p0, &a_p1)?;
    let cha2 = b.or_("cha2", &cha1, &a_p3)?;
    let chka = b.or_("chka", &cha2, &a_flush)?;
    let wr1 = b.and_("wr1", &r_ge1, &r_le_wd)?;
    let w_p0 = b.and_("w_p0", &mbsel0, &wr1)?;
    let w_p1 = b.and_("w_p1", &mbsel1, &wr1)?;
    let r_lt_wd2 = b.lt_u("r_lt_wd2", &r0c, &w_depth_c)?;
    let w_p3 = b.and_("w_p3", &r_lt_wd2, &chk_p3)?;
    let w_flush = if w_depth == max_depth { flush_sel } else { z1 };
    let chw1 = b.or_("chw1", &w_p0, &w_p1)?;
    let chw2 = b.or_("chw2", &chw1, &w_p3)?;
    let chkw = b.or_("chkw", &chw2, &w_flush)?;
    let cr0_1 = b.and_("cr0_1", &r_ge1, &r_le_cd)?;
    let c_p0 = b.and_("c_p0", &mbsel0, &cr0_1)?;
    let c_p1 = b.and_("c_p1", &mbsel1, &cr0_1)?;
    let r_lt_cd2 = b.lt_u("r_lt_cd2", &r0c, &c_depth_c)?;
    let c_p3 = b.and_("c_p3", &r_lt_cd2, &chk_p3)?;
    let c_flush = if c_depth == max_depth { flush_sel } else { z1 };
    let chc1 = b.or_("chc1", &c_p0, &c_p1)?;
    let chc2 = b.or_("chc2", &chc1, &c_p3)?;
    let chkc = b.or_("chkc", &chc2, &c_flush)?;

    // A: any slice mismatch is fatal.
    let p8_exp = slc(&mut b, "p8_exp", &exp32, 0, 8)?;
    let mut a_or = z1;
    for i in 0..(2 * rows) {
        let fi = slc(&mut b, &format!("mbf_a{i}"), &mb_rdata_a, i * 8, i * 8 + 8)?;
        let eqi = b.eq(&format!("mbq_a{i}"), &fi, &p8_exp)?;
        let mis = b.not_(&format!("mbm_a{i}"), &eqi)?;
        a_or = b.or_(&format!("mbo_a{i}"), &a_or, &mis)?;
    }
    let a_fail = b.and_("a_fail", &chka, &a_or)?;

    // W/C: per-physical-column mismatch -> defect_col[jp].
    let pw_exp = slc(&mut b, "pw_exp", &exp32, 0, wbits)?;
    let mut wdef: Vec<Src> = Vec::with_capacity(pcols as usize);
    for jp in 0..pcols {
        let mut mis_or = z1;
        for bb in 0..2u32 {
            let pos = (bb * pcols + jp) * wbits;
            let fi = slc(
                &mut b,
                &format!("mbf_w{bb}_{jp}"),
                &mb_rdata_w,
                pos,
                pos + wbits,
            )?;
            let eqi = b.eq(&format!("mbq_w{bb}_{jp}"), &fi, &pw_exp)?;
            let mis = b.not_(&format!("mbm_w{bb}_{jp}"), &eqi)?;
            mis_or = b.or_(&format!("mbo_w{bb}_{jp}"), &mis_or, &mis)?;
        }
        wdef.push(b.and_(&format!("wdef_{jp}"), &chkw, &mis_or)?);
    }
    let mut cdef: Vec<Src> = Vec::with_capacity(cols as usize);
    for s in 0..cols {
        let mut mis_or = z1;
        for bb in 0..2u32 {
            let pos = bb * cols * 32 + s * 32;
            let fi = slc(
                &mut b,
                &format!("mbf_c{bb}_{s}"),
                &mb_rdata_c,
                pos,
                pos + 32,
            )?;
            let eqi = b.eq(&format!("mbq_c{bb}_{s}"), &fi, &exp32)?;
            let mis = b.not_(&format!("mbm_c{bb}_{s}"), &eqi)?;
            mis_or = b.or_(&format!("mbo_c{bb}_{s}"), &mis_or, &mis)?;
        }
        cdef.push(b.and_(&format!("cdef_{s}"), &chkc, &mis_or)?);
    }

    // ---- PE test (feed = 1, k_t = 1, m_t = rows, n_t = cols, dst C0) ----
    // `arr_go` pulses in the first PEW cycle (registered from st_pel); the
    // core's array launch is itself registered, so `arr_busy` rises one edge
    // AFTER the pulse and `arr_idle` is still high in the launch cycle. The
    // PEC transition must additionally require `pe_latched` (set on the
    // launch cycle) or PEC would start reading C while the array is still
    // streaming (entry-hole race — same family as seq's `st_pending_q`).
    let arr_go_q = b.reg("arr_go_q", &st_pel, Word::from_u64(0, 1), None)?;
    let pew_idle = b.and_("pew_idle", &st_pew, &arr_idle)?;
    let h_pel = b.reg_new("pe_latched", Word::from_u64(0, 1), None)?;
    let pel0 = h_pel.out();
    let pec_entry = b.and_("pec_entry", &pew_idle, &pel0)?;
    let pel_set = b.and_("pe_lat_set", &st_pew, &arr_go_q)?;
    let i_last_c = b.const_("i_last_c", Word::from_u64(u64::from(rows - 1), 8))?;
    let i_last = b.eq("i_last", &i0, &i_last_c)?;
    let i_inc = b.add_u("pec_i_inc", &i0, &one8)?;
    let nilt = b.not_("nilt", &i_last)?;
    let adv1 = b.and_("adv1", &sub_sel1, &nilt)?;
    let pec_adv = b.and_("pec_adv", &st_pec, &adv1)?;
    let i_n1 = b.mux("pec_i_t1", &pec_adv, &i_inc, &i0)?;
    let i_n = b.mux("pec_i_n", &pec_entry, &z8, &i_n1)?;
    let sub_n1 = b.mux("pec_sub_t1", &sub_sel0, &one1, &z1)?;
    let sub_n2 = b.mux("pec_sub_t2", &st_pec, &sub_n1, &sub0)?;
    let sub_n = b.mux("pec_sub_n", &pec_entry, &z1, &sub_n2)?;

    // pe_latched: set on the launch cycle, cleared when the last PEC row
    // compare completes (sub==1, i==rows-1).
    let pel_last = b.and_("pe_lat_last", &sub_sel1, &i_last)?;
    let pel_n1 = b.mux("pe_lat_t1", &pel_set, &one1, &pel0)?;
    let pel_n = b.mux("pe_lat_n", &pel_last, &z1, &pel_n1)?;
    b.reg_finish(h_pel, &pel_n)?;
    let arr_kt_c = b.const_("arr_kt_c", Word::from_u64(1, 16))?;
    let arr_mt_c = b.const_("arr_mt_c", Word::from_u64(u64::from(rows), 8))?;
    let arr_nt_c = b.const_("arr_nt_c", Word::from_u64(u64::from(cols), 8))?;
    let h_pkt = b.reg_new("arr_kt_q", Word::from_u64(0, 16), Some(st_pel))?;
    let pkt_q = b.reg_finish(h_pkt, &arr_kt_c)?;
    let h_pmt = b.reg_new("arr_mt_q", Word::from_u64(0, 8), Some(st_pel))?;
    let pmt_q = b.reg_finish(h_pmt, &arr_mt_c)?;
    let h_pnt = b.reg_new("arr_nt_q", Word::from_u64(0, 8), Some(st_pel))?;
    let pnt_q = b.reg_finish(h_pnt, &arr_nt_c)?;
    let h_pz = b.reg_new("arr_zero_q", Word::from_u64(0, 1), Some(st_pel))?;
    let pz_q = b.reg_finish(h_pz, &one1)?;
    let h_pb = b.reg_new("arr_bank_q", Word::from_u64(0, 1), Some(st_pel))?;
    let pb_q = b.reg_finish(h_pb, &z1)?;
    let h_pet = b.reg_new("arr_pet_q", Word::from_u64(0, 1), Some(st_pel))?;
    let pet_q = b.reg_finish(h_pet, &one1)?;

    // c_rd readback: en pulses on sub==0 of PEC (entry or sub-1 advance);
    // addr holds the row for the next sub==0 cycle.
    let crd_ret = b.and_("crd_ret", &st_pec, &pec_adv)?;
    let crd_en_n = b.or_("crd_en_n", &pec_entry, &crd_ret)?;
    let crd_en_q = b.reg("c_rd_en_q", &crd_en_n, Word::from_u64(0, 1), None)?;
    let crd_bank_q = b.reg("c_rd_bank_q", &z1, Word::from_u64(0, 1), None)?;
    let i_addr = width_fit(&mut b, "pec_addr", &i0, ab_c)?;
    let i_inc_addr = width_fit(&mut b, "pec_addr_i", &i_inc, ab_c)?;
    let crd_addr_s = b.mux("crd_addr_s", &sub_sel1, &i_inc_addr, &i_addr)?;
    let crd_addr_n = b.mux("c_rd_addr_n", &pec_entry, &z_addr, &crd_addr_s)?;
    let crd_addr_q = b.reg("c_rd_addr_q", &crd_addr_n, Word::new(ab_c), None)?;

    // PE readback compare (all-1s expected) at sub==1 of PEC.
    let pe_en = b.and_("pe_en", &st_pec, &sub_sel1)?;
    let mut pedef: Vec<Src> = Vec::with_capacity(pcols as usize);
    for j in 0..pcols {
        if j < cols {
            let wj = slc(
                &mut b,
                &format!("pec_w{j}"),
                &c_rd_data,
                j * 32,
                j * 32 + 32,
            )?;
            let eqj = b.eq(&format!("pec_q{j}"), &wj, &one32)?;
            let mis = b.not_(&format!("pec_m{j}"), &eqj)?;
            pedef.push(b.and_(&format!("pec_d{j}"), &pe_en, &mis)?);
        } else {
            pedef.push(z1);
        }
    }

    // ---- defect sticks (cleared on SELF_TEST entry) ----
    let dclear = b.and_("dclear", &st_idle, &go0)?;
    let h_def = b.reg_new("defect_col_q", Word::from_u64(0, pcols), None)?;
    let def0 = h_def.out();
    let wdef_v = concat(&mut b, "wdef_v", &wdef, 1)?;
    let cdef_pad: Vec<Src> = cdef
        .iter()
        .chain(std::iter::repeat(&z1).take((pcols - cols) as usize))
        .cloned()
        .collect();
    let cdef_v = concat(&mut b, "cdef_v", &cdef_pad, 1)?;
    let pedef_v = concat(&mut b, "pedef_v", &pedef, 1)?;
    let def_or3 = b.or_("def_o3", &cdef_v, &pedef_v)?;
    let def_or1 = b.or_("def_o1", &wdef_v, &def_or3)?;
    let def_or2 = b.or_("def_o2", &def0, &def_or1)?;
    let z_pcols = b.const_("z_pcols", Word::from_u64(0, pcols))?;
    let def_n = b.mux("def_n", &dclear, &z_pcols, &def_or2)?;
    let def_q = b.reg_finish(h_def, &def_n)?;

    let h_fail = b.reg_new("selftest_fail_q", Word::from_u64(0, 1), None)?;
    let fail0 = h_fail.out();
    let fail_or = b.or_("fail_o", &fail0, &a_fail)?;
    let fail_n = b.mux("fail_n", &dclear, &z1, &fail_or)?;
    let fail_q = b.reg_finish(h_fail, &fail_n)?;

    // ---- harvest: col_map (first-free-spare) + col_inv ----
    let none_c = b.const_("none_c", Word::from_u64(u64::from(pcols), cbw))?;
    // "Spare assigned" vector: only the pcols-cols spare bits are tracked —
    // the low `cols` bits are constant 0 (logical columns never map to
    // spares) and are never read.
    let ns = pcols - cols;
    let mut used: Src = if ns > 0 {
        b.const_("z_hus", Word::from_u64(0, ns))?
    } else {
        z_pcols
    };
    let mut map_vals: Vec<Src> = Vec::with_capacity(cols as usize);
    for j in 0..cols {
        let used_cur = used;
        let dj = bit(&mut b, &format!("hdc{j}"), &def0, j)?;
        // Priority over spares: smallest free (all smaller used).
        let mut no_free = z1;
        let mut asu = one1;
        let mut ff_phys = none_c;
        for (idx, phys) in (cols..pcols).enumerate() {
            let uk = bit(&mut b, &format!("hus{j}_{phys}"), &used_cur, phys - cols)?;
            no_free = b.or_(&format!("hnf{j}_{phys}"), &no_free, &uk)?;
            let nuk = b.not_(&format!("hnuk{j}_{phys}"), &uk)?;
            let ffk = b.and_(&format!("hffk{j}_{phys}"), &nuk, &asu)?;
            let phys_c = b.const_(
                &format!("hphys{j}_{phys}"),
                Word::from_u64(u64::from(phys), cbw),
            )?;
            ff_phys = b.mux(&format!("hfv{j}_{idx}"), &ffk, &phys_c, &ff_phys)?;
            asu = b.and_(&format!("hasu{j}_{phys}"), &asu, &uk)?;
        }
        let j_c = b.const_(&format!("hjv{j}"), Word::from_u64(u64::from(j), cbw))?;
        let map1 = b.mux(&format!("hmap1{j}"), &no_free, &j_c, &ff_phys)?;
        let map_j = b.mux(&format!("hmap2{j}"), &dj, &map1, &j_c)?;
        map_vals.push(map_j);
        // used_next = used | (defective & spare_found ? onehot(ff_phys) : 0)
        let snf = b.not_(&format!("hsnf{j}"), &no_free)?;
        let sel = b.and_(&format!("hsel{j}"), &dj, &snf)?;
        if ns > 0 {
            let mut next_bits: Vec<Src> = Vec::with_capacity(ns as usize);
            for phys in cols..pcols {
                let uk = bit(&mut b, &format!("hun{j}_{phys}"), &used_cur, phys - cols)?;
                let phys_c = b.const_(
                    &format!("hphc{j}_{phys}"),
                    Word::from_u64(u64::from(phys), cbw),
                )?;
                let eqp = b.eq(&format!("heq{j}_{phys}"), &ff_phys, &phys_c)?;
                let set = b.and_(&format!("hset{j}_{phys}"), &sel, &eqp)?;
                next_bits.push(b.or_(&format!("hbit{j}_{phys}"), &uk, &set)?);
            }
            used = concat(&mut b, &format!("hused{j}"), &next_bits, 1)?;
        }
    }

    // col_inv[jp] = the logical j mapped to jp, else NONE.
    let mut inv_parts: Vec<Src> = Vec::with_capacity(pcols as usize);
    for jp in 0..pcols {
        let jp_c = b.const_(&format!("hjp{jp}"), Word::from_u64(u64::from(jp), cbw))?;
        let mut inv = none_c;
        for (j, mv) in map_vals.iter().enumerate() {
            let selj = b.eq(&format!("hinv{jp}_{j}"), mv, &jp_c)?;
            let j_c = b.const_(&format!("hinvj{jp}_{j}"), Word::from_u64(j as u64, cbw))?;
            inv = b.mux(&format!("hinvx{jp}_{j}"), &selj, &j_c, &inv)?;
        }
        inv_parts.push(inv);
    }
    let colinv_c = concat(&mut b, "colinv_c", &inv_parts, cbw)?;
    // Reset = identity (jp < cols -> jp, spares -> NONE).
    let mut colinv_reset = Word::new(pcols * cbw);
    for jp in 0..pcols {
        let v = (if jp < cols { jp } else { pcols }) as u64;
        for k in 0..cbw {
            if v & (1 << k) != 0 {
                colinv_reset.set_bit(jp * cbw + k, 1);
            }
        }
    }
    let h_colv = b.reg_new("colinv_q", colinv_reset, Some(st_hav))?;
    let colv_q = b.reg_finish(h_colv, &colinv_c)?;

    // ---- FSM next state ----
    let pec_last = b.and_("pec_last", &sub_sel1, &i_last)?;
    let f_idle_m = b.mux("f_idle_m", &mb_entry, &c1, &c0)?;
    let from_idle = b.mux("f_idle_h", &hav_entry, &c6, &f_idle_m)?;
    let from_mb = b.mux("f_mb", &mb_end, &c2, &c1)?;
    // PEW holds until the launch has been issued (pe_latched) and the array
    // has fully drained (arr_idle); raw arr_idle is still high in the launch
    // cycle itself (arr_busy rises one edge after the arr_go pulse).
    let from_pew = b.mux("f_pew", &pec_entry, &c5, &c4)?;
    let from_pec = b.mux("f_pec", &pec_last, &c0, &c5)?;
    let mut sn = b.mux("sc_hav", &st_hav, &c0, &c0)?; // base: HARV -> IDLE
    sn = b.mux("sc1", &st_idle, &from_idle, &sn)?;
    sn = b.mux("sc2", &st_mb, &from_mb, &sn)?;
    sn = b.mux("sc3", &st_mbf0, &c3, &sn)?;
    sn = b.mux("sc4", &st_pel, &c4, &sn)?;
    sn = b.mux("sc5", &st_pew, &from_pew, &sn)?;
    sn = b.mux("sc6", &st_pec, &from_pec, &sn)?;
    b.reg_finish(h_state, &sn)?;
    b.reg_finish(h_r, &r_n2)?;
    b.reg_finish(h_p, &p_n3)?;
    b.reg_finish(h_i, &i_n)?;
    b.reg_finish(h_sub, &sub_n)?;

    // ---- outputs (all registered) ----
    let busy_c = b.not_("st_busy_c", &st_idle)?;
    let busy_q = b.reg("st_busy_q", &busy_c, Word::from_u64(0, 1), None)?;
    b.drive_output(o_busy, &busy_q)?;
    b.drive_output(o_arr_go, &arr_go_q)?;
    b.drive_output(o_arr_kt, &pkt_q)?;
    b.drive_output(o_arr_mt, &pmt_q)?;
    b.drive_output(o_arr_nt, &pnt_q)?;
    b.drive_output(o_arr_zero, &pz_q)?;
    b.drive_output(o_arr_bank, &pb_q)?;
    b.drive_output(o_arr_pet, &pet_q)?;
    b.drive_output(o_mb_en_a, &mb_en_a_q)?;
    b.drive_output(o_mb_en_w, &mb_en_w_q)?;
    b.drive_output(o_mb_en_c, &mb_en_c_q)?;
    b.drive_output(o_mb_wen, &mb_wen_q)?;
    b.drive_output(o_mb_waddr, &r0)?;
    b.drive_output(o_mb_wdata, &mb_wdata_q)?;
    b.drive_output(o_mb_raddr, &r0)?;
    b.drive_output(o_crd_en, &crd_en_q)?;
    b.drive_output(o_crd_bank, &crd_bank_q)?;
    b.drive_output(o_crd_addr, &crd_addr_q)?;
    b.drive_output(o_colv, &colv_q)?;
    b.drive_output(o_def, &def_q)?;
    b.drive_output(o_fail, &fail_q)?;

    Ok(())
}
