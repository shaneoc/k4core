//! Processing-element modules (one per weight precision).
//!
//! Every PE multiplies (or, for Ternary, conditionally adds/subtracts) its
//! two inputs and accumulates into a 32-bit `acc`, while passing `a` one
//! stage **right** (across the row) and `b` one stage **down** (down the
//! column). With the input skew applied by the array (A delayed by row, B by
//! column), PE `(i, j)` multiplies `A[i, k] * B[k, j]` at cycle `k + i + j`
//! — the classical K-streaming systolic alignment (doc §4.1).
//!
//! `en` is the staggered-wake gate; `defect_inj` implements the stuck-at-0
//! fault model (a disabled accumulator holds its reset value = 0), which the
//! self-test PE check turns into `defect_col[j]`; `clear` zeros the
//! accumulator (the array pulses it at tile start).

use anyhow::{Result, ensure};
use k4core_hdl::Context;
use k4core_hdl::word::Word;
use k4core_ir::Precision;

pub const PE_INT8: &str = "pe_int8";
pub const PE_INT4: &str = "pe_int4";
pub const PE_TERNARY: &str = "pe_ternary";

/// Module name of the PE for a given weight precision.
pub fn pe_module_name(precision: Precision) -> &'static str {
    match precision {
        Precision::Int8 => PE_INT8,
        Precision::Int4 => PE_INT4,
        Precision::Ternary => PE_TERNARY,
    }
}

/// Build the single PE module for `precision` into `ctx`.
pub fn build_pe(ctx: &mut Context, precision: Precision) -> Result<()> {
    let (name, ternary) = match precision {
        Precision::Int8 => (PE_INT8, false),
        Precision::Int4 => (PE_INT4, false),
        Precision::Ternary => (PE_TERNARY, true),
    };
    // The weight input width is the canonical packed width (Int8 = 8,
    // Int4 = 4, Ternary = 2): the W bank stores one slice per column at
    // exactly this width.
    let weight_bits = precision.weight_bits();
    build_pe_variant(ctx, name, weight_bits, ternary)
}

fn build_pe_variant(ctx: &mut Context, name: &str, weight_bits: u32, ternary: bool) -> Result<()> {
    let mut b = ctx.build(name);
    b.input("clk", 1)?;
    b.input("rst_n", 1)?;
    let a_in = b.input("a_in", 8)?;
    let b_in = b.input("b_in", weight_bits)?;
    let en = b.input("en", 1)?;
    let defect = b.input("defect_inj", 1)?;
    let clear = b.input("clear", 1)?;
    let o_a = b.output("a_out", 8)?;
    let o_b = b.output("b_out", weight_bits)?;
    let o_acc = b.output("acc", 32)?;

    // Data pass-throughs: `a` right, `b` down (one register stage each).
    let a_q = b.reg("a_q", &a_in, Word::from_u64(0, 8), None)?;
    let b_q = b.reg("b_q", &b_in, Word::from_u64(0, weight_bits), None)?;

    // Product term (exact 8×weight_bits, sign-extended to the accumulator).
    let prod32 = if ternary {
        // t = (b == 0) ? 0 : (b == 1) ? a : -a. The 2-bit weight code is
        // the canonical packing (0b00 = 0, 0b01 = +1, 0b11 = -1; the
        // undefined 0b10 falls through to -a like any other non-0/1 code).
        let zero_w = b.const_("b_zero", Word::from_u64(0, weight_bits))?;
        let one_w = b.const_("b_one", Word::from_u64(1, weight_bits))?;
        let b_eq0 = b.eq("b_eq0", &b_in, &zero_w)?;
        let b_eq1 = b.eq("b_eq1", &b_in, &one_w)?;
        let neg_a = b.neg("neg_a", &a_in)?;
        let t_sel = b.mux("t_sel", &b_eq1, &a_in, &neg_a)?;
        let zero8 = b.const_("a_zero", Word::from_u64(0, 8))?;
        let t = b.mux("t", &b_eq0, &zero8, &t_sel)?;
        b.sign_ext("prod32", &t, 32)?
    } else {
        let a16 = b.sign_ext("a16", &a_in, 16)?;
        let b16 = b.sign_ext("b16", &b_in, 16)?;
        // 8×8 (or 8×4) signed product fits exactly in 16 bits.
        let prod16 = b.mul("prod16", &a16, &b16)?;
        b.sign_ext("prod32", &prod16, 32)?
    };

    // Staggered wake gate + stuck-at-0 fault: the accumulator updates only
    // when awake and non-defective; a defective PE holds its reset (0).
    // `clear` dominates both and zeros the grid at tile start.
    let no_defect = b.not_("no_defect", &defect)?;
    let en_eff = b.and_("en_eff", &en, &no_defect)?;
    ensure!(en_eff.width() == 1, "en_eff width");
    let acc_q = b.reg_rmw_add_en_clear("acc_q", &prod32, &en_eff, &clear, Word::from_u64(0, 32))?;

    b.drive_output(o_a, &a_q)?;
    b.drive_output(o_b, &b_q)?;
    b.drive_output(o_acc, &acc_q)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use k4core_hdl::sim::CycleSim;
    use k4core_ir::Precision;

    fn step(sim: &mut CycleSim, rst: u64, a: i64, b: i64, en: u64, defect: u64) {
        sim.set_input_u64("rst_n", rst).expect("rst");
        sim.set_input_u64("a_in", a as u64).expect("a");
        sim.set_input_u64("b_in", b as u64).expect("b");
        sim.set_input_u64("en", en).expect("en");
        sim.set_input_u64("defect_inj", defect).expect("d");
        sim.step();
    }

    #[test]
    fn pe_int8_mac_wake_and_stuck_at_zero() {
        let mut ctx = Context::new();
        build_pe(&mut ctx, Precision::Int8).expect("build");
        let mut sim = CycleSim::new(&ctx, PE_INT8).expect("sim");

        step(&mut sim, 0, 0, 0, 0, 0); // reset
        assert_eq!(sim.output("acc").expect("acc").as_i64(), 0, "reset");

        // two MACs: 3*4 + 2*5 = 22
        step(&mut sim, 1, 3, 4, 1, 0);
        assert_eq!(sim.output("acc").expect("acc").as_i64(), 12, "3*4");
        step(&mut sim, 1, 2, 5, 1, 0);
        assert_eq!(sim.output("acc").expect("acc").as_i64(), 22, "12+10");

        // negative product: 22 + (-3*2) = 16
        step(&mut sim, 1, -3, 2, 1, 0);
        assert_eq!(sim.output("acc").expect("acc").as_i64(), 16, "16");

        // wake gate low -> hold
        step(&mut sim, 1, 9, 9, 0, 0);
        assert_eq!(sim.output("acc").expect("acc").as_i64(), 16, "held (en=0)");

        // a_out/b_out are the registered pass-throughs
        assert_eq!(sim.output("a_out").expect("a").as_i64(), 9, "a delayed");
        assert_eq!(sim.output("b_out").expect("b").as_i64(), 9, "b delayed");

        // stuck-at-0: defect asserted from reset holds the accumulator at 0
        step(&mut sim, 0, 0, 0, 0, 0); // reset
        step(&mut sim, 1, 1, 1, 1, 1);
        assert_eq!(sim.output("acc").expect("acc").as_i64(), 0, "stuck at 0");
        step(&mut sim, 1, 5, 5, 1, 1);
        assert_eq!(sim.output("acc").expect("acc").as_i64(), 0, "still stuck");
    }

    #[test]
    fn pe_clear_resets_accumulator() {
        let mut ctx = Context::new();
        build_pe(&mut ctx, Precision::Int8).expect("build");
        let mut sim = CycleSim::new(&ctx, PE_INT8).expect("sim");

        step(&mut sim, 0, 0, 0, 0, 0);
        step(&mut sim, 1, 3, 4, 1, 0);
        step(&mut sim, 1, 2, 5, 1, 0);
        assert_eq!(sim.output("acc").expect("acc").as_i64(), 22, "22");

        // clear pulses high for one cycle -> acc back to 0
        sim.set_input_u64("clear", 1).expect("clear");
        sim.step();
        assert_eq!(sim.output("acc").expect("acc").as_i64(), 0, "cleared");
        sim.set_input_u64("clear", 0).expect("clear");
        sim.set_input_u64("a_in", 1).expect("a");
        sim.set_input_u64("b_in", 7).expect("b");
        sim.step();
        assert_eq!(sim.output("acc").expect("acc").as_i64(), 7, "fresh");
    }

    #[test]
    fn pe_ternary_multiplierless() {
        let mut ctx = Context::new();
        build_pe(&mut ctx, Precision::Ternary).expect("build");
        let mut sim = CycleSim::new(&ctx, PE_TERNARY).expect("sim");

        step(&mut sim, 0, 0, 0, 0, 0);
        assert_eq!(sim.output("acc").expect("acc").as_i64(), 0, "reset");
        // b=+1: acc += a
        step(&mut sim, 1, 5, 1, 1, 0);
        assert_eq!(sim.output("acc").expect("acc").as_i64(), 5, "+a");
        // b=0: acc += 0
        step(&mut sim, 1, 5, 0, 1, 0);
        assert_eq!(sim.output("acc").expect("acc").as_i64(), 5, "skip");
        // b=-1: acc -= a  (5 - 3 = 2)
        step(&mut sim, 1, 3, -1, 1, 0);
        assert_eq!(sim.output("acc").expect("acc").as_i64(), 2, "-a");
    }

    #[test]
    fn pe_int4_product() {
        let mut ctx = Context::new();
        build_pe(&mut ctx, Precision::Int4).expect("build");
        let mut sim = CycleSim::new(&ctx, PE_INT4).expect("sim");
        step(&mut sim, 0, 0, 0, 0, 0);
        // 8-bit a = 10, 4-bit b = -3 -> 10 * -3 = -30
        step(&mut sim, 1, 10, -3, 1, 0);
        assert_eq!(sim.output("acc").expect("acc").as_i64(), -30, "10*-3");
    }
}
