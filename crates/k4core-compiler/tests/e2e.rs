//! End-to-end cross-check (doc §9.3): the compiler's uop schedule, executed
//! on the full-NPU cycle-accurate harness, must stage the same off-chip
//! output regions as the golden interpreter — bit for bit.
//!
//! The config mirrors the scheduler unit tests: 8x8 Int8, 1 KiB
//! scratchpads (short MBIST), 64-bit bus (A-slot 8 bytes, so A->W re-packs
//! fit), 8 lanes.

use anyhow::Result;
use k4core_arch::harness::Harness;
use k4core_compiler::{
    build_plan, fill_ext, golden_run, lower, schedule, Domain, Program, TensorPlan,
};
use k4core_hdl::word::Word;
use k4core_ir::model::LayerSpec;
use k4core_ir::rng::XorShift64;
use k4core_ir::{HwConfig, ModelGraph, Precision};

/// 8x8 Int8, 1 KiB scratchpads, 64-bit bus, 8 lanes.
fn cfg() -> HwConfig {
    HwConfig {
        model: "compiler-e2e".into(),
        tech: "t".into(),
        pe_rows: 8,
        pe_cols: 8,
        precision: Precision::Int8,
        weight_sram_kb: 1,
        act_sram_kb: 1,
        acc_sram_kb: 1,
        dma_bus_bits: 64,
        vector_lanes: 8,
        fifo_depth: 16,
        spare_pe_cols: 1,
        spare_sram_rows: 1,
        dse: Default::default(),
    }
}

fn graph(layers: Vec<LayerSpec>) -> ModelGraph {
    ModelGraph {
        name: "e2e".into(),
        seed: 7,
        layers,
    }
}

fn mm(m: u32, n: u32, k: u32) -> LayerSpec {
    LayerSpec::MatMul {
        m,
        n,
        k,
        weight: Precision::Int8,
        act: Precision::Int8,
    }
}

fn program_of(layers: Vec<LayerSpec>) -> (Program, TensorPlan) {
    let p = lower(&graph(layers)).expect("lowers");
    let plan = build_plan(&p, &cfg()).expect("plans");
    (p, plan)
}

/// Build, schedule, and run the model on the harness to `halt`.
fn run_model(layers: Vec<LayerSpec>) -> Result<(Harness, Program, k4core_compiler::Schedule)> {
    let p = lower(&graph(layers))?;
    let c = cfg();
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut h = Harness::new(&c, sched.uops.len() as u32, ext_len)?;
    fill_ext(&mut h.ext, &p, &plan)?;
    h.load_program(&sched.uops)?;
    h.start()?;
    h.run_to_halt(1_000_000)?;
    Ok((h, p, sched))
}

/// Assert the off-chip region of `p.output` matches the golden values.
/// C-domain outputs are i32 words (c-slot stride); A8 outputs are i8 bytes
/// (a-slot stride, first `cols` bytes per row).
fn check_output(h: &Harness, p: &Program, golden: &[i32]) -> Result<()> {
    let plan = build_plan(p, &cfg()).expect("plans");
    let region = plan
        .region(p.output)
        .expect("the output is staged off-chip");
    let out = p.tensor(p.output)?;
    let stride = region.stride as usize;
    let elem_bytes = if out.domain == Domain::C { 4 } else { 1 };
    let mut idx = 0usize;
    for r in 0..out.rows {
        for c in 0..out.cols {
            let off = region.ext_addr as usize + r as usize * stride + c as usize * elem_bytes;
            let got = match out.domain {
                Domain::C => {
                    i32::from_le_bytes([h.ext[off], h.ext[off + 1], h.ext[off + 2], h.ext[off + 3]])
                }
                Domain::A8 => h.ext[off] as i8 as i32,
                Domain::W => panic!("weight output"),
            };
            assert_eq!(got, golden[idx], "output[{r}][{c}]");
            idx += 1;
        }
    }
    Ok(())
}

#[test]
fn e2e_single_matmul_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 8)])?;
    let golden = golden_run(&p)?;
    check_output(&h, &p, &golden)
}

#[test]
fn e2e_two_layer_matmul_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 8), mm(8, 8, 8)])?;
    let golden = golden_run(&p)?;
    check_output(&h, &p, &golden)
}

#[test]
fn e2e_matmul_rmsnorm_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 8), LayerSpec::RmsNorm { m: 8, n: 8 }])?;
    let golden = golden_run(&p)?;
    check_output(&h, &p, &golden)
}

#[test]
fn e2e_swiglu_bit_exact() -> Result<()> {
    // n=4: the gate/up matmuls reduce over k=2n=8 (fits pe_rows=8).
    let (h, p, _s) = run_model(vec![LayerSpec::SwiGLU {
        m: 8,
        n: 4,
        weight: Precision::Int8,
        act: Precision::Int8,
    }])?;
    let golden = golden_run(&p)?;
    check_output(&h, &p, &golden)
}

#[test]
fn e2e_attention_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![LayerSpec::FusedAttention {
        m: 8,
        d: 8,
        heads: 2,
        weight: Precision::Int8,
        act: Precision::Int8,
    }])?;
    let golden = golden_run(&p)?;
    check_output(&h, &p, &golden)
}

/// A stuck-at-0 physical column (bit `i * phys_cols + 3`) is found by the
/// boot self-test, remapped by the harvest (the schedule emits both), and
/// the matmul is still bit-exact (doc §9.3).
#[test]
fn e2e_defect_injection_harvest_still_exact() -> Result<()> {
    let p = lower(&graph(vec![mm(8, 8, 8)]))?;
    let c = cfg();
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut h = Harness::new(&c, sched.uops.len() as u32, ext_len)?;
    fill_ext(&mut h.ext, &p, &plan)?;

    let pcols = c.phys_cols();
    let mut inj = Word::new(c.pe_rows * pcols);
    for i in 0..c.pe_rows {
        inj.set_bit(i * pcols + 3, 1);
    }
    h.set_defect_inj(&inj)?;

    h.load_program(&sched.uops)?;
    h.start()?;
    h.run_to_halt(1_000_000)?;
    assert_eq!(h.output("selftest_fail")?.as_u64(), 0, "no fatal fault");
    let golden = golden_run(&p)?;
    check_output(&h, &p, &golden)
}

/// Guards the `fill_ext` / `golden_run` input convention against drift: the
/// staged input bytes are exactly the seeded Int8 draws, row-major.
#[test]
fn e2e_input_draw_matches_golden_convention() {
    let (p, plan) = program_of(vec![mm(8, 8, 8)]);
    let mut ext = vec![0u8; plan.total_bytes as usize];
    fill_ext(&mut ext, &p, &plan).expect("fills");
    let region = plan.region(p.input).expect("input region");
    let mut rng = XorShift64::new(p.seed);
    for r in 0..8u32 {
        for c in 0..8u32 {
            let v = rng.int8();
            let off = region.ext_addr as usize + r as usize * 8 + c as usize;
            assert_eq!((ext[off] as i8) as i32, v, "input[{r}][{c}]");
        }
    }
}
