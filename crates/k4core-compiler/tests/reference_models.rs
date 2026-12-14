//! Schedule-only coverage for the repo's 32x64 reference models
//! (`model_llama_block.toml`: GQA + partial RoPE + residuals + SwiGLU,
//! `model_bitnet_block.toml`: Ternary + Relu2FFN + residuals, and
//! `model_qwen38_hybrid_block.toml`: GQA + partial RoPE + a Gated DeltaNet
//! sub-layer + residuals).
//!
//! These shapes are too slow for the Rust CycleSim as a routine CI gate
//! (doc §9: full-size simulation is deep verification, not a gate); the
//! per-op bit-exactness is carried by the small-scale e2e tests in
//! `e2e.rs`. This file is the fast CI check that the reference model *files*
//! themselves parse, lower, plan, and schedule legally — on both the
//! test-scale 32x32 config and the DSE-selected 64x64 config.

use k4core_compiler::{build_plan, lower, schedule};
use k4core_ir::model::ModelFile;
use k4core_ir::{HwConfig, Precision};

fn repo_file(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(name)
}

/// The test-scale config (doc §9 sim-scale convention): small enough for the
/// MBIST self-test sweep to stay short, legal for the reference models
/// (pe_rows/pe_cols >= 32 is the attention floor; c_depth = 32 = m keeps the
/// live head C regions bank-wide).
fn test_scale(precision: Precision, model: &str) -> HwConfig {
    HwConfig {
        model: model.into(),
        tech: "sky130_small".into(),
        pe_rows: 32,
        pe_cols: 32,
        precision,
        weight_sram_kb: 1,
        act_sram_kb: 1,
        acc_sram_kb: 4,
        dma_bus_bits: 64,
        vector_lanes: 32,
        fifo_depth: 32,
        spare_pe_cols: 4,
        spare_sram_rows: 382,
        dse: Default::default(),
    }
}

/// The config the DSE selects for both reference models (64x64, 16+16+16
/// KiB, 64-bit bus).
fn dse_scale(precision: Precision, model: &str) -> HwConfig {
    HwConfig {
        model: model.into(),
        tech: "sky130_small".into(),
        pe_rows: 64,
        pe_cols: 64,
        precision,
        weight_sram_kb: 16,
        act_sram_kb: 16,
        acc_sram_kb: 16,
        dma_bus_bits: 64,
        vector_lanes: 64,
        fifo_depth: 64,
        spare_pe_cols: 8,
        spare_sram_rows: 4603,
        dse: Default::default(),
    }
}

/// Parse the model file and assert it lowers, plans, and schedules on the
/// given config, with the model output staged off-chip.
fn schedule_on(graph: &k4core_ir::ModelGraph, cfg: &HwConfig, label: &str) {
    let file = format!("model `{}`", graph.name);
    let p = lower(graph).unwrap_or_else(|e| panic!("{file} does not lower: {e}"));
    let plan =
        build_plan(&p, cfg).unwrap_or_else(|e| panic!("{file} on {label}: plan failed: {e}"));
    let sched = schedule(&p, &plan, cfg)
        .unwrap_or_else(|e| panic!("{file} on {label}: schedule failed: {e}"));
    assert!(!sched.uops.is_empty(), "{file} on {label}: no uops");
    assert!(sched.est_cycles > 0, "{file} on {label}: est_cycles is 0");
    plan.region(p.output)
        .expect("{file} on {label}: model output is staged off-chip");
}

fn schedule_both(file: &str, precision: Precision) {
    let graph = load(file);
    for (label, cfg) in [
        ("test-scale 32x32", test_scale(precision, &graph.name)),
        ("dse-scale 64x64", dse_scale(precision, &graph.name)),
    ] {
        schedule_on(&graph, &cfg, label);
    }
}

fn load(file: &str) -> k4core_ir::ModelGraph {
    let text =
        std::fs::read_to_string(repo_file(file)).unwrap_or_else(|e| panic!("reading {file}: {e}"));
    ModelFile::from_toml(&text)
        .unwrap_or_else(|e| panic!("{file} does not parse/validate: {e}"))
        .get(None)
        .expect("has a model")
        .clone()
}

#[test]
fn llama_block_schedules() {
    schedule_both("model_llama_block.toml", Precision::Int8);
}

#[test]
fn bitnet_block_schedules() {
    schedule_both("model_bitnet_block.toml", Precision::Ternary);
}

/// The Gated DeltaNet hybrid: the loop-state A-bank co-location (2·d_h = 32
/// array rows) is exactly at the test-scale A-bank array-row budget, so this
/// is the placement gate the full RTL co-sim (cosim_npu) exercises only
/// impractically fast.
#[test]
fn qwen38_hybrid_block_schedules() {
    schedule_both("model_qwen38_hybrid_block.toml", Precision::Int8);
}
