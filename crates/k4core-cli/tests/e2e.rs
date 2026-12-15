//! CLI end-to-end (doc §9.6): the `k4core` binary itself.
//!
//! 1. `dse` -> `gen` round-trip on the repo's block model: the DSE writes
//!    hw_config.toml + reports, and `gen` builds the NPU DAG and emits
//!    SystemVerilog that passes `verilator --lint-only -Wall --sv` (the
//!    lint gate runs inside `gen` and fails the command on any warning).
//! 2. `sim` on a small model: the full flow (dse -> arch build -> compile ->
//!    golden -> CycleSim) verifies the output bit-exact against the golden.

use std::path::PathBuf;
use std::process::Command;

fn k4core() -> Command {
    Command::new(env!("CARGO_BIN_EXE_k4core"))
}

fn repo_file(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(name)
}

/// Per-test scratch dir under the system temp (tests share the process id,
/// so each test gets its own subdir).
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("k4core_cli_{}", std::process::id()))
        .join(name);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

#[test]
fn dse_then_gen_block_model() {
    let dir = scratch("dse_gen");
    let out = dir.join("hw_block.toml");
    let rtl = dir.join("rtl");

    let dse = k4core()
        .args([
            "dse",
            "--model",
            repo_file("model_transformer_block.toml")
                .to_str()
                .expect("utf-8 path"),
            "--tech",
            repo_file("tech.toml").to_str().expect("utf-8 path"),
            "--out",
            out.to_str().expect("utf-8 path"),
        ])
        .output()
        .expect("runs k4core dse");
    assert!(
        dse.status.success(),
        "dse failed: {}",
        String::from_utf8_lossy(&dse.stderr)
    );
    assert!(out.exists(), "hw_config.toml written");
    assert!(dir.join("hw_block.report.json").exists());
    assert!(dir.join("hw_block.report.md").exists());
    let stdout = String::from_utf8_lossy(&dse.stdout);
    assert!(
        stdout.contains("64x64"),
        "only the 64x64 PE shape fits: {stdout}"
    );

    let gen_result = k4core()
        .args([
            "gen",
            "--config",
            out.to_str().expect("utf-8 path"),
            "--out-dir",
            rtl.to_str().expect("utf-8 path"),
        ])
        .output()
        .expect("runs k4core gen");
    assert!(
        gen_result.status.success(),
        "gen failed: {}",
        String::from_utf8_lossy(&gen_result.stderr)
    );
    let top = rtl.join("npu_top.sv");
    assert!(top.exists(), "npu_top.sv emitted");
    // The lint gate ran inside gen (skipped only when verilator is absent).
    let gstdout = String::from_utf8_lossy(&gen_result.stdout);
    let gstderr = String::from_utf8_lossy(&gen_result.stderr);
    assert!(
        gstdout.contains("verilator") || gstderr.contains("verilator not found"),
        "lint gate reported: {gstdout}{gstderr}"
    );
}

#[test]
fn sim_small_model_bit_exact() {
    let dir = scratch("sim");
    let model = dir.join("tiny.toml");
    std::fs::write(
        &model,
        "# Tiny CLI e2e model: one 8x8x8 Int8 matmul + RmsNorm (m=8, n=8).\n\
         [[model]]\nname = \"tiny\"\nseed = 7\n\n\
         [[model.layers]]\nkind = \"MatMul\"\nm = 8\nn = 8\nk = 8\nweight = \"Int8\"\nact = \"Int8\"\n\n\
         [[model.layers]]\nkind = \"RmsNorm\"\nm = 8\nn = 8\n",
    )
    .expect("writes tiny.toml");

    let sim = k4core()
        .args([
            "sim",
            "--model",
            model.to_str().expect("utf-8 path"),
            "--tech",
            repo_file("tech.toml").to_str().expect("utf-8 path"),
        ])
        .output()
        .expect("runs k4core sim");
    let stdout = String::from_utf8_lossy(&sim.stdout);
    let stderr = String::from_utf8_lossy(&sim.stderr);
    assert!(sim.status.success(), "sim failed: {stderr}\n{stdout}");
    assert!(
        stdout.contains("BIT-EXACT"),
        "bit-exact vs golden: {stdout}"
    );
    assert!(
        stdout.contains("DSE prediction"),
        "DSE comparison printed: {stdout}"
    );
}
