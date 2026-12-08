//! Full-NPU RTL lint gate: `verilator --lint-only -Wall --sv` over the
//! emitted `npu_top` (the AGENTS.md / doc §3 RTL conventions: explicit
//! widths, registered module boundaries, no latches, no unused nets).
//!
//! The gate runs on the fast [`test_cfg`] geometry (8x8, 9 physical
//! columns, 128-bit bus). Skipped with a notice when Verilator is not on
//! `PATH`.

use std::process::Command;

use k4core_arch::harness::test_cfg;
use k4core_arch::top::{build_npu, TOP};
use k4core_hdl::sv::emit_sv;
use k4core_hdl::Context;

#[test]
fn npu_top_lint_clean() {
    // Skip when Verilator is unavailable (same convention as the hdl
    // co-simulation tests).
    let out = match Command::new("verilator").arg("--version").output() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("verilator not found on PATH ({e}); skipping full-NPU lint gate");
            return;
        }
    };
    if !out.status.success() {
        eprintln!("verilator --version failed; skipping full-NPU lint gate");
        return;
    }

    let cfg = test_cfg();
    let mut ctx = Context::new();
    build_npu(&mut ctx, &cfg, 8).expect("build_npu");
    ctx.check().expect("check");

    let work = std::env::temp_dir().join(format!("k4core_lint_top_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).expect("create workdir");
    let files = emit_sv(&ctx, &work).expect("emit sv");

    let mut cmd = Command::new("verilator");
    cmd.arg("--lint-only")
        .arg("-Wall")
        .arg("--sv")
        .arg("--top-module")
        .arg(TOP);
    for f in &files {
        cmd.arg(f);
    }
    let out = cmd.output().expect("run verilator lint");
    assert!(
        out.status.success(),
        "verilator --lint-only failed on {TOP}\n--- stdout ---\n{}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_dir_all(&work);
}
