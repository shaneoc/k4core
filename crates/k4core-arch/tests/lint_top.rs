//! Full-NPU RTL lint gate: `verilator --lint-only -Wall --sv` over the
//! emitted `npu_top` (the AGENTS.md / doc §3 RTL conventions: explicit
//! widths, registered module boundaries, no latches, no unused nets).
//!
//! The gate runs on the fast [`test_cfg`] geometry (8x8, 9 physical
//! columns, 128-bit bus).
//!
//! The test harness is strict: when Verilator is not on `PATH` the test
//! **fails** with install/opt-out instructions, unless
//! `K4CORE_ALLOW_NO_VERILATOR` is set to a non-empty value other than `0`
//! (which skips with a notice). The `k4core` binary itself stays lenient.

use std::process::Command;

use k4core_arch::harness::test_cfg;
use k4core_arch::top::{TOP, build_npu};
use k4core_hdl::Context;
use k4core_hdl::sv::emit_sv;

/// True when the operator has opted the RTL gates out: `K4CORE_ALLOW_NO_VERILATOR`
/// is set to a non-empty value that is not `0` (an empty value or `0` does
/// **not** opt out — the gates stay strict by default).
fn verilator_opted_out() -> bool {
    std::env::var("K4CORE_ALLOW_NO_VERILATOR").is_ok_and(|v| !v.is_empty() && v != "0")
}

#[test]
fn npu_top_lint_clean() {
    // Strict by default (the harness gate, unlike the `k4core generate` binary's
    // lint step, must not silently skip).
    let out = match Command::new("verilator").arg("--version").output() {
        Ok(o) => o,
        Err(e) => {
            if verilator_opted_out() {
                eprintln!(
                    "verilator not found on PATH ({e}); skipping full-NPU lint gate (K4CORE_ALLOW_NO_VERILATOR set)"
                );
                return;
            }
            panic!(
                "verilator not found on PATH ({e}); the full-NPU RTL lint gate cannot run.\n\
                 Install Verilator (https://verilator.org) and retry, or set\n\
                 K4CORE_ALLOW_NO_VERILATOR=1 to skip the RTL gate tests."
            );
        }
    };
    if !out.status.success() {
        if verilator_opted_out() {
            eprintln!(
                "verilator --version failed; skipping full-NPU lint gate (K4CORE_ALLOW_NO_VERILATOR set)"
            );
            return;
        }
        panic!(
            "verilator --version exited with an error status; the full-NPU RTL lint gate cannot run.\n\
             Install Verilator (https://verilator.org) and retry, or set\n\
             K4CORE_ALLOW_NO_VERILATOR=1 to skip the RTL gate tests."
        );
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
