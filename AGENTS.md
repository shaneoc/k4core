# k4core — Agent Guide

Workload- and PDK-driven AI-accelerator ASIC generator + cycle-accurate simulator.
It takes a model graph (`model.toml`) and a technology file (`tech.toml`), solves a
design-space exploration, and emits (a) synthesizable SystemVerilog and (b) a
matching cycle-accurate Rust simulator from one unified hardware DAG, then compiles
a static tiled microcode schedule and verifies bit-exact, cycle-accurate execution.

**Read `docs/architecture.md` before touching code.** It is the source of truth for
crate contracts, the NPU microarchitecture, the microcode encoding, the fixed-point
conventions, and the RTL conventions. If code and docs disagree, fix the code (or
update the doc deliberately in the same commit).

## Commands

```bash
cargo build --workspace                 # build
cargo test --workspace                  # unit + integration tests (must pass)
cargo clippy --workspace --all-targets  # must be warning-free
cargo fmt --all                         # format
```

SystemVerilog gates (invoked automatically by integration tests): the test
harness is **strict** — when the binary is missing from `PATH`, the RTL gate
tests (the co-sim tests and the full-NPU lint test) **fail** with
install/opt-out instructions, unless `K4CORE_ALLOW_NO_VERILATOR` is set to a
non-empty value other than `0` (which skips with a notice). The `k4core generate`
binary itself stays lenient (notice + skip).

```bash
verilator --lint-only -Wall --sv <emitted>/*.sv     # RTL lint gate
verilator --cc --exe --build ...                    # co-sim vs CycleSim (StreamFifo, MAC/accumulator)
```

## Conventions

- Crate dependency order: `k4core-ir` -> `k4core-hdl` -> `k4core-arch` ->
  `k4core-compiler` / `k4core-dse` -> `k4core-cli`.
- `anyhow` for errors; no `unwrap`/`expect` in library code (tests are exempt).
- Every crate milestone leaves `cargo test` and `cargo clippy` green.
- The SystemVerilog emitter must stay `verilator --lint-only -Wall --sv` clean:
  explicit widths everywhere, registered module boundaries, no latches.
- Fixed-point math lives in `k4core-ir::fp`. The golden model, the generated RTL,
  and the DSE cost model must all agree with it bit-for-bit. Do not "improve" a
  formula in one place without updating the others and the doc.
- Example sizes: `model_transformer_block.toml` (m=32, d=64) is the DSE /
  RTL-gen / `k4core verify` reference model; `model_transformer_medium.toml`
  (m=256, d=512) is for DSE runs against the 4–16 mm² budgets.
- **Sim scale**: the cycle-sim test path (arch e2e, CLI `verify` e2e) runs a
  small `HwConfig` (8x8, KiB-scale SRAMs) so the MBIST self-test sweep stays
  short — that is the size at which the full NPU is verified bit-exact vs the
  golden in seconds. `k4core verify` on the 64x64 block model *works* end-to-end
  but is MBIST-dominated (the self-test sweeps every SRAM row, ~4x total rows)
  and takes tens of minutes; it is an optional deep-verification, not a CI
  gate. Large PE arrays and full-sized models are the RTL's domain: the
  generated SystemVerilog is checked by `verilator --lint-only -Wall` (and
  co-sim) and is what runs on FPGA/ASIC.

## Git Commit Attribution

- When creating Git commits, always append an `Assisted-by:` trailer at the
  very bottom of the commit message (separated by a blank line) using the
  format:

```text
Assisted-by: <client-tool-name> (<active-model-id>)
```

- Substitute `<client-tool-name>` with the actual coding agent/client you are
  running inside (for example, OpenCode).
- Substitute `<active-model-id>` with the exact model identifier currently
  active in your session (for example, unsloth/Qwen3.8-27B-GGUF:Q6_K_XL or
  unsloth/Qwen4-35B-A3B-GGUF:Q6_K_XL).
