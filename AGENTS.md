# k4npu — Agent Guide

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

SystemVerilog gates (invoked automatically by integration tests; skipped with a
notice when the binary is missing from `PATH`):

```bash
verilator --lint-only -Wall --sv <emitted>/*.sv     # RTL lint gate
verilator --cc --exe --build ...                    # co-sim vs CycleSim (StreamFifo, PE array)
```

## Conventions

- Crate dependency order: `k4npu-ir` -> `k4npu-hdl` -> `k4npu-arch` ->
  `k4npu-compiler` / `k4npu-dse` -> `k4npu-cli`.
- `anyhow` for errors; no `unwrap`/`expect` in library code (tests are exempt).
- Every crate milestone leaves `cargo test` and `cargo clippy` green.
- The SystemVerilog emitter must stay `verilator --lint-only -Wall --sv` clean:
  explicit widths everywhere, registered module boundaries, no latches.
- Fixed-point math lives in `k4npu-ir::fp`. The golden model, the generated RTL,
  and the DSE cost model must all agree with it bit-for-bit. Do not "improve" a
  formula in one place without updating the others and the doc.
- Example sizes: `model_transformer_block.toml` (m=32, d=64) is the fast
  sim/test path; `model_transformer_medium.toml` (m=256, d=512) is for DSE runs
  against the 4–16 mm² budgets and must not enter the cycle-sim tests.
