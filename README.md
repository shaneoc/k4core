# SDAC

> **Important:** SDAC is under active early development and is not
> currently usable by third parties. At this stage, the repository is best
> suited for reading the architecture, code, and simulation tests in order to
> follow development progress.

**SDAC** (Spatial Dataflow Architecture Compiler) is an open-source, PDK-
and workload-driven spatial dataflow AI-accelerator generator and compiler,
written in Rust. It takes a model
graph (`model.toml`, or a GGUF checkpoint) and a technology file
(`tech.toml`), solves a design-space exploration (DSE) against the PDK's
area, frequency, and off-chip-bandwidth budgets, and — from **one**
hardware DAG — produces:

1. **synthesizable IEEE SystemVerilog** RTL (for ASICs and FPGAs),
2. a **matching cycle-accurate Rust simulator** (`CycleSim`) of that exact
   DAG, and
3. a **compiler** that lowers the model to a static tiled microcode
   schedule (a flat uop ROM) and **verifies bit-exact, cycle-accurate
   execution** against a golden fixed-point model.

The generated RTL, the golden model, and the DSE cost model all share one
fixed-point specification (`sdac-ir::fp`), so the numbers agree
bit-for-bit end to end.

## Architecture highlights

- **Parameterizable wire-systolic PE array.** The array is
  `pe_rows × pe_cols` PEs with K-streaming: activation tokens enter the
  left edge of each row and stream right, weight tokens enter the top edge
  of each column and stream down, with a staggered per-row wake-up. PE
  `(i, jp)` meets `A[i][k]` and `W[k][·]` at cycle `i + jp + k` into a
  32-bit accumulator. Three native precision modes build from the same
  DAG, one mode per build:
  - **Int8** — signed 8×8 multiply, 32-bit accumulate;
  - **Int4** — packed 4-bit signed weights, 32-bit accumulate;
  - **Ternary** — multiplier-less: `w ∈ {−1, 0, +1}` maps to
    `acc += w == 0 ? 0 : (w > 0 ? a : −a)`.
- **Double-buffered ping-pong banked SRAM scratchpads.** Six banks —
  `W0/W1`, `A0/A1`, `C0/C1` — hold the matmul operands and the Int32
  accumulator tile (A is stored transposed, one slice per `k`; W one slice
  per weight column; C one slice per output column). A DMA engine moves
  tiles between off-chip memory and the banks over a 32–512-bit bus, and
  a stream FIFO decouples the drain of the C tile from the array.
- **`VEC_POST` fused post-processing.** A parameterizable-lane vector pipe
  executes the fused vector ops — `ScaleShift` (quantize), `Extend`
  (sign-extend), `SiLU`, `RmsNorm`, `Softmax`, `Transpose`, and `SwiGLU`
  (gate from the C bank, up from the A bank, in-place) — as single uops
  directly on the SRAM banks, so fused ops cost no off-chip round-trips.
- **MBIST self-test + spare-column defect harvesting.** Every schedule
  boots with `SELF_TEST`: an MBIST checkerboard sweep of every SRAM row
  plus a PE stuck-at-0 check (driven through the `defect_inj` test hook,
  which force-holds a PE's accumulator to 0 without disturbing the
  pass-throughs). `HARVEST` then remaps any defective physical column onto
  a spare column via the harvested `colinv` table, and the same tile still
  computes bit-exact.
- **Static microcode + compile-time verifier.** The program is a flat ROM
  of 192-bit uops (`6 × u32`): `SELF_TEST`, `HARVEST`, `DMA_LOAD`,
  `DMA_STORE`, `COMPUTE_TILE`, `VEC_POST`, `NOP`, `HALT` (sticky). The
  compiler's `Schedule::verify` runs *at compile time*, inside
  `schedule()`: it checks the `SELF_TEST → HARVEST → … → HALT` frame, the
  192-bit uop word round-trip, and per-uop legality — bank/geometry
  bounds for tiles and the exact bank pair each vector op requires (e.g.
  `Transpose` needs two disjoint C banks, `SwiGLU` reads gate-C and
  up-A).
- **`CycleSim`, the cycle-accurate simulator.** A Rust interpreter of the
  same hardware DAG (two-phase clock edge, registered module boundaries,
  behavioral SRAM/FIFO primitives) driven by a harness that emulates the
  off-chip memory and its 1-cycle read latency. End-to-end tests run the
  full NPU — boot self-test, harvest, DMA, array, vector pipe — and assert
  the off-chip output is bit-exact against the golden model.
- **DSE.** A 38,880-candidate grid (`pe_rows, pe_cols ∈ {2,4,8,16,32,64}`,
  `{weight,act,acc}_sram_kb ∈ {16…512}`, `dma_bus_bits ∈ {32…512}`) is
  filtered by the same tile-fit rules the compiler enforces (including the
  4-bit quantization-shift bound) and the die-area budget, then scored by a
  per-layer roofline (`max(compute, dma) + 2·nops`) and a PDK area model
  (PE/SRAM/vec/FIFO/router + spare hardening + routing utilization). The
  minimum-cycle config wins (tie-break: minimum area); reports come out as
  JSON + Markdown (per-layer roofline, area breakdown, top-10, TOPS,
  energy, TOPS/W). The array precision is fixed by the model (widest weight
  precision used) and is not swept.

## Workspace layout

```
sdac/
├── crates/
│   ├── sdac-ir/          # shared semantics: fixed-point spec, model/tech
│   │                     #   types, HwConfig, 192-bit microcode encoding,
│   │                     #   RNG, and the tile-fit rules (dependency-free)
│   ├── sdac-hdl/         # generic hardware-DAG kernel: Context/ModuleBuilder,
│   │                     #   CycleSim, SystemVerilog emitter, StreamFifo/
│   │                     #   1RW-SRAM primitives (no sdac deps)
│   ├── sdac-arch/        # builds the concrete NPU (pe array, banked SRAM,
│   │                     #   DMA, vector pipe, uop sequencer, selftest) into
│   │                     #   one npu_top DAG + the off-chip harness
│   ├── sdac-compiler/    # ModelGraph -> Program lowering, off-chip plan,
│   │                     #   bank scheduler + static verifier, golden model
│   ├── sdac-dse/         # candidate grid, feasibility, area/cycle models,
│   │                     #   JSON/Markdown reports
│   └── sdac-cli/         # the `sdac` binary: design / generate / compile / serve
├── docs/architecture.md  # source of truth: contracts, microarchitecture,
│                         #   microcode, fixed-point and RTL conventions
├── model_transformer_block.toml    # reference workload (m=32, d=64): DSE /
│                                   #   RTL-gen / sim
├── model_transformer_medium.toml   # DSE workload (m=256, d=512, width-64
│                                   #   stages) for the 4–16 mm² budgets
└── tech.toml                       # default PDK (sky130-small sample)
```

Dependency order: `sdac-ir → sdac-hdl → sdac-arch →
{sdac-compiler, sdac-dse} → sdac-cli` (the DSE deliberately does not
depend on the compiler; it drives its own scheduler-free cycle model).

## Quickstart

### Install

Requirements: **Rust** (edition 2024; `rust-version = "1.85"`; developed on rustc 1.85) and
**Verilator 5.x** on `PATH` for the RTL lint and co-simulation gates. The
test harness is strict: a `cargo test` run needs Verilator installed, or set
`SDAC_ALLOW_NO_VERILATOR=1` to skip the RTL gate tests (an empty value or
`0` does not skip). The `sdac` binary itself stays lenient — `sdac generate`
works without Verilator and skips its lint step with a notice.

```bash
cargo build --release
./target/release/sdac --help
```

```
workload- and PDK-driven AI-accelerator ASIC generator + cycle-accurate simulator

Usage: sdac <COMMAND>

Commands:
  design    Design-space exploration: sweep the candidate grid (optionally with pinned constraints) and write the selected config + JSON/Markdown reports
  generate  Emit the RTL for a config (DSE-free): *.sv + arch_summary.md, with the verilator lint gate when Verilator is on PATH
  compile   Compile a model + config into a self-contained .sdac-bin bundle (doc §5.4): the plan, the uop stream, and the staged off-chip image
  serve     Serve a compiled bundle: line-oriented JSON requests on stdin, responses on stdout
  help      Print this message or the help of the given subcommand(s)

Options:
  -h, --help  Print help
```

(`verify` is a hidden verb: it runs a bundle on the NPU harness and checks
the output bit-exact against the golden model.)

### 1. Design (DSE)

Sweep the 38,880-candidate grid against the PDK budget and write the
selected config plus JSON/Markdown reports. The model is a `model.toml` or
a GGUF checkpoint (the graph is extracted from the GGUF metadata at
`--seq-len` token rows); the `--pe-rows`-style flags pin individual DSE
candidate parameters (doc §6):

```console
$ ./target/release/sdac design --model model_transformer_block.toml \
      --tech tech.toml --out build/hw_config.toml
DSE `transformer_block` on `sky130_small`: selected 64x64 PEs, 16+16+16 KiB SRAM, 64-bit bus
  cycles=21205  area=1.324 mm²  TOPS=0.0080  TOPS/W=0.44  (3250 of 38880 candidates feasible)
  wrote build/hw_config.toml, build/hw_config.report.json, build/hw_config.report.md
```

`sdac design --help`:

```
Design-space exploration: sweep the candidate grid (optionally with pinned constraints) and write the selected config + JSON/Markdown reports

Usage: sdac design [OPTIONS] --model <MODEL> --tech <TECH> --out <OUT>

Options:
      --model <MODEL>                Model file (model.toml or model.gguf)
      --tech <TECH>                  Technology file (tech.toml)
      --out <OUT>                    Output path for hw_config.toml (reports go to <out>.report.*)
      --model-name <MODEL_NAME>      Model name within a multi-model .toml file (default: the first; not used for .gguf models)
      --seq-len <SEQ_LEN>            Token rows (m) of every block layer for a .gguf model (default 128) [default: 128]
      --pe-rows <PE_ROWS>            Pin the systolic array rows (DSE constraint, doc §6)
      --pe-cols <PE_COLS>            Pin the systolic array columns (DSE constraint, doc §6)
      --weight-sram-kb <WEIGHT_SRAM_KB>
                                     Pin the weight scratchpad in KiB (DSE constraint, doc §6)
      --act-sram-kb <ACT_SRAM_KB>    Pin the activation scratchpad in KiB (DSE constraint, doc §6)
      --acc-sram-kb <ACC_SRAM_KB>    Pin the accumulator scratchpad in KiB (DSE constraint, doc §6)
      --dma-bus-bits <DMA_BUS_BITS>  Pin the off-chip DMA bus width in bits (DSE constraint, doc §6)
      --spare-sram-rows <SPARE_SRAM_ROWS>
                                     Pin the yield-hardening SRAM spare rows (overrides the derived default; DSE constraint, doc §6)
  -h, --help                         Print help
```

### 2. Generate the RTL

Emit SystemVerilog for a config (DSE-free), plus an `arch_summary.md`.
When Verilator is on `PATH`, `generate` also runs `verilator --lint-only
-Wall --sv` over the emission and fails on any warning:

```console
$ ./target/release/sdac generate --config build/hw_config.toml --out-dir build/rtl
  verilator --lint-only -Wall --sv: clean
generate `transformer_block`: 64x64 PEs, 16+16+16 KiB SRAM, 64-bit bus, 256-uop ROM -> 7 .sv files in build/rtl

$ ls build/rtl
arch_summary.md  sdac_sram_1rw.sv  sdac_stream_fifo.sv  npu_core.sv
npu_top.sv       pe_int8.sv          selftest.sv            uop_seq.sv
```

`sdac generate --help`:

```
Emit the RTL for a config (DSE-free): *.sv + arch_summary.md, with the verilator lint gate when Verilator is on PATH

Usage: sdac generate [OPTIONS] --config <CONFIG> --out-dir <OUT_DIR>

Options:
      --config <CONFIG>    hw_config.toml
      --out-dir <OUT_DIR>  Output directory for the emitted *.sv + arch_summary.md
      --uops <UOPS>        Uop ROM depth for the emitted top (default 256) [default: 256]
  -h, --help               Print help
```

You can lint the output yourself at any time:

```bash
verilator --lint-only -Wall --sv build/rtl/*.sv
```

### 3. Compile the bundle, verify it bit-exact, and serve it

`compile` packs a model + config into one self-contained `.sdac-bin`
bundle (doc §5.4): the resolved `HwConfig`, the model graph, the off-chip
tensor plan, the uop stream, the input embeddings, and the staged
off-chip image:

```console
$ ./target/release/sdac compile --model model_transformer_block.toml \
      --config build/hw_config.toml --out build/model.sdac-bin
compile `transformer_block`: 133 uops, 55296-byte off-chip image, output 32x64 -> build/model.sdac-bin
```

The hidden `verify` verb runs the bundle on the full-NPU cycle-accurate
harness and checks the output bit-exact against the golden model (a
mismatch is a hard error at the first diverging element):

```console
$ ./target/release/sdac verify --bundle build/model.sdac-bin
verify `transformer_block`: BIT-EXACT vs golden (2048 elements)
  total cycles: 80057   (DSE prediction 21205, compiler est 235935)
  array utilization: 6.3%   (5029 array cycles)
  dma bytes: 94208   sram accesses: 1071688   effective MACs: 2428928
```

`serve` answers line-oriented JSON requests on stdin — each request is one
cold boot (MBIST self-test + harvest + run), so it is a reference server,
not a throughput one. A request is `{"input": [i8; rows*cols]}` (the input
tensor values, row-major) or `{}` to use the bundle's embeddings; the
response is `{"output": [i32; m*n], "cycles": N}` — the model output read
back from off-chip memory:

```console
$ echo '{}' | ./target/release/sdac serve --bundle build/model.sdac-bin
{"cycles":80057,"output":[<2048 i32 values>]}
```

> **Sim scale.** `verify` on the 64×64 block model is MBIST-dominated (the
> boot self-test sweeps every SRAM row) and takes on the order of an hour
> in a release build — it is an optional deep verification. The routine
> test path sims a small (8×8, KiB-scale) array in seconds; `design`'s pin
> flags (`--pe-rows`, `--pe-cols`, ...) pin any test-scale config instead
> of the DSE selection. Large PE arrays and full-sized models are the
> RTL's domain: verify them with the emitted SystemVerilog (lint / co-sim
> / FPGA), not the Rust cycle-sim. See `AGENTS.md` for the policy.

`sdac compile --help` / `serve --help` / `verify --help`:

```
Compile a model + config into a self-contained .sdac-bin bundle (doc §5.4): the plan, the uop stream, and the staged off-chip image

Usage: sdac compile [OPTIONS] --model <MODEL> --config <CONFIG> --out <OUT>

Options:
      --model <MODEL>            Model file (model.toml or model.gguf)
      --config <CONFIG>          hw_config.toml (the resolved design)
      --out <OUT>                Output path for the bundle
      --model-name <MODEL_NAME>  Model name within a multi-model .toml file (default: the first; not used for .gguf models)
      --seq-len <SEQ_LEN>        Token rows (m) of every block layer for a .gguf model (default 128) [default: 128]
  -h, --help                     Print help

Usage: sdac serve [OPTIONS] --bundle <BUNDLE>

Options:
      --bundle <BUNDLE>    The .sdac-bin bundle
      --backend <BACKEND>  Cycle-sim backend: auto | jit | interp (default: $SDAC_SIM_BACKEND, else auto)
      --cap <CAP>          Simulation cycle cap per request (default 20M) [default: 20000000]
  -h, --help               Print help

Usage: sdac verify [OPTIONS] --bundle <BUNDLE>

Options:
      --bundle <BUNDLE>    The .sdac-bin bundle
      --backend <BACKEND>  Cycle-sim backend: auto | jit | interp (default: $SDAC_SIM_BACKEND, else auto)
      --cap <CAP>          Simulation cycle cap (default 20M) [default: 20000000]
  -h, --help               Print help
```

### Tests

```bash
cargo test --workspace                  # unit + integration (must pass)
cargo clippy --workspace --all-targets  # warning-free
cargo fmt --all
```

What the test suite covers:

- **`sdac-ir`** — serde round-trips, fixed-point LUT properties
  (`isqrt`/recip bounds), 192-bit microcode round-trip, RNG determinism,
  tile-fit rules (incl. the 4-bit shift bound).
- **`sdac-hdl`** — `CycleSim` vs hand-computed goldens, and **Verilator
  co-simulation** (the harness is strict: fails with a clear error when
  Verilator is absent unless `SDAC_ALLOW_NO_VERILATOR` is set): a
  StreamFifo backpressure top and a signed 16×16→32 MAC/accumulator top
  are emitted, linted (`--lint-only -Wall`), then compiled with
  `verilator --cc --exe --build` and their traces compared
  cycle-for-cycle against `CycleSim` for a shared per-cycle stimulus.
- **`sdac-arch`** — full-NPU e2e through the harness: matmul, every
  vector op, SwiGLU, attention, defect-column harvest, and Ternary — all
  bit-exact vs the golden — plus the full-NPU
  `verilator --lint-only -Wall --sv` gate.
- **`sdac-compiler`** — schedule legality (uop round-trip, bank
  legality), the static `Schedule::verify`, tiler bounds, golden
  self-consistency, and the single-tile evict regression.
- **`sdac-dse`** — hand-computed roofline/area anchors, fit and
  area-budget rejections, report round-trips, and integration runs on the
  repository model files.
- **`sdac-cli`** — the `sdac` binary itself: a `design → generate`
  round-trip (the 64×64 emission passes the in-CLI Verilator gate), a
  `design → compile → verify → serve` flow verified bit-exact on a small
  pinned model, and the GGUF input path end to end.

## Model and tech files

Workloads are `[[model]]` entries with `[[model.layers]]`
(`kind = "MatMul" | "FusedAttention" | "RmsNorm" | "SwiGLU" | "Softmax"`,
PascalCase `weight`/`act` precision) and a per-model `seed`; the tech file
carries the PDK (die-area budget, frequency, off-chip bandwidth, PE/SRAM
area and energy, standard-cell area, routing utilization, spare overhead).
Two reference workloads ship in the repo root (`model_transformer_block.toml`,
`model_transformer_medium.toml`) together with the default PDK
(`tech.toml`). GGUF checkpoints also load directly (`sdac design` /
`compile --model model.gguf`): the block sequence and hyperparameters are
extracted from the file's metadata at `--seq-len` token rows. See
`docs/architecture.md` for the full file formats, the NPU
microarchitecture, the microcode encoding, and the fixed-point and
RTL conventions.

## Development notes

This project was developed iteratively via [OpenCode](https://opencode.ai): the
code was generated by local LLMs —
[unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) and
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
running on [llama.cpp](https://llama.app/) — which wrote, tested, and reviewed
their own output as they went, with a single human steering the milestones;
significant advice was also provided by [Google Search AI
Mode](https://www.google.com/search), which was consulted often during the
implementation.

## Acknowledgments

The hardware DAG syntax implemented by the `sdac-hdl` crate was inspired by
the [kaze project](https://github.com/yupferris/kaze).

## License

SDAC is dual-licensed: you may use it under the terms of either the
[MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE)
at your option.

Copyright (c) 2026 Shane O'Connell.
