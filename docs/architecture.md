# k4npu Architecture

k4npu is a workload-and-PDK-driven AI-accelerator ASIC generator and
cycle-accurate simulator. Inputs:

1. **Model Topology Graph** — `model.toml` (JSON-compatible IR): layers
   (`MatMul`, `FusedAttention`, `RmsNorm`, `SwiGLU`, `Softmax`) with exact
   `(M, N, K)` shapes and `Int8` / `Int4` / `Ternary {-1,0,+1}` precisions.
2. **Silicon & PDK Constraints** — `tech.toml`: `max_die_area_mm2`,
   `target_freq_mhz`, `offchip_bw_gbps`, and cell/SRAM area & energy parameters
   for standard cells, INT8/INT4 MACs, multiplierless ternary PEs, and SRAM.

Outputs: a resolved `HwConfig` (DSE result), synthesizable SystemVerilog RTL,
a cycle-accurate Rust simulator *of the same hardware DAG*, a static tiled
microcode schedule, and end-to-end bit-exact + cycle-accurate verification.

---

## 1. Workspace layout

```
k4npu/
├── Cargo.toml                  # virtual workspace (resolver = "2")
├── AGENTS.md                   # build/test/clippy/verilator commands
├── docs/architecture.md        # this file
├── crates/
│   ├── k4npu-ir/               # IR types + fixed-point spec + microcode encoding
│   ├── k4npu-hdl/              # "kaze"-style hardware DAG + emit_sv + CycleSim
│   ├── k4npu-arch/             # builds the concrete NPU DAG from HwConfig
│   ├── k4npu-compiler/         # lowering, tiler, microcode scheduler, golden model
│   ├── k4npu-dse/              # roofline + area-budget DSE, JSON/MD reports
│   └── k4npu-cli/              # `k4npu` binary (dse / gen / sim)
└── examples/
    ├── tech_sky130_small.toml      # 4.0 mm² budget
    ├── tech_asap7_edge.toml        # 16.0 mm² budget
    ├── model_transformer_block.toml   # m=32, d=64  (Int8 + Ternary graphs)
    └── model_transformer_medium.toml  # m=256, d=512, 4 layers (Int8 + Ternary)
```

Dependency order (strict):

```
k4npu-ir  <-  k4npu-hdl  <-  k4npu-arch  <-  k4npu-cli
   ^                                 ^
   |                                 |
   +---- k4npu-compiler ----+        +---- k4npu-dse ----+
```

- `k4npu-ir` is dependency-free (serde only). It owns the *shared semantics*:
  model/tech/config types, the fixed-point spec (`fp`), the microcode word
  encoding (`microcode`), and the seeded RNG (`rng`).
- `k4npu-hdl` is generic (no k4npu deps): a small hardware-DAG kernel with two
  backends — SystemVerilog emission and a cycle-accurate Rust simulator.
- `k4npu-arch` instantiates the NPU microarchitecture into a `k4npu-hdl` DAG from
  an `HwConfig`.
- `k4npu-compiler` lowers `ModelGraph` -> `Program` (typed primitive ops), tiles
  it to `HwConfig`, schedules `MicroOp`s, and hosts the golden reference.
- `k4npu-dse` sweeps configurations against the `TechSpec` budget.
- `k4npu-cli` wires it together.

---

## 2. `k4npu-ir` — shared semantics

### 2.1 Types (serde, TOML + JSON)

```rust
pub enum Precision { Int8, Int4, Ternary }
// weight_bits: Int8 -> 8, Int4 -> 4, Ternary -> 8 (stored packed; ternary is
// multiplierless in silicon: add/sub/skip on the activation).

pub enum LayerSpec {
    MatMul { m: u32, n: u32, k: u32, weight: Precision, act: Precision },
    // Self-attention block: d = d_model, heads, d_head = d/heads.
    FusedAttention { m: u32, d: u32, heads: u32, weight: Precision, act: Precision },
    RmsNorm { m: u32, n: u32 },
    SwiGLU { m: u32, n: u32, weight: Precision, act: Precision }, // in: m x 2n, out: m x n
    Softmax { m: u32, n: u32 },
}

pub struct ModelGraph { pub name: String, pub seed: u64, pub layers: Vec<LayerSpec> }
// A model file is { "meta": {...}, "models": [ModelGraph, ...] }; TOML uses
// [[model]] arrays. `act` precisions other than Int8 are rejected at load time
// (MVP: activations are always Int8; Ternary/Int4 apply to weights).

pub struct TechSpec {
    pub name: String,
    pub max_die_area_mm2: f64,
    pub target_freq_mhz: f64,
    pub offchip_bw_gbps: f64,        // GB/s off-chip
    pub pe_area_um2: f64,            // Int8 MAC PE
    pub pe_area_int4_um2: f64,
    pub pe_area_ternary_um2: f64,    // add/sub/skip PE (no multiplier)
    pub pe_energy_pj: f64,           // energy per MAC, Int8
    pub pe_energy_int4_pj: f64,
    pub pe_energy_ternary_pj: f64,
    pub sram_area_per_kib_um2: f64,
    pub sram_access_energy_pj: f64,  // per 32-bit access (read or write)
    pub std_cell_area_um2: f64,      // NAND2-equivalent cell (vec lane / FIFO area)
    pub offchip_byte_energy_pj: f64,
    pub routing_utilization: f64,    // 0..1, area / utilization = die area
    pub spare_overhead_factor: f64,  // extra area fraction for spare PEs/SRAM rows
}

pub struct HwConfig {
    pub model: String, pub tech: String,
    pub pe_rows: u32, pub pe_cols: u32,
    pub precision: Precision,
    pub weight_sram_kb: u32, pub act_sram_kb: u32, pub acc_sram_kb: u32,
    pub dma_bus_bits: u32,           // 32 | 64 | 128 | 256 | 512
    pub vector_lanes: u32,
    pub fifo_depth: u32,             // power of two
    pub spare_pe_cols: u32,
    pub spare_sram_rows: u32,
    // DSE result (filled by the solver, serialized alongside):
    pub dse: DseSummary,             // total_cycles, area_mm2, tops, tops_per_w
}
```

Derived hardware geometry (single source of truth, `HwConfig` methods):

```
w_slice_depth = weight_sram_kb * 1024 * 8 / (pe_cols * weight_bits)   // max k-tile
a_slice_depth = act_sram_kb    * 1024 * 8 / (pe_rows * 8)
c_slice_depth = acc_sram_kb    * 1024 * 8 / (pe_cols * 32)
```

SRAM banks are **slice-organized** (one 1R/1W SRAM per slice), so the total
area is exactly `slices * depth * width * sram_bit_area` with
`sram_bit_area = sram_area_per_kib_um2 / 8192`.

### 2.2 Fixed-point spec — `ir::fp`

Data domains:

| domain   | width | where                                   |
|----------|-------|-----------------------------------------|
| Int8     | 8 s   | activations, weights (Int8 mode)        |
| Int4     | 4 s   | weights (Int4 mode)                     |
| Ternary  | {-1,0,+1} | weights (Ternary mode)           |
| Int32 acc| 32 s  | systolic accumulators, matmul outputs   |
| vec32    | 32 s  | vector-pipe lane data                   |

All vector post-processing operates on the **Int32 acc domain** and emits
**Int8** (the activation domain), so the PE array is precision-uniform.
Quantization of a raw value `v` to `b` signed bits:
`q = clamp(round(v), -(2^(b-1)), 2^(b-1)-1)`.

LUTs (built at runtime by `ir::fp::build_*`; the golden and the SV emitter call
the *same* Rust functions, so constants agree bit-for-bit; the emitter inlines
them as `logic [w-1:0] LUT [0:N-1] = '{...}`):

```
SILU_LUT[i], i in 0..1024:  round(32768 * sigmoid(i/16 - 32))
EXP_LUT[i],  i in 0..256:   round(2048  * exp(-i/16))
```

Operations (exact integer semantics; the golden implements these verbatim in
Rust and the vector pipe implements the same algorithms in RTL):

- **ScaleShift** (in: Int32, out: Int8 or Int16):
  `y = clamp((x >> shift) + add)` (arithmetic shift; shift in 0..31).
- **SiLU** (in: Int16, out: Int16; Q10.2, i.e. `x16` represents `x/1024`):
  `idx = clamp((x + 32768) >> 6, 0, 1023)`
  `y = clamp16((x * SILU_LUT[idx] + (1<<14)) >> 15)`
- **RmsNorm** (in: Int8, out: Int8), per row of `n`:
  `ss = max(Σ x_i², n)`  (64-bit)
  `r  = isqrt(n * 2^40 / ss)`  (≤ 2^20)
  `y_i = clamp8((x_i * r) >> 20)`
- **Softmax** (in: Int32, out: Int8), per row of `n`, parameter `shift`:
  `mx  = max x_i`
  `e_i = EXP_LUT[ min((mx - x_i) >> shift, 255) ]`   (u32)
  `se  = Σ e_i`
  `q   = (2^32 + se/2) / se`                          (integer reciprocal, rounded)
  `p16_i = (e_i * q) >> 16`
  `y_i = clamp8((p16_i + 64) >> 7)`
- **SwiGLU** (in1: Int16 silued gate, in2: Int8 up, out: Int8):
  `y = clamp8((in1 * in2 + (1<<14)) >> 15)`
- **Transpose** (in: Int32 m×n, out: Int32 n×m): exact, no rounding.

`isqrt(n)` — restoring bit-by-bit, 32 iterations (the RTL FSM mirrors it
cycle-for-cycle):

```
x = 0; bit = 1 << 62
while bit != 0:
    t = x + bit
    if n >= t: n -= t; x = (x >> 1) + bit
    else:      x >>= 1
    bit >>= 2
return x
```

`recip32(num, den) = (num + den/2) / den` with `num = 2^32` (rounding); RTL
counterpart is a 33-bit restoring divider, 33 cycles.

### 2.3 Microcode encoding — `ir::microcode`

One uop = 192 bits = 6×u32 words (little-endian):

```
w0: op(8) | dst(8) | src(8) | flags(8)
w1: k_t(16) | k_off(16)
w2: m_off(16) | n_off(16)
w3: m_t(8) | n_t(8) | vec_op(4) | shift(4) | rsvd(8)
w4: len(32)
w5: ext_addr(32)
```

`op` codes:

| code | name         | fields used                                                        |
|------|--------------|--------------------------------------------------------------------|
| 0    | `DMA_LOAD`   | dst bank, ext_addr, len_bytes (offchip -> bank)                    |
| 1    | `DMA_STORE`  | src bank, ext_addr, len_bytes (bank -> offchip)                    |
| 2    | `COMPUTE_TILE` | m_off,n_off,k_off, m_t,n_t,k_t, dst c-bank, flags.zero_acc      |
| 3    | `VEC_POST`   | dst bank, src bank, m, n, vec_op, shift                            |
| 4    | `SELF_TEST`  | none                                                               |
| 5    | `HARVEST`    | none                                                               |
| 6    | `NOP`        | none                                                               |
| 7    | `HALT`       | none                                                               |

Bank ids: 0=W0, 1=W1, 2=A0, 3=A1, 4=C0, 5=C1 (double-buffered pairs).
`vec_op` (4 bits): 0=ScaleShift(out8), 1=SiLU, 2=RmsNorm, 3=Softmax,
4=Transpose, 5=SwiGLU; `shift` (4 bits) parameterizes ScaleShift/Softmax.
For `VEC_POST`, `m_off`/`n_off` carry the region shape (m, n).
SwiGLU reads banks `dst` (gate, Int16 domain) and `src` (up, Int8 domain).

The compiler emits uops; `k4npu-arch`'s uop sequencer consumes the same words.

### 2.4 RNG — `ir::rng`

`XorShift64 { seed }`: `x ^= x<<13; x ^= x>>7; x ^= x<<17`.
Sampling: `int8() = (next() % 255) as i64 - 127`;
`ternary() = (next() % 3) as i64 - 1`; `int4() = (next() % 15) as i64 - 7`.
Per-matmul weight seed = `model.seed ^ (0x9E3779B97F4A7C15 * op_index)`.
The golden and the CLI both draw weights/inputs from this — never invent data.

---

## 3. `k4npu-hdl` — hardware DAG kernel

### 3.1 IR

Word-level (bus-width) netlist. `Word` = little-endian `Vec<u64>` chunks with a
known bit width. Nodes live inside `Module`s; modules form an acyclic instance
graph inside a `Context`.

```rust
pub struct Context { modules: BTreeMap<String, Module> }
pub struct Module {
    name: String,
    inputs:  Vec<Port>,   // { name, width }
    outputs: Vec<Port>,
    nodes: Vec<Node>,
}
pub enum Node {
    Op   { id, name, kind: Op, width, inputs: Vec<Src> },
    Reg  { id, name, width, input: Src, reset: Word, enable: Option<Src> },
    Sram1Rw  { id, name, rows, cols_bits },
    StreamFifo { id, name, depth /*pow2*/, width },
    Instance { id, name, child: String, conns: Vec<(port, Src)> },
}
pub enum Src {
    Port { id, lo, hi },                  // slice of a module input
    Node { id, sig: String, lo, hi },     // "" = Op/Reg output; otherwise a
                                          // named signal (rdata, in_ready, ...)
}
pub enum Op { Add, Sub, Mul, And, Or, Xor, Not, Mux, Eq, Lt, Shl, Shr,
              SignExt, ZeroExt, BitSlice, Neg, Abs, Const(Word) }
```

Rules (enforced by the builder at construction time):

- All slices/widths are checked: `lo <= hi < width`, op operand widths,
  `Mul` result width <= a+b, extends grow, etc. Widths are tracked exactly.
- **Registered module boundaries**: every module *output* port must be driven
  by a `Reg`, `Sram1Rw.rdata`, or `StreamFifo` output (inherently registered
  signals). The builder asserts this; the emitters rely on it.
- Every module with a `clk` input also has `rst_n` (active-low, async).
  `Reg` nodes latch their `reset` value while `rst_n == 0`.
- `Sram1Rw` semantics: 1-cycle registered read
  (`rdata <= mem[raddr]` when `ren`), write `mem[waddr] <= wdata` when `wen`
  (read returns the pre-write value on a same-cycle read/write collision).
  MBIST wrapper hooks: `mbist_en, mbist_wen, mbist_waddr, mbist_wdata,
  mbist_raddr` + `mbist_rdata, mbist_rvalid`; when `mbist_en`, these override
  the normal ports.
- `StreamFifo` semantics: `in_ready = !full`, `out_valid = !empty`,
  push when `in_valid && in_ready`, pop when `out_valid && out_ready`.
  Depth is a power of two (binary pointer FIFO).

### 3.2 Builder API (kaze-style)

```rust
let mut ctx = Context::new();
let m = ctx.module("pe");
m.input("clk", 1);  m.input("rst_n", 1);
let a = m.input("a", 8);   let b = m.input("b", 8);
let p = m.mul("prod", &a, &b);
let acc = m.reg("acc_q", &m.add("acc_next", &p, &m.input("acc_in", 32)), W0);
m.output("acc_out", 32).drive(&acc);
let mem = m.sram("buf", 64, 32);      // -> SramRef with .wen() .rdata() ...
let f   = m.fifo("f", 8, 32);         // -> FifoRef with .in_valid() .out_data() ...
let sub = m.instance("sub", "child", &[("clk", &clk), ...]); // -> InstRef
```

All helpers return `Src` (a named, width-carrying reference). The same `Context`
feeds both backends — there is no second description of the hardware.

### 3.3 Backend A — `emit_sv`

One `.sv` file per module, written to an output dir (or string). Conventions:

- `module <name> ( input logic clk, input logic rst_n, ... );` with
  `localparam` bit widths (`DW`, `AW`, ...).
- Combinational nodes: `assign <name> = <expr>;` — signed buses are declared
  `logic signed` and the op is the same token (`+ - * == <`).
- `Reg`: `always_ff @(posedge clk or negedge rst_n) begin if (!rst_n) q <= RST;
  else if (EN) q <= D; end`.
- `Sram1Rw` / `StreamFifo` emit as *behavioral* parameterized modules
  (`k4npu_sram_1rw`, `k4npu_stream_fifo`) with MBIST hooks and reset, as
  specified in 3.1.
- `Instance`: plain instantiation with named connections; connection widths are
  checked at build time.
- Header comment per file: generator version, module, port table, DAG node map.
- Emitted RTL must pass `verilator --lint-only -Wall --sv` (explicit widths,
  no latches, registered outputs, no unused internal signals).

### 3.4 Backend B — `CycleSim`

Evaluates the *same* DAG cycle-by-cycle in pure Rust.

Protocol (one `step()` = one rising clock edge):

1. **Combinational settle** — walk the instance DAG bottom-up (children first);
   within a module evaluate `Op` nodes in topological order, resolving `Src`s
   from: primary inputs, child instance outputs (the child's *current* register
   values — registered boundaries), `Reg` state, SRAM `rdata` registers, FIFO
   handshake outputs.
2. **Clock edge** — for every instance: `Reg`s latch (`reset` wins while
   `rst_n == 0`), SRAMs apply writes and 1-cycle reads, FIFOs push/pop per the
   valid/ready handshake.

`CycleSim::output(name)` returns the top's registered output values (stable
between edges) — the same values a Verilator testbench samples after the
positive edge. This convention is what makes the co-sim equivalence test
well-defined.

State is word-chunked (`Vec<u64>`) and updated in place; no per-cycle
allocation on the hot path.

---

## 4. `k4npu-arch` — the NPU

Built by `build_npu(ctx, &HwConfig, uop_count)` into a single `Context` whose
top module is `npu_top`. All of it is plain `k4npu-hdl` DAG.

### 4.1 Dataflow (K-streaming systolic, double-buffered)

For tile `(m_t, n_t, k_t)` with `m_t <= pe_rows`, `n_t <= pe_cols`,
`k_t <= min(w_slice_depth, a_slice_depth, c_slice_depth)`:

- **Columns = M dimension, rows = N dimension.**
  - A-tile `A[m_t × k_t]` (Int8) lives in **A-bank**: `pe_rows` slices, slice `i`
    = row `i` of A (depth `a_slice_depth`). The feed reads one `v_a[k]`
    vector (m_t values, one per slice) per cycle.
  - B-tile `B[k_t × n_t]` (weights) lives in **W-bank**: `pe_cols` slices,
    slice `j` = column `j` of B (depth `w_slice_depth`). The feed reads one
    `u_b[k]` vector (n_t values) per cycle.
  - C-tile `C[m_t × n_t]` (Int32) lives in **C-bank**: `pe_cols` slices,
    slice `j` = column `j` of C (depth `c_slice_depth`).
- **Skew feed**: column `i` of the array receives `A[i, k]` at cycle `k + i`;
  row `j` receives `B[k, j]` at cycle `k + j`. Implemented as per-column /
  per-row register delay chains (depth `i` / `j`) on the feed vectors. PE
  `(row j, col i)` then multiplies `A[i,k] * B[k,j]` at cycle `k+i+j` —
  exactly the classical systolic alignment.
- **PE** (`pe_int8` / `pe_int4` / `pe_ternary`):
  `acc_q <= acc_q + a * b` (Int8/Int4: signed MAC; Ternary:
  `acc <= acc + mux(w==0 ? 0 : w>0 ? a : -a)`, no multiplier).
  `a` is delayed one stage down the column, `b` one stage right.
  `defect_inj` (test hook) force-clears a PE's acc update (stuck-at-0).
- **Staggered wake-up**: a per-row enable counter wakes rows one row per cycle
  (di/dt wake) during the stream phase — power-spiking mitigation; it gates
  acc updates and is emitted as documented counter logic.
- **Drain**: after the stream, each PE row's accs stream out one row per cycle
  (n_t × 32 bits) into the C-fifo, then a read-modify-write adder writes
  `C[row] += drained` into the C-bank (`zero_acc` flag overwrites instead).
- **Cycle count** (used identically by DSE and the array FSM):

```
tile_cycles(k_t, m_t, n_t) = (k_t + m_t + n_t - 2)      # stream (fill + drain of data)
                            + (m_t + 1)                  # drain + RMW pipeline
                            = k_t + 2*m_t + n_t - 1
```

- **Spare columns**: `spare_pe_cols` physical columns beyond `pe_cols` exist in
  the array; a `col_map` register per logical column selects the physical
  column feeding it (`col_map[j] = j` normally, a spare id after harvest).
  Bypass mux = a (cols+spares+1)-to-1 mux on the B feed of logical column `j`.

### 4.2 Banks & DMA

- W/A/C are **double-buffered**: banks `W0/W1`, `A0/A1`, `C0/C1`
  (independent slice arrays; the array feed and the vector pipe select a bank
  pair via the uop `dst`/`src` fields).
- **DMA engine**: burst FSM, `dma_bus_bits/8` bytes per beat, 4-byte-aligned
  offchip addresses. Offchip interface (simulated by the harness; in RTL it is
  the SoC-side slave port):

```
out: dma_req_valid, dma_req_addr[31:0], dma_req_we, dma_req_data[dma_bus_bits-1:0]
in:  dma_rdata[dma_bus_bits-1:0]      # 1-cycle read latency
```

- Feed FIFOs (`a_fifo`, `w_fifo`, `c_fifo`): `StreamFifo`s between banks and
  the array/vector pipe, depth `fifo_depth`, widths
  `m_max*8`, `n_max*weight_bits`, `n_max*32`.

### 4.3 Vector post pipe

`vector_lanes` lanes of 32-bit data, fed from C-bank slice reads (one region
row = `n_t` values per cycle). Ops per `ir::fp` semantics:
`ScaleShift`, `SiLU` (LUT), `RmsNorm` (2 passes: SS accumulate -> scale),
`Softmax` (3 passes: max -> exp/sum -> normalize), `Transpose` (m×n -> n×m,
one output write per cycle), `SwiGLU` (reads gate bank + up bank, one pass).
Per-row `isqrt` (32 cycles) and restoring division (33 cycles) run as small
FSMs; the golden mirrors them exactly.

**Cycle counts (DSE + sim agree):**
`ScaleShift/SiLU/SwiGLU: ceil(m*n/lanes)`; `RmsNorm: 2*ceil(m*n/lanes) + m*32`;
`Softmax: 3*ceil(m*n/lanes) + m*(33+32)`; `Transpose: m*n`.

### 4.4 Uop sequencer

`uop_rom` (`Sram1Rw`, `uop_count` × 192b, boot-loaded via the `uop_load_*`
ports), PC register, decode + issue logic. A uop is *launched* (fire-and-forget)
into its unit — DMA, array, or vector pipe — when the unit is ready; the PC
advances on launch. Per-bank busy tracking serializes units on the same bank,
which is what produces **double-buffered overlap** (DMA into bank B while the
array computes from bank A). `HALT` raises the `halt` pulse.

### 4.5 Self-test & harvest

- `SELF_TEST` uop:
  1. **MBIST**: per bank slice, checkerboard write (all rows) -> readback
     compare -> inverted pattern -> compare; mismatch sets `defect_sram`.
  2. **PE test**: one k_t=1, m_t=rows, n_t=cols compute with A=B=1 (test muxes
     on the feed); drained acc must equal 1 at every PE; per-column mismatch
     sets `defect_col[j]` (a column is defective if any PE in it fails).
- `HARVEST` uop: for each logical column `j`, if `defect_col[j]` and a spare is
  free, `col_map[j] = first free spare` (else identity). The bypass muxes from
  4.1 take effect from the next compute.
- `defect_col` and `selftest_fail` are registered top outputs.
- `defect_inj[rows*cols]` is a documented debug/test input (default 0) used by
  tests to inject stuck-at-0 PEs; production binds it to 0.

### 4.6 `npu_top` ports

```
clk, rst_n
dma_req_valid, dma_req_addr[31:0], dma_req_we, dma_req_data[bus-1:0]   (out)
dma_rdata[bus-1:0]                                                    (in)
uop_load_valid, uop_load_addr, uop_load_data[191:0]                  (in, boot)
start                                                                (in, pulse)
halt, array_busy, dma_busy, vec_busy, selftest_fail                  (out)
defect_col[cols+spares-1:0], uop_pc[31:0]                            (out, status)
defect_inj[rows*cols-1:0]                                            (in, test hook)
```

### 4.7 `Harness` (Rust, used by CLI + tests)

Implements the offchip side: an ext memory `Vec<u8>`, the 1-cycle `dma_rdata`
feedback, uop boot load, start pulse, `defect_inj` injection, and runs
`CycleSim` to `halt`. Returns `SimStats { cycles, array_cycles, dma_bytes,
sram_accesses, macs }` for utilization/TOPS/W reporting.

---

## 5. `k4npu-compiler`

### 5.1 Lowering — `ModelGraph -> Program`

```rust
pub struct Tensor { id, name, rows, cols, bits /*8|16|32*/ }
pub enum PrimOp {
    MatMul { a, b, c, m, n, k, a_off, b_off, c_off, weight: Precision },
    Vec { kind: VecKind, in1, in2, out, m, n, off1, off2, off_out,
          shift, in1_bits, in2_bits, out_bits },
}
pub struct Program { model: String, tensors: Vec<Tensor>, ops: Vec<PrimOp>,
                     input: u32, output: u32 }
```

`Program` is the **single semantic source**: the golden interpreter, the tiler,
and the uop scheduler all consume it. Lowerings:

- `MatMul` -> one `MatMul`.
- `FusedAttention{m,d,heads}` (d_h = d/heads):
  `Q=X·Wq`, `K=X·Wk`, `V=X·Wv` (each m×d×d); per head `h`:
  `K_T[h] = Transpose(K[:, h*d_h..(h+1)*d_h])` (m×d_h -> d_h×m),
  `S_h = Q_h · K_T[h]` (m×m×d_h), `ScaleShift(S_h, shift=14)`, `Softmax(S_h,
  shift=14)`, `ScaleShift(P, shift=7)` -> Int8, `O[h] = P · V_h` (m×d_h×m);
  finally `Y = O · Wo` (m×d×d). All matmul operands Int8; shifts per `ir::fp`.
- `RmsNorm` -> `Vec RmsNorm` (Int8 in/out).
- `SwiGLU{m,n}` -> `G32 = X·Wg` (m×n×2n), `ScaleShift(G32, shift_u16)` -> Int16,
  `SiLU` -> Int16, `U32 = X·Wu`, `ScaleShift(U32, shift_u8)` -> Int8,
  `SwiGLU(gate16, up8)` -> Int8.
- `Softmax` -> `ScaleShift(shift=14)` + `Vec Softmax(shift=14)`.

Scale shifts (documented, in `ir::fp::shift_for`): matmul out Int32 (k-deep,
|acc| <= k·127²) -> Int16: `shift = 1 + log2(k)`; -> Int8: `shift = 9 + log2(k)`
(clamped 0..31, `log2` = floor of log2 for exact powers, else rounded up).

### 5.2 Tiler & scheduler — `Program + HwConfig -> Schedule`

- Tiling per `MatMul`: `m_t = min(pe_rows, m)`, `n_t = min(pe_cols, n)`,
  `k_t = min(k, w_slice_depth, a_slice_depth, c_slice_depth)`, exact last
  k-tile (no padding).
- Offchip tensor plan: contiguous byte layout (input, all weights, staged
  intermediates, output); the scheduler emits `DMA_LOAD`/`DMA_STORE` around
  `COMPUTE_TILE`/`VEC_POST` with **double-buffered overlap** (a LOAD into bank
  B is scheduled as soon as the array/pipe are done with bank A).
- Output: `Schedule { uops: Vec<MicroOp>, plan: TensorPlan, est_cycles: u64 }`
  where `est_cycles` uses the exact 4.1/4.3 formulas.

### 5.3 Golden reference — `golden::run`

A Rust interpreter over `Program` + tensor data (the exact `ir::fp` formulas,
i64 intermediates, `ir::rng`-generated Int8 inputs and per-precision weights).
`golden::run(program, inputs) -> outputs` is what every e2e test compares
against bit-for-bit.

---

## 6. `k4npu-dse`

Candidate sweep: `pe_rows, pe_cols ∈ {2,4,8,16,32,64}` (rows ≤ cols allowed),
`{weight,act,acc}_sram_kb ∈ {16,32,64,128,256,512}`, `dma_bus_bits ∈
{32,64,128,256,512}`; derived: `vector_lanes = pe_cols`,
`fifo_depth = next_pow2(max(4, pe_cols/2))`,
`spare_pe_cols = max(1, pe_cols/8)`, `spare_sram_rows = max(1, total_rows/8)`.

**Area model** (µm², then `/ routing_utilization` = die area; must be ≤
`max_die_area_mm2 * 1e6`):

```
pe_area  = (rows*cols + rows*spare_cols) * pe_area_um2(precision)
           * (1 + spare_overhead_factor * spare_cols/cols)
sram     = (w_kb + a_kb + c_kb) * 8192 * sram_area_per_kib_um2/8192 * 8 * 1024
           (== bits * sram_bit_area) * (1 + spare_sram_rows * row_fraction)
vec      = lanes * std_cell_area_um2 * 32
fifo     = (a+w+c)_fifo_bits * sram_bit_area
router   = rows*cols*2 * std_cell_area_um2 * 8
die      = (pe + sram + vec + fifo + router) / routing_utilization
```

**Cycle model** (per layer, double-buffered roofline):

```
MatMul(m,n,k):
  m_t,n_t,k_t as in 5.2 (k_t also limited by a/c slice depth)
  compute = Σ over all tiles of tile_cycles(k_tile, m_t, n_t)
  dma_bytes = m*k*abits/8 + k*n*wbits/8 + m*n*4      (loads + final stores)
  dma = max(dma_bytes / (bus/8), dma_bytes / bw_bytes_per_cycle)
  layer = max(compute, dma) + dma_first_load
Vec ops: counts from 4.3
```

`explore(model, tech) -> Report`: evaluates all candidates, rejects
infeasible (area or tile fit) with a reason, selects minimum total cycles,
emits JSON + Markdown (per-layer roofline table, area breakdown, top-10
candidates, TOPS, energy, TOPS/W from the `TechSpec` energy model).

TOPS = `2 * Σ(m*n*k) / (total_cycles / freq)`;
energy = `Σmac*pe_energy(p) + sram_bits*8*sram_access_energy_pj/32 +
dma_bytes*offchip_byte_energy_pj`; TOPS/W = TOPS / (energy / (total_cycles/freq)).

---

## 7. `k4npu-cli`

```
k4npu dse --model <model.toml> --tech <tech.toml> --out <hw_config.toml>
              [--model-name NAME]
    # writes hw_config.toml + <out>.report.json + <out>.report.md
k4npu gen --config <hw_config.toml> --out-dir <build_rtl/>
    # DSE-free: builds the NPU DAG, emits *.sv + arch_summary.md
k4npu sim --model <model.toml> --tech <tech.toml> [--model-name NAME]
    # dse -> arch build -> compile -> golden -> CycleSim -> bit-exact verify
    # prints: total cycles, DSE prediction, utilization %, TOPS, TOPS/W
```

`sim` flow: load model+tech -> `dse::explore` (selects `HwConfig`) ->
`arch::build_npu` + `Compiler::schedule` -> fill ext memory from
`golden` (inputs + weights at plan offsets) -> `Harness::run_until_halt` ->
compare output tensor bit-for-bit -> report. Mismatch = hard error with the
first diverging offset.

---

## 8. RTL conventions

- One module per `.sv` file, named as in the DAG (`npu_top`, `pe_int8`,
  `k4npu_sram_1rw`, ...). Snake_case; registers end in `_q`, next-value
  combinational in `_nxt`.
- Single clock `clk`; async active-low reset `rst_n` on all flops (the
  builder's `Reg` convention).
- **Registered module boundaries**: all top/child output ports are flops
  (or `sram rdata` / fifo outputs). No combinational port-to-port paths across
  instances.
- All buses carry explicit widths via `localparam`; signed arithmetic on
  `logic signed`.
- SRAMs and FIFOs are the behavioral primitives of 3.1 (MBIST hooks on every
  SRAM; FIFOs are binary-pointer with reset).
- Spare-column bypass muxes are `always_comb` `case` muxes keyed on the
  harvested `col_map` registers.
- Staggered wake-up: per-row enable = `wake_counter >= row` during the stream
  phase (di/dt counter), emitted with a comment.
- Every file header: `// AUTO-GENERATED by k4npu <ver> — do not edit.`

## 9. Test strategy

1. **`k4npu-ir`**: serde round-trips (TOML + JSON), `fp` LUT/isqrt/recip
   properties (isqrt² ≤ n < (isqrt+1)²), microcode word round-trip, RNG
   determinism.
2. **`k4npu-hdl`**: `CycleSim` vs hand-computed golden on a small DAG;
   `StreamFifo` backpressure (throttled `out_ready`, random `in_valid` — no
   loss/duplication); `Reg` reset behavior; SV structural assertions
   (module/always_ff/assign presence, balanced begin/end, FIFO/SRAM/MBIST
   constructs). **Verilator integration** (skip if absent from PATH):
   - `--lint-only -Wall --sv` over emitted files;
   - `--cc --exe --build` co-sim of a `StreamFifo` top and a 2×2 PE-array
     tile: identical output traces to `CycleSim` for a shared stimulus.
3. **`k4npu-arch`**: build for a small `HwConfig`, tick smoke, harness
   DMA round-trip (load/store a pattern through ext memory).
4. **`k4npu-compiler`**: tiler bounds (tiles fit SRAMs), schedule legality
   (uop word round-trip, bank conflicts), golden self-consistency (matmul vs
   naive nested loops).
5. **`k4npu-dse`**: hand-computed roofline for a tiny model/tech (assert exact
   cycle count of the selected candidate); area enforcement (impossible budget
   -> `Err`; tight budget -> selected area ≤ budget); determinism.
6. **`k4npu-cli` e2e**: Int8 and Ternary transformer-block matmul + fused
   vector post verified bit-exact vs golden; **defective-column harvest**
   (inject a faulted PE column -> SELF_TEST flags it -> HARVEST remaps ->
   matmul still bit-exact); verilator lint over the full emitted NPU RTL.
