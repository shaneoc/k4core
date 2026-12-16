# k4core Architecture

k4core is a workload-and-PDK-driven AI-accelerator ASIC generator and
cycle-accurate simulator. Inputs:

1. **Model Topology Graph** — `model.toml` (JSON-compatible IR): layers
   (`MatMul`, `FusedAttention`, `RmsNorm`, `L2Norm`, `SwiGLU`, `Softmax`) with exact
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
k4core/
├── Cargo.toml                  # virtual workspace (resolver = "2")
├── AGENTS.md                   # build/test/clippy/verilator commands
├── tech.toml                   # default PDK (sky130-small, 4.0 mm² budget)
├── docs/architecture.md        # this file
├── crates/
│   ├── k4core-ir/               # IR types + fixed-point spec + microcode encoding
│   ├── k4core-hdl/              # hardware DAG + emit_sv + CycleSim
│   ├── k4core-arch/             # builds the concrete NPU DAG from HwConfig
│   ├── k4core-compiler/         # lowering, tiler, microcode scheduler, golden model
│   ├── k4core-dse/              # roofline + area-budget DSE, JSON/MD reports
│   └── k4core-cli/              # `k4core` binary (dse / gen / sim)
├── model_transformer_block.toml     # m=32, d=64  (Int8 + Ternary graphs)
├── model_transformer_medium.toml    # m=256, d=512, 4 layers (Int8 + Ternary)
├── model_llama_block.toml           # m=32, d=64, GQA + partial RoPE + SwiGLU
├── model_bitnet_block.toml          # m=32, d=64, ternary + squared-ReLU FFN
└── model_qwen38_hybrid_block.toml   # m=32, d=64, GQA + RoPE + GatedDeltaNet
```

Dependency order (strict):

```
k4core-ir  <-  k4core-hdl  <-  k4core-arch  <-  k4core-cli
   ^                                 ^
   |                                 |
   +---- k4core-compiler ----+        +---- k4core-dse ----+
```

- `k4core-ir` is dependency-free (serde only). It owns the *shared semantics*:
  model/tech/config types, the fixed-point spec (`fp`), the microcode word
  encoding (`microcode`), and the seeded RNG (`rng`).
- `k4core-hdl` is generic (no k4core deps): a small hardware-DAG kernel with two
  backends — SystemVerilog emission and a cycle-accurate Rust simulator.
- `k4core-arch` instantiates the NPU microarchitecture into a `k4core-hdl` DAG from
  an `HwConfig`.
- `k4core-compiler` lowers `ModelGraph` -> `Program` (typed primitive ops), tiles
  it to `HwConfig`, schedules `MicroOp`s, and hosts the golden reference.
- `k4core-dse` sweeps configurations against the `TechSpec` budget.
- `k4core-cli` wires it together.

---

## 2. `k4core-ir` — shared semantics

### 2.1 Types (serde, TOML + JSON)

```rust
pub enum Precision { Int8, Int4, Ternary }
// weight_bits (the canonical *packed* width): Int8 -> 8, Int4 -> 4,
// Ternary -> 2. Weights are stored bit-packed off-chip and in the W
// banks: Int4 = 2 weights/byte (sign-extended nibbles), Ternary =
// 4 trits/byte with codes 0b00 = 0, 0b01 = +1, 0b11 = -1 (0b10 is never
// produced; the PE's `b != 0 && b != 1 -> -a` rule decodes it to -1 like
// any non-0/1 code). Ternary is multiplierless in silicon: add/sub/skip
// on the activation.

pub enum LayerSpec {
    MatMul { m: u32, n: u32, k: u32, weight: Precision, act: Precision },
    // Self-attention block: d = d_model, heads, d_head = d/heads.
    // `kv_heads` (default `heads`) enables GQA: K/V are projected to
    // `kv_heads` groups, head h attends group h / (heads / kv_heads).
    // `rope_dim` (default `d_head`) applies RoPE to Q and K per head right
    // before QK^T (even, <= d_head; partial RoPE leaves trailing dims).
    FusedAttention {
        m: u32, d: u32, heads: u32, weight: Precision, act: Precision,
        kv_heads: Option<u32>, rope_dim: Option<u32>,
    },
    // Gated DeltaNet (d_head = d/heads): per head, q/k/v projections, a
    // per-step recurrence over the m steps on a d_head x d_head Int8 state
    // S (the Gated Delta Rule), then an output projection (doc §5.1).
    GatedDeltaNet { m: u32, d: u32, heads: u32, weight: Precision, act: Precision },
    RmsNorm { m: u32, n: u32 },
    // Row-wise L2 normalization (in: m x n, out: m x n, Int8 domain):
    // each row scaled to unit L2 length (the coarse Int8 image of x / ||x||).
    L2Norm { m: u32, n: u32 },
    SwiGLU { m: u32, n: u32, weight: Precision, act: Precision }, // in: m x 2n, out: m x n
    Softmax { m: u32, n: u32 },
    // Squared-ReLU FFN (BitNet-style): H = relu2(X·W_up) (k x n weights),
    // Y = H·W_down (n x k); in: m x k, out: m x k (residual-friendly).
    Relu2FFN { m: u32, n: u32, k: u32, weight: Precision, act: Precision },
    // Standalone RoPE over the m x d activation (`d_head = d / heads`):
    // each head's pairs (2i, 2i+1) with 2i < rope_dim rotate at position
    // row + pos_offset.
    RoPE { m: u32, d: u32, heads: u32, rope_dim: u32, pos_offset: u32 },
    // Residual skip (shape-preserving; slots validated in
    // `ModelGraph::validate` against the running (m, n)): save the current
    // activation / add a saved one in place (`cur = clamp8(cur + saved)`).
    ResidualSave { slot: u32 },
    ResidualAdd { slot: u32 },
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

// Partial DSE constraints (doc §6): each Some field pins one candidate
// parameter; None leaves it free.
pub struct HwConstraints {
    pub pe_rows: Option<u32>, pub pe_cols: Option<u32>,
    pub weight_sram_kb: Option<u32>, pub act_sram_kb: Option<u32>,
    pub acc_sram_kb: Option<u32>, pub dma_bus_bits: Option<u32>,
    pub spare_sram_rows: Option<u32>,  // overrides the derived default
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

**Packed weight storage.** Sub-byte weights are stored bit-packed both
off-chip and in the W banks, at their canonical `weight_bits` width
(Int8 = 8, Int4 = 4, Ternary = 2). The layout (canonical little-endian,
`ir::model::pack_weights` / `unpack_weights`) is row-major: within each
row the element of column `j` sits at bits `[j * weight_bits,
(j+1) * weight_bits)` (for Int4 the low nibble holds the lower column;
for Ternary the low crumb), and the trailing sub-byte padding of a
ragged row (`cols % 2` for Int4, `cols % 4` for Ternary) is
zero-filled. A packed row of `cols` elements is
`packed_row_bytes = ceil(cols * weight_bits / 8)` bytes. The W bank
stores one slice per column at exactly `weight_bits` (a Ternary array
therefore has 4x the slice depth of the same SRAM budget at Int8); the
DMA unpacker sign-extends each sub-byte source element to the array's
weight width, so a mixed-precision model (Int8 array + Int4/Ternary
layers) keeps the 2x/4x DMA bandwidth savings — the element code written
to the slice is the packed code itself (0xFF -> 0b11 for Ternary, a
nibble -> Int4).

LUTs (built at runtime by `ir::fp::build_*`; the golden and the SV emitter call
the *same* Rust functions, so constants agree bit-for-bit; the emitter inlines
them as `logic [w-1:0] LUT [0:N-1] = '{...}`):

```
SILU_LUT[i], i in 0..1024:  round(32768 * sigmoid(i/16 - 32))
EXP_LUT[i],  i in 0..256:   round(2048  * exp(-i/16))
ROPE_SIN_LUT[a], a in 0..1024: round(16384 * sin(2*pi*a/1024))   (i16, Q1.14)
ROPE_FREQ_ROM[(log2(d_h/2)) << 6 | i], i in 0..64, d_h in {2..128}:
    round((1024 / 2*pi) * 10000^(-2i/d_h) * 2^26)   (u34; pair freq F_i)
```

The RoPE ROMs: `ROPE_SIN_LUT` is the Q1.14 sine over the 1024-step
full-circle index space (the cosine is the same ROM at `(a + 256) mod
1024`). `ROPE_FREQ_ROM` precomputes each head-pair's fixed-point frequency
`F_i` for every head-dimension class `d_h` (the uop's `k_t` field selects
the class `log2(d_h/2)`); entries past a class's `d_h/2` pairs are zero,
and block 7 (`d_h = 256`, unsupported) is reserved.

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
- **L2Norm** (in: Int8, out: Int8, in place on C), per row of `n`:
  `ss = max(Σ x_i², 1)`  (64-bit)
  `r  = isqrt(2^40 / ss)`  (≤ 2^20)
  `y_i = clamp8((x_i * r) >> 20)`

  The scale is `1/||x||` (no `n` average, unlike RmsNorm): the row maps to
  unit L2 length in exact math, so `x_i/||x||` lies in (-1, 1) for every
  element of a row with more than one nonzero element and the arithmetic
  (toward -∞) shift gives the coarse Int8 unit-vector image — 0 for the
  positive fractions, -1 for the negative ones (±1 only for a row dominated
  by a single power-of-two spike, where `a · floor(2^20/a) == 2^20`). The
  `ss` floor is 1 (not `n`): a zero row keeps `r = 2^20` and stays zero.
- **Softmax** (in: Int32, out: Int8), per row of `n`, parameter `shift`:
  `mx  = max x_i`
  `e_i = EXP_LUT[ min((mx - x_i) >> shift, 255) ]`   (u32)
  `se  = Σ e_i`
  `q   = (2^32 + se/2) / se`                          (integer reciprocal, rounded)
  `p16_i = (e_i * q) >> 16`
  `y_i = clamp8((p16_i + 64) >> 7)`
- **SwiGLU** (in1: Int16 silued gate, in2: Int8 up, out: Int8):
  `y = clamp8((in1 * in2 + (1<<14)) >> 15)`
- **Extend** (in: Int8, out: Int32): `y = sext(x)` — sign-extension only,
  no math.
- **Transpose** (in: Int32 m×n, out: Int32 n×m): exact, no rounding.
- **Relu2** (in: Int8, out: Int8, in place on C; parameter `shift`):
  squared ReLU — `y = 0` for `x <= 0`, else
  `clamp8(((x*x) + (1 << (shift-1))) >> shift)` (round-half-up on the
  truncating shift; `shift == 0` is a plain clamp of `x*x`).
- **Add** (in1, in2: Int8, out: Int8, in place on the destination):
  element-wise residual add `y = clamp8(in1 + in2)` (Int8-clamped inputs,
  clamped output).
- **Sub** (in1, in2: Int8, out: Int8, in place on the destination):
  element-wise residual subtract `y = clamp8(in1 − in2)` — the `add8`
  mirror (the GDN state-update correction `S ← S − err·kᵀ`, `err = pred − v`).
- **Scale** (in: Int8, out: Int8, in place on the destination; parameter `u`,
  unsigned 8-bit, carried on the uop's `scale_u` slot):
  `y = clamp8(x · u >> 7)` with the arithmetic (toward −∞) shift, so the
  value is `x · u/128` in [−2·128, 2·128) before the Int8 clamp. `x` is
  clamped to the Int8 domain first, like every other C-read op; `u == 128`
  is the identity, `u == 0` zeros the region. The RTL lane mirrors this
  exactly: `clamp8(ashr(sext(x8) · zext(u), 7))`.
- **Conv1D** (in: Int8 `m×n` region + Int8 `K×n` weight region, out: Int8
  `m×n`, in place on the destination; parameter `K = shift` ∈ 1..=4):
  depthwise causal 1-D convolution over the m (row) axis,
  `y[m][c] = clamp8(Σ_{j<K} w[j][c] · x[m−j][c])` with the input zero-padded
  below row 0 (rows `m−j < 0` contribute 0). Each column is independent;
  `w` is the `K×n` weight region (row-major). All values are clamped to the
  Int8 domain first; `|acc| ≤ 4·127² < 2^31`. In place is legal for every
  `K` (each row's C read latches before the previous row's C write).
- **RoPE** (in: Int8, out: Int8, in place on A; parameters the head pair
  frequency class, `rope_dim`, and position `pos`): rotate each adjacent
  pair (2i, 2i+1) with `2i < rope_dim` of the `head_dim`-wide row by the
  position angle of intra-head pair `i`, leave `rope_dim` and above
  unchanged. `a_i = ((pos * F_i) >> 26) & 1023`, `s = SIN[a_i]`,
  `c = SIN[(a_i + 256) & 1023]` (Q1.14):
  - even 2i:    `y0 = clamp8(((x0*c - x1*s) + 8192) >> 14)`
  - odd  2i+1:  `y1 = clamp8(((x1*c + x0*s) + 8192) >> 14)`

  `pos` is 16-bit (`row + pos_offset mod 2^16` in the golden). The lane
  computes `xj*c ± partner*s`: even lanes subtract the (j+1) partner, odd
  lanes add the (j-1) partner.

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

`recip32(num, den) = (num + den/2) / den` with `num = 2^32` (rounding); its
RTL counterpart is the Softmax's 33-bit restoring division
(`VEC_SMX_DIV_STEPS = 33` cycles, quotient `q ≤ 2^32`). RmsNorm's larger
dividend `n·2^40 / max(ss, n)` and L2Norm's `2^40 / max(ss, 1)` use the
wider 54-bit divider (`VEC_DIV_STEPS = 54`, doc §4.3) followed by the
32-step `isqrt`.

### 2.3 Microcode encoding — `ir::microcode`

One uop = 192 bits = 6×u32 words (little-endian):

```
w0: op(8) | dst(8) | src(8) | flags(8)
w1: lo16 | hi16  (aliased per op kind, below)
w2: lo16 | n_off(16)  (lo16 aliased per op kind, below)
w3: m_t(8) | n_t(8) | vec_op(4) | shift(5) | rsvd(7)
w4: len(32)
w5: ext_addr(32)  (VEC non-RoPE: lo16 = C row offset, [23:16] = Scale `u`,
                   [31:24] reserved 0)
```

`w1`/`w2[0:16]`/`w5` slots by op kind:

| op             | `w1[0:16)`                 | `w1[16:32)`        | `w2[0:16)`       | `w5`                        |
|----------------|----------------------------|--------------------|------------------|-----------------------------|
| `DMA_LOAD/STORE` | bank-family row offset   | off-chip `stride`  | `m_off` (rows)   | `ext_addr`                  |
| `COMPUTE_TILE` | `k_t`                     | `k_off`            | C drain row offset | `ext_addr`                |
| `VEC_POST` non-RoPE | A dst row offset      | A src row offset   | `m_off` (m)      | lo16 = C row offset, [23:16] = Scale `u` (0 for every other op), [31:24] = 0 |
| `VEC_POST` RoPE  | `k_t` (FREQ class)        | `rope_dim`         | `m_off` (m)      | `pos_offset`                |
| others         | 0                          | 0                  | 0                | 0                           |

The row-offset fields are kind-aliased over slots that are free for the
respective op kind, so the encoding is 100% round-trippable and every
pre-existing schedule (all row offsets 0) encodes bit-identically.

`op` codes:

| code | name         | fields used                                                        |
|------|--------------|--------------------------------------------------------------------|
| 0    | `DMA_LOAD`   | dst bank, ext_addr, rows=`m_off`, cols=`n_off`, stride=`k_off` slot, bank-family row offset = `k_t` slot |
| 1    | `DMA_STORE`  | src bank, ext_addr, rows=`m_off`, cols=`n_off`, stride=`k_off` slot, bank-family row offset = `k_t` slot |
| 2    | `COMPUTE_TILE` | n_off,k_off, m_t,n_t,k_t, dst c-bank, flags.zero_acc, C drain row offset = `m_off` slot (always-0 `m_off`) |
| 3    | `VEC_POST`   | dst bank, src bank, m, n, vec_op, shift; non-RoPE row offsets in the `w1`/`w5` slots (RoPE: row offsets forced 0) |
| 4    | `SELF_TEST`  | none                                                               |
| 5    | `HARVEST`    | none                                                               |
| 6    | `NOP`        | none                                                               |
| 7    | `HALT`       | none                                                               |
| 8    | `LOOP_BEGIN` | `len` = trip count, `ext_addr` = per-iteration byte `delta` for DMAs inside the frame |
| 9    | `LOOP_END`   | none (closes the innermost open frame)                             |

A DMA uop carries an explicit transfer **shape**: `m_off` = row count,
`n_off` = columns per row (bytes for A/W loads and A stores, 32-bit words
for C stores), `stride` = the off-chip row pitch in bytes — the latter
shares the `k_off` bit slot (`w1[16:32]`), which it is mutually exclusive
with by op kind. `stride == 0` selects the natural contiguous layout
(§4.2); a nonzero `stride` strides a wider region (a sub-tile
load/store). `len = rows·cols` is bookkeeping only; the hardware derives
everything else from the shape fields. A W-bank load's `flags[1:0]` carry
the source off-chip **packing mode** (`DMA_PACK_INT8/INT4/TERNARY` =
0/1/2): `n_off` stays the *logical* element count, the packed row is
`ceil(n_off / E)` bytes (`E` = 1/2/4 elements/byte), and `stride` is the
region's packed row pitch; the DMA unpacker sign-extends each element to
the array's weight width (§4.2). Every other op (and every store) keeps
`flags` as documented per kind — `Schedule::verify` rejects a nonzero
packing mode anywhere but a W load. The 4-byte `ext_addr` alignment rule
exempts W-bank loads (a packed stream is byte-granular).

Bank ids are in the **microcode space and unified across every unit** (DMA,
`COMPUTE_TILE`, and the vector pipe's `dst`/`src`): 0=W0, 1=W1, 2=A0, 3=A1,
4=C0, 5=C1 (double-buffered pairs).
`vec_op` (4 bits): 0=ScaleShift(out8), 1=SiLU, 2=RmsNorm, 3=Softmax,
4=Transpose, 5=SwiGLU, 6=Extend, 7=Relu2, 8=RoPE, 9=Add, 10=L2Norm,
11=Sub, 12=Scale, 13=Conv1D; `shift` (5 bits, 0..=31) parameterizes
ScaleShift/Softmax/Relu2 and carries the Conv1D tap count `K` (1..=4); the
Scale factor `u` rides `w5[23:16]` (`scale_u`).
For `VEC_POST`, `m_off`/`n_off` carry the region shape (m, n).
SwiGLU reads the `src` C bank (silued gate, Int16-in-C domain) and the
`dst` A bank (up, Int8 domain); the result overwrites the `dst` A bank.
Extend reads the `src` bank (Int8 domain) and writes the `dst` C bank
(sign-extended words). Relu2 is in place on C (`src == dst`), the Int8
value of the C word is the input. RmsNorm/L2Norm/SiLU are C-bank ops: they
read the Int8 value of the C word from the `src` C bank and write the
resulting Int8 word to the `dst` C bank (in place when `src == dst`).
Add reads the `src` A bank (in1) and the
`dst` A bank (in2) and overwrites the `dst` A bank. Sub is the Add mirror
(`in1 − in2`, same banks). Scale is a C-bank op: it reads the Int8 value
of the C word from the `src` C bank, scales by `u` (`w5[23:16]`), and
overwrites the `dst` C bank (in place when `src == dst`). Conv1D is a
C-bank op: it reads the Int8 value of the C word from the `src` C bank and
overwrites the `dst` C bank (in place when `src == dst`, legal for every
`K`); its `K×n` Int8 weight region (a W tensor) is pre-loaded by the
scheduler into the A bank mirrored on the src C bank (C0 ↔ A0, C1 ↔ A1)
and read out by the V_WL preamble (doc §4.3/§5.2). RoPE is in place on A
(`src == dst`) and reuses three otherwise-free VEC_POST fields for its
parameters: `k_t` = `log2(d_h / 2)` (the FREQ ROM class; n == d_h, the
head dimension), `k_off` = `rope_dim`, `ext_addr` = `pos_offset`.

**Row offsets (tenant co-location, §5.2).** A bank may hold several
row-tenants at once; a uop addresses its tenant at `row counter + row
offset`. The offsets are kind-aliased slots (table above):

- **DMA** carries one row offset for the transfer's *bank family*
  (load → `dst` bank, store → `src` bank; family W/A/C selects
  `row_off_w`/`row_off_a`/`row_off_c`). The transfer's row index stays
  0-based for the off-chip address (`addr = ext_addr + d_row·stride`);
  the offset applies only to the bank-side SRAM address
  (`d_brow = d_row + rowoff`), so a co-located tenant stores/loads to
  its natural off-chip rows.
- **`COMPUTE_TILE`** carries the C drain row offset in the `m_off` slot
  (compute `m_off` is always 0 — matmuls drain C rows
  `[off, off+m_t)`).
- **`VEC_POST` (non-RoPE)** carries the dst A-bank row offset, the src
  A-bank row offset (Add's `in1`, Extend's source read), and the C row
  offset (the pipe's C read/write base); `w5[23:16]` carries the Scale
  factor `u` (checked to 0 at decode for every other op) and `w5[31:24]`
  is reserved 0. Conv1D's `row_off_c` is 0 (the scheduler always emits 0:
  the weight tenant's row base is in the mirrored A bank, not the C bank).
  The pipe addresses each A bank at
  `v_row + (bank == dst A bank ? row_off_a : row_off_asrc)` and each C
  bank at `row + row_off_c`.
- **`VEC_POST` RoPE** keeps the legacy `k_t`/`k_off`/`ext_addr`
  parameters and forces every row offset to 0 (the sequencer muxes them
  to 0): an in-bank RoPE requires a row-0 tenant, else the strip path.

`VEC_POST` `flags` (8 bits) select the wide-strip mode. `0` is the legacy
single-shot mode (the whole region processed by one uop, `n <= pe_cols`).
The one-hot wide modes are legal only on `RmsNorm`/`L2Norm`/`Softmax`
regions wider than `pe_cols`, and process the region per-row (`m = 1` uops)
with the row scalar state held in pipe registers across strip uops:
`RESET` (1, clear the row accumulators), `ACCUM` (2, pass 1: `ss += Σx²`
for RmsNorm/L2Norm / `mx = max(mx, x)` for Softmax), `ACCUM_SE` (4, pass 2:
`se += Σexp(mx − x)`, Softmax), `COMPUTE` (8, run the divider once for the
row scale `r`/`q`), and
`APPLY` (16, scale and store the strip using the held scalar). The per-row
order is `RESET → [C-load + ACCUM]×strips → COMPUTE →
[C-load + (ACCUM_SE)]* → [C-load + APPLY + store]×strips` (§4.3).

The vector pipe's restoring divider runs a fixed `VEC_DIV_STEPS = 54` steps
(RmsNorm dividend `n·2^40`, which needs all 54 bits for `n < 2^14`; the
L2Norm dividend `2^40` fits with room to spare), the integer square root a
fixed `VEC_ISQ_STEPS = 32`, and the Softmax-only divider a fixed
`VEC_SMX_DIV_STEPS = 33` (`q = ⌊(2^32 + se/2)/se⌋ ≤ 2^32`).

The compiler emits uops; `k4core-arch`'s uop sequencer consumes the same words.

### 2.4 RNG — `ir::rng`

`XorShift64 { seed }`: `x ^= x<<13; x ^= x>>7; x ^= x<<17`.
Sampling: `int8() = (next() % 255) as i64 - 127`;
`ternary() = (next() % 3) as i64 - 1`; `int4() = (next() % 15) as i64 - 7`.
Per-matmul weight seed = `model.seed ^ (0x9E3779B97F4A7C15 * op_index)`.
The golden and the CLI both draw weights/inputs from this — never invent data.

---

## 3. `k4core-hdl` — hardware DAG kernel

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

### 3.2 Builder API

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
- Combinational nodes: `assign <name> = <expr>;` — all nets are plain
  `logic` (two's-complement); signed ops emit a `$signed()` cast on the
  operands: `$signed(a) * $signed(b)`, `$signed(a) < $signed(b)`, and
  `$signed(a) >>> b`. The cast is what makes `Op::Ashr` correct: in
  SystemVerilog the fill of a shift follows the *signedness of the left
  operand*, so a bare `logic` net shifted with `>>>` zero-fills and
  corrupts every negative value (the DAG's `shift_arith` sign-fills).
- `Reg`: `always_ff @(posedge clk or negedge rst_n) begin if (!rst_n) q <= RST;
  else if (EN) q <= D; end`.
- `Sram1Rw` / `StreamFifo` emit as *behavioral* parameterized modules
  (`k4core_sram_1rw`, `k4core_stream_fifo`) with MBIST hooks and reset, as
  specified in 3.1.
- `Instance`: plain instantiation with named connections; connection widths are
  checked at build time.
- Header comment per file: generator version, module, port table, DAG node map.
- Emitted RTL must pass `verilator --lint-only -Wall --sv` (explicit widths,
  no latches, registered outputs, no unused internal signals). A driven net
  whose bits are only partially or entirely unread (wide arithmetic
  intermediates whose low bits the design never consumes, `reconnect`
  placeholder constants, structurally wide interface fields) gets a targeted
  `/* verilator lint_off UNUSEDSIGNAL|UNUSEDPARAM */` around its declaration —
  the emitter computes the exact union of referenced bit ranges per net.

### 3.4 Backend B — `CycleSim`

Evaluates the *same* DAG cycle-by-cycle in pure Rust. The DAG is compiled
once at construction into a flat *compiled plan*: `Copy` instructions per
instance over a preallocated arena, with every signal read pre-resolved to
an arena slot. Register state, SRAM `rdata`, and FIFO outputs are mirrored
into the arena at the start of each settle, so the hot path only walks flat
instruction slices and precomputed edge metadata — `step()` performs no heap
allocation.

Protocol (one `step()` = one rising clock edge):

1. **Combinational settle** — mirror state into the arena, then walk the
   instance DAG in topological node order (children first, via compiled
   instance instructions that drive the child's input slots). Source reads
   are uniform arena reads: primary inputs (written directly into their
   arena slots), child instance outputs (the child's *current* register
   values — registered boundaries), `Reg` state, SRAM `rdata` registers,
   FIFO handshake outputs, combinational ROM lookups, and zero-latency
   SRAM reads.
2. **Async reset** — where `rst_n` is low, Regs take their reset value,
   FIFOs empty, and SRAM `rdata` clears; if any instance entered reset the
   combinational network re-settles (mirrors the `negedge rst_n`
   sensitivity in the RTL).
3. **Clock edge** — two-phase plan/apply over the frozen arena: all edge
   actions (`Reg` latches with `reset` winning while `rst_n == 0`, SRAM
   writes and 1-cycle reads, FIFO push/pop per the valid/ready handshake)
   are resolved from the pre-edge state first, then applied — register
   updates stay atomic across nodes and instances exactly like the
   concurrent `always_ff` evaluation they model.

`CycleSim::output(name)` returns the top's registered output values (stable
between edges) — the same values a Verilator testbench samples after the
positive edge. This convention is what makes the co-sim equivalence test
well-defined. Outputs resolve through precomputed state regions.

State is word-chunked (`Vec<u64>`) and updated in place; `step()` performs
no allocation on the hot path (the harness's per-cycle `output()` calls
allocate `Word`s, as the public API requires).

**JIT backend (feature `jit`, default-on).** `k4core-hdl` can additionally
compile the *same* settle + edge hot paths to native code with Cranelift, for
a Verilator-comparable runtime. A `CycleSim` runs on a `SimBackend`: `Auto`
(the default) uses the JIT when the feature is compiled in, the host is
supported, and the JIT compile succeeds — otherwise it falls back to the
interpreter silently; `Jit` forces the JIT (a build failure is an error);
`Interp` forces the interpreter. `K4CORE_SIM_BACKEND=jit|interp|auto`
overrides the choice, and `CycleSim::backend` / `backend_name` report which
backend actually ran (`k4core verify`/`serve` print it). Shapes the JIT does not inline
— multi-chunk multiplies, wide compares, degenerate slices — route
per-instruction to the interpreter through an FFI trampoline, so results stay
bit-identical to the interpreter by construction (the differential test drives
both in lockstep). The compiled code addresses simulator state through raw
pointers, so a `CycleSim` with the JIT active is `!Send`/`!Sync`.

---

## 4. `k4core-arch` — the NPU

Built by `build_npu(ctx, &HwConfig, uop_count)` into a single `Context` whose
top module is `npu_top`. All of it is plain `k4core-hdl` DAG.

### 4.1 Dataflow (wire-systolic, K-streaming, double-buffered)

For tile `(m_t, n_t, k_t)` with `m_t <= pe_rows`, `n_t <= pe_cols`,
`k_t <= pe_rows` (there is one A-slice per `k`, so `k` cannot exceed the
row/slice count):

- **A is stored transposed.** A-tile `A[m_t × k_t]` (Int8) lives in the
  **A-bank**: `pe_rows` slices, slice `k` holds column `k` of A (row `i` =
  `A[i][k]`, depth `a_slice_depth`). At stream cycle `c`, slice `k` is read at
  row `c-k`, giving `A[c-k][k]`, which feeds row `c-k`; equivalently row `i`
  presents `A[i][c-i]` at cycle `c`. So the token `A[i][k]` enters the left
  edge of row `i` at cycle `i+k` and streams right (A feeds left-to-right).
- **B lives in the W-bank**: `pe_cols` slices, slice `s` = logical weight
  column `s` (row `k` = `W[k][s]`, depth `w_slice_depth`). The B token
  `W[k][s]` enters the top edge of the physical column that computes logical
  column `s` (see §4.1 spares) at cycle `pos + k` and streams down (B feeds
  top-to-bottom).
- **C-tile `C[m_t × n_t]` (Int32)** lives in the **C-bank**: `pe_cols` slices,
  slice `j` = C column `j` (row `i` = `C[i][j]`, depth `c_slice_depth`).
- **PE** (`pe_int8` / `pe_int4` / `pe_ternary`): `acc_q <= acc_q + a*b`
  (Int8/Int4 signed MAC; Ternary `acc += mux(w==0 ? 0 : w>0 ? a : -a)`, no
  multiplier). `a` passes one stage **right** (along the row), `b` one stage
  **down** (down the column). With the feed above, PE `(row i, phys col jp)`
  meets `A[i][k]` and `W[k][·]` at cycle `c = i + jp + k` — the classical
  K-streaming alignment — so `C[i][jp] = Σ_k A[i][k]·W[k][colinv[jp]]`.
  `defect_inj` (test hook) force-holds a PE's accumulator at 0 (stuck-at-0);
  the pass-throughs are unaffected, so one defective PE zeros only its own
  output cell.
- **Staggered wake-up**: a per-row enable `en[i] = st_stream & (c >= i)` wakes
  each row once its first A token has entered — power-spiking mitigation. It
  gates accumulator updates (and the `mac_count`).
- **Drain**: after the stream, a row counter `a_d` walks the rows; each cycle
  the `cols` physical-column accs of row `a_d` are selected, mapped to logical
  columns by `colinv` (§4.1 spares), packed into `c_fifo`, and a
  read-modify-write adder writes the C-bank (`zero_acc` overwrites instead of
  accumulating for the first tile). The uop's C row offset
  (`row_off_c`, the `m_off` slot, §2.3) latches at launch and shifts the RMW
  read and write together (`a_d + row_off_c`), so the drain serves a C
  tenant at a bank row offset; pre-existing schedules carry 0.
- **Cycle count** (used identically by DSE and the array FSM). The stream
  sweeps the **full physical width `pcols`** (not just `n_t`), because a
  harvested spare sits at a physical position ≥ `cols` and its A/B tokens must
  still propagate the full distance:

```
tile_cycles(k_t, m_t) = (k_t + m_t + pcols - 2)     # stream (fills the full width)
                       + (m_t + 1)                  # drain + RMW pipeline
                       = k_t + 2*m_t + pcols - 1
```

- **Spare columns & the harvest map**: `spare_pe_cols` physical columns beyond
  `pe_cols` exist in the array (`pcols = pe_cols + spare_pe_cols`). The core
  receives `colinv[jp]` — the logical column that physical column `jp`
  computes, or `NONE (= pcols)` when `jp` is idle. Its inverse, `col_map[s]`
  (the physical position for logical column `s`), is derived in the core and is
  the single source of truth for three things that must agree: (a) the B-feed
  read address and live window for slice `s` are timed for `col_map[s]` (so a
  spare's B stream lands on the same systolic diagonal as its A stream),
  (b) the drain maps `C[i][s]` from `PE(i, col_map[s]).acc`, and (c) the
  `mac_count` only credits assigned (`colinv[jp] < cols`) non-defective PEs.

### 4.2 Banks & DMA

- W/A/C are **double-buffered**: banks `W0/W1`, `A0/A1`, `C0/C1`
  (independent slice arrays; the array feed and the vector pipe select a bank
  pair via the uop `dst`/`src` fields). The A and W feeds are **zero-latency
  combinational SRAM reads** (`rdata_comb`) addressed by the stream counter
  (§4.1) — no A/W feed FIFOs. The only array FIFO is `c_fifo` (drain), a
  `StreamFifo` of depth `fifo_depth` and width `cols*32`, between the PE acc
  select and the C-bank RMW writer.
- **DMA engine** (in the core): burst FSM, `dma_bus_bits/8` bytes per beat,
  4-byte-aligned offchip addresses. Offchip interface (simulated by the
  harness; in RTL it is the SoC-side slave port):

```
out: dma_req_valid, dma_req_addr[31:0], dma_req_we, dma_req_data[dma_bus_bits-1:0],
     dma_req_be[dma_bus_bits/8-1:0]   # store byte enables (gate the zero pad)
in:  dma_rdata[dma_bus_bits-1:0]      # 1-cycle read latency
```

  Every uop is a **strided, width-limited 2-D transfer**: `rows`
  (`m_off`) rows, each `cols` (`n_off`) elements (bytes for A/W loads and
  A stores, 32-bit words for C loads and C stores), at an off-chip row pitch of
  `stride` bytes (the `dma_stride` signal, latched at launch). `stride ==
  0` selects the natural contiguous layout (loads: the raw row width,
  `cols` bytes; stores: the beat-aligned row width `chm·bbytes`, since a
  store writes full zero-padded beats); a nonzero `stride` strides a wider
  region (a sub-tile load/store, §5.2). Off-chip sub-row `r` starts at
  `ext_addr + r·stride`; a beat may run past the sub-row end — on a load
  the over-read bytes are discarded at the row boundary (the `d_bcnt`
  flush), on a store the tail is zero-padded AND byte-disabled (`dma_req_be`
  enables exactly the row's data bytes: `byte_g < cols` for an A store,
  `byte_g < 4·cols` for a C store) so the pad never commits off-chip; a
  strided sub-store's beat may therefore overrun the sub-row without
  clobbering adjacent live region bytes — so a beat boundary need not
  coincide with the row pitch.

  **Bank-side row offset (tenant co-location, §5.2).** A DMA uop may carry
  a row offset for its bank family (the `k_t` slot, §2.3; family chosen by
  the transfer's dst/load or src/store bank). The row counter `d_row`
  stays the **0-based off-chip transfer index** (off-chip address
  `ext_addr + d_row·stride`, `row_valid = d_row < rows`); the offset
  latches at launch and applies only to the bank-side SRAM address
  (`d_brow = d_row + rowoff` — the A write/read rows, the C store read,
  the C-load write, the W write row), so a co-located tenant transfers
  to/from its natural off-chip rows.

  - **Load** (A/W): a byte-stream shift register de-packs beats into the
    per-slice write ports (sub-row `r` = the bytes
    `[r·stride, r·stride+cols)`); a 1-cycle `rwait` absorbs the read
    latency. The same engine covers A sub-tiles (`rows=m_t'`, `cols=k_t'`),
    W sub-tiles (`rows=k_t'`, `cols=n_t'`), and full-region re-load loads
    (`cols = region stride`, the extra slot-padding bytes land in bank
    slices the consumer never reads — A-bank writes are one-hot masked to
    the slice count, W writes gated to `cols`). A W load additionally
    carries the source **packing mode** in the uop's `flags[1:0]`
    (`DMA_PACK_INT8`/`INT4`/`TERNARY` = 0/1/2, `ir::microcode`): `cols`
    stays the *logical* element count, the row is
    `ceil(cols / E)` packed bytes (`E` = 1/2/4 elements per byte), and the
    unpacker sign-extends element (k mod E) of the incoming byte
    (k / E) to the array's weight width into beat slot k — mode 0 is the
    raw Int8 byte stream (byte-identical to the legacy path), mode 1
    sign-extends nibbles (Int4), mode 2 sign-extends 2-bit crumbs (the
    undefined Ternary code 0b10 decodes like any non-0/1 code, to -1).
    The ragged row's trailing sub-byte padding elements land in slices
    whose W write-enable (`jp < d_cols`) is gated off. The scheduler only
    emits a nonzero mode on a W-bank load (`Schedule::verify` rejects it
    elsewhere and on any store), and the packed source width must fit the
    array's weight width (an Int4/Ternary stream loads into an Int8/Int4
    array; a wider source would overflow the W slices). A W load's
    off-chip address is byte-granular (a packed row stride and a
    sub-tile's column byte offset are not multiples of 4), so the
    microcode 4-byte `ext_addr` alignment rule exempts W-bank loads only.
  - **Load** (C): the byte stream is gathered into 32-bit words: a word
    accumulator shifts in one stream byte per cycle (little-endian: stream
    byte 0 lands in the word's low byte) and the word writes its C-bank
    slice when the byte index reaches 3 mod 4. `cols` is the **word**
    count (row length `cols·4` bytes, one write per row word); the
    row-stride select is `cols·4` bytes, and rows start and end on word
    boundaries, so no re-alignment is needed between rows. This is the
    strip-staging path: the scheduler C-loads `(m_s, n_s)` CSlot sub-tiles
    into the bank at (0,0) before the op that consumes them (§5.2).
  - **Store** (C): width-limited to the uop `cols` words per row —
    `chm = ceil(cols·32 / dma_bus_bits)` 32-bit words per beat, streamed
    over `chm` chunks per row; bytes beyond `cols` in the last chunk are
    zero-padded and byte-disabled.
  - **Store** (A): mirrors the C store, width-limited to `cols` bytes per
    row — `chm_a = ceil(cols·8 / dma_bus_bits)` beats per row; the row
    bytes occupy the first `cols` bytes of the slot, zero-padded to the
    beat width (the slot pitch is beat-aligned, §5.2); the pad bytes are
    byte-disabled, so a sub-row store (columns inside a wider row) never
    clobbers the row's live bytes beyond the sub-row.

### 4.3 Vector post pipe

`vector_lanes` lanes of 32-bit data, fed from C-bank slice reads (one region
row = `n` values per cycle, chunked by `lanes`). Ops per `ir::fp` semantics,
one op per uop (`ScaleShift`/`SiLU`/`RmsNorm`/`L2Norm`/`Softmax`/
`Transpose`/`SwiGLU`/`Extend`/`Relu2`/`RoPE`/`Add`/`Sub`/`Scale`/`Conv1D`):

- **LUTs**: a 12-bit **EXP ROM** (natural-exponential table for `Softmax`,
  indexed by the reduced exponent/mantissa), a 16-bit **SILU ROM**, a
  16-bit **SIN ROM** (Q1.14 sine over the 1024-step full circle, §2.2) and
  a 34-bit × 512-entry **FREQ ROM** (the RoPE pair frequencies, one 64-entry
  block per head-dimension class, §2.2). All are `Rom` nodes
  (combinational, registered at the pipe boundary).
- **Per-row restoring division and integer `isqrt`** run as their own pipe
  states (`DIV`, `ISQ`); the golden mirrors them exactly. The divider is a
  fixed **54-bit** restoring divider (`VEC_DIV_STEPS = 54` steps) wide enough
  for the RmsNorm dividend `n·2^40` at `n < 2^14` and the L2Norm dividend
  `2^40`; the `isqrt` runs a fixed `VEC_ISQ_STEPS = 32`. `Softmax` skips
  the `isqrt` entirely (its row scale is
  the reciprocal `q = ⌊(2^32 + se/2)/se⌋`, a `VEC_SMX_DIV_STEPS = 33`-step
  division — the legacy dead `isqrt` pass was removed).
- `RmsNorm`/`L2Norm` (2 passes: SS-accumulate → scale) and `Softmax`
  (3 passes: max → exp/sum → normalize) read the **32-bit** C region. A
  **wide** region
  (`n > pe_cols`) runs the per-row multi-strip protocol below instead of the
  single-shot passes. `Transpose` (m×n → n×m, one output write per cycle),
  `SwiGLU` (reads gate + up bank, one pass), and `Extend` (reads the `src`
  A-bank byte, writes the `dst` C-bank word, no math) are single-pass.
  `Relu2` (in place on C: square the Int8 value of the C word, shift
  round-half-up, clamp), `Add` (two A banks: `y = clamp8(in1 + in2)`
  in place on the `dst` bank), `Sub` (the Add mirror: `y = clamp8(in1 − in2)`,
  same banks), and `Scale` (in place on C: `y = clamp8(x·u >> 7)`, the
  factor `u` latched from the uop's `scale_u` slot) are single-pass
  element-wise lanes.
- **`Conv1D`** (in place on C, `K` taps ∈ 1..=4): depthwise causal
  over the m (row) axis, `y[m][c] = clamp8(Σ_{j<K} w[j][c]·x[m−j][c])`,
  zero-padded below row 0. The `K×n` Int8 weight region is pre-loaded by
  the scheduler into the **A bank mirrored on the src C bank** (C0 ↔ A0,
  C1 ↔ A1); the launch enters a K-cycle **V_WL** preamble (tap 0 read at
  launch, then one A read per V_WL cycle) that captures the K weight rows
  into the per-tap weight latches, then the pipe sweeps the m rows
  depthwise through a K−1 delay-line shift register per lane (the
  tap-`j` line holds the `j`-th most recent row; taps `t >= K` and the
  sub-row-0 reads are masked to 0 — the zero pad). In place is legal for
  every `K`: each row's C read latches before the previous row's C write,
  so the zero-pad reads below row 0 are real SRAM reads, not hazards.
- **`RoPE` is in place on the A bank and single-shot only** (`src == dst`):
  one (m, n) strip per uop, with `n = d_h` (the head dimension) and the
  region at bank column 0 — the pipe's A read has no column offset, so a
  head sub-view at a nonzero column is strip-loaded to column 0 first
  (the scheduler's load/rotate/store path, §5.2). The lane `j` (the A-row
  column, 0..n) rotates pair `j/2` of the row at position = the A-row row
  `+ pos_offset` (16-bit); lanes `j >= rope_dim` pass their byte through
  (partial RoPE). The per-lane angle index rebuilds the 50-bit `pos·F`
  product without a wide multiplier: `F = F_hi·2^16 + F_lo` from the FREQ
  ROM, `P_hi = pos·F_hi` (< 2^34) and `P_lo = pos·F_lo` (< 2^32) are
  16-bit-wide products, and `a = ((P_hi + (P_lo >> 16)) >> 10) & 1023` —
  the disjoint bit ranges make the shift exact. Lane `j` then computes
  `xj·c ± partner·s` (odd lanes take partner `j−1` and add, even lanes
  partner `j+1` and subtract), `+ 2^13`, `>> 14`, `clamp8` (§2.2).
- **Row offsets (tenant co-location, §5.2).** The pipe's row counter
  `v_row` walks 0..m; every bank address gets the uop's tenant row offset
  latched at launch: the dst A bank reads/writes at `v_row + row_off_a`
  (and, for Add, its `in1` from the src A bank at `v_row + row_off_asrc`),
  the C banks at `row + row_off_c` (reads and writes, including the
  transpose write). The row-0 read latches **on the launch edge itself**
  (the banks' zero-latency `rdata_comb` is captured in the same edge that
  loads the offset registers), so the launch-cycle addresses mux the
  *inputs* in (`row_off_a`/`row_off_asrc`/`row_off_c` are launch-muxed
  exactly like `dst_now`/`src_now`); every later row, read after the edge,
  takes the settled registers — a stale offset from the previous vec uop
  would misplace only row 0's read. Conv1D's dst is a C bank, so both A
  banks take the src offset — the mirrored A bank serves the weight rows
  at `tap + row_off_asrc` during the V_WL preamble (the non-mirrored bank's
  read data is ignored). RoPE launches carry 0 — the sequencer forces
  every row offset to 0 on RoPE uops (their `w1`/`w5` slots are the FREQ
  class / `rope_dim` / `pos`), so an in-bank RoPE requires a row-0
  tenant.

**Wide multi-strip row reduction (doc §2.3 flags).** When `n > pe_cols` a row
does not fit one C-bank row, so the pipe processes it per row (`m = 1` uops),
C-loading each `n_s`-wide strip (strip width `pe_cols` for `RmsNorm`/`L2Norm`,
`min(pe_cols, pe_rows)` for `Softmax` — the A write has no column offset), with
the row scalar state (sum of squares / row max / exp sum) held in pipe
registers across the strip uops:

- `RmsNorm`: `RESET → [C-load + ACCUM]×strips → COMPUTE →
  [C-load + APPLY + C-store]×strips`. `ACCUM` folds `ss += Σx²` across strips;
  `COMPUTE` runs the 54-step division + 32-step `isqrt` once for the row scale
  `r = isqrt(n·2^40 / max(ss, n))`; `APPLY` scales and stores each strip.
- `L2Norm`: the same protocol with the constant COMPUTE dividend `2^40`
  (row scale `r = isqrt(2^40 / max(ss, 1))`, §2.2).
- `Softmax`: `RESET → [C-load + ACCUM]×strips → [C-load + ACCUM_SE]×strips →
  COMPUTE → [C-load + APPLY + A-store]×strips`. `ACCUM` folds the row max,
  `ACCUM_SE` folds `se += Σexp(mx − x)`, `COMPUTE` runs the 33-step division
  once for `q`; `APPLY` normalizes and stores each strip.

The row scalar is latched (not recomputed) between strips, so the full-row
`ss`/`mx`/`se` are exact and the golden (`rmsnorm_row`/`softmax_row`) agrees
bit-for-bit. A wide `C` output is staged by the per-strip stores — the
scheduler marks it stored and skips the `finalize` full-region C-store (a C
bank row is only `pe_cols` words wide; a wider store would read zeros).

**Tile-fit rules enforced by the compiler (doc §5.2):** the *elementwise*
ops (`ScaleShift`, `SiLU`, `SwiGLU`, `Extend`, `Add`, `Sub`, `Scale`)
**strip-schedule** — the scheduler splits the region into `(m_s, n_s)`
strips at bank (0,0) with
`n_s = min(n, pe_cols, pe_rows for the A side)` and C-loads (or A-loads)
each strip, so they fit **any** region width. `Conv1D` is **single-shot**
when `n <= pe_cols && n <= pe_rows` (x resident at row 0 of the src C
bank, weights at row 0 of the mirrored A bank) and **strip-schedules**
otherwise (per `n_s`-wide strip: A-load the strip's K weight rows,
C-load the x strip, run in place, C-store the strip; the m rows always
fit one C sweep). The row-reduction ops
(`RmsNorm`, `L2Norm`, `Softmax`) likewise fit **any** region width: `n <=
pe_cols` runs the single-shot passes above, and `n > pe_cols` runs the wide
multi-strip protocol — their only extra bounds are the 54-bit dividend
(`RmsNorm`: `n < 2^14`; `L2Norm` mirrors the bound) and non-degenerate bank
geometry. `Softmax` rejects the one
unexpressible case `pe_rows < n <= pe_cols` (the C input stays bank-only with
no region to strip-load, and the A write has no column offset). `Transpose`
reads/writes whole bank rows and keeps the bank-width bounds. `n <= lanes`
chunks the elementwise ops. `RoPE` is single-shot (no strips): the whole
(m, d_h) region is one pass, so `n = d_h <= pe_rows` (the A row width) and
`m <= a_depth`; a head sub-view never exceeds a bank row.

**Cycle counts (DSE + sim agree):** `ScaleShift/SiLU/SwiGLU/Extend/Relu2/
Add/Sub/Scale: ceil(n/lanes) * m`; `RoPE: ceil(n/lanes) * m` (one pass, the
lane math is per-cycle); `Conv1D: ceil(n/lanes) * m + K` (the K weight-load
preamble cycles, launch edge excluded as for the element-wise ops, + the m
chunk passes); `RmsNorm`/`L2Norm: 2*ceil(n/lanes)*m + m*(54+32)` (two chunk
passes + the 54-step division + the 32-step `isqrt`; a wide region uses
`ceil(n/pe_cols)` strips per pass); `Softmax: 3*ceil(n/lanes)*m + m*33`
(three chunk passes + the 33-step division; a wide region uses
`ceil(n/min(pe_cols,pe_rows))` strips per pass); `Transpose: m*n`.

### 4.4 Uop sequencer

`uop_rom` (`Sram1Rw`, `rom_depth >= 2` × 192b, boot-loaded via the
`uop_load_*` ports, one 192-bit word per uop), a PC register, and decode +
issue logic. The FSM is `S_IDLE / S_FETCH / S_WAIT / S_HALT`. Each uop takes
**two cycles** (a `FETCH` to present the decoded fields, a `WAIT` while its
unit(s) run). A uop is *launched* (fire-and-forget) when every unit it touches
is idle and its per-unit "need" is satisfied; the PC advances on launch. A
`NOP` launches unconditionally (need = 0) and is the filler between real uops.

- **Per-bank busy/mask atomicity (core contract).** Each unit's `(busy, mask)`
  pair flips at the *same* register edge: the launch edge latches the mask from
  the launch-time input bank field and holds it while `busy`. The mask is the
  set of banks the unit occupies:
  `load = 1<<dst`, `store = 1<<src`, `compute = {dst-4, dst-2, dst}` (W, A, C),
  `vec = {dst, src}`, `self_test`/`harvest = all six`, `nop`/`halt = 0`.
  The sequencer serializes units that share any bank, which is what produces
  **double-buffered overlap** (a DMA into bank B while the array computes from
  bank A) while forbidding a second compute on the same banks.
- **`HALT`** is a *registered level* (sticky). `S_HALT` is entered only from
  `S_IDLE`, and only when **every** unit (array, DMA, vector, self-test) is
  idle; once entered it is sticky and drives the `halt` output. A ROM
  exhaustion with the PC past the last valid uop also halts, gated by
  `ge_idle = pc_ge & halt_idle` (the launch path requires the PC to be in
  range, so this is the only way to observe a past-end PC).
- **Self-test entry hole.** The self-test's `st_go`/`st_mode` are one-cycle
  pulses from the sequencer but the self-test only becomes non-idle two edges
  later (pulse → entry → non-idle), so `st_busy` lags the launch. The
  sequencer tracks this with `st_pending_q` (set when it issues `st_go`,
  cleared when `st_busy` rises) and treats the self-test as busy while
  `st_pending_q | st_busy`, closing the hole where a following uop could launch
  into the not-yet-busy self-test.
 - **Hardware loop frames (`LOOP_BEGIN`/`LOOP_END`, op 8/9).** Compact uops
   that roll a repetitive body so a 3D-tiled program fits a small uop ROM.
   `LOOP_BEGIN` (`len` = trip count, `ext_addr` = per-iteration byte `delta`)
   pushes a frame `(start_pc, remaining, iter, delta)`; a `LOOP_END` with more
   than one iteration remaining decrements `remaining`, bumps `iter`, and
   back-jumps the PC to the frame's body (`start_pc + 1`, the first body uop),
   so nested inner `LOOP_BEGIN`s re-arm naturally on each outer pass; the
   final `LOOP_END` pops. Up to `LOOP_DEPTH = 3` nested frames. Every DMA
   launched while frames are active gets
   `ext_addr += Σ iter_f · delta_f` (low 32 bits, over all active frames), so
   a body can sweep the rows/strips of a strided off-chip region without
   re-encoding the address. Loop uops launch like `NOP`s (no unit, no banks)
   and add zero cycles to the 2-cycle rhythm. A `LOOP_BEGIN` always pushes
   (the PC never re-visits an active begin — back-jumps land in the body), and
   the compiler never emits a zero-trip frame.

### 4.5 Self-test & harvest

The self-test FSM is
`IDLE → MB → MBF0 → PEL → PEW → PEC → IDLE` (mode 0, `SELF_TEST`) and
`IDLE → HARV → IDLE` (mode 1, `HARVEST`); it accepts `st_go` only from `IDLE`
and assumes the array is idle on entry (guaranteed by the sequencer bank masks,
which hold all six banks for the whole self-test).

- **MBIST (A/W/C in parallel).** Each bank's slices are swept row by row with a
  two-phase checkerboard: even rows `P = 0xAAAAAAAA`, odd rows `~P = 0x55555555`
  (the pattern is replicated across the full slice width). Four sub-phases per
  row, `r` held for 4 cycles: write `P(r)`, write `~P(r)`, read back and check.
  - **Readback latency (verified):** a `Sram1Rw` MBIST read shows during cycle
    `t` the word at `mem[raddr during t−2]` (pre-write at edge `t−2`) — the
    SRAM `rdata_q` plus the core's re-latch of `mb_*_q`. All checks are
    scheduled two edges after the corresponding write.
  - **Depth-constant width rule.** A slice's depth can be `2^ab_max` (one more
    than fits in `ab_max` bits), so every `r < depth` comparison uses an
    `ab_max+1`-bit constant and a zero-extended row register (`r_n2c`/`r0c` via
    `width_fit`); the flush/terminal checks (`r_last`) use the same widened
    constants and *hold* `r`/phase at `r_last`/`3` (no wrap) for the final
    `MBF0`/`PEL` read-backs.
  - A-bank mismatch is **fatal** (`selftest_fail`); W/C mismatches are
    per-physical-column (`defect_col[jp]`), identity-mapped pre-harvest.
- **PE test.** A single `k_t=1, m_t=rows, n_t=cols` compute with `zero_acc=1`
  and the feed **muxed to 1** (the `arr_pe_test` → `petest_q` latch). The 1 is
  substituted for the SRAM value *inside* the live-window gate, so each row/
  column sees a single in-window pulse (not a continuous 1, which would
  over-accumulate into a staircase); every PE therefore does exactly one MAC and
  the drained C-tile is all-ones. A per-column mismatch flags
  `defect_col[jp]`.
- **PEC (PE check read-back).** After the array drains, PEC reads each C row
  back through the C-bank combinational read port (`c_rd`), one row every two
  cycles (the en pulse and the 1-edge-later read data alternate), comparing
  against all-ones. **Entry-hole fix:** `arr_go` pulses in the first `PEW` cycle
  (registered from `st_pel`) but the core's array launch is itself registered,
  so `arr_idle` is still high in the launch cycle. `PEC` entry therefore
  requires `pe_latched` (set on the launch cycle, cleared on the last `PEC` row
  compare) in addition to `arr_idle`, or PEC would read C while the array is
  still streaming — same race family as the sequencer's `st_pending_q`.
- **`HARVEST`.** A one-cycle state: for each logical column `j`, if
  `defect_col` marks its current physical column and a spare is free, the
  harvested `colinv_q` maps `j` onto the first free spare (ascending), else
  identity; `NONE` for idle spares. `colinv_q` resets to identity and updates
  only on `HARVEST`; from the next compute the §4.1 B-feed timing, the drain
  map, and the `mac_count` all follow it.
- `defect_col` and `selftest_fail` are registered top outputs.
- `defect_inj[rows*pcols]` (bit `i*pcols+jp` sticks `PE(i, phys col jp)` at 0)
  is a documented test input, default 0; production binds it to 0.

### 4.6 `npu_top` ports

`npu_top` composes `npu_core` + `uop_seq` + `selftest`. The core's
array-control inputs are **muxed by the self-test's `arr_go`** between the two
mutually-exclusive launchers (the sequencer's compute launch and the self-test's
PE-test launch): `arr_kt/mt/nt/zero/bank/pe_test` select the active launcher's
values, and `arr_go = seq.arr_go | st.arr_go`. The sibling graph has two
reference cycles (core↔sequencer: launch pulses vs. registered busy/mask;
sequencer↔self-test: `st_go`/`st_mode` vs. `st_busy`), so instances are built
with placeholder constants and patched with `reconnect` once their drivers
exist.

```
clk, rst_n
dma_req_valid, dma_req_addr[31:0], dma_req_we, dma_req_data[bus-1:0],
dma_req_be[bus/8-1:0]                                                (out)
dma_rdata[bus-1:0]                                                    (in)
uop_load_valid, uop_load_addr, uop_load_data[191:0]                  (in, boot)
start                                                                (in, pulse)
halt, array_busy, dma_busy, vec_busy, selftest_fail                  (out)
defect_col[pcols-1:0], uop_pc[31:0], mac_count[39:0], sram_count[39:0] (out)
defect_inj[rows*pcols-1:0]                                           (in, test hook)
```

### 4.7 `Harness` (Rust, used by CLI + tests)

Implements the offchip side: an ext memory `Vec<u8>`, the 1-cycle `dma_rdata`
feedback, uop boot load, start pulse, `defect_inj` injection, and runs
`CycleSim` to `halt`. Returns `SimStats { cycles, array_cycles, dma_bytes,
sram_accesses, macs }` for utilization/TOPS/W reporting.

---

## 5. `k4core-compiler`

### 5.1 Lowering — `ModelGraph -> Program`

```rust
pub enum Domain { A8 /*Int8 A-bank bytes*/, C /*8/16/32-bit values in 32-bit
                       C words*/, W /*RNG-drawn weights*/ }
pub struct Tensor { id, name, rows, cols, bits /*8|16|32*/, domain }
pub enum PrimOp {
    MatMul { a, b, c, m, n, k, a_off, b_off, c_off, weight: Precision },
    Vec { kind: VecKind, in1, in2, out, m, n, off1, off2, off_out,
          shift, in1_bits, in2_bits, out_bits, pos },
    Loop { count: u32, streams: Vec<u32>, body: Vec<PrimOp> },
}
pub struct Program { model: String, seed: u64, tensors: Vec<Tensor>,
                     ops: Vec<PrimOp>, input: u32, output: u32 }
```

`Program` is the **single semantic source**: the golden interpreter, the
offchip plan, and the uop scheduler all walk the same op list, so they
cannot disagree about the dataflow. Every data movement is an op in the
list — `Extend`, `ScaleShift`, `Transpose` are explicit, and the scheduler
emits them 1:1 (it adds only *placement*: bank choice, DMA, A-store
evictions). In-place ops use `out == in1`. Lowerings:

- `MatMul{m,n,k}` -> `ensure_a8(cur)` + one `MatMul` (A8 × W -> Int32 C).
  `ensure_a8` moves a C producer into the A-bank byte domain: an Int32
  C region gets the quantizing `ScaleShift(shift_to_bits(k', 8))`
  (k' = the producer matmul's depth), an Int8-in-C region gets
  `ScaleShift(shift=0)` (the Int8 clamp — the identity for in-range
  values).
- `RmsNorm{m,n}` / `L2Norm{m,n}` -> **in-place** `Vec RmsNorm` / `Vec
  L2Norm` on an Int8-in-C region (`ensure_int8_c` inserts an `Extend` for an
  A8 producer, `ScaleShift` + `Extend` for an Int32 producer); the pipe
  latches each row before overwriting it.
- `Softmax{m,n}` -> `Vec Softmax(shift=14)` reading the **Int32 C row
  directly** (no pre-scale op) and writing Int8 bytes straight into the
  A bank.
- `SwiGLU{m,n}` (k2 = 2n) -> 7 ops: `G32 = X·Wg` (m×n×k2),
  `ScaleShift(G32, shift_to_bits(k2,8))` -> Int8 `g8`, `Extend(g8)` ->
  Int16-in-C `g16`, `SiLU(g16)` in place, `U32 = X·Wu`,
  `ScaleShift(U32, shift_to_bits(k2,8))` -> Int8 `u8`,
  `SwiGLU(g16, u8)` -> Int8 (overwrites `u8`). There is **no Int16 matmul
  output**: the gate is quantized to Int8, sign-extended into a C word,
  and SiLU runs in Q10.2 on that word.
- `FusedAttention{m,d,heads,kv_heads?,rope_dim?}` (d_h = d/heads) -> a
  **two-pass, per-head** expansion. **Pass A** (per head `h`, no live Y):
  `Q_h = X·Wq[:, h·d_h..]`, `K_h = X·Wk[...]`, `V_h = X·Wv[...]` (each
  m×d_h, k=d; `b_off = h·d_h` selects the head's weight block), each
  followed by `ScaleShift(shift_to_bits(d,8))` -> Int8. **GQA**
  (`kv_heads < heads`): the K/V projections run **once per KV group**
  `kv_h = h / (heads / kv_heads)` (at the group's first head) and are
  shared by the group's `heads / kv_heads` query heads — the K/V weight
  blocks are `kv_heads·d_h` wide and head `h` reads column
  `kv_h·d_h + [0..d_h)`. **RoPE** (`rope_dim` set): right after its
  quantization, each `Q8_h` and each group's `K8` is rotated **in place**
  by a single-shot `Vec RoPE` (n = d_h, `off2 = rope_dim`, position = row,
  `pos_offset = 0` — doc §4.3). Then the K^T
  re-pack chain on the *quantized* K8 — `Extend` (A->C), `Transpose`
  (C->C), `ScaleShift(0)` (C->A) — producing the A8 tensor `ktr8`;
  `S_h = Q8_h·ktr8` (m×m×d_h; B is the A->W re-pack of `ktr8`);
  `Softmax(S_h, shift_to_bits(d_h,8))` -> Int8 `P8_h`;
  `O_h = P8_h·v8` (m×d_h×m; B is the A->W re-pack of `v8`);
  `ScaleShift(shift_to_bits(m,8))` -> Int8 `O8_h`. **Pass B** (per head):
  `Y += O8_h·Wo[:, h·d_h..]` into one **shared** Int32 C tensor `Y` (m×d):
  each head is its own (m, d, k=d_h) matmul over the HeadSliced `Wo`, and
  the scheduler zero-accumulates only the first head's write. A **wide** Y
  (d > pe_cols) is not a bank-wide row, so it gets a CSlot region: each
  head C-stores its `(m, n)` strips after computing, and heads after the
  first **C-load the running-sum strip before accumulating** (doc §4.2);
  a narrow Y accumulates in its C bank with zero C traffic. A final
  `ScaleShift(shift_to_bits(d,8))` quantizes `Y` to the Int8 `y8` output
  (strip-scheduled for wide d).
- `GatedDeltaNet{m,d,heads,weight,act}` (d_h = d/heads) -> a **two-pass,
  per-head** expansion around one hardware `Loop`. **Pass A** (per head
  `h`, single-shot, before the loop): `Q_h = X·Wq[:, h·d_h..]`,
  `K_h = X·Wk[...]`, `V_h = X·Wv[...]` (each m×d_h, k=d, `b_off = h·d_h`),
  each followed by `ScaleShift(shift_to_bits(d,8))` -> Int8 `q8`/`k8`/`v8`;
  the quantized key is L2-normalized **in place** (`Extend` A->C,
  `L2Norm` on the Int8-in-C region, `ScaleShift(0)` back to A) producing
  `k8n` (the normalized `k̂`, doc §2.2's row-wise `l2norm_row`). **The
  recurrence** is one `Loop { count: m, streams: [q8, k8n, v8, o8], body }`
  per head — an 11-op body (`m = d_h` rows, `n` per op):
  `p32 = S·k̂n` (d_h×1×d_h; the `c` output is fresh every iteration),
  `ScaleShift(p32, shift_to_bits(d_h,8))` -> `p8`,
  `Sub(v8 − p8)` -> `p8` in place (`p8 = −e`, the delta error),
  `corr32 = p8·k̂nᵀ` (d_h×d_h×**1** — a rank-1 outer product, the first
  k = 1 tile the array runs),
  `ScaleShift(corr32, shift_to_bits(1,8)=0)` -> `corr8`,
  `Add(corr8)` into `S` in place (`S ← S − e·k̂ᵀ`),
  `Extend(S)` -> Int32 `sc`, `Scale(sc, u)` in place (`S ← S ⊙ u/128`,
  the gated decay; `u` is one seeded Int8 draw per layer, `(g8+128)&0x7F` ∈
  [0,127], salt `2^32 + li` — never a matmul op index, so it cannot
  collide with a weight draw, doc §2.4),
  `ScaleShift(sc, 0)` back to A -> `S` (the decayed, quantized state,
  in place), `o32 = S·q8` (d_h×1×d_h), `ScaleShift(o32,
  shift_to_bits(d_h,8))` -> `o8` (the output stream, A-stored every
  iteration). The `d_h×d_h` Int8 state `S` is **unproduced** (the zero
  state): a body read of a tensor no op produces resolves to zero, and
  the scheduler one-time zero-loads the state region (doc §5.2). **Pass
  B** (per head): `Y += o8_h·Wo[:, h·d_h..]` into one shared Int32 C
  tensor `Y` (m×d, k=d_h) — the same protocol as FusedAttention pass B
  (the o8 regions are staged off-chip by the loop's per-iteration
  A-stores); a final `ScaleShift(shift_to_bits(d,8))` quantizes `Y` to
  the Int8 `y8` output. `PrimOp::Loop` stream semantics: each stream
  tensor is a `count × cols` A8 region whose row `t` is a flat `cols`-
  element slice, re-shaped by the consuming body op (a body `MatMul`
  operand re-shapes to `m·k`/`k·n`; a body `Vec` operand requires
  `m·n == cols`); a body `MatMul` `c` can never be a stream (the C write
  addresses bank (0,0) and cannot advance per iteration); a body `MatMul`
  with a non-stream `c` is fresh every iteration (zero-accumulation,
  doc §5.2). `Program::flatten_ops` (DFS pre-order: a `Loop` op, then its
  body, recursively) is the op-index basis for `golden::weight_draw`,
  `golden::fill_ext`, and `plan::weight_layout`, so matmuls nested in
  loop bodies get deterministic, reproducible seeds.
- `Relu2FFN{m,n,k}` (BitNet-style; in: m×k, out: m×k) -> 5 ops:
  `H32 = X·W_up` (m×n×k), `ScaleShift(shift_to_bits(k,8))` -> Int8 `h8`
  (in place on C), `Vec Relu2` in place on the same C region (the
  square/shift/clamp of §2.2), `ScaleShift(0)` (the Int8 clamp before the
  next matmul), `Y32 = h8·W_down` (m×k×n), and the final quantizing
  `ScaleShift(shift_to_bits(n,8))` -> the m×k `y8` output (the
  residual-friendly m×k shape).
- `RoPE{m,d,heads,rope_dim,pos_offset}` (standalone; in: m×d A8) -> per
  head `h`, one single-shot `Vec RoPE` on the head sub-view
  (n = d_h, `off1 = h·d_h`, `off2 = rope_dim`, `pos = pos_offset`;
  position = region row + pos_offset — doc §4.3).
- `ResidualSave{slot}` / `ResidualAdd{slot}` (slot-only, shape-
  preserving) -> the save resolves the running activation to the A-bank
  byte domain (`ensure_a8`) and pins it in the scheduler's slot table
  (no op); the add is a `Vec Add` (in place on the current activation,
  the saved tensor as in1). Slot existence and matching (m, n) are
  validated in `ModelGraph::validate`.

Scale shifts (`ir::fp::shift_to_bits`): a k-deep Int8×Int8 accumulator has
|acc| ≤ k·127², so `shift_to_bits(k, out) = clamp(ceil_log2(k·16129) + 1
− out, 0, 31)`. The uop `shift` field is 5 bits (0..=31), matching the
clamp, so the quantization shift always fits and a matmul's k is bounded
by the tile geometry below, not the shift field.

### 5.2 Plan & scheduler — `Program + HwConfig -> (TensorPlan, Schedule)`

**Offchip tensor plan** (`plan::build_plan`): contiguous, 4-byte-aligned
byte layout, regions assigned in tensor-id order (deterministic
addresses): the model input (`Dense`, row-major `stride = cols` bytes),
every weight (`Dense` for a single consumer, `HeadSliced` when several
matmuls consume head slices of it — FusedAttention: `heads` blocks of
`k × d_h` elements, block `b_off/off_step`), bit-packed at the consuming
matmul's weight precision (a weight row of `cols` elements is
`packed_row_bytes(cols, precision)` bytes — Int8 = 1 byte/element, Int4 =
2/byte, Ternary = 4/byte; a W tensor no matmul consumes — the Conv1D
weight rows — keeps the raw Int8 byte layout), every other A8 intermediate
(`ASlot`: one A-store row per region row; the row pitch is
`beat_pad(cols)` — the width-limited A-store writes `cols` data bytes plus
zero padding to the beat width), every wide C intermediate
(`cols > pe_cols`: the strips a narrow bank cannot hold bank-wide), and
the C-domain final output (`CSlot`: one
C-store row per region row; each row is split into **beat-aligned per
n-strip slots** — strip `i` (of `n_tiles = ceil(cols/n_t)`,
`n_t = min(cols, pe_cols)`) occupies `beat_pad(n_t·4)` bytes, the last
slot `beat_pad(last·4)`; the row pitch is the sum of the slots). The slot
padding bytes are never re-read as data. `Region::elem_off(cfg, r, c)`
resolves an element's byte offset for every layout (the e2e tests read
the staged output through it).

**Tiling** (`ir::tiling::matmul_tiles`, shared with the DSE): **all three
dimensions tile** — `m_t = min(m, pe_rows, a_depth, c_depth)`,
`n_t = min(n, pe_cols)`, `k_t = min(k, pe_rows, a_depth, w_depth)`, with
exact last tiles (no padding). The tile `(m_t×n_t×k_t)` fits one bank
pair, and the C bank accumulates over the k-tiles of each
`(m-tile, n-tile)` before the strip is stored (the scheduler's 3D loop
below). A **live** C output that has an off-chip region (the model output,
or a wide row: `cols > pe_cols`) **may** m/n-tile — the strips are
C-stored to the region and the strip-scheduled consumer C-loads them back
(doc §4.2); a live C **without** a region (narrow, bank-only) cannot
m/n-tile (nothing would re-stage a tiled one): `m > m_t` or `n > n_t`
with a regionless live dst is a hard error. Any C output's k may still
tile. The 5-bit `shift` field (0..=31)
matches the `shift_to_bits` clamp, so the quantization shift always fits.
`vec_fit` checks the vec ops the same way: the elementwise ops
(ScaleShift/SiLU/SwiGLU/Extend/Relu2/Add/Sub/Scale) **strip-schedule**
and fit any region width (the strip is at most `pe_cols`/`pe_rows` wide,
C-/A-loaded from the region). `Conv1D` fits `m <= c_depth` (the
per-column delay state is pipe-local, so the m rows must fit one C sweep)
and single-shots at `n <= min(pe_cols, pe_rows)` (the C read + the
mirrored-A-bank weight rows, one A slice per column), n-strips for
`n > pe_cols` (like the elementwise ops — the columns are independent),
and rejects the one unexpressible case `pe_rows < n <= pe_cols` (the
weights need one A slice per column and the bank-only C input cannot be
strip-loaded). The row-reduction ops (RmsNorm, L2Norm, Softmax) **also**
fit any region width: `n <= pe_cols` keeps the single-shot bank bounds (RmsNorm/
L2Norm C-read fit; Softmax C-read + A-write fit), and `n > pe_cols` runs the
wide multi-strip protocol (doc §4.3) — bounded only by the 54-bit dividend
(RmsNorm: `n < 2^14`; L2Norm mirrors the bound) and non-degenerate bank
geometry. Softmax rejects the one
unexpressible case `pe_rows < n <= pe_cols` (bank-only C input, no A column
offset). Transpose reads/writes whole bank rows and keeps the bank-width
bounds (the (n,m) output fits). `attention_fit` is the
FusedAttention-specific rule (doc §5.1's per-head lowering): it requires
an **Int8 array** (`weight_bits >= 8`) — the Int8 A->W re-pack operands
(K^T8/V8/O8) would be truncated into 4-/2-bit W slices on a narrower
array; the live-C
intermediates (Q/K/V32, S, P, O32) must fit one m/n tile each
(`m ≤ pe_rows` and `m ≤ pe_cols` for S/P, `d_h ≤ pe_cols` for QKV);
`d` is **unbounded** — the per-head Y matmuls (m, d, k=d_h) n/k-tile, and
a wide Y stages its strips in the CSlot region — and the quantized
A-stored regions (q8/k8/v8/o8, p8, ktr8) need `m ≤ pe_rows` and
`d_h ≤ min(pe_rows, a_depth, c_depth)`. The QKV reduction (`k=d`), the O
projection (`k=m`), and the Y projections (`k=d_h`) k-tile like any other
matmul.

**Scheduling** (`scheduler::schedule`): a sequential uop program — no
DMA/compute overlap is emitted (the hardware's bank-conflict masks still
guard every launch, so the emitted program is correct by construction).
Prefix: `SELF_TEST` + `HARVEST` (doc §9.3). Then, per Program op:

- *tenants & liveness* — the six banks hold tenants (A regions, W weights,
  C regions); `alive(t, i) = last_use(t) > i`. An **A bank is
  multi-tenant**: it may hold several row-tenants at once, each owning a
  disjoint row range `[row_off, row_off + rows)` within the A slice depth
  (a uop addressing the bank carries the tenant's row offset — §2.3); a
  typical layout is a residual slot co-located above a matmul's A
  operand. C and W banks hold a single tenant by construction (their
  traffic always works from bank row 0). Live C tenants never leave
  their C bank (at most 2 live C regions); dead C is silently
  overwritten; nonzero `a_off`/`c_off` are not expressible (the tile
  reads/writes bank address (0,0)) and are rejected. Evictions happen
  DURING op `i`, whose remaining operands may still read the evicted
  tenant (the B re-pack, a non-direct A-load): an A tenant is therefore
  evicted as dead only when `last_use(t) < i` (op `i`'s own use counts
  as live — it gets the lazy A-store instead of a bare clear).
- *compute pair* — `COMPUTE_TILE` with dst `C{0,1}` reads the **paired**
  `A{0,1}`/`W{0,1}` banks (pair 0 = W0/A0/C0, pair 1 = W1/A1/C1). Pair
  choice: (1) the dst C tenant's pair (accumulation pins it), (2) the
  pair whose A bank holds the A operand full (direct use), (3) pair 0,
  (4) pair 1, else bail.
- *A operand* — used directly from its A bank when the bank holds the
  full region **at bank row 0**, `m ≤ m_t`, **and** `k_tiles == 1` (the
  tile reads bank address (0,0), slices `0..k_t'` — a k-tiled A cannot be
  shared across k-tiles without a C-bank reload); otherwise the bank's
  row-0 window `[0, m_t)` is evicted *surgically* (only the tenants whose
  row range overlaps it; a co-located tenant above the window stays
  resident), the region is staged (A-stored from the tenant's row offset
  into its `ASlot` — the **lazy A-store**) and the A sub-tile is A-loaded
  per (m-tile, n-tile, k-tile) with a strided load (`cols = k_rows`,
  `stride = region stride`) at bank row 0.
- *B operand* — a weight W-loads its sub-tile per (n-tile, k-tile)
  (`rows = k_rows`, `cols = n_t'`, strided at `(k_off, n_off)` inside the
  block; HeadSliced: block `b_off/off_step`), at the weight tensor's own
  packing (`flags[1:0]`, §4.2 — the sub-tile's column byte offset is
  `col · weight_bits / 8`); an A8 B (the A->W re-pack,
  e.g. the attention `ktr8`/`v8`) is A-stored first, then W-loaded from
  its `ASlot` (row pitch = the beat-padded slot, `cols = n_t'` data
  bytes) as a raw Int8 byte stream (the re-pack operands are Int8 and
  must never truncate into 4-/2-bit W slices — `attention_fit` requires
  an Int8 array for FusedAttention for exactly this reason).
- *vec op* — an elementwise op with `n > pe_cols` (ScaleShift, SiLU,
  SwiGLU, Extend) strip-schedules over its staged region: per
  `(m_off, n_off)` strip (`m_s = min(m, c_depth[, a_depth])`,
  `n_s = min(n, pe_cols[, pe_rows for the A side])`) it C-loads (or
  A-loads) the strip into the bank at (0,0), runs the pipe over the
  strip, and strip-stores the result (A-store for an A8 output, C-store
  for a C output, in place to the same slot for SiLU). An op with
  `n <= pe_cols` runs bank-wide over its resident rows, addressing each
  bank's tenant at its row offset (the uop carries the per-bank offsets,
  §2.3); a new A dst tenant is placed by the tiers below. The strip
  paths always work at bank row 0 (their loads/stores are pinned there).
  Transpose is always bank-wide.
  The row-reduction ops (RmsNorm, L2Norm, Softmax) **also** fit any
  width: `n <= pe_cols` runs the single-shot bank-wide op, and `n > pe_cols`
  runs the **wide multi-strip protocol** (doc §4.3) — a per-row (`m = 1`)
  sequence of flag-mode uops, `RESET`, then `C-load + ACCUM` per strip
  (RmsNorm/L2Norm strip width `pe_cols`; Softmax
  `min(pe_cols, pe_rows)`), `COMPUTE` once (L2Norm with the constant `2^40`
  dividend), then `C-load + (ACCUM_SE) + (APPLY) + store` per strip. The
  per-row body is rolled into one hardware loop (`LOOP_BEGIN`/`LOOP_END`,
  doc §4.4) only when every DMA in the body shares the same byte `delta`
  (RmsNorm/L2Norm: always — one C stride; Softmax: only when the C and A
  regions share a row stride) and `m >= 2`; otherwise it is emitted per
  row, unrolled.
  `Relu2` is in place on C and follows the in-place SiLU shape (bank-wide
  when `n <= pe_cols`, strip C-load/in-place C-store otherwise). `Add`
  (two distinct A banks, in place on the `dst` bank) runs bank-wide when
  `n <= pe_cols` (the resident dst rows read their in1 from the other
  bank; each operand is addressed at its own tenant's row offset — `dst`
  at `row_off_a`, `in1` at `row_off_asrc` — and the sum overwrites the
  `dst` tenant's rows) and strip-schedules otherwise (per strip: A-load
  in2 into the dst bank, A-load in1 into the other bank, run the pipe,
  A-strip-store). If `in1`'s tenant sits in the `dst` bank it is
  re-loaded at the other bank's row 0 first (stage it, drop the dst-bank
  copy). `Sub` is the Add mirror (same banks, same bounds,
  `y = clamp8(in1 − in2)`). `Scale` is in place on C (like Relu2):
  bank-wide when `n <= pe_cols`, strip C-load/in-place C-store otherwise;
  the factor `u` rides the uop's `scale_u` slot.
  `Conv1D` (in place on C, `K` taps 1..=4) pins the `K×n` Int8 weight
  region (a W tensor) in the **A bank mirrored on the src C bank**
  (C0 ↔ A0, C1 ↔ A1): the V_WL preamble reads the weight rows out of
  that bank, so the tenant must sit at the mirrored bank's row 0
  (single-shot) or at the strip's row 0 (strip path). It is
  **single-shot** when `n <= pe_cols && n <= pe_rows` (x resident at row
  0 of the src C bank — the m rows fit one C sweep; the weights preload
  at row 0 of the mirrored A bank) and **strip-schedules** otherwise
  (per `n_s`-wide strip: A-load the strip's K weight rows into the
  mirrored A bank, C-load the x strip, run the pipe in place on the C
  bank, C-store the strip — the output region may be the x region
  itself, each strip's C write landing after the strip's last C read).
  In place is legal for every `K`. The mirrored-bank rule is
  two-sided: while the conv pipe runs, the core's `vec_mask_q` holds the
  mirrored A bank (a concurrently launched A-store would otherwise
  collide with the V_WL's weight reads through the `vec_a_rd > a_store`
  raddr priority); while the weights' A-load is still running, the
  sequencer's bank-conflict mask for the Conv1D uop includes that same
  A bank (its `need` mask ORs in the mirrored A bit), so the conv cannot
  launch before the weight load retires.
  `RoPE` is **single-shot** (doc §4.3): when the tensor's full region is a
  full tenant at bank **row 0** and column 0 (the RoPE uop forces its row
  offsets to 0 — its `w1`/`w5` slots carry the FREQ class / `rope_dim` /
  `pos`) **and the region is not staged yet**
  (`!ext_written` — the bank is then the sole authoritative copy; a staged
  region is canonical off-chip, and a full re-store after the in-bank
  mutation could clobber newer columns held by a *partial* tenant of the
  same tensor in the other bank), the uop runs in place in the bank with
  zero DMA. Gated off (partial tenant, or already staged), it goes through
  the strip path: stage the region, A-load the (m, d_h) sub-view to bank
  column 0, run the pipe, A-strip-store the sub-row.
  **Staging invariants:** a strip path stages its operand(s) *before*
  choosing/evicting a bank (an eviction of a bank holding the sole
  unstaged full tenant of an operand not needed later would drop the
  data; a staged full tenant evicts store-free), and an in-bank op that
  rewrites the *whole* dst row at region width (Add, Sub, SwiGLU) marks
  the region dirty (`ext_written = false`) so the next eviction or the
  finalize re-stores it.
- *3D tile loop & zero-acc* — for each `(m-tile, n-tile)` the k-tiles run
  as `A-load, W-load, COMPUTE_TILE` triples accumulating in the C bank
  (the A sub-tile is re-loaded per n-tile, the W sub-tile per m-tile —
  the price of the single C bank pair); `zero_acc` is set on the first
  k-tile of a fresh strip only. A pass whose C bank already holds the
  same output (FusedAttention's per-head Y matmuls) **never**
  zero-accumulates: when the output is a wide C (a CSlot region), the
  strip is **C-loaded first** (`rows = m_rows`, `cols = n_t'` words,
  strided to `(m_off, n_off)`) so every k-tile adds on top of the
  running sum; a narrow Y has no region and accumulates in the bank
  with zero C traffic. Afterwards, a C output that has a region
  (the model output, or a wide live intermediate) is stored
  width-limited per strip (`rows = m_rows`, `cols = n_t'` words) into
  its slot at `(m_off, n_off)` (row pitch = the region stride); a
  narrow live C intermediate is never stored (it stays in its bank).
- *loop op* (`PrimOp::Loop`, doc §5.1) — the v1 scheduler supports a
   **single loop level** (nested loops are rejected here; the golden runs
   them recursively). **Body class:** every body op is single-tile and
   in-bank — a body `MatMul` is one m/n/k tile at zero offsets with a
   C-domain `c` that is **narrow** (`n ≤ pe_cols`), non-stream, and unique
   per body matmul (the body zero-accumulates every matmul; cross-matmul
   C accumulation is inexpressible between iterations), with an A8 `a`
   and a **stream** `b` (a W-domain B would need a static W-load, an A8
   re-pack B an in-frame A-load); a body `Vec` is `ScaleShift`/`Add`/
   `Sub`/`Extend`/`Scale` only (the strip-scheduled kinds are unrollable
   only outside a frame) and `vec_fit`-bounded. **Pre-loop one-shots**
   (first-use order): each stream read is staged (an A-store of a resident
   tenant, if any) and its bank copy dropped — a bank-resident row cannot
   advance with the frame; the per-iteration stream DMAs read the region.
   **State detection:** a body `A8` READ that is produced nowhere — not a
   top-level input/output, not a stream, and not written by an *earlier*
   body op (body order — a tensor the body re-writes in place, like the
   decayed state, still counts, its first use being the read) — is the
   **loop state** (unproduced ⇒ the golden resolves it to zero). Each
   state must fit `rows ≤ a_depth` and `rows + cols ≤ a_depth` (its stream
   co-location) and is A-loaded **once** into a bank **row-0 full tenant**
   before the frame (`loop_live`, so it never evicts mid-body). Because
   both the state (row 0 of one A-bank, stream above) and the body
   intermediates (row 0 of the other) need row 0, the scheduler first
   frees the state's row-0 window `[0, rows+cols)` in **both** A-banks
   (an `evict_a_range`): a live, full, *unstaged* tenant blocking it (a
   pinned residual, or the loop's own input — full at wide geometries,
   partial and non-blocking at narrow ones) is A-stored off-chip and
   re-loaded by its later consumers; staged/partial/dead tenants clear
   store-free. **Body
   emission** (iteration-0 addresses): a body `MatMul` uses its A tenant
   directly at row 0 in the A bank's own compute pair, W-loads the stream
   B row per iteration (one region row re-shaped to (k, n): bank row `i`
   takes bytes `[i·n, i·n+n)` — stride `n`), and zero-accumulates the C
   (fresh every iteration); a body `ScaleShift` reads the src C bank and
   writes the A dst — an A tenant of the same tensor already resident is
   **overwritten in place** (the state's decay write-back) with no new
   placement, and a *stream* out is always a partial tenant A-stored per
   iteration (its bank rows packed into region row `t`); `Add`/`Sub` are
   in place (`out == in2`, the resident state) with `in1` either a stream
   (A-loaded per iteration into the src A bank, co-located *above* the
   dst tenant — the two A banks must differ) or a body-produced bank
   tenant read in place; `Extend` (resident A8 → C) and `Scale` (in place
   on C) are the single-shot forms. **Framing:** with `count ≥ 2` the body
   rolls into one `LOOP_BEGIN(count, delta)` / `LOOP_END` frame only when
   **every** body DMA steps by the same per-iteration byte `delta`
   (`Body::uniform_delta`; the GDN body's stream DMAs all share
   `beat_pad(d_h)`); `count == 1` emits the body unframed.
- *placement & evictions* — a new `rows`-row A tenant is placed in five
  tiers that mirror the legacy single-tenant eviction preference
  *exactly* (so every pre-existing schedule is byte-identical) before the
  new co-location: (1) a completely free bank, at row 0; (2) a bank whose
  tenants are ALL dead (the legacy score-0 class — it must beat a merely
  staged bank, which keeps a live-staged tenant like the model input
  resident); (3) a store-free bank (every tenant already staged or
  partial, so clearing it costs no A-store — the legacy score-1 class),
  at row 0; (4) first-fit in a free row range of an occupied bank (A0
  before A1) — the co-location; (5) evict the cheaper bank (worst tenant
  by dead > staged/partial > live-unstaged) at row 0. An A eviction
  A-stores each live, full, unstaged tenant **from its row offset**; a
  matmul evicts only its row-0 A window `[0, m_t)` (`evict_a_range`), so
  a co-located tenant above the window survives and is itself lazy-A-
  stored (from its row offset) when the op needs the region staged.
  W tenants always evict (re-loadable from offchip).
- *output* — the model output is stored at the end: A8 via A-store
  (re-stored when an in-bank op — Add, SwiGLU — marked the region
  dirty after it was staged, doc above), strip-scheduled when
  `n > pe_cols` (per strip a width-limited A-store, `cols = min(n,
  pe_cols)` — a full beat is always written, but its pad bytes are
  byte-disabled, so a sub-row store never clobbers the row's live bytes
  — column-offset A-stores never exist), C-domain via the per-strip
  C-stores above. A C-domain output that a *producing* op already staged
  off-chip per strip — a matmul (per `(m,n)` tile) or a **wide** RmsNorm/
  L2Norm (per row strip) — is marked stored and the finalize full-region
  C-store is **skipped**: the C bank holds one `pe_cols`-word row at a
  time, so a store wider than `pe_cols` would read zeros past the bank
  row. A narrow in-place RmsNorm/L2Norm output (the C bank still holds the
  whole row) is stored width-limited from the bank, `cols = region cols`.
  Then `HALT` (sticky).

Output: `Schedule { uops: Vec<MicroOp>, plan: TensorPlan, est_cycles: u64 }`.
`est_cycles` is a documented *estimate* for reporting (`k4core verify` prints it
next to the DSE prediction and the measured run; the DSE itself uses its own
per-layer roofline, doc §6 — it must not depend on this crate): per
uop, the 2-cycle FETCH+WAIT plus the busy cycles — compute
`k_t + 2·m_t + pcols − 1` (§4.1 full-width stream);
ScaleShift/SiLU/SwiGLU/Extend/Relu2/Add/RoPE `m·ceil(n/lanes)`;
RmsNorm/L2Norm (legacy) `m·(2·ceil(n/lanes)+54+32)` (two chunk passes + the
54-step division + the 32-step `isqrt` — the L2Norm dividend `2^40` still
takes the 54-bit divider); Softmax (legacy) `m·(3·ceil(n/lanes)+33)` (three
chunk passes + the 33-step division); the wide-strip modes bill per uop —
`RESET` 0, `ACCUM`/`ACCUM_SE`/`APPLY` `ceil(n/lanes)`, `COMPUTE` `54+32`
(RmsNorm/L2Norm) or `33` (Softmax) — so a
rolled wide row sums to the same per-row cost; Transpose `m·n`; A-load
`rows·cols + rows·(1 + ceil(cols·8/bus)) + 8`; A/C-store
`rows·ceil(cols·row_bits_elem/bus) + rows + 8` (width-limited by the uop
`cols`: `row_bits_elem` = 32 for a C bank, 8 for an A bank); SELF_TEST
`4·(pe_rows·a_depth + pcols·w_depth + pe_cols·c_depth)`; HARVEST `pcols`.

### 5.3 Golden reference — `golden::run`

A Rust interpreter over `Program` (the exact `ir::fp` formulas, i64
intermediates). The run is **image-backed**: `golden::run(&Program,
&TensorPlan, &[u8]) -> Vec<i32>` reads the model input and every weight
block straight out of the staged off-chip image — the same bytes the
hardware's DMA loads, at the plan's region addresses (packed weight
blocks unpacked at the tensor's precision, HeadSliced blocks at their
`block_addr`) — so a bundle whose image carries staged GGUF weights
(doc §5.4) verifies against exactly those weights.
`golden::run_seeded(&Program, &HwConfig)` is the convenience path for the
`.toml` flow: it stages the image with `golden::fill_ext` (the seeded
`ir::rng` draws by tensor id / Program op index) and delegates, and is
what every e2e test compares against bit-for-bit. A `PrimOp::Loop` runs
its `body` `count` times, re-shaping each stream tensor's region row `t`
(a flat `cols`-element slice) into the consuming op's view (a body
`MatMul` operand to `m·k`/`k·n`, a body `Vec` operand to `m·n`, both
required to equal `cols`). Two loop rules keep the golden in lock-step
with the scheduler's frame: (1) a body `MatMul` with a **non-stream** `c`
is **fresh every iteration** — the interpreter resets the C output before
each iteration's body (the zero-accumulation contract, doc §5.2; the
hardware zero-accumulates the body C at iteration 0's launch and the
frame's per-iteration relaunch), so accumulation is only *within* one
iteration; and (2) a body READ of a tensor **produced nowhere** (the loop
state) resolves to **zero** — the golden zero-fills such operands
(`body_view`), mirroring the scheduler's one-shot zero A-load of the state
region. Nested loops are executed recursively (the v1 scheduler rejects
them, doc §5.2).

### 5.4 Compiled model bundle — `.k4core-bin`

`bundle::Bundle` packs a compiled artifact into one self-contained file:
the resolved `HwConfig`, the `ModelGraph`, the `TensorPlan`, the uop
stream, the input embeddings, and the staged off-chip image. The
container is hand-rolled little-endian:

```text
magic      9 bytes: "K4COREBIN"
version    u32 = 1
count      u32
sections   count x (kind u32 | byte_len u64 | payload)
  1 hw_config    JSON      4 uops         u32 count + LE u32 words
  2 model_graph  JSON      5 embeddings   rows*cols i8 bytes
  3 tensor_plan  JSON      6 weights      the staged ext image
```

The `weights` payload is exactly what `golden::fill_ext` stages (input
draws + `weight_draw` blocks, packed per layer) — the image is the
authoritative weight source for a run, and the image-backed golden
(doc §5.3) reads it back. `Bundle::compile_gguf` stages a GGUF model's
requantized tensors into the same image (the mapping and the orientation
conversion are doc §7): each mapped weight tensor is dequantized,
requantized per-tensor (absmax), transposed from the GGUF's
`[in_features, out_features]` orientation into the program's
`(rows = k, cols = n)` row-major layout, and packed at the plan's block
addresses (HeadSliced tensors split into their per-head blocks); tensors
absent from the file keep their seeded draws. The container format is
unchanged. The `Program` is **not** stored (it is a pure function of the
graph): the
loader recomputes it via `lower` and verifies the stored plan against
`build_plan(program, cfg)`, re-decodes and verifies the uop stream
(`Schedule::verify`), and bounds-checks every section against the
recomputed shapes. Unknown section kinds are skipped (forward
compatibility).

---

## 6. `k4core-dse`

Candidate sweep: `pe_rows, pe_cols ∈ {2,4,8,16,32,64}` (rows ≤ cols allowed),
`{weight,act,acc}_sram_kb ∈ {16,32,64,128,256,512}`, `dma_bus_bits ∈
{32,64,128,256,512}`; derived: `vector_lanes = pe_cols`,
`fifo_depth = next_pow2(max(4, pe_rows))` (the drain holds up to `pe_rows` acc
words, so the C-fifo is at least that deep),
`spare_pe_cols = max(1, pe_cols/8)`, `spare_sram_rows = max(1, total_rows/8)`.
The array precision is fixed by the model (the widest weight precision used,
one precision mode per build) — not a sweep dimension.

**Area model** (µm², then `/ routing_utilization` = die area; must be ≤
`max_die_area_mm2 * 1e6`):

```
pe_area  = (rows*cols + rows*spare_cols) * pe_area_um2(precision)
           * (1 + spare_overhead_factor * spare_cols/cols)
sram     = total_sram_bits * sram_bit_area
           * (1 + spare_sram_rows / total_rows)
           # total_rows = pe_rows*a_depth + phys_cols*w_depth + pe_cols*c_depth
vec      = lanes * std_cell_area_um2 * 32
fifo     = fifo_depth * (pe_rows*8 + phys_cols*wbits + pe_cols*32) * sram_bit_area
router   = rows*cols*2 * std_cell_area_um2 * 8
die      = (pe + sram + vec + fifo + router) / routing_utilization
```

**Cycle model** (per layer — the layer's standard lowering, §5.1, scored
without running the scheduler, which the DSE must not depend on):

```
tiles: the §5.2 3D tiling (m_t/m_tiles, n_t/n_tiles, k_t/k_tiles)
compute  = Σ over (m,n,k) sub-tiles (k_j + 2·m_j + pcols − 1)   # §4.1
           + the vec counts from §4.3
dma_bytes: MatMul n_tiles·m·k + m_tiles·k·packed_row_bytes(n, weight) + 4·m·n
           # A re-loaded per n-tile, W re-loaded per m-tile (the 3D
           # lowering, §5.2; the W rows are bit-packed at the layer's
           # weight precision, §2.2); the C output is counted
           # unconditionally (it is stored only for the model output —
           # approximation);
           SwiGLU 2·n·m + 2·(2n)·packed_row_bytes(n, weight) + m·n;
           FusedAttention m·d + 2·d·(packed_row_bytes(d, weight)
               + packed_row_bytes(kv_d, weight)) + 2·m·(d + kv_d)
               + (2·heads−1)·4·m·d if d > pe_cols
               # Wq/Wo full width, Wk/Wv at the GQA projection width
               # kv_d = kv_heads·d_h (kv_d = d without GQA); Q/Y per
               # head, K/V per KV group; wide-Y CSlot strip traffic
               # (head 0 C-stores, later heads C-load the running sum;
               # §5.1 pass B);
           GatedDeltaNet 3·heads·m·d
               + 4·heads·d·packed_row_bytes(d_h, weight) + 5·m·d + m·d
               # A input (q/k/v per head), Wq/Wk/Wv/Wo (d×d_h each per
               # head), the loop streams (v, k×2, q, o per step), the
               # final y8;
           Relu2FFN m·k + k·packed_row_bytes(n, weight)
               + n·packed_row_bytes(k, weight) + m·k;
               # X, W_up + W_down (packed), Y
           RmsNorm/L2Norm/Softmax 0  (in-chip re-pack traffic is not counted)
           RoPE/Residual* 0  (in-bank passes)
dma      = max(⌈dma_bytes/(bus/8)⌉, ⌈dma_bytes/offchip_bytes_per_cycle⌉)
layer    = max(compute, dma) + 2·nops
```

with `sub = m_tiles·n_tiles·k_tiles` and `nops` = the standard 3D
lowering's uop count (MatMul: `3·sub + (1 if output) + 3`; SwiGLU:
`6·sub + 3`; RmsNorm/L2Norm/Softmax: `2`; FusedAttention: `heads·(3·Σsub + 11)
+ 3`, plus `(2·heads−1)·ty_subtiles` for a wide Y (d > pe_cols: one C
DMA uop per (m,n) strip, per head — C-store, and C-load of the running
sum for heads after the first), plus inline RoPE `heads + kv_heads`
(one in-bank uop per Q head and per K group), minus the GQA
`kvn = 2·sub_tq + 8` uops each of the `heads − kv_heads` group followers
skips (the K/V matmul uops + the re-pack/quant chain); Relu2FFN:
`3·sub_u + 3·sub_d + 5` (the two matmuls + the Relu2/SS chain);
GatedDeltaNet: `heads·(9·psub + 6 + 4 + 16·m + 2 + 3·wsub) + y_c_nops + 1`
(the three projection matmuls at `3·psub` each — `9·psub`, the six
quantization/normalization chain uops, the loop prelude: three stream
A-stores + the state zero A-load = `4`, the rolled body `16·m` (5 DMAs +
3 computes + 8 vec per step), the `LOOP_BEGIN`/`END` frame = `2`, the
pass-B matmul `3·wsub`, the wide-Y C-strip `y_c_nops = (2·heads−1)·m_tiles·n_tiles`
when `d > pe_cols`, and the final `y8` SS = `1`);
standalone RoPE: `3·heads`; ResidualAdd: `3` (A-load both, add,
A-store); ResidualSave: `0`) — A-load/W-load/compute per sub-tile,
plus the program frame). The model total is `Σ over layers`;
deliberately pessimistic, but every candidate is scored with the same
formula, so the ranking is consistent.

`explore(model, tech, constraints) -> Report`: evaluates all candidates,
rejects infeasible (area or tile fit) with a reason, selects minimum total
cycles, emits JSON + Markdown (per-layer roofline table, area breakdown,
top-10 candidates, TOPS, energy, TOPS/W from the `TechSpec` energy model).
`constraints: Option<&HwConstraints>` pins candidate parameters
(`pe_rows`, `pe_cols`, `{weight,act,acc}_sram_kb`, `dma_bus_bits`): each
pinned grid field collapses that grid dimension to the pinned value (pins
need not sit on the grid — tile fit and the area budget still decide
feasibility, and the infeasible error names the pinned fields), and a
pinned `spare_sram_rows` overrides the derived default on every candidate.
`None` sweeps the full grid.

TOPS = `2 * Σ(m*n*k) / (total_cycles / freq)`;
energy = `Σmac*pe_energy(p) + sram_bits*8*sram_access_energy_pj/32 +
dma_bytes*offchip_byte_energy_pj`; TOPS/W = TOPS / (energy / (total_cycles/freq)).

---

## 7. `k4core-cli`

```
k4core design --model <model.toml|model.gguf> --tech <tech.toml> --out <hw_config.toml>
              [--model-name NAME] [--seq-len N]
              [--pe-rows N] [--pe-cols N] [--weight-sram-kb N] [--act-sram-kb N]
              [--acc-sram-kb N] [--dma-bus-bits N] [--spare-sram-rows N]
    # DSE (optionally pinned, doc §6) -> hw_config.toml + <out>.report.{json,md}
    # (.gguf: the graph is extracted from the metadata at --seq-len token rows)
k4core generate --config <hw_config.toml> --out-dir <build_rtl/> [--uops N]
    # DSE-free: builds the NPU DAG, emits *.sv + arch_summary.md
    # (+ verilator --lint-only -Wall --sv when Verilator is on PATH)
k4core compile --model <model.toml|model.gguf> --config <hw_config.toml>
               --out <model.k4core-bin> [--model-name NAME] [--seq-len N]
    # graph + config -> Bundle (plan + uops + staged image, doc §5.4)
    # (.gguf: the requantized tensor weights are staged into the image)
k4core serve --bundle <model.k4core-bin> [--backend auto|jit|interp] [--cap N]
    # line-oriented JSON requests on stdin -> {"output": [...], "cycles": N}
    # on stdout; each request is one cold boot (MBIST + harvest + run)
k4core verify --bundle <model.k4core-bin> [--backend ...] [--cap N]   (hidden)
    # run the bundle on the NPU harness, bit-exact vs the golden model
```

`design` flow: load model+tech (`.toml` or `.gguf`) -> `dse::explore` with
the optional `HwConstraints` pins -> write the config + reports.
`compile` flow: load model+config -> `Bundle::compile` (lower -> plan ->
schedule -> stage the off-chip image; `.gguf`: `Bundle::compile_gguf`
additionally stages the requantized tensor weights) -> one
`.k4core-bin` artifact.
`verify` flow: load bundle -> `golden::run` (the image-backed golden over
the bundle's staged image, doc §5.3) -> `Harness::run_to_halt` ->
compare the output tensor bit-for-bit -> report (cycles, DSE prediction,
utilization, DMA/SRAM/MAC counters). Mismatch = hard error with the first
diverging offset. `serve`/`verify` pick their cycle-sim backend from
`--backend`, falling back to `K4CORE_SIM_BACKEND` (`auto` default).

GGUF weight staging: a bundle's `weights` section is the authoritative
weight source for a run, and for a `.gguf` model `compile` stages the
requantized tensors into it (`Bundle::compile_gguf`), printing a
`staged N/M weight tensors from the GGUF` summary (the fallback list when
some tensors are absent). The mapping: each block's `wq/wk/wv/wo` <-
`blk.{i}.attn_{q,k,v,output}.weight` (fallbacks: the merged
`attn_qkv.weight`, split along the output dimension into q | k | v, and
`attn_out.weight`); `Relu2FFN`'s `wu/wd` <- `ffn_up.weight` (fallback
`ffn_gate.weight`) + `ffn_down.weight`; `SwiGLU`'s `wg/wu` <-
`ffn_gate.weight` + `ffn_up.weight`; the block index `i` counts attention
and FFN weight layers in graph order. GGUF projection weights are stored
as `dims = [in_features, out_features]` with `in_features` fastest (the
llama.cpp convention — `ir::gguf` stays format-faithful and returns the
values in storage order); staging validates the dims against the program
tensor (hard error on mismatch — the convention is unconditional),
requantizes per-tensor (absmax, so the relative magnitudes across heads /
Q|K|V are preserved), and transposes into the program's
`(rows = k, cols = n)` row-major layout, splitting HeadSliced tensors
into their per-head blocks. Tensors absent from the file keep their
seeded `weight_draw` blocks, and `verify` checks the run against the
image-backed golden — so a staged bundle is bit-exact against exactly the
weights it carries.

---

## 8. RTL conventions

- One module per `.sv` file, named as in the DAG (`npu_top`, `pe_int8`,
  `k4core_sram_1rw`, ...). Snake_case; registers end in `_q`, next-value
  combinational in `_nxt`.
- Single clock `clk`; async active-low reset `rst_n` on all flops (the
  builder's `Reg` convention).
- **Registered module boundaries**: all top/child output ports are flops
  (or `sram rdata` / fifo outputs). No combinational port-to-port paths across
  instances.
- All buses carry explicit widths via `localparam`; signed arithmetic uses
  `$signed()` casts on plain `logic` nets (§3.3), arithmetic shifts included
  (`$signed(x) >>> n` — SV shift fill follows left-operand signedness).
- SRAMs and FIFOs are the behavioral primitives of 3.1 (MBIST hooks on every
  SRAM; FIFOs are binary-pointer with reset).
- Spare-column routing is `always_comb` muxes keyed on the harvested `colinv`
  table (and the `col_map` derived from it in the core): the B-feed, the drain
  map, and the `mac_count` all follow `colinv`/`col_map`.
- Staggered wake-up: per-row enable = `st_stream & (c >= i)` (the stream counter
  `c` reaches row `i` once its first A token has entered), emitted with a
  comment.
- Every file header: `// AUTO-GENERATED by k4core <ver> — do not edit.`

## 9. Test strategy

1. **`k4core-ir`**: serde round-trips (TOML + JSON), `fp` LUT/isqrt/recip
   properties (isqrt² ≤ n < (isqrt+1)²), microcode word round-trip, RNG
   determinism.
2. **`k4core-hdl`**: `CycleSim` vs hand-computed golden on a small DAG;
   `StreamFifo` backpressure (throttled `out_ready`, random `in_valid` — no
   loss/duplication); `Reg` reset behavior; SV structural assertions
   (module/always_ff/assign presence, balanced begin/end, FIFO/SRAM/MBIST
   constructs). **Verilator integration** (the harness is strict: fails if
   absent from PATH unless `K4CORE_ALLOW_NO_VERILATOR` is set to a
   non-empty value other than `0`, which skips with a notice; the `k4core
   gen` binary itself stays lenient):
   - `--lint-only -Wall --sv` over emitted files;
   - `--cc --exe --build` co-sim of a `StreamFifo` backpressure top, a
     signed 16x16->32 MAC/accumulator top, and a bitwise top
     (And/Or/Xor/Not/Shr with shift-clamp): identical output traces to
     `CycleSim` for a shared per-cycle stimulus.
3. **`k4core-arch`**: build for a small `HwConfig`, tick smoke, harness
   DMA round-trip (load/store a pattern through ext memory).
4. **`k4core-compiler`**: tiler bounds (tiles fit SRAMs), schedule legality
   (uop word round-trip, per-uop bank/geometry legality via the static
   verifier), golden self-consistency (matmul vs
   naive nested loops). Full-NPU e2e (`tests/e2e.rs`, doc §9.3): the
   compiler's uop schedule executed on the cycle-accurate harness must
   stage the same off-chip output regions as the golden — bit for bit —
   covering GQA attention, Ternary Relu2FFN, standalone full + partial
   RoPE, residual add, a full pre-norm block (RmsNorm + GQA/RoPE +
   residual, RmsNorm + SwiGLU + projection + residual), native packed
   Int4/Ternary MatMuls (incl. ragged rows), and a mixed-precision
   Int8+Int4+Ternary graph on an Int8 array.
5. **Full-`npu_top` co-simulation** (`k4core-compiler/tests/cosim_npu.rs`):
   the emitted RTL is compiled to C++ (`verilator --cc --exe --build -O2`,
   with `OPT_FAST=-O1` via `MAKEFLAGS` — verilated.mk's default `-Os` makes
   the huge generated C++ slow to compile, and `-O1` trades a slightly
   slower simulation for a ~3x faster build) and driven by the closed-loop
   `tb_npu.cpp` (boot-loads the 192-bit uop ROM word-wise, models off-chip
   memory with 1-cycle read latency, runs the program to `halt`, compares
   the final off-chip state). Three gates: the 8x8 pre-norm block (the e2e
   model through the emitted RTL, ~14 s wall) and the 32x64 llama and
   Qwen3.8-hybrid blocks on a 32x32 config (1024-PE arrays the Rust
   CycleSim covers only impractically, ~85-90 s wall each, dominated by
   the co-sim build). The expected state is the golden run's final values
   for every region the schedule stores (`golden_run_all` + the schedule's
   `DmaStore` uops); every other byte — input/weight staging, never-stored
   regions, everything outside the regions — must remain exactly as filled,
   and the beat-padded tails of narrow stored rows are masked out (they hold
   on-chip residue, not architectural state). The harness is strict: a
   missing Verilator / C++ compiler / `make` fails with install/opt-out
   instructions unless `K4CORE_ALLOW_NO_VERILATOR` is set to a non-empty
   value other than `0` (skip with a notice); the `k4core generate` binary stays
   lenient.
6. **`k4core-dse`**: hand-computed roofline for a tiny model/tech (assert exact
   cycle count of the selected candidate); area enforcement (impossible budget
   -> `Err`; tight budget -> selected area ≤ budget); determinism.
7. **`k4core-cli` e2e**: Int8 and Ternary transformer-block matmul + fused
   vector post verified bit-exact vs golden; **defective-column harvest**
   (inject a faulted PE column -> SELF_TEST flags it -> HARVEST remaps ->
   matmul still bit-exact); verilator lint over the full emitted NPU RTL.
