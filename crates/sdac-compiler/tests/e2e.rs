//! End-to-end cross-check (doc §9.3): the compiler's uop schedule, executed
//! on the full-NPU cycle-accurate harness, must stage the same off-chip
//! output regions as the golden interpreter — bit for bit.
//!
//! The config mirrors the scheduler unit tests: 8x8 Int8, 1 KiB
//! scratchpads (short MBIST), 64-bit bus (A-slot 8 bytes, so A->W re-packs
//! fit), 8 lanes.

use anyhow::Result;
use sdac_arch::harness::Harness;
use sdac_compiler::{
    Domain, MatMul, NO_TENSOR, PrimOp, Program, Tensor, TensorPlan, VecOp, build_plan, fill_ext,
    golden_run_seeded, golden_run_sub, lower, lower_cached, schedule,
};
use sdac_hdl::word::Word;
use sdac_ir::microcode::{BANK_A0, DMA_PACK_INT4, DMA_PACK_TERNARY, UopKind, VecKind};
use sdac_ir::model::LayerSpec;
use sdac_ir::rng::XorShift64;
use sdac_ir::{HwConfig, ModelGraph, Precision};

/// 8x8 Int8, 1 KiB scratchpads, 64-bit bus, 8 lanes.
fn cfg() -> HwConfig {
    cfg_shape(8, 8)
}

/// 16x16 Int8, 1 KiB scratchpads, 64-bit bus, 16 lanes.
fn cfg16() -> HwConfig {
    cfg_shape(16, 16)
}

fn cfg_shape(pe_rows: u32, pe_cols: u32) -> HwConfig {
    HwConfig {
        model: "compiler-e2e".into(),
        tech: "t".into(),
        pe_rows,
        pe_cols,
        precision: Precision::Int8,
        weight_sram_kb: 1,
        act_sram_kb: 1,
        acc_sram_kb: 1,
        dma_bus_bits: 64,
        vector_lanes: pe_cols,
        fifo_depth: 16,
        spare_pe_cols: 1,
        spare_sram_rows: 1,
        dse: Default::default(),
    }
}

fn graph(layers: Vec<LayerSpec>) -> ModelGraph {
    ModelGraph {
        name: "e2e".into(),
        max_seq_len: None,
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
    let p = lower(&graph(layers), &cfg()).expect("lowers");
    let plan = build_plan(&p, &cfg()).expect("plans");
    (p, plan)
}

/// Build, schedule, and run the model on the harness to `halt`.
fn run_model(layers: Vec<LayerSpec>) -> Result<(Harness, Program, sdac_compiler::Schedule)> {
    run_model_with(layers, cfg())
}

/// `run_model` on an explicit config (the 16x16 wide-matmul tests).
fn run_model_with(
    layers: Vec<LayerSpec>,
    c: HwConfig,
) -> Result<(Harness, Program, sdac_compiler::Schedule)> {
    let p = lower(&graph(layers), &c)?;
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut h = Harness::new(&c, sched.uops.len() as u32, ext_len)?;
    fill_ext(&mut h.ext, &p, &plan)?;
    h.load_program(&sched.uops)?;
    h.run_single_pass(0, sched.subroutines[1].start_pc, 1_000_000)?;
    Ok((h, p, sched))
}

/// Assert the off-chip region of `p.output()` matches the golden values.
/// C-domain outputs are i32 words (c-slot row pitch, beat-aligned per
/// n-strip slots when n > pe_cols); A8 outputs are i8 bytes (a-slot row
/// pitch, first `cols` bytes per row). [`Region::elem_off`] resolves both.
fn check_output(h: &Harness, p: &Program, c: &HwConfig, golden: &[i32]) -> Result<()> {
    let plan = build_plan(p, c).expect("plans");
    let region = plan
        .region(p.output())
        .expect("the output is staged off-chip");
    let out = p.tensor(p.output())?;
    let mut idx = 0usize;
    for r in 0..out.rows {
        for cc in 0..out.cols {
            let off = region.elem_off(c, r, cc) as usize;
            let got = match out.domain {
                Domain::C => {
                    i32::from_le_bytes([h.ext[off], h.ext[off + 1], h.ext[off + 2], h.ext[off + 3]])
                }
                Domain::A8 => h.ext[off] as i8 as i32,
                Domain::W => panic!("weight output"),
            };
            assert_eq!(got, golden[idx], "output[{r}][{cc}]");
            idx += 1;
        }
    }
    Ok(())
}

#[test]
fn e2e_single_matmul_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 8)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

#[test]
fn e2e_two_layer_matmul_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 8), mm(8, 8, 8)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

#[test]
fn e2e_matmul_rmsnorm_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 8), LayerSpec::RmsNorm { m: 8, n: 8 }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// L2Norm on 8x8 (doc §2.2/§4.3): the RmsNorm two-pass structure with the
/// constant 2^40 COMPUTE dividend and the ss floor 1; in place on the C
/// bank, bit-exact vs the golden.
#[test]
fn e2e_matmul_l2norm_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 8), LayerSpec::L2Norm { m: 8, n: 8 }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Wide L2Norm on 8x8 (doc §4.3/§5.2): the 8x32 C output (n = 32 >
/// pe_cols = 8) is staged in a CSlot region and each row runs the same
/// multi-strip protocol as the wide RmsNorm (RESET, 4 x C-load+ACCUM,
/// COMPUTE, 4 x C-load+APPLY+C-store); the body rolls into one hardware
/// loop over the 8 rows — bit-exact vs the golden.
#[test]
fn e2e_wide_l2norm_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![mm(8, 32, 8), LayerSpec::L2Norm { m: 8, n: 32 }])?;
    assert!(
        s.uops
            .iter()
            .any(|u| u.kind == UopKind::LoopBegin && u.len == 8),
        "the wide L2Norm per-row body should roll into one 8-trip loop"
    );
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Wide RmsNorm on 8x8 (doc §4.3/§5.2): the 8x32 C output (n = 32 >
/// pe_cols = 8) is staged in a CSlot region and each row runs the
/// multi-strip protocol (RESET, 2 x C-load+ACCUM, COMPUTE, 2 x
/// C-load+APPLY+C-store; the row scalar is held in pipe registers across
/// the strip uops). Every DMA in the per-row body steps by the region
/// stride per row, so the body rolls into one hardware loop over the 8
/// rows — bit-exact vs the golden.
#[test]
fn e2e_wide_rmsnorm_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![mm(8, 32, 8), LayerSpec::RmsNorm { m: 8, n: 32 }])?;
    assert!(
        s.uops
            .iter()
            .any(|u| u.kind == UopKind::LoopBegin && u.len == 8),
        "the wide RmsNorm per-row body should roll into one 8-trip loop"
    );
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Wide RmsNorm with more strips: n = 128 is 16 strips of 8 words on the
/// 8-lane pipe (16 C-loads + 16 C-stores per row), still one hardware loop
/// over the 8 rows.
#[test]
fn e2e_wide_rmsnorm_deep_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 128, 8), LayerSpec::RmsNorm { m: 8, n: 128 }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Wide Softmax on 8x8: the 8x32 C output is staged (CSlot) and each row
/// runs the 5-phase protocol (RESET, 2 x C-load+ACCUM, 2 x C-load+ACCUM_SE,
/// COMPUTE, 2 x C-load+APPLY+A-store) into the 8x32 A8 region. The C-slot
/// row pitch (128 B) and the A-slot row pitch (32 B) differ, so the per-row
/// body does not roll and the schedule stays fully unrolled.
#[test]
fn e2e_wide_softmax_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![mm(8, 32, 8), LayerSpec::Softmax { m: 8, n: 32 }])?;
    assert!(
        !s.uops.iter().any(|u| u.kind == UopKind::LoopBegin),
        "disagreed C/A strides must not roll the wide Softmax body"
    );
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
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
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

#[test]
fn e2e_attention_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![LayerSpec::FusedAttention {
        m: 8,
        d: 8,
        heads: 2,
        weight: Precision::Int8,
        act: Precision::Int8,
        kv_heads: None,
        rope_dim: None,
    }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

#[test]
fn e2e_gdn_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![LayerSpec::GatedDeltaNet {
        m: 8,
        d: 8,
        heads: 2,
        weight: Precision::Int8,
        act: Precision::Int8,
    }])?;
    // One hardware loop frame per head over the 8 steps; the frame's
    // per-iteration delta is the stream region's byte pitch.
    let lbs: Vec<usize> = (0..s.uops.len())
        .filter(|&i| s.uops[i].kind == UopKind::LoopBegin)
        .collect();
    assert_eq!(lbs.len(), 2, "one loop frame per head");
    for &lb in &lbs {
        assert_eq!(s.uops[lb].len, 8, "the loop runs over the m steps");
        assert_eq!(
            s.uops[lb].ext_addr, 8,
            "delta = beat_pad(d_h) on a 64-bit bus"
        );
    }
    // The rolled body: 5 DMAs + 3 computes + 8 vector ops = 16 uops.
    let le = s
        .uops
        .iter()
        .position(|u| u.kind == UopKind::LoopEnd)
        .expect("the loop frame closes");
    let body = &s.uops[lbs[0] + 1..le];
    assert_eq!(
        (
            body.iter().filter(|u| u.kind == UopKind::DmaLoad).count(),
            body.iter().filter(|u| u.kind == UopKind::DmaStore).count(),
            body.iter()
                .filter(|u| u.kind == UopKind::ComputeTile)
                .count(),
            body.iter().filter(|u| u.kind == UopKind::VecPost).count(),
        ),
        (4, 1, 3, 8),
        "the rolled GDN body is 5 DMAs + 3 computes + 8 vec uops: {body:?}"
    );
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Wide attention on 8x8 (doc §5.1 pass B): d=16 > pe_cols=8, so the Y
/// output (8x16) stages its two (m,n) strips in a CSlot region. Each head
/// runs its own (8, 16, k=4) Y matmul: head 0 computes the strips and
/// C-stores them; heads 1..3 C-load the running-sum strip before
/// accumulating and C-store it back (the new RTL C-load path, doc §4.2).
/// The final ScaleShift strip-schedules the 8x16 A8 output.
#[test]
fn e2e_wide_attention_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![LayerSpec::FusedAttention {
        m: 8,
        d: 16,
        heads: 4,
        weight: Precision::Int8,
        act: Precision::Int8,
        kv_heads: None,
        rope_dim: None,
    }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Two-layer wide: the first matmul's 8x16 output is a *live* wide C
/// (CSlot region, per-strip C-store), quantized by the strip-scheduled
/// ScaleShift into an 8x16 A8 region; the second matmul reduces over it
/// (k=16 = two k-tiles of 8, strided A sub-tile loads).
#[test]
fn e2e_wide_two_layer_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 16, 8), mm(8, 8, 16)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Wide SwiGLU on 8x8: the gate/up matmuls (8, 16, k=32) n/k-tile
/// (2 n-tiles x 4 k-tiles each) and the SwiGLU pipe strip-schedules its
/// 8x16 A8 output (2 strips of 8 columns).
#[test]
fn e2e_wide_swiglu_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![LayerSpec::SwiGLU {
        m: 8,
        n: 16,
        weight: Precision::Int8,
        act: Precision::Int8,
    }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Wide matmul on 8x8: m=16 (2 m-tiles), n=32 (4 n-tiles), k=16 (2
/// k-tiles) — exercises all three tile axes, the per-strip C-store into
/// the beat-aligned CSlot slots (bus=64: a full n-strip is 32 words = 128
/// bytes, several beats, and the slots are beat-aligned), and the strided
/// A/W sub-tile loads (doc §4.2/§5.2).
#[test]
fn e2e_wide_matmul_3d_tiled_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(16, 32, 16)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Ragged 3D tiling: no dimension is a multiple of a tile size (m = 8+6,
/// n = 8+8+4, k = 8+5 on the 8x8 array) — the exact-last-tile path on all
/// three axes at once.
#[test]
fn e2e_ragged_matmul_3d_tiled_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(14, 20, 13)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// The same 3D tiling on a 16x16 array: m=32 (2 m-tiles), n=33
/// (16+16+1 n-tiles), k=17 (the 1 KiB acc SRAM's C depth of 16 caps k_t,
/// so k = 16+1 k-tiles). Deep verification: the 16x16 cycle-sim DAG costs
/// ~3x per cycle vs 8x8 (~12 s in debug) — the most expensive default-gate
/// test, but well inside CI budget.
#[test]
fn e2e_wide_matmul_16x16_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model_with(vec![mm(32, 33, 17)], cfg16())?;
    let golden = golden_run_seeded(&p, &cfg16())?;
    check_output(&h, &p, &cfg16(), &golden)
}

/// K deeper than the array: k=20 k-tiles as 8+8+4 on the 8x8 array (the
/// C bank accumulates across the k-tiles of every (m, n) strip).
#[test]
fn e2e_deep_k_matmul_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 20)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Deep-k two-layer matmul on the 8x8 array: the first matmul reduces over
/// k=264 (33 k-tiles accumulating in the C bank), and the second consumes
/// its A8 output — the quantizing ScaleShift needs `shift_to_bits(264, 8)
/// = 16`, beyond the old 4-bit shift field's 15. Together this is the
/// deep-d execution path (k > pe_rows) the 5-bit shift field and the
/// C-bank zero-acc/accum rule exist for.
#[test]
fn e2e_deep_k_264_two_layer_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 264), mm(8, 8, 8)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// A stuck-at-0 physical column (bit `i * phys_cols + 3`) is found by the
/// boot self-test, remapped by the harvest (the schedule emits both), and
/// the matmul is still bit-exact (doc §9.3).
#[test]
fn e2e_defect_injection_harvest_still_exact() -> Result<()> {
    let p = lower(&graph(vec![mm(8, 8, 8)]), &cfg())?;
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
    h.run_single_pass(0, sched.subroutines[1].start_pc, 1_000_000)?;
    assert_eq!(h.output("selftest_fail")?.as_u64(), 0, "no fatal fault");
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

fn attn(m: u32, d: u32, heads: u32, kv_heads: Option<u32>, rope_dim: Option<u32>) -> LayerSpec {
    LayerSpec::FusedAttention {
        m,
        d,
        heads,
        weight: Precision::Int8,
        act: Precision::Int8,
        kv_heads,
        rope_dim,
    }
}

/// GQA on 8x8 (doc §5.1): d = 8, heads = 4, kv_heads = 2 — the K/V
/// projections run once per KV group (kv_d = 4 columns) and each query
/// head h reads group h / 2. d_h = 2 keeps the per-head QK^T / PV at
/// k = 2. Bit-exact vs the golden.
#[test]
fn e2e_gqa_attention_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![attn(8, 8, 4, Some(2), None)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Flash Attention on 8x8 (doc §2.2/§5.1): m = 32 > min(pe_rows, pe_cols)
/// = 8 and d = 64 > pe_cols, so the tiled online-softmax path runs (the
/// m×m S/P matrices are never materialized): query tiles of B_r rows, KV
/// tiles of B_c cols, the pipe's per-row state register file carrying
/// (m_i, l_i) across the per-row `FlashSoftmax` uops, and `FlashNormalize`
/// dividing the query tile's O_acc by l_i. d_h = 8 = lanes keeps the O_acc
/// row within one C-bank row. The full-NPU harness must match the golden
/// bit for bit.
#[test]
fn e2e_flash_attention_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![attn(32, 64, 8, None, None)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Flash Attention with GQA (2 KV heads per 8 query heads) and partial
/// RoPE (rope_dim = 4 of d_h = 8) on 8x8 — the per-group K^T re-pack chain
/// (RoPE at the KV tile's position base) shared by the group's query heads,
/// and the flash row state across the tile-major uop stream. Bit-exact vs
/// the golden.
#[test]
fn e2e_flash_attention_gqa_rope_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![attn(32, 64, 8, Some(2), Some(4))])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Squared-ReLU FFN with Ternary weights (BitNet-style, doc §2.2):
/// H = relu2(X·W_up) in place on C, Y = H·W_down, k = 8 (single k-tile).
#[test]
fn e2e_relu2ffn_ternary_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![LayerSpec::Relu2FFN {
        m: 8,
        n: 8,
        k: 8,
        weight: Precision::Ternary,
        act: Precision::Int8,
    }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Native packed Ternary MatMul (doc §4.2): the off-chip W region stores
/// 4 trits/byte (the W loads carry `DMA_PACK_TERNARY`), and the DMA
/// unpacker sign-extends each crumb into the array's weight slices. Both
/// ragged row widths are covered: n=5 (2 packed bytes/row, the top 6 bits
/// of the last byte zero-filled padding) and n=13 (4 packed bytes/row, 6
/// padding trits, n-tiled 8+5 on the 8x8 array). Bit-exact vs the golden.
#[test]
fn e2e_packed_ternary_matmul_bit_exact() -> Result<()> {
    for n in [5u32, 13] {
        let (h, p, s) = run_model(vec![LayerSpec::MatMul {
            m: 8,
            n,
            k: 8,
            weight: Precision::Ternary,
            act: Precision::Int8,
        }])?;
        let w_loads: Vec<_> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::DmaLoad && u.dst < BANK_A0)
            .collect();
        assert!(!w_loads.is_empty(), "ternary W loads exist");
        for u in &w_loads {
            assert_eq!(
                u.flags, DMA_PACK_TERNARY,
                "the W load carries the ternary packing mode"
            );
        }
        let golden = golden_run_seeded(&p, &cfg())?;
        check_output(&h, &p, &cfg(), &golden)?;
    }
    Ok(())
}

/// Native packed Int4 MatMul (doc §4.2): 2 weights/byte (the W loads carry
/// `DMA_PACK_INT4`), sign-extended nibbles. Odd n=5 exercises the ragged
/// row (3 packed bytes, the last nibble zero-filled padding). Bit-exact vs
/// the golden.
#[test]
fn e2e_packed_int4_matmul_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![LayerSpec::MatMul {
        m: 8,
        n: 5,
        k: 8,
        weight: Precision::Int4,
        act: Precision::Int8,
    }])?;
    let w_loads: Vec<_> = s
        .uops
        .iter()
        .filter(|u| u.kind == UopKind::DmaLoad && u.dst < BANK_A0)
        .collect();
    assert!(!w_loads.is_empty(), "int4 W loads exist");
    for u in &w_loads {
        assert_eq!(
            u.flags, DMA_PACK_INT4,
            "the W load carries the int4 packing mode"
        );
    }
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Mixed-precision graph on the Int8 array (doc §4.2): an Int8 MatMul, an
/// Int4 MatMul, and a Ternary Relu2FFN chained — each layer's W loads
/// carry their own packing mode (flags 0/1/2), the A8 activations stay in
/// the byte domain, and the whole chain is bit-exact vs the golden. This
/// is the path a quantized transformer block takes: the 2x/4x DMA
/// bandwidth savings of the sub-byte layers on a wider array.
#[test]
fn e2e_mixed_precision_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![
        LayerSpec::MatMul {
            m: 8,
            n: 8,
            k: 8,
            weight: Precision::Int8,
            act: Precision::Int8,
        },
        LayerSpec::MatMul {
            m: 8,
            n: 8,
            k: 8,
            weight: Precision::Int4,
            act: Precision::Int8,
        },
        LayerSpec::Relu2FFN {
            m: 8,
            n: 8,
            k: 8,
            weight: Precision::Ternary,
            act: Precision::Int8,
        },
    ])?;
    let flags: Vec<u8> = s
        .uops
        .iter()
        .filter(|u| u.kind == UopKind::DmaLoad && u.dst < BANK_A0)
        .map(|u| u.flags)
        .collect();
    assert!(flags.contains(&0), "the Int8 W load is the raw byte stream");
    assert!(flags.contains(&DMA_PACK_INT4), "the Int4 W load is packed");
    assert!(
        flags.contains(&DMA_PACK_TERNARY),
        "the Ternary W load is packed"
    );
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Standalone RoPE on 8x8 (doc §2.2/§4.3): d = 8, heads = 2 (d_h = 4).
/// The first layer rotates the full head (rope_dim = 4) at pos = row;
/// the second is Qwen-style partial RoPE (rope_dim = 2) with a position
/// offset of 3, so each head's trailing pair passes through untouched.
/// The quantizing ScaleShift after the matmul plus the two single-shot
/// in-place A-bank rotations must stay bit-exact vs the golden.
#[test]
fn e2e_rope_standalone_full_and_partial_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![
        mm(8, 8, 8),
        LayerSpec::RoPE {
            m: 8,
            d: 8,
            heads: 2,
            rope_dim: 4,
            pos_offset: 0,
        },
        LayerSpec::RoPE {
            m: 8,
            d: 8,
            heads: 2,
            rope_dim: 2,
            pos_offset: 3,
        },
    ])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Residual skip on 8x8: save the first matmul's quantized output to slot
/// 0, run a second matmul, and fold the slot back in with the in-bank
/// element-wise Add (`cur = clamp8(cur + saved)`); the saved A-bank
/// tenant must survive across the whole second matmul's schedule.
#[test]
fn e2e_residual_add_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![
        mm(8, 8, 8),
        LayerSpec::ResidualSave { slot: 0 },
        mm(8, 8, 8),
        LayerSpec::ResidualAdd { slot: 0 },
    ])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// A full pre-norm transformer block on 8x8 (doc §9.3): RmsNorm ->
/// GQA attention (heads = 4, kv_heads = 2, full RoPE at d_h = 2) with a
/// residual skip, then RmsNorm -> SwiGLU FFN (8x4) -> output projection
/// (8x8x4) with a second residual skip. The two saved slots exercise
/// A-bank liveness across the attention and FFN schedules, and the
/// whole block must come out bit-exact vs the golden.
#[test]
fn e2e_pre_norm_block_gqa_rope_residual_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![
        LayerSpec::ResidualSave { slot: 0 },
        LayerSpec::RmsNorm { m: 8, n: 8 },
        attn(8, 8, 4, Some(2), Some(2)),
        LayerSpec::ResidualAdd { slot: 0 },
        LayerSpec::ResidualSave { slot: 1 },
        LayerSpec::RmsNorm { m: 8, n: 8 },
        LayerSpec::SwiGLU {
            m: 8,
            n: 4,
            weight: Precision::Int8,
            act: Precision::Int8,
        },
        mm(8, 8, 4),
        LayerSpec::ResidualAdd { slot: 1 },
    ])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// A-bank tenant co-location with row offsets (doc §5.2): residual saves
/// of the first two quantized matmul outputs (`t2` -> slot 0, `t4` ->
/// slot 1) keep both A-bank tenants live across the third matmul, so the
/// third quantizing ScaleShift co-locates its `t6` output above `t4` in
/// A0 (row 8 on the 8-row pitch). The residual Add of slot 0 then reads
/// `t6` at `row_off_a = 8`, and the following matmul (A-operand `t6` at
/// row 8) evicts only its row-0 window — A-storing the *live* `t4` below
/// it while `t6` stays resident and is itself A-stored from row 8 before
/// the A-load re-reads it. The whole block must stay bit-exact vs the
/// golden.
#[test]
fn e2e_residual_colocation_rowoff_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![
        mm(8, 8, 8),
        LayerSpec::ResidualSave { slot: 0 },
        mm(8, 8, 8),
        LayerSpec::ResidualSave { slot: 1 },
        mm(8, 8, 8),
        LayerSpec::ResidualSave { slot: 2 },
        LayerSpec::ResidualAdd { slot: 0 },
        mm(8, 8, 8),
        LayerSpec::ResidualAdd { slot: 1 },
        LayerSpec::ResidualAdd { slot: 2 },
    ])?;
    // The co-located tenant is addressed by a non-zero A row offset: both
    // the in-bank Adds (dst bank) and the lazy A-store of the co-located
    // tenant carry it.
    assert!(
        s.uops.iter().any(|u| {
            u.kind == UopKind::VecPost
                && u.vec_op == sdac_ir::microcode::VecKind::Add as u8
                && u.row_off_a > 0
        }),
        "an in-bank Add must read the co-located tenant at a non-zero row offset"
    );
    assert!(
        s.uops
            .iter()
            .any(|u| u.kind == UopKind::DmaStore && u.row_off_a > 0),
        "the lazy A-store must read the co-located tenant at a non-zero row offset"
    );
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Hand-built `Program` substrate (the Sub/Scale/Conv1D primitives have
/// no `LayerSpec` — they are internal ops): x (8x8 A8 input) -> mm (8x8
/// W) -> c0 (C) -> SS -> x8 (A8) -> Extend -> x8c (C).
fn stream_base() -> (Vec<Tensor>, Vec<PrimOp>) {
    let ss = PrimOp::Vec(VecOp {
        kind: VecKind::ScaleShift,
        in1: 2,
        in2: NO_TENSOR,
        out: 3,
        m: 8,
        n: 8,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: sdac_ir::fp::shift_to_bits(8, 8) as u8,
        in1_bits: 32,
        in2_bits: 0,
        out_bits: 8,
        pos: 0,
        kv_mask: false,
    });
    let extend = PrimOp::Vec(VecOp {
        kind: VecKind::Extend,
        in1: 3,
        in2: NO_TENSOR,
        out: 4,
        m: 8,
        n: 8,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: 0,
        in1_bits: 8,
        in2_bits: 0,
        out_bits: 8,
        pos: 0,
        kv_mask: false,
    });
    (
        vec![
            Tensor {
                id: 0,
                name: "x".into(),
                rows: 8,
                cols: 8,
                bits: 8,
                domain: Domain::A8,
                persistent: false,
            },
            Tensor {
                id: 1,
                name: "w".into(),
                rows: 8,
                cols: 8,
                bits: 8,
                domain: Domain::W,
                persistent: false,
            },
            Tensor {
                id: 2,
                name: "c0".into(),
                rows: 8,
                cols: 8,
                bits: 32,
                domain: Domain::C,
                persistent: false,
            },
            Tensor {
                id: 3,
                name: "x8".into(),
                rows: 8,
                cols: 8,
                bits: 8,
                domain: Domain::A8,
                persistent: false,
            },
            Tensor {
                id: 4,
                name: "x8c".into(),
                rows: 8,
                cols: 8,
                bits: 8,
                domain: Domain::C,
                persistent: false,
            },
        ],
        vec![
            PrimOp::MatMul(MatMul {
                a: 0,
                b: 1,
                c: 2,
                m: 8,
                n: 8,
                k: 8,
                a_off: 0,
                b_off: 0,
                c_off: 0,
                weight: Precision::Int8,
            }),
            ss,
            extend,
        ],
    )
}

/// Build a schedule for a hand-built `Program` and run it on the harness
/// to `halt`.
fn run_program(p: &Program, c: &HwConfig) -> Result<(Harness, sdac_compiler::Schedule)> {
    let plan = build_plan(p, c)?;
    let sched = schedule(p, &plan, c)?;
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut h = Harness::new(c, sched.uops.len() as u32, ext_len)?;
    fill_ext(&mut h.ext, p, &plan)?;
    h.load_program(&sched.uops)?;
    h.run_single_pass(0, sched.subroutines[1].start_pc, 1_000_000)?;
    Ok((h, sched))
}

/// Sub (doc §2.2/§4.3): two quantized streams (x8, y8) in two A banks,
/// `y8 = clamp8(x8 - y8)` in place on y8 — the exact Add mirror,
/// bit-exact vs the golden.
#[test]
fn e2e_sub_bit_exact() -> Result<()> {
    let (mut tensors, mut ops) = stream_base();
    tensors.extend([
        Tensor {
            id: 5,
            name: "w2".into(),
            rows: 8,
            cols: 8,
            bits: 8,
            domain: Domain::W,
            persistent: false,
        },
        Tensor {
            id: 6,
            name: "c1".into(),
            rows: 8,
            cols: 8,
            bits: 32,
            domain: Domain::C,
            persistent: false,
        },
        Tensor {
            id: 7,
            name: "y8".into(),
            rows: 8,
            cols: 8,
            bits: 8,
            domain: Domain::A8,
            persistent: false,
        },
    ]);
    ops.push(PrimOp::MatMul(MatMul {
        a: 3,
        b: 5,
        c: 6,
        m: 8,
        n: 8,
        k: 8,
        a_off: 0,
        b_off: 0,
        c_off: 0,
        weight: Precision::Int8,
    }));
    ops.push(PrimOp::Vec(VecOp {
        kind: VecKind::ScaleShift,
        in1: 6,
        in2: NO_TENSOR,
        out: 7,
        m: 8,
        n: 8,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: sdac_ir::fp::shift_to_bits(8, 8) as u8,
        in1_bits: 32,
        in2_bits: 0,
        out_bits: 8,
        pos: 0,
        kv_mask: false,
    }));
    ops.push(PrimOp::Vec(VecOp {
        kind: VecKind::Sub,
        in1: 3,
        in2: 7,
        out: 7,
        m: 8,
        n: 8,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: 0,
        in1_bits: 8,
        in2_bits: 8,
        out_bits: 8,
        pos: 0,
        kv_mask: false,
    }));
    let p = Program::single("e2e-sub", 7, tensors, ops, 0, 7);
    let (h, _s) = run_program(&p, &cfg())?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Scale (doc §2.2/§4.3): in place on the Int8-in-C stream, factor
/// u = 200 (~1.5625x, exercises the Int8 clamp); the factor rides
/// `scale_u` with the uop's `shift` slot reserved-zero.
#[test]
fn e2e_scale_bit_exact() -> Result<()> {
    let (tensors, mut ops) = stream_base();
    ops.push(PrimOp::Vec(VecOp {
        kind: VecKind::Scale,
        in1: 4,
        in2: NO_TENSOR,
        out: 4,
        m: 8,
        n: 8,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: 200,
        in1_bits: 8,
        in2_bits: 0,
        out_bits: 8,
        pos: 0,
        kv_mask: false,
    }));
    let p = Program::single("e2e-scale", 7, tensors, ops, 0, 4);
    let (h, s) = run_program(&p, &cfg())?;
    // The factor rides scale_u; the shift slot stays 0.
    let sc = s
        .uops
        .iter()
        .find(|u| u.kind == UopKind::VecPost && u.vec_op == VecKind::Scale as u8)
        .expect("the Scale uop");
    assert_eq!(sc.scale_u, 200);
    assert_eq!(sc.shift, 0);
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Conv1D K=4, cross-bank (doc §2.2/§4.3): the 4x8 Int8 weight rows
/// (a W tensor) A-load into the bank mirrored on the x bank, the V_WL
/// preamble captures the taps, and the pipe sweeps the 8 rows depthwise
/// causal (zero-padded below row 0) into a second C bank.
#[test]
fn e2e_conv1d_bit_exact() -> Result<()> {
    let (mut tensors, mut ops) = stream_base();
    tensors.extend([
        Tensor {
            id: 5,
            name: "wcv".into(),
            rows: 4,
            cols: 8,
            bits: 8,
            domain: Domain::W,
            persistent: false,
        },
        Tensor {
            id: 6,
            name: "yc".into(),
            rows: 8,
            cols: 8,
            bits: 8,
            domain: Domain::C,
            persistent: false,
        },
    ]);
    ops.push(PrimOp::Vec(VecOp {
        kind: VecKind::Conv1D,
        in1: 4,
        in2: 5,
        out: 6,
        m: 8,
        n: 8,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: 4,
        in1_bits: 8,
        in2_bits: 8,
        out_bits: 8,
        pos: 0,
        kv_mask: false,
    }));
    let p = Program::single("e2e-conv1d", 7, tensors, ops, 0, 6);
    let (h, _s) = run_program(&p, &cfg())?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Conv1D K=1 in place: the output is the x stream itself — the C read
/// latches each row before the previous row's C write, so in place is
/// legal for every K.
#[test]
fn e2e_conv1d_k1_inplace_bit_exact() -> Result<()> {
    let (mut tensors, mut ops) = stream_base();
    tensors.push(Tensor {
        id: 5,
        name: "wcv".into(),
        rows: 1,
        cols: 8,
        bits: 8,
        domain: Domain::W,
        persistent: false,
    });
    ops.push(PrimOp::Vec(VecOp {
        kind: VecKind::Conv1D,
        in1: 4,
        in2: 5,
        out: 4,
        m: 8,
        n: 8,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: 1,
        in1_bits: 8,
        in2_bits: 8,
        out_bits: 8,
        pos: 0,
        kv_mask: false,
    }));
    let p = Program::single("e2e-conv1d-k1", 7, tensors, ops, 0, 4);
    let (h, s) = run_program(&p, &cfg())?;
    let cv = s
        .uops
        .iter()
        .find(|u| u.kind == UopKind::VecPost && u.vec_op == VecKind::Conv1D as u8)
        .expect("the Conv1D uop");
    assert_eq!(cv.src, cv.dst, "K=1 in place on the x bank");
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Guards the `fill_ext` / `golden_run` input convention against drift: the
/// staged input bytes are exactly the seeded Int8 draws, row-major.
#[test]
fn e2e_input_draw_matches_golden_convention() {
    let (p, plan) = program_of(vec![mm(8, 8, 8)]);
    let mut ext = vec![0u8; plan.total_bytes as usize];
    fill_ext(&mut ext, &p, &plan).expect("fills");
    let region = plan.region(p.input()).expect("input region");
    let mut rng = XorShift64::new(p.seed);
    for r in 0..8u32 {
        for c in 0..8u32 {
            let v = rng.int8();
            let off = region.ext_addr as usize + r as usize * 8 + c as usize;
            assert_eq!((ext[off] as i8) as i32, v, "input[{r}][{c}]");
        }
    }
}

// ---- stateful KV-cache prefill + decode (doc §5.1) ------------------------
//
// One `Harness`, one uop ROM `[boot, prefill, decode]`: boot (MBIST
// self-test + harvest) runs once, then `prefill` ingests the prompt
// (m = prefill_len) at pos_offset 0, then `decode` is re-entered once per
// step at the step's pos_offset — **no `rst_n` toggle between calls** (the
// `colinv` / MBIST calibration and the off-chip `ext` survive, so the
// persistent KV caches / GDN state carry across the runs). Every step is
// checked bit-exact against the golden interpreter's `run_sub` at the same
// pos_offset against the same staged image.

/// The cached test model: a FusedAttention sub-layer followed by a
/// GatedDeltaNet sub-layer, `m` token rows, `d` wide, `heads` heads.
/// `max_seq_len = Some(max_seq)` turns on the cached lowering (every
/// FusedAttention gets a KV cache, every GatedDeltaNet a persistent state —
/// Decision 9).
fn cached_graph(
    m: u32,
    d: u32,
    heads: u32,
    max_seq: u32,
    kv_heads: Option<u32>,
    rope_dim: Option<u32>,
) -> ModelGraph {
    ModelGraph {
        name: "e2e-cached".into(),
        max_seq_len: Some(max_seq),
        seed: 7,
        layers: vec![
            LayerSpec::FusedAttention {
                m,
                d,
                heads,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads,
                rope_dim,
            },
            LayerSpec::GatedDeltaNet {
                m,
                d,
                heads,
                weight: Precision::Int8,
                act: Precision::Int8,
            },
        ],
    }
}

/// Read a tensor's off-chip region back into row-major i32 values (the
/// readback `check_output` uses, generalized to any staged tensor — a
/// subroutine's input or output, not just `Program::output`).
fn read_tensor(h: &Harness, plan: &TensorPlan, c: &HwConfig, p: &Program, t: u32) -> Vec<i32> {
    let tensor = p.tensor(t).expect("tensor");
    let region = plan.region(t).expect("region");
    let mut out = vec![0i32; (tensor.rows * tensor.cols) as usize];
    for r in 0..tensor.rows {
        for cc in 0..tensor.cols {
            let off = region.elem_off(c, r, cc) as usize;
            out[(r * tensor.cols + cc) as usize] = match tensor.domain {
                Domain::C => {
                    i32::from_le_bytes([h.ext[off], h.ext[off + 1], h.ext[off + 2], h.ext[off + 3]])
                }
                Domain::A8 => h.ext[off] as i8 as i32,
                Domain::W => panic!("weight tensor {t} read back as output"),
            };
        }
    }
    out
}

/// The cached flow on the harness: boot once, prefill at pos_offset 0, then
/// `decode` re-entered once per step at pos_offset = prefill_len .. max_seq-1.
/// Returns the harness output for prefill and each decode step (row-major).
fn run_cached(
    p: &Program,
    plan: &TensorPlan,
    sched: &sdac_compiler::Schedule,
    c: &HwConfig,
    prefill_len: u32,
    max_seq: u32,
) -> Result<(Harness, Vec<Vec<i32>>)> {
    let boot_pc = sched.subroutines[0].start_pc;
    let prefill_pc = sched.subroutines[1].start_pc;
    let decode_pc = sched.subroutines[2].start_pc;
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut h = Harness::new(c, sched.uops.len() as u32, ext_len)?;
    fill_ext(&mut h.ext, p, plan)?;
    h.load_program(&sched.uops)?;

    let mut outputs = Vec::new();
    // Boot: MBIST self-test + harvest (HALT).
    h.start_at(boot_pc, 0)?;
    h.run_to_halt(2_000_000)?;
    // Prefill at pos_offset 0.
    h.start_at(prefill_pc, 0)?;
    h.run_to_halt(2_000_000)?;
    outputs.push(read_tensor(&h, plan, c, p, p.subroutines[0].output));
    // Decode steps at the step's pos_offset.
    for t in prefill_len..max_seq {
        h.start_at(decode_pc, t)?;
        h.run_to_halt(2_000_000)?;
        outputs.push(read_tensor(&h, plan, c, p, p.subroutines[1].output));
    }
    Ok((h, outputs))
}

/// The cached flow on the golden: the same staged image, `run_sub` per
/// subroutine run in the same order. Returns the golden outputs.
fn golden_cached(
    p: &Program,
    plan: &TensorPlan,
    prefill_len: u32,
    max_seq: u32,
) -> Result<Vec<Vec<i32>>> {
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut ext = vec![0u8; ext_len];
    fill_ext(&mut ext, p, plan)?;
    let mut outputs = Vec::new();
    outputs.push(golden_run_sub(p, plan, &mut ext, 0, 0)?);
    for t in prefill_len..max_seq {
        outputs.push(golden_run_sub(p, plan, &mut ext, 1, t)?);
    }
    Ok(outputs)
}

/// The stateful KV-cache flow, bit-exact: prefill + every decode step on the
/// harness matches the golden `run_sub` at the same pos_offset, against one
/// staged image and one `[boot, prefill, decode]` ROM (no reset between).
#[test]
fn e2e_cached_prefill_decode_bit_exact() -> Result<()> {
    let c = cfg();
    let (prefill_len, max_seq) = (4u32, 8u32);
    let g = cached_graph(prefill_len, 8, 2, max_seq, None, None);
    let p = lower_cached(&g, &c, prefill_len, max_seq)?;
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;
    assert_eq!(sched.subroutines.len(), 3, "boot + prefill + decode");

    let (_h, hw) = run_cached(&p, &plan, &sched, &c, prefill_len, max_seq)?;
    let golden = golden_cached(&p, &plan, prefill_len, max_seq)?;
    assert_eq!(hw.len(), golden.len(), "one prefill + one output per step");
    assert_eq!(hw[0], golden[0], "prefill output");
    for (i, t) in (prefill_len..max_seq).enumerate() {
        assert_eq!(hw[i + 1], golden[i + 1], "decode output at pos_offset {t}");
    }
    Ok(())
}

/// The same flow with grouped-query attention and partial RoPE (the decode
/// K^T re-pack reads the GQA group cache; RoPE's position rides the runtime
/// `pos_offset` port): still bit-exact vs the golden.
#[test]
fn e2e_cached_gqa_rope_bit_exact() -> Result<()> {
    let c = cfg();
    let (prefill_len, max_seq) = (4u32, 8u32);
    // d=8, heads=2, kv_heads=1 (one KV group), rope_dim=4 (partial, even,
    // <= d_h = 4).
    let g = cached_graph(prefill_len, 8, 2, max_seq, Some(1), Some(4));
    let p = lower_cached(&g, &c, prefill_len, max_seq)?;
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;

    let (_h, hw) = run_cached(&p, &plan, &sched, &c, prefill_len, max_seq)?;
    let golden = golden_cached(&p, &plan, prefill_len, max_seq)?;
    assert_eq!(hw[0], golden[0], "prefill output");
    for (i, t) in (prefill_len..max_seq).enumerate() {
        assert_eq!(hw[i + 1], golden[i + 1], "decode output at pos_offset {t}");
    }
    Ok(())
}
