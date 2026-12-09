//! End-to-end tests of the full NPU (`npu_top`) driven through the
//! off-chip [`crate::harness::Harness`]: uop boot-load, start, run-to-halt,
//! and bit-exact verification against the golden model (doc §9.3).

use k4core_hdl::word::Word;
use k4core_ir::microcode::{MicroOp, BANK_A0, BANK_C0, BANK_W0};
use k4core_ir::{HwConfig, Precision};

use crate::harness::Harness;

/// The fast test config (8x8 Int8, 32/32/16 KiB, 128-bit bus).
pub use crate::harness::test_cfg;

/// Same geometry as [`test_cfg`] but with 1 KiB scratchpads: the MBIST
/// sweep (4 x max slice depth) stays short, so the self-test/harvest
/// e2e test runs in a few hundred simulated cycles.
fn small_cfg() -> HwConfig {
    HwConfig {
        weight_sram_kb: 1,
        act_sram_kb: 1,
        acc_sram_kb: 1,
        ..test_cfg()
    }
}

fn a_val(i: u32, k: u32) -> i8 {
    ((i * 7 + k * 3) % 13) as i8 - 6
}
fn w_val(k: u32, j: u32) -> i8 {
    ((k * 5 + j * 11) % 11) as i8 - 5
}

/// Golden 8x8x8 Int8 matmul: C[i][j] = sum_k a(i,k) * w(k,j).
fn golden_c() -> [[i32; 8]; 8] {
    let mut c = [[0i32; 8]; 8];
    for i in 0..8u32 {
        for j in 0..8u32 {
            for k in 0..8u32 {
                c[i as usize][j as usize] += i32::from(a_val(i, k)) * i32::from(w_val(k, j));
            }
        }
    }
    c
}

/// Fill the external memory with the standard A@0 / W@64 / C@128 layout.
fn fill_ext(h: &mut Harness) {
    for i in 0..8u32 {
        for k in 0..8u32 {
            h.ext[i as usize * 8 + k as usize] = a_val(i, k) as u8;
        }
    }
    for k in 0..8u32 {
        for j in 0..8u32 {
            h.ext[64 + k as usize * 8 + j as usize] = w_val(k, j) as u8;
        }
    }
}

/// Assert the off-chip C region equals `expect` (little-endian i32 words).
fn check_ext_c(h: &Harness, expect: &[[i32; 8]; 8]) {
    for i in 0..8u32 {
        for j in 0..8u32 {
            let off = 128 + (i * 8 + j) as usize * 4;
            let v =
                i32::from_le_bytes([h.ext[off], h.ext[off + 1], h.ext[off + 2], h.ext[off + 3]]);
            assert_eq!(v, expect[i as usize][j as usize], "C[{i}][{j}]");
        }
    }
}

/// Ternary weight pattern: hits all of {-1, 0, 1}.
fn w3_val(k: u32, j: u32) -> i8 {
    match (k + j) % 3 {
        0 => -1,
        1 => 0,
        _ => 1,
    }
}

/// Golden 8x8x8 ternary matmul: C[i][j] = sum_k a(i,k) * w3(k,j).
fn golden_c_ternary() -> [[i32; 8]; 8] {
    let mut c = [[0i32; 8]; 8];
    for i in 0..8u32 {
        for j in 0..8u32 {
            for k in 0..8u32 {
                c[i as usize][j as usize] += i32::from(a_val(i, k)) * i32::from(w3_val(k, j));
            }
        }
    }
    c
}

/// Fill ext with the standard A@0 layout and the ternary W@64 layout.
fn fill_ext_ternary(h: &mut Harness) {
    for i in 0..8u32 {
        for k in 0..8u32 {
            h.ext[i as usize * 8 + k as usize] = a_val(i, k) as u8;
        }
    }
    for k in 0..8u32 {
        for j in 0..8u32 {
            h.ext[64 + k as usize * 8 + j as usize] = w3_val(k, j) as u8;
        }
    }
}

#[test]
fn top_build_smoke() {
    let cfg = test_cfg();
    let h = Harness::new(&cfg, 8, 384).expect("build npu_top");
    // Idle after reset: no unit busy, no halt, PC at 0.
    assert_eq!(h.output("array_busy").expect("b").as_u64(), 0, "arr idle");
    assert_eq!(h.output("dma_busy").expect("b").as_u64(), 0, "dma idle");
    assert_eq!(h.output("vec_busy").expect("b").as_u64(), 0, "vec idle");
    assert_eq!(h.output("selftest_fail").expect("f").as_u64(), 0);
    assert_eq!(h.output("halt").expect("h").as_u64(), 0, "no halt yet");
    assert_eq!(h.output("uop_pc").expect("p").as_u64(), 0, "pc at 0");
}

#[test]
fn top_matmul_roundtrip_via_uops() {
    let cfg = test_cfg();
    let mut h = Harness::new(&cfg, 8, 384).expect("build");
    fill_ext(&mut h);

    let uops = [
        MicroOp::dma_load_shape(BANK_A0, 0, 8, 8, 8),
        MicroOp::dma_load_shape(BANK_W0, 64, 8, 8, 8),
        MicroOp::compute(BANK_C0, true, 0, 0, 0, 8, 8, 8),
        MicroOp::dma_store_shape(BANK_C0, 128, 8, 8, 32),
        MicroOp::halt(),
    ];
    h.load_program(&uops).expect("load program");
    h.start().expect("start");
    h.run_to_halt(20_000).expect("halts");

    // The stored C is bit-exact against the golden Int8 matmul.
    check_ext_c(&h, &golden_c());

    let stats = h.stats().expect("stats");
    assert_eq!(stats.macs, 8 * 8 * 8, "one tile = 512 MACs");
    assert!(stats.dma_bytes > 0, "DMA moved data");
    // The tile sweeps the full physical width: kt + 2*mt + pcols - 1 cycles.
    assert!(stats.array_cycles >= 31, "array busy for the whole tile");
    assert_eq!(h.output("selftest_fail").expect("f").as_u64(), 0);
}

/// Ternary precision end-to-end (doc §9.6): the same 8x8x8 matmul with
/// `precision = Ternary`. The ternary PE replaces the multiplier with a
/// conditional add/subtract (`b==1 -> +a`, `b==0 -> 0`, `b==-1 -> -a`), which
/// is bit-exact against the golden's `a*b` for `b in {-1,0,1}`. The weight
/// bytes are laid out identically to Int8 (8 bits each: 0xFF = -1), so the
/// uop program and DMA shapes are unchanged.
#[test]
fn top_ternary_matmul_e2e() {
    let cfg = HwConfig {
        precision: Precision::Ternary,
        ..small_cfg()
    };
    let mut h = Harness::new(&cfg, 8, 384).expect("build ternary npu_top");
    fill_ext_ternary(&mut h);

    let uops = [
        MicroOp::dma_load_shape(BANK_A0, 0, 8, 8, 8),
        MicroOp::dma_load_shape(BANK_W0, 64, 8, 8, 8),
        MicroOp::compute(BANK_C0, true, 0, 0, 0, 8, 8, 8),
        MicroOp::dma_store_shape(BANK_C0, 128, 8, 8, 32),
        MicroOp::halt(),
    ];
    h.load_program(&uops).expect("load program");
    h.start().expect("start");
    h.run_to_halt(20_000).expect("halts");

    check_ext_c(&h, &golden_c_ternary());

    let stats = h.stats().expect("stats");
    assert_eq!(stats.macs, 8 * 8 * 8, "one tile = 512 MACs");
    assert_eq!(h.output("selftest_fail").expect("f").as_u64(), 0);
}

/// Defective-column harvest end-to-end (doc §9.3): a stuck-at-0 physical
/// column is found by the self-test (PE check), harvest remaps the logical
/// column onto the spare, and a subsequent matmul is still bit-exact.
#[test]
fn top_harvest_e2e() {
    let cfg = small_cfg();
    let pcols = cfg.phys_cols();
    let rows = cfg.pe_rows;
    let mut h = Harness::new(&cfg, 8, 384).expect("build");
    fill_ext(&mut h);

    // Stuck-at-0 on every PE of physical column 3 (bit i*pcols + 3).
    let mut inj = Word::new(rows * pcols);
    for i in 0..rows {
        inj.set_bit(i * pcols + 3, 1);
    }
    h.set_defect_inj(&inj).expect("defect_inj");

    let uops = [
        MicroOp::self_test(),
        MicroOp::harvest(),
        MicroOp::dma_load_shape(BANK_A0, 0, 8, 8, 8),
        MicroOp::dma_load_shape(BANK_W0, 64, 8, 8, 8),
        MicroOp::compute(BANK_C0, true, 0, 0, 0, 8, 8, 8),
        MicroOp::dma_store_shape(BANK_C0, 128, 8, 8, 32),
        MicroOp::halt(),
    ];
    h.load_program(&uops).expect("load program");
    h.start().expect("start");
    h.run_to_halt(200_000).expect("halts");

    // The self-test found exactly the injected column, no false fatal.
    assert_eq!(
        h.output("selftest_fail").expect("f").as_u64(),
        0,
        "no fatal A-bank fault"
    );
    assert_eq!(
        h.output("defect_col").expect("d").as_u64(),
        1 << 3,
        "only physical column 3 is defective"
    );

    // The matmul ran through the harvested col_map: the spare physical
    // column computed logical column 3, so the stored C is still golden.
    check_ext_c(&h, &golden_c());

    // MACs = 512 (the 8x8x8 compute) + 56 (the PE test: 8 cols x 8 rows x
    // k_t=1, minus the 8 defective PEs of physical column 3, which the
    // mac_count's fault gate excludes).
    let stats = h.stats().expect("stats");
    assert_eq!(stats.macs, 512 + 56, "compute + PE test (col-3 defective)");
}
