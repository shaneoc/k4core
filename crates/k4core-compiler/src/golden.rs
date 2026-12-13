//! The golden interpreter (doc §5.1): walks the `Program` op list and
//! reproduces the hardware's bit-exact value flow.
//!
//! - matmuls accumulate in i64 and truncate to i32 (the PE accumulator is
//!   i32; wrapping is equivalent mod 2^32, and the head-accumulated Y
//!   matches the bank's wrapping 32-bit RMW adds);
//! - every vector op calls the shared `ir::fp` functions, which the RTL
//!   mirrors bit-for-bit;
//! - C-domain tensors store *word* values: every hardware C word holds the
//!   true sign-extended value, so the stored i32 is exactly the word the
//!   pipe would see (including the Int8-in-C regions, whose words hold the
//!   Int8 value sign-extended);
//! - a matmul's B operand is either a weight tensor — drawn from
//!   `weight_seed(seed, op_index)` exactly as [`fill_ext`] stages the
//!   off-chip block — or a computed A8 region (the FusedAttention A->W
//!   re-packs), taken from the program data.

use anyhow::{bail, Result};
use k4core_ir::fp;
use k4core_ir::microcode::VecKind;
use k4core_ir::rng::XorShift64;
use k4core_ir::Precision;

use crate::plan::TensorPlan;
use crate::program::{Domain, PrimOp, Program};

/// Run the program and return the output tensor's values (row-major i32).
pub fn run(program: &Program) -> Result<Vec<i32>> {
    let mut data = run_all(program)?;
    let out_t = program.tensor(program.output)?;
    let vals = data
        .get_mut(program.output as usize)
        .and_then(std::option::Option::take)
        .ok_or_else(|| anyhow::anyhow!("output tensor not produced"))?;
    Ok(vals
        .into_iter()
        .take((out_t.rows * out_t.cols) as usize)
        .collect())
}

/// Run the program and return every produced tensor's final values,
/// indexed by tensor id (row-major i32). Weight tensors are never
/// produced (they are only read off-chip) and stay `None`.
///
/// The staged off-chip regions of a run hold exactly these values at
/// halt: a region's final content is the last value stored into it, and
/// every tile/store of a region lands the corresponding slice of the
/// tensor's final data.
pub fn run_all(program: &Program) -> Result<Vec<Option<Vec<i32>>>> {
    let mut data: Vec<Option<Vec<i32>>> = vec![None; program.tensors.len()];

    // Model input: seeded Int8 draws, row-major.
    let in_t = program.tensor(program.input)?;
    let mut rng = XorShift64::new(program.seed);
    let mut vals = Vec::with_capacity((in_t.rows * in_t.cols) as usize);
    for _ in 0..in_t.rows * in_t.cols {
        vals.push(rng.int8());
    }
    data[in_t.id as usize] = Some(vals);

    for (i, op) in program.ops.iter().enumerate() {
        match op {
            PrimOp::MatMul(mm) => {
                let a_t = program.tensor(mm.a)?;
                let a = data[mm.a as usize].as_ref().ok_or_else(|| {
                    anyhow::anyhow!("op {i}: matmul A tensor {} not produced", mm.a)
                })?;
                let b = if program.tensor(mm.b)?.domain == Domain::W {
                    // The off-chip block (tensor, b_off) is staged by the
                    // first op that uses it — the DMA re-reads those same
                    // bytes for every later user, so the golden must draw
                    // with that op's seed.
                    let filler = first_b_consumer(program, mm.b, mm.b_off)?;
                    weight_draw(program, filler, mm.k, mm.n, mm.weight)
                } else {
                    data[mm.b as usize].clone().ok_or_else(|| {
                        anyhow::anyhow!("op {i}: matmul B tensor {} not produced", mm.b)
                    })?
                };
                let c_old = data[mm.c as usize].clone().unwrap_or_default();
                let mut c = vec![0i32; (mm.m * mm.n) as usize];
                for r in 0..mm.m {
                    for j in 0..mm.n {
                        let mut acc: i64 = 0;
                        for t in 0..mm.k {
                            let av =
                                a[r as usize * a_t.cols as usize + mm.a_off as usize + t as usize];
                            let bv = b[t as usize * mm.n as usize + j as usize];
                            acc += i64::from(av) * i64::from(bv);
                        }
                        let base = c_old
                            .get(r as usize * mm.n as usize + j as usize)
                            .copied()
                            .unwrap_or(0);
                        c[r as usize * mm.n as usize + j as usize] = (i64::from(base) + acc) as i32;
                    }
                }
                data[mm.c as usize] = Some(c);
            }
            PrimOp::Vec(v) => {
                let in1 = data[v.in1 as usize].as_ref().ok_or_else(|| {
                    anyhow::anyhow!("op {i}: vec in1 tensor {} not produced", v.in1)
                })?;
                let in2 = (v.in2 != crate::program::NO_TENSOR)
                    .then(|| data[v.in2 as usize].as_ref())
                    .flatten();
                let mut o = vec![0i32; (v.m * v.n) as usize];
                if v.kind == VecKind::Conv1D {
                    // Depthwise causal over the m axis: the per-column
                    // delay state spans rows, so the golden computes the
                    // whole m x n region at once. The weights are a
                    // W-domain tensor drawn from the first consumer's
                    // seed (the same draw [`fill_ext`] stages).
                    let w = vec_weight_draw(program, v.in2)?;
                    o.copy_from_slice(&fp::conv1d(
                        &in1[..(v.m * v.n) as usize],
                        v.m,
                        v.n,
                        &w,
                        u32::from(v.shift),
                    ));
                } else {
                    for r in 0..v.m {
                        match v.kind {
                            VecKind::ScaleShift => {
                                for j in 0..v.n {
                                    o[r as usize * v.n as usize + j as usize] = fp::scale_shift(
                                        in1[r as usize * v.n as usize + j as usize],
                                        u32::from(v.shift),
                                        0,
                                        v.out_bits,
                                    );
                                }
                            }
                            // Sign-extension is the identity on the stored value.
                            VecKind::Extend => {
                                for j in 0..v.n {
                                    o[r as usize * v.n as usize + j as usize] =
                                        in1[r as usize * v.n as usize + j as usize];
                                }
                            }
                            VecKind::Silu => {
                                for j in 0..v.n {
                                    o[r as usize * v.n as usize + j as usize] =
                                        fp::silu16(in1[r as usize * v.n as usize + j as usize]);
                                }
                            }
                            VecKind::RmsNorm => {
                                let row: Vec<i32> = (0..v.n)
                                    .map(|j| in1[r as usize * v.n as usize + j as usize])
                                    .collect();
                                let y = fp::rmsnorm_row(&row);
                                for j in 0..v.n {
                                    o[r as usize * v.n as usize + j as usize] = y[j as usize];
                                }
                            }
                            VecKind::L2Norm => {
                                let row: Vec<i32> = (0..v.n)
                                    .map(|j| in1[r as usize * v.n as usize + j as usize])
                                    .collect();
                                let y = fp::l2norm_row(&row);
                                for j in 0..v.n {
                                    o[r as usize * v.n as usize + j as usize] = y[j as usize];
                                }
                            }
                            VecKind::Softmax => {
                                let row: Vec<i32> = (0..v.n)
                                    .map(|j| in1[r as usize * v.n as usize + j as usize])
                                    .collect();
                                let y = fp::softmax_row(&row, u32::from(v.shift));
                                for j in 0..v.n {
                                    o[r as usize * v.n as usize + j as usize] = y[j as usize];
                                }
                            }
                            VecKind::Transpose => {
                                for j in 0..v.n {
                                    o[j as usize * v.m as usize + r as usize] =
                                        in1[r as usize * v.n as usize + j as usize];
                                }
                            }
                            VecKind::SwiGLU => {
                                let in2 = in2.ok_or_else(|| {
                                    anyhow::anyhow!("op {i}: SwiGLU in2 tensor not produced")
                                })?;
                                for j in 0..v.n {
                                    o[r as usize * v.n as usize + j as usize] = fp::swiglu(
                                        in1[r as usize * v.n as usize + j as usize],
                                        in2[r as usize * v.n as usize + j as usize],
                                    );
                                }
                            }
                            // Squared ReLU, in place on the Int8-in-C region.
                            VecKind::Relu2 => {
                                for j in 0..v.n {
                                    o[r as usize * v.n as usize + j as usize] = fp::relu2(
                                        in1[r as usize * v.n as usize + j as usize],
                                        u32::from(v.shift),
                                    );
                                }
                            }
                            // Rotary embedding, in place: the region is the
                            // tensor's columns off1..off1+d_h (off1 == 0 for
                            // the per-head attention tensors), position =
                            // row + pos.
                            VecKind::RoPE => {
                                let cols = in1.len() / v.m as usize;
                                let row: Vec<i32> = (0..v.n)
                                    .map(|j| in1[r as usize * cols + v.off1 as usize + j as usize])
                                    .collect();
                                let y = fp::rope_row(&row, r + v.pos, v.n, v.off2);
                                for j in 0..v.n {
                                    o[r as usize * v.n as usize + j as usize] = y[j as usize];
                                }
                            }
                            // Residual add: out == in2, in1 from its own A bank.
                            VecKind::Add => {
                                let in2 = in2.ok_or_else(|| {
                                    anyhow::anyhow!("op {i}: Add in2 tensor not produced")
                                })?;
                                for j in 0..v.n {
                                    o[r as usize * v.n as usize + j as usize] = fp::add8(
                                        in1[r as usize * v.n as usize + j as usize],
                                        in2[r as usize * v.n as usize + j as usize],
                                    );
                                }
                            }
                            // Residual subtract: the exact Add mirror
                            // (y = in1 - in2, out == in2).
                            VecKind::Sub => {
                                let in2 = in2.ok_or_else(|| {
                                    anyhow::anyhow!("op {i}: Sub in2 tensor not produced")
                                })?;
                                for j in 0..v.n {
                                    o[r as usize * v.n as usize + j as usize] = fp::sub8(
                                        in1[r as usize * v.n as usize + j as usize],
                                        in2[r as usize * v.n as usize + j as usize],
                                    );
                                }
                            }
                            // In-place Int8 scale (the GDN decay image).
                            VecKind::Scale => {
                                for j in 0..v.n {
                                    o[r as usize * v.n as usize + j as usize] = fp::scale8(
                                        in1[r as usize * v.n as usize + j as usize],
                                        v.shift,
                                    );
                                }
                            }
                            // Conv1D is handled above the row loop (its
                            // per-column delay state spans rows).
                            VecKind::Conv1D => {}
                        }
                    }
                }
                // In-place RoPE over a sub-view of a wider tensor: write
                // the region back into a copy of the full tensor's data
                // (every other op's output is exactly the region).
                if v.kind == VecKind::RoPE {
                    let mut full = in1.clone();
                    let cols = full.len() / v.m as usize;
                    for r in 0..v.m {
                        for j in 0..v.n {
                            full[r as usize * cols + v.off1 as usize + j as usize] =
                                o[r as usize * v.n as usize + j as usize];
                        }
                    }
                    data[v.out as usize] = Some(full);
                } else {
                    data[v.out as usize] = Some(o);
                }
            }
        }
    }

    Ok(data)
}

/// Draw the B block of matmul op `i`: `k * n` values, row-major, from the
/// op's weight seed and precision. The off-chip plan stages exactly these
/// values into the weight block selected by the op's `b_off`.
pub fn weight_draw(program: &Program, i: usize, k: u32, n: u32, weight: Precision) -> Vec<i32> {
    let mut rng = XorShift64::new(XorShift64::weight_seed(program.seed, i as u64));
    let mut vals = Vec::with_capacity((k * n) as usize);
    for _ in 0..k * n {
        vals.push(match weight {
            Precision::Int8 => rng.int8(),
            Precision::Int4 => rng.int4(),
            Precision::Ternary => rng.ternary(),
        });
    }
    vals
}

/// Stage the off-chip memory for a simulated run: the input region and the
/// weight regions (per-matmul draws, the same values the golden consumes).
/// A/CSlot regions are left zero — the hardware stores them before reading.
pub fn fill_ext(ext: &mut [u8], program: &Program, plan: &TensorPlan) -> Result<()> {
    let in_t = program.tensor(program.input)?;
    let in_region = plan
        .region(program.input)
        .ok_or_else(|| anyhow::anyhow!("plan has no input region"))?;
    let mut rng = XorShift64::new(program.seed);
    for r in 0..in_t.rows {
        for c in 0..in_t.cols {
            let v = rng.int8() as u8;
            let off =
                in_region.ext_addr as usize + r as usize * in_region.stride as usize + c as usize;
            ext[off] = v;
        }
    }

    let mut filled: Vec<(u32, u32)> = Vec::new(); // (tensor, b_off) blocks
    for (i, op) in program.ops.iter().enumerate() {
        if let PrimOp::MatMul(mm) = op {
            let b_t = program.tensor(mm.b)?;
            if b_t.domain != Domain::W || filled.contains(&(mm.b, mm.b_off)) {
                continue;
            }
            let region = plan.region(mm.b).ok_or_else(|| {
                anyhow::anyhow!("op {i}: no off-chip region for weight tensor {}", mm.b)
            })?;
            let vals = weight_draw(program, i, mm.k, mm.n, mm.weight);
            let base = region.block_addr(mm.b_off) as usize;
            let (rows, cols) = region.w_load_shape(mm.b_off);
            for (r, row) in vals.chunks(mm.n as usize).enumerate() {
                if (r as u32) >= rows {
                    anyhow::bail!("op {i}: weight draw has {} rows, block holds {rows}", r + 1);
                }
                for (c, v) in row.iter().enumerate() {
                    ext[base + r * cols as usize + c] = *v as u8;
                }
            }
            filled.push((mm.b, mm.b_off));
        }
    }

    // Conv1D weights: a W tensor consumed only by vec ops is staged by
    // its first consumer (the same draw the golden interpreter uses).
    let mut vec_filled: Vec<u32> = Vec::new();
    for op in program.ops.iter() {
        let v = match op {
            PrimOp::Vec(v) if v.kind == VecKind::Conv1D => v,
            _ => continue,
        };
        if vec_filled.contains(&v.in2) {
            continue;
        }
        let w_t = program.tensor(v.in2)?;
        if w_t.domain != Domain::W {
            continue;
        }
        let region = plan
            .region(v.in2)
            .ok_or_else(|| anyhow::anyhow!("no off-chip region for weight tensor {}", v.in2))?;
        let vals = vec_weight_draw(program, v.in2)?;
        let base = region.ext_addr as usize;
        for (r, row) in vals.chunks(w_t.cols as usize).enumerate() {
            for (c, val) in row.iter().enumerate() {
                ext[base + r * region.stride as usize + c] = *val as u8;
            }
        }
        vec_filled.push(v.in2);
    }
    Ok(())
}

/// The op index that stages the off-chip block `(tensor, b_off)`: the first
/// matmul referencing it (its `weight_draw` is what `fill_ext` writes).
fn first_b_consumer(program: &Program, tensor: u32, b_off: u32) -> Result<usize> {
    for (i, op) in program.ops.iter().enumerate() {
        if let PrimOp::MatMul(mm) = op {
            if mm.b == tensor && mm.b_off == b_off && program.tensor(mm.b)?.domain == Domain::W {
                return Ok(i);
            }
        }
    }
    bail!("weight tensor {tensor} (b_off {b_off}) has no matmul consumer")
}

/// The weight values of a W tensor consumed by a vec op (`Conv1D`
/// weights): drawn exactly as [`fill_ext`] stages its region — from the
/// seed of the first op that references the tensor. A tensor that is
/// also a matmul B operand is a contradiction: the two consumers would
/// draw different off-chip blocks.
fn vec_weight_draw(program: &Program, tensor: u32) -> Result<Vec<i32>> {
    let w_t = program.tensor(tensor)?;
    let mut first_vec: Option<usize> = None;
    for (i, op) in program.ops.iter().enumerate() {
        match op {
            PrimOp::MatMul(mm) if mm.b == tensor => bail!(
                "weight tensor {tensor}: consumed by both a matmul (op {i}) \
                 and a vec op — the two consumers draw different off-chip blocks"
            ),
            PrimOp::Vec(v) if v.in2 == tensor && first_vec.is_none() => {
                first_vec = Some(i);
            }
            _ => {}
        }
    }
    let i =
        first_vec.ok_or_else(|| anyhow::anyhow!("weight tensor {tensor} has no vec consumer"))?;
    Ok(weight_draw(program, i, w_t.rows, w_t.cols, Precision::Int8))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lowering::lower;
    use k4core_ir::model::LayerSpec;
    use k4core_ir::{ModelGraph, Precision};

    fn graph(layers: Vec<LayerSpec>) -> ModelGraph {
        ModelGraph {
            name: "t".into(),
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

    fn input_draws(program: &Program, rows: u32, cols: u32) -> Vec<i32> {
        let mut rng = XorShift64::new(program.seed);
        (0..rows * cols).map(|_| rng.int8()).collect()
    }

    /// Naive Int8 matmul with the hardware's i32 wrap.
    fn naive_mm(a: &[i32], a_cols: u32, b: &[i32], m: u32, n: u32, k: u32) -> Vec<i32> {
        let mut c = vec![0i32; (m * n) as usize];
        for r in 0..m {
            for j in 0..n {
                let mut acc: i64 = 0;
                for t in 0..k {
                    acc += i64::from(a[r as usize * a_cols as usize + t as usize])
                        * i64::from(b[t as usize * n as usize + j as usize]);
                }
                c[r as usize * n as usize + j as usize] = acc as i32;
            }
        }
        c
    }

    #[test]
    fn single_matmul_matches_naive() {
        let p = lower(&graph(vec![mm(8, 8, 8)])).expect("lowers");
        let got = run(&p).expect("runs");
        let x = input_draws(&p, 8, 8);
        let w = weight_draw(&p, 0, 8, 8, Precision::Int8);
        assert_eq!(got, naive_mm(&x, 8, &w, 8, 8, 8));
    }

    #[test]
    fn two_matmul_matches_naive() {
        let p = lower(&graph(vec![mm(8, 8, 8), mm(8, 8, 8)])).expect("lowers");
        let got = run(&p).expect("runs");
        let x = input_draws(&p, 8, 8);
        let c1 = naive_mm(&x, 8, &weight_draw(&p, 0, 8, 8, Precision::Int8), 8, 8, 8);
        // The inserted ScaleShift quantizes with the producer's shift.
        let q = fp::shift_to_bits(8, 8);
        let c1q: Vec<i32> = c1.iter().map(|v| fp::scale_shift(*v, q, 0, 8)).collect();
        let want = naive_mm(&c1q, 8, &weight_draw(&p, 2, 8, 8, Precision::Int8), 8, 8, 8);
        assert_eq!(got, want);
    }

    #[test]
    fn matmul_rmsnorm_matches_naive() {
        let p =
            lower(&graph(vec![mm(8, 8, 8), LayerSpec::RmsNorm { m: 8, n: 8 }])).expect("lowers");
        let got = run(&p).expect("runs");
        let x = input_draws(&p, 8, 8);
        let c1 = naive_mm(&x, 8, &weight_draw(&p, 0, 8, 8, Precision::Int8), 8, 8, 8);
        // RmsNorm reads the Int8-in-C values: quantize, then sign-extend.
        let q = fp::shift_to_bits(8, 8);
        let c8: Vec<i32> = c1.iter().map(|v| fp::scale_shift(*v, q, 0, 8)).collect();
        let mut want = vec![0i32; 64];
        for r in 0..8u32 {
            let row: Vec<i32> = c8[r as usize * 8..(r + 1) as usize * 8].to_vec();
            let y = fp::rmsnorm_row(&row);
            want[r as usize * 8..(r + 1) as usize * 8].copy_from_slice(&y);
        }
        assert_eq!(got, want);
    }

    #[test]
    fn matmul_l2norm_matches_naive() {
        let p = lower(&graph(vec![mm(8, 8, 8), LayerSpec::L2Norm { m: 8, n: 8 }])).expect("lowers");
        let got = run(&p).expect("runs");
        let x = input_draws(&p, 8, 8);
        let c1 = naive_mm(&x, 8, &weight_draw(&p, 0, 8, 8, Precision::Int8), 8, 8, 8);
        // L2Norm reads the Int8-in-C values: quantize, then sign-extend.
        let q = fp::shift_to_bits(8, 8);
        let c8: Vec<i32> = c1.iter().map(|v| fp::scale_shift(*v, q, 0, 8)).collect();
        let mut want = vec![0i32; 64];
        for r in 0..8u32 {
            let row: Vec<i32> = c8[r as usize * 8..(r + 1) as usize * 8].to_vec();
            let y = fp::l2norm_row(&row);
            want[r as usize * 8..(r + 1) as usize * 8].copy_from_slice(&y);
        }
        assert_eq!(got, want);
    }

    #[test]
    fn swiglu_matches_naive() {
        let p = lower(&graph(vec![LayerSpec::SwiGLU {
            m: 8,
            n: 4,
            weight: Precision::Int8,
            act: Precision::Int8,
        }]))
        .expect("lowers");
        let got = run(&p).expect("runs");
        // Input is 8x8 (the gate/up matmuls reduce over k=2n=8); the gate
        // and up regions are 8x4.
        let x = input_draws(&p, 8, 8);
        // Ops: 0 mm(g32, wg), 1 SS, 2 Extend, 3 Silu, 4 mm(u32, wu), 5 SS,
        // 6 SwiGLU.
        let wg = weight_draw(&p, 0, 8, 4, Precision::Int8);
        let wu = weight_draw(&p, 4, 8, 4, Precision::Int8);
        let g32 = naive_mm(&x, 8, &wg, 8, 4, 8);
        let u32 = naive_mm(&x, 8, &wu, 8, 4, 8);
        let shift = fp::shift_to_bits(8, 8);
        let mut want = vec![0i32; 32];
        for idx in 0..32 {
            let g16 = fp::silu16(fp::scale_shift(g32[idx], shift, 0, 8));
            let u8 = fp::scale_shift(u32[idx], shift, 0, 8);
            want[idx] = fp::swiglu(g16, u8);
        }
        assert_eq!(got, want);
    }

    use crate::program::{MatMul, Tensor, VecOp, NO_TENSOR};

    /// The shared substrate: x (8x8 A8 input) -> mm (8x8 W) -> c0 (C) ->
    /// SS -> x8 (A8) -> Extend -> x8c (C). Ops 0..2, tensors 0..4.
    fn stream_prefix() -> (Vec<Tensor>, Vec<PrimOp>) {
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
            shift: fp::shift_to_bits(8, 8) as u8,
            in1_bits: 32,
            in2_bits: 0,
            out_bits: 8,
            pos: 0,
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
        });
        (
            vec![
                Tensor::new(0, "x", 8, 8, 8, Domain::A8),
                Tensor::new(1, "w", 8, 8, 8, Domain::W),
                Tensor::new(2, "c0", 8, 8, 32, Domain::C),
                Tensor::new(3, "x8", 8, 8, 8, Domain::A8),
                Tensor::new(4, "x8c", 8, 8, 8, Domain::C),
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

    /// The quantized x8 stream (the Conv1D/Scale inputs): x -> c0 -> SS.
    fn stream_x8(p: &Program) -> Vec<i32> {
        let x = input_draws(p, 8, 8);
        let c0 = naive_mm(&x, 8, &weight_draw(p, 0, 8, 8, Precision::Int8), 8, 8, 8);
        let q = fp::shift_to_bits(8, 8);
        c0.iter().map(|v| fp::scale_shift(*v, q, 0, 8)).collect()
    }

    /// Sub (doc §2.2): two quantized streams x8 / y8, `y8 = x8 - y8` in
    /// place on y8 (out == in2).
    #[test]
    fn sub_matches_naive() {
        let (mut tensors, mut ops) = stream_prefix();
        tensors.extend([
            Tensor::new(5, "w2", 8, 8, 8, Domain::W),
            Tensor::new(6, "c1", 8, 8, 32, Domain::C),
            Tensor::new(7, "y8", 8, 8, 8, Domain::A8),
        ]);
        ops.extend([
            PrimOp::MatMul(MatMul {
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
            }),
            PrimOp::Vec(VecOp {
                kind: VecKind::ScaleShift,
                in1: 6,
                in2: NO_TENSOR,
                out: 7,
                m: 8,
                n: 8,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: fp::shift_to_bits(8, 8) as u8,
                in1_bits: 32,
                in2_bits: 0,
                out_bits: 8,
                pos: 0,
            }),
            PrimOp::Vec(VecOp {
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
            }),
        ]);
        let p = Program {
            model: "sub".into(),
            seed: 7,
            tensors,
            ops,
            input: 0,
            output: 7,
        };
        let got = run(&p).expect("runs");
        let x8 = stream_x8(&p);
        // Ops: 0 mm, 1 SS, 2 Extend, 3 mm, 4 SS, 5 Sub — the second
        // matmul's draw is seeded by op 3.
        let c1 = naive_mm(&x8, 8, &weight_draw(&p, 3, 8, 8, Precision::Int8), 8, 8, 8);
        let q = fp::shift_to_bits(8, 8);
        let y8: Vec<i32> = c1.iter().map(|v| fp::scale_shift(*v, q, 0, 8)).collect();
        let want: Vec<i32> = (0..64).map(|i| fp::sub8(x8[i], y8[i])).collect();
        assert_eq!(got, want);
    }

    /// Scale (doc §2.2): in place on the Int8-in-C stream, factor
    /// u = 200 (~1.5625x, clamps) and u = 1 (the GDN decay image: floor
    /// of x/128, the arithmetic shift's negative-fraction behavior).
    #[test]
    fn scale_matches_naive() {
        for u in [200u8, 1] {
            let (tensors, mut ops) = stream_prefix();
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
                shift: u,
                in1_bits: 8,
                in2_bits: 0,
                out_bits: 8,
                pos: 0,
            }));
            let p = Program {
                model: "scale".into(),
                seed: 7,
                tensors,
                ops,
                input: 0,
                output: 4,
            };
            let got = run(&p).expect("runs");
            let x8c = stream_x8(&p);
            let want: Vec<i32> = x8c.iter().map(|v| fp::scale8(*v, u)).collect();
            assert_eq!(got, want, "u = {u}");
        }
    }

    /// Conv1D (doc §2.2): K=4 depthwise causal over the m axis of the
    /// Int8-in-C stream, weights a W tensor (4x8) drawn from the conv op's
    /// seed (the first consumer); K=1 in place on the same stream.
    #[test]
    fn conv1d_matches_naive() {
        for (k, in_place) in [(4u32, false), (1u32, true)] {
            let (mut tensors, mut ops) = stream_prefix();
            let out = if in_place { 4 } else { 6 };
            tensors.push(Tensor::new(5, "wcv", k, 8, 8, Domain::W));
            if !in_place {
                tensors.push(Tensor::new(6, "yc", 8, 8, 8, Domain::C));
            }
            ops.push(PrimOp::Vec(VecOp {
                kind: VecKind::Conv1D,
                in1: 4,
                in2: 5,
                out,
                m: 8,
                n: 8,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: k as u8,
                in1_bits: 8,
                in2_bits: 8,
                out_bits: 8,
                pos: 0,
            }));
            let p = Program {
                model: "conv1d".into(),
                seed: 7,
                tensors,
                ops,
                input: 0,
                output: out,
            };
            let got = run(&p).expect("runs");
            let x8c = stream_x8(&p);
            // Ops: 0 mm, 1 SS, 2 Extend, 3 Conv1D — the weight draw is
            // seeded by the conv op index.
            let w = weight_draw(&p, 3, k, 8, Precision::Int8);
            let want = fp::conv1d(&x8c, 8, 8, &w, k);
            assert_eq!(got, want, "K = {k}, in_place = {in_place}");
        }
    }
}
