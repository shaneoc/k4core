//! Small hardware-DAG construction helpers shared across arch modules.

use anyhow::{ensure, Result};
use k4core_hdl::build::{addr_bits, ModuleBuilder};
use k4core_hdl::word::Word;
use k4core_hdl::Src;

/// Concatenate equal-width parts into one wide bus: `parts[i]` lands in bits
/// `[i*width, (i+1)*width)` (little part order). Built with shift+OR since
/// the IR has no multi-source concat node.
pub fn concat(b: &mut ModuleBuilder, base: &str, parts: &[Src], width: u32) -> Result<Src> {
    ensure!(!parts.is_empty(), "concat: no parts");
    ensure!(width >= 1, "concat: width must be >= 1");
    for (i, p) in parts.iter().enumerate() {
        ensure!(
            p.width() == width,
            "concat part {i} width {} != {width}",
            p.width()
        );
    }
    if parts.len() == 1 {
        return Ok(parts[0]);
    }
    let full = parts.len() as u32 * width;
    let mut acc = b.zero_ext(&format!("{base}_e0"), &parts[0], full)?;
    for (i, part) in parts.iter().enumerate().skip(1) {
        let ext = b.zero_ext(&format!("{base}_e{i}"), part, full)?;
        let amt = b.const_(
            &format!("{base}_a{i}"),
            Word::from_u64(i as u64 * width as u64, 64),
        )?;
        let sh = b.shl(&format!("{base}_s{i}"), &ext, &amt)?;
        acc = b.or_(&format!("{base}_o{i}"), &acc, &sh)?;
    }
    Ok(acc)
}

/// The `total_w`-bit beat with byte `k` (bits `[8k, 8(k+1))`) replaced by
/// `byte` (8 bits); all other bits of `beat` are preserved. The lo/byte/hi
/// parts are disjoint, so a shift+OR of zero-extended slices is exact.
pub fn merge_byte_at(
    b: &mut ModuleBuilder,
    base: &str,
    beat: &Src,
    byte: &Src,
    k: u32,
    total_w: u32,
) -> Result<Src> {
    ensure!(total_w >= 8, "merge_byte_at: total_w {total_w}");
    ensure!(k * 8 + 8 <= total_w, "merge_byte_at: byte k out of range");
    ensure!(
        byte.width() == 8,
        "merge_byte_at: byte width {}",
        byte.width()
    );
    let mut acc: Option<Src> = None;
    if k > 0 {
        let lo = b.slice(&format!("{base}_lo"), beat, 0, k * 8)?;
        acc = Some(place_part(b, base, "lo", &lo, 0, total_w)?);
    }
    let byte_part = place_part(b, base, "byte", byte, k * 8, total_w)?;
    acc = Some(match acc {
        Some(a) => b.or_(&format!("{base}_ob"), &a, &byte_part)?,
        None => byte_part,
    });
    if k * 8 + 8 < total_w {
        let hi = b.slice(&format!("{base}_hi"), beat, k * 8 + 8, total_w)?;
        // `hi`'s bit 0 is the (k+1)-th byte; shift it onto byte slot k+1.
        let hi_part = place_part(b, base, "hi", &hi, (k + 1) * 8, total_w)?;
        acc = Some(b.or_(&format!("{base}_oh"), &acc.expect("acc"), &hi_part)?);
    }
    Ok(acc.expect("acc"))
}

/// Zero-extend `part` to `total_w` and shift it left by `shift` bits.
fn place_part(
    b: &mut ModuleBuilder,
    base: &str,
    nm: &str,
    part: &Src,
    shift: u32,
    total_w: u32,
) -> Result<Src> {
    let e = b.zero_ext(&format!("{base}_{nm}_e"), part, total_w)?;
    if shift == 0 {
        return Ok(e);
    }
    let amt = b.const_(
        &format!("{base}_{nm}_a"),
        Word::from_u64(u64::from(shift), 64),
    )?;
    b.shl(&format!("{base}_{nm}_s"), &e, &amt)
}

/// Select bit `i` of a wider bus (a 1-bit slice).
pub fn bit(b: &mut ModuleBuilder, base: &str, bus: &Src, i: u32) -> Result<Src> {
    b.slice(&format!("{base}_{i}"), bus, i, i + 1)
}

/// `(bus == i)` — one-hot compare against a constant index.
pub fn onehot(b: &mut ModuleBuilder, base: &str, bus: &Src, i: u32) -> Result<Src> {
    let w = bus.width();
    let ci = b.const_(&format!("{base}_c{i}"), Word::from_u64(i as u64, w))?;
    b.eq(&format!("{base}_m{i}"), bus, &ci)
}

/// A `parts.len()`-to-1 mux over equal-width parts, selected by `sel`. Since
/// exactly one part is "live" (one-hot match), a priority chain yields the
/// selected part's value; no match yields part 0's value (callers guarantee
/// a match or feed a don't-care).
pub fn sel_mux(b: &mut ModuleBuilder, base: &str, parts: &[Src], sel: &Src) -> Result<Src> {
    ensure!(!parts.is_empty(), "sel_mux: no parts");
    if parts.len() == 1 {
        return Ok(parts[0]);
    }
    let sb = addr_bits(parts.len() as u32);
    let mut acc = parts[0];
    for (i, part) in parts.iter().enumerate().skip(1) {
        let m = onehot(b, &format!("{base}_s{i}"), sel, i as u32)?;
        acc = b.mux(&format!("{base}_x_{i}"), &m, part, &acc)?;
        let _ = sb;
    }
    Ok(acc)
}

/// Popcount of the 1-bit `bits` as an unsigned binary number
/// (width = `addr_bits(len + 1)`), via a balanced adder tree.
pub fn popcount_add(b: &mut ModuleBuilder, base: &str, bits: &[Src]) -> Result<Src> {
    ensure!(!bits.is_empty(), "popcount_add: no bits");
    let w = addr_bits(bits.len() as u32 + 1);
    if bits.len() == 1 {
        return Ok(bits[0]);
    }
    let mut level = bits.to_vec();
    let mut width: u32 = 1;
    let mut lvl = 0u32;
    while level.len() > 1 {
        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        let mut i = 0;
        while i < level.len() {
            if i + 1 < level.len() {
                // Widen both operands so the sum keeps its carry bit.
                let ea = b.zero_ext(&format!("{base}_l{lvl}_ea{i}"), &level[i], width + 1)?;
                let eb = b.zero_ext(&format!("{base}_l{lvl}_eb{i}"), &level[i + 1], width + 1)?;
                next.push(b.add_u(&format!("{base}_l{lvl}_p{i}"), &ea, &eb)?);
                i += 2;
            } else {
                // Odd pass-through: align its width for the next level.
                next.push(b.zero_ext(&format!("{base}_l{lvl}_x{i}"), &level[i], width + 1)?);
                i += 1;
            }
        }
        level = next;
        width += 1;
        lvl += 1;
    }
    // The tree may emit a narrower value; zero-extend to the declared width.
    if level[0].width() < w {
        Ok(b.zero_ext(&format!("{base}_z"), &level[0], w)?)
    } else {
        Ok(level[0])
    }
}

/// Clamp a signed value to the `bits`-bit signed range (comparisons done at
/// the value's own width).
pub fn clamp_signed(b: &mut ModuleBuilder, base: &str, x: &Src, bits: u32) -> Result<Src> {
    ensure!((2..=32).contains(&bits), "clamp_signed: bits {bits}");
    let w = x.width();
    let half = 1i64 << (bits - 1);
    let lo = b.const_(&format!("{base}_lo"), Word::from_i64(-half, w))?;
    let hi = b.const_(&format!("{base}_hi"), Word::from_i64(half - 1, w))?;
    let lt_lo = b.lt(&format!("{base}_ll"), x, &lo)?;
    let gt_hi = b.lt(&format!("{base}_gh"), &hi, x)?;
    let t = b.mux(&format!("{base}_t"), &lt_lo, &lo, x)?;
    b.mux(&format!("{base}_y"), &gt_hi, &hi, &t)
}

/// The 32-bit words of a wide **node** signal, little word order (build-time
/// bit slices).
pub fn word32s_of(b: &mut ModuleBuilder, base: &str, bus: &Src) -> Result<Vec<Src>> {
    let n = (bus.width() / 32) as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let lo = (i as u32) * 32;
        out.push(b.slice(&format!("{base}_w{i}"), bus, lo, lo + 32)?);
    }
    Ok(out)
}

/// `bus[lo..hi)` slice (build helper with a generated name).
pub fn slc(b: &mut ModuleBuilder, base: &str, bus: &Src, lo: u32, hi: u32) -> Result<Src> {
    b.slice(&format!("{base}_{lo}_{hi}"), bus, lo, hi)
}

/// Balanced unsigned adder tree over equal-width parts (part width is kept;
/// callers guarantee the sum fits).
pub fn sum_tree(b: &mut ModuleBuilder, base: &str, parts: &[Src]) -> Result<Src> {
    ensure!(!parts.is_empty(), "sum_tree: no parts");
    let mut level = parts.to_vec();
    let mut lvl = 0u32;
    while level.len() > 1 {
        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        let mut i = 0;
        while i < level.len() {
            if i + 1 < level.len() {
                next.push(b.add_u(&format!("{base}_t{lvl}_{i}"), &level[i], &level[i + 1])?);
                i += 2;
            } else {
                next.push(level[i]);
                i += 1;
            }
        }
        level = next;
        lvl += 1;
    }
    Ok(level[0])
}

/// Balanced signed max tree over equal-width parts.
pub fn max_s_tree(b: &mut ModuleBuilder, base: &str, parts: &[Src]) -> Result<Src> {
    ensure!(!parts.is_empty(), "max_s_tree: no parts");
    let mut level = parts.to_vec();
    let mut lvl = 0u32;
    while level.len() > 1 {
        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        let mut i = 0;
        while i < level.len() {
            if i + 1 < level.len() {
                // max(a, b) = a < b ? b : a (signed)
                let lt = b.lt(&format!("{base}_m{lvl}_{i}"), &level[i], &level[i + 1])?;
                next.push(b.mux(&format!("{base}_x{lvl}_{i}"), &lt, &level[i + 1], &level[i])?);
                i += 2;
            } else {
                next.push(level[i]);
                i += 1;
            }
        }
        level = next;
        lvl += 1;
    }
    Ok(level[0])
}
