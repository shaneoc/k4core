//! `Word`: a fixed-width bit vector stored as little-endian 64-bit chunks.
//!
//! Used for constant/reset values in the IR and for converting between the
//! simulator's chunk state and u64 in tests. The hot simulation path operates
//! on `&[u64]` slices of the right length (no allocation per op).

use anyhow::{bail, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    /// Little-endian chunks; only `width` low bits are significant.
    pub chunks: Vec<u64>,
    pub width: u32,
}

impl Word {
    pub fn new(width: u32) -> Self {
        assert!(width >= 1, "Word width must be >= 1");
        Word {
            chunks: vec![0; (width as usize + 63) / 64],
            width,
        }
    }

    /// A word from a u64 value (truncated/zero-extended to `width`).
    pub fn from_u64(v: u64, width: u32) -> Self {
        let mut w = Word::new(width);
        w.chunks[0] = v & width_mask(width);
        w
    }

    /// A word from an i64 value (two's complement in `width` bits).
    pub fn from_i64(v: i64, width: u32) -> Self {
        Word::from_u64(v as u64, width)
    }

    /// All-ones in `width` bits (any width, not just <= 64).
    pub fn ones(width: u32) -> Self {
        let mut w = Word::new(width);
        let full = (width / 64) as usize;
        for c in w.chunks.iter_mut().take(full) {
            *c = u64::MAX;
        }
        if width % 64 != 0 {
            if let Some(c) = w.chunks.last_mut() {
                *c = (1u64 << (width % 64)) - 1;
            }
        }
        w
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    /// Number of 64-bit chunks.
    pub fn chunks_len(&self) -> usize {
        self.chunks.len()
    }

    /// Read the value as u64 (panics when width > 64).
    pub fn as_u64(&self) -> u64 {
        assert!(self.width <= 64, "Word::as_u64 needs width <= 64");
        self.chunks[0]
    }

    /// Read the value as i64 (width <= 64, two's complement sign-extended).
    pub fn as_i64(&self) -> i64 {
        assert!(self.width <= 64, "Word::as_i64 needs width <= 64");
        let v = self.chunks[0];
        if self.width < 64 {
            let shift = 64 - self.width;
            ((v << shift) as i64) >> shift
        } else {
            v as i64
        }
    }

    /// Single bit at position `pos` (0 = LSB).
    pub fn bit(&self, pos: u32) -> u64 {
        assert!(
            (pos as usize) < self.width as usize,
            "bit {pos} out of width {}",
            self.width
        );
        (self.chunks[(pos as usize) / 64] >> (pos as usize % 64)) & 1
    }

    /// Set a single bit.
    pub fn set_bit(&mut self, pos: u32, v: u64) {
        assert!(
            (pos as usize) < self.width as usize,
            "bit {pos} out of width {}",
            self.width
        );
        let m = pos as usize;
        if v != 0 {
            self.chunks[m / 64] |= 1u64 << (m % 64);
        } else {
            self.chunks[m / 64] &= !(1u64 << (m % 64));
        }
    }

    /// Is the whole word zero?
    pub fn is_zero(&self) -> bool {
        self.chunks.iter().all(|&c| c == 0)
    }

    /// Zero-extend or truncate to `width` bits.
    pub fn resize(&self, width: u32) -> Result<Self> {
        if width < 1 {
            bail!("resize to width 0");
        }
        let mut out = Word::new(width);
        let n = out.chunks.len().min(self.chunks.len());
        for (d, s) in out.chunks[..n].iter_mut().zip(self.chunks.iter().take(n)) {
            *d = *s;
        }
        let rem = width % 64;
        if rem != 0 {
            let last = out.chunks.len() - 1;
            out.chunks[last] &= (1u64 << rem) - 1;
        }
        Ok(out)
    }

    /// Human-readable hex (LSB-first chunks shown as MSB-first groups).
    pub fn to_hex(&self) -> String {
        let bytes: u64 = if self.width <= 64 {
            self.chunks[0]
        } else {
            // multi-chunk: print chunk by chunk, high first
            let mut s = String::new();
            for c in self.chunks.iter().rev() {
                s.push_str(&format!("{c:016x}"));
            }
            return s;
        };
        let nibbles = (self.width as usize + 3) / 4;
        format!("{bytes:0nibbles$x}")
    }
}

/// Chunk count for a given bit width.
pub fn chunks_for(width: u32) -> usize {
    (width as usize + 63) / 64
}

/// Bit mask for the low `width` bits of a u64 (all-ones for width >= 64).
pub fn width_mask(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u64_round_trip() {
        let w = Word::from_u64(0xDEAD_BEEF, 32);
        assert_eq!(w.as_u64(), 0xDEAD_BEEF);
        // two's complement: bit 31 set -> negative
        assert_eq!(w.as_i64(), 0xDEAD_BEEFu32 as i32 as i64);

        let w = Word::from_u64(0x1234_5678_9ABC_DEF0, 64);
        assert_eq!(w.as_u64(), 0x1234_5678_9ABC_DEF0);
        assert_eq!(w.as_i64(), 0x1234_5678_9ABC_DEF0);
    }

    #[test]
    fn sign_extension() {
        let w = Word::from_i64(-1, 8);
        assert_eq!(w.as_u64(), 0xFF);
        assert_eq!(w.as_i64(), -1);

        let w = Word::from_i64(-128, 8);
        assert_eq!(w.as_i64(), -128);

        let w = Word::from_i64(5, 4);
        assert_eq!(w.as_u64(), 5);
    }

    #[test]
    fn multi_chunk() {
        let mut w = Word::new(200);
        w.chunks[0] = 0xF;
        w.chunks[2] = 1 << 7;
        assert_eq!(w.bit(200 - 1), 0);
        assert_eq!(w.bit(128 + 7), 1);
        assert_eq!(w.bit(0), 1);
        assert_eq!(w.bit(3), 1);
        assert_eq!(w.bit(4), 0);
        assert_eq!(w.chunks[3], 0);
    }

    #[test]
    fn resize_and_bits() {
        let w = Word::from_u64(0xAB, 8);
        let big = w.resize(32).expect("extends");
        assert_eq!(big.as_u64(), 0xAB);
        let small = w.resize(4).expect("truncates");
        assert_eq!(small.as_u64(), 0xB);
        assert!(w.resize(0).is_err());
    }
}
