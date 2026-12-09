//! Microcode word encoding (192 bits = 6 × u32, little-endian words).
//!
//! Layout (fields packed from bit 0 of each word):
//!
//! ```text
//! w0: op(8) | dst(8) | src(8) | flags(8)
//! w1: k_t(16) | k_off(16)
//! w2: m_off(16) | n_off(16)
//! w3: m_t(8) | n_t(8) | vec_op(4) | shift(5) | rsvd(7)
//! w4: len(32)            # bytes for DMA ops
//! w5: ext_addr(32)       # 4-byte-aligned offchip address
//! ```
//!
//! The compiler emits these words; the `npu_top` uop sequencer consumes them.
//! For `VEC_POST`, `m_off`/`n_off` carry the region shape (m, n).

use anyhow::{bail, Result};

pub const UOP_WORDS: usize = 6;
pub const UOP_BITS: u32 = (UOP_WORDS as u32) * 32;

/// Bank ids (double-buffered pairs): W0 W1 A0 A1 C0 C1.
pub const BANK_W0: u8 = 0;
pub const BANK_W1: u8 = 1;
pub const BANK_A0: u8 = 2;
pub const BANK_A1: u8 = 3;
pub const BANK_C0: u8 = 4;
pub const BANK_C1: u8 = 5;
pub const BANK_COUNT: u8 = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum UopKind {
    DmaLoad = 0,
    DmaStore = 1,
    ComputeTile = 2,
    VecPost = 3,
    SelfTest = 4,
    Harvest = 5,
    Nop = 6,
    Halt = 7,
}

impl UopKind {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(UopKind::DmaLoad),
            1 => Ok(UopKind::DmaStore),
            2 => Ok(UopKind::ComputeTile),
            3 => Ok(UopKind::VecPost),
            4 => Ok(UopKind::SelfTest),
            5 => Ok(UopKind::Harvest),
            6 => Ok(UopKind::Nop),
            7 => Ok(UopKind::Halt),
            other => bail!("invalid uop kind {other}"),
        }
    }
}

/// Vector-post op selectors (4 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum VecKind {
    ScaleShift = 0,
    Silu = 1,
    RmsNorm = 2,
    Softmax = 3,
    Transpose = 4,
    SwiGLU = 5,
    /// Sign-extend an A-bank region (Int8) into a C-bank region (Int32).
    /// Pure data movement (no math); `src` is the A bank, `dst` the C bank.
    Extend = 6,
}

impl VecKind {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(VecKind::ScaleShift),
            1 => Ok(VecKind::Silu),
            2 => Ok(VecKind::RmsNorm),
            3 => Ok(VecKind::Softmax),
            4 => Ok(VecKind::Transpose),
            5 => Ok(VecKind::SwiGLU),
            6 => Ok(VecKind::Extend),
            other => bail!("invalid vec op {other}"),
        }
    }
}

/// COMPUTE_TILE flag bits.
pub const FLAG_ZERO_ACC: u8 = 1 << 0;

/// One microcode word (192 bits = 6 little-endian u32 words).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MicroOp {
    pub kind: UopKind,
    /// Destination bank (LOAD dst, COMPUTE dst, VEC dst).
    pub dst: u8,
    /// Source bank (STORE src, VEC up/gate-in2).
    pub src: u8,
    /// Flags (e.g. [`FLAG_ZERO_ACC`]).
    pub flags: u8,
    /// K-tile depth.
    pub k_t: u16,
    /// K offset (element index) within the operand tensors (COMPUTE_TILE).
    pub k_off: u16,
    /// Off-chip row pitch in bytes (DMA ops only). `0` for non-DMA uops; for
    /// a DMA uop it shares the `k_off` bit slot (`w1[16:32]`) — the two are
    /// mutually exclusive by op kind, so only one is ever meaningful.
    pub stride: u16,
    /// M offset (element index).
    pub m_off: u16,
    /// N offset (element index).
    pub n_off: u16,
    /// M-tile size (rows).
    pub m_t: u8,
    /// N-tile size (cols).
    pub n_t: u8,
    /// Vector-post op selector (4 bits).
    pub vec_op: u8,
    /// Shift parameter (ScaleShift / Softmax), 5 bits (0..=31).
    pub shift: u8,
    /// Byte length (DMA ops).
    pub len: u32,
    /// Offchip byte address (4-byte aligned).
    pub ext_addr: u32,
}

impl MicroOp {
    // ---- constructors ----

    pub fn dma_load(dst: u8, ext_addr: u32, len: u32) -> Self {
        MicroOp {
            kind: UopKind::DmaLoad,
            dst,
            ..Self::nop()
        }
        .with_ext(ext_addr, len)
    }

    pub fn dma_store(src: u8, ext_addr: u32, len: u32) -> Self {
        MicroOp {
            kind: UopKind::DmaStore,
            src,
            ..Self::nop()
        }
        .with_ext(ext_addr, len)
    }

    /// DMA load with an explicit transfer shape: `rows` rows of `cols`
    /// columns each (bytes for A/W loads, 32-bit words for C stores), with an
    /// off-chip row pitch `stride` in bytes. `stride == cols` is the
    /// contiguous (row-major) case; a larger `stride` reads a sub-tile of a
    /// wider off-chip region. The hardware derives the byte remainder from
    /// `rows * cols`; `len` is set to that product for bookkeeping.
    pub fn dma_load_shape(dst: u8, ext_addr: u32, rows: u16, cols: u16, stride: u16) -> Self {
        MicroOp {
            kind: UopKind::DmaLoad,
            dst,
            m_off: rows,
            n_off: cols,
            stride,
            len: u32::from(rows) * u32::from(cols),
            ..Self::nop()
        }
        .with_ext(ext_addr, u32::from(rows) * u32::from(cols))
    }

    /// DMA store with an explicit transfer shape (see [`Self::dma_load_shape`]).
    /// `cols` is in elements (32-bit words for C stores, bytes for A stores);
    /// `stride` is the off-chip row pitch in bytes.
    pub fn dma_store_shape(src: u8, ext_addr: u32, rows: u16, cols: u16, stride: u16) -> Self {
        MicroOp {
            kind: UopKind::DmaStore,
            src,
            m_off: rows,
            n_off: cols,
            stride,
            len: u32::from(rows) * u32::from(cols),
            ..Self::nop()
        }
        .with_ext(ext_addr, u32::from(rows) * u32::from(cols))
    }

    fn with_ext(mut self, ext_addr: u32, len: u32) -> Self {
        self.ext_addr = ext_addr;
        self.len = len;
        self
    }

    #[allow(clippy::too_many_arguments)] // one field per uop bit-field; builder-style is clearer
    pub fn compute(
        dst: u8,
        zero_acc: bool,
        m_off: u16,
        n_off: u16,
        k_off: u16,
        m_t: u8,
        n_t: u8,
        k_t: u16,
    ) -> Self {
        MicroOp {
            kind: UopKind::ComputeTile,
            dst,
            flags: if zero_acc { FLAG_ZERO_ACC } else { 0 },
            k_t,
            k_off,
            m_off,
            n_off,
            m_t,
            n_t,
            ..Self::nop()
        }
    }

    pub fn vec_post(dst: u8, src: u8, op: VecKind, shift: u8, m: u16, n: u16) -> Self {
        MicroOp {
            kind: UopKind::VecPost,
            dst,
            src,
            m_off: m,
            n_off: n,
            vec_op: op as u8,
            shift,
            ..Self::nop()
        }
    }

    pub fn self_test() -> Self {
        MicroOp {
            kind: UopKind::SelfTest,
            ..Self::nop()
        }
    }

    pub fn harvest() -> Self {
        MicroOp {
            kind: UopKind::Harvest,
            ..Self::nop()
        }
    }

    pub fn nop() -> Self {
        MicroOp {
            kind: UopKind::Nop,
            dst: 0,
            src: 0,
            flags: 0,
            k_t: 0,
            k_off: 0,
            stride: 0,
            m_off: 0,
            n_off: 0,
            m_t: 0,
            n_t: 0,
            vec_op: 0,
            shift: 0,
            len: 0,
            ext_addr: 0,
        }
    }

    pub fn halt() -> Self {
        MicroOp {
            kind: UopKind::Halt,
            ..Self::nop()
        }
    }

    /// The bank(s) this uop touches, for scheduler conflict checking.
    pub fn banks(&self) -> [u8; 2] {
        match self.kind {
            UopKind::DmaLoad => [self.dst, self.dst],
            UopKind::DmaStore => [self.src, self.src],
            UopKind::ComputeTile => [self.dst, self.dst],
            UopKind::VecPost => [self.dst, self.src],
            _ => [0, 0],
        }
    }

    // ---- encoding ----

    /// Encode to 6 little-endian u32 words. `w1[16:32]` carries `k_off` for
    /// COMPUTE_TILE and the DMA row `stride` for the DMA ops (mutually
    /// exclusive by kind).
    pub fn to_words(&self) -> [u32; UOP_WORDS] {
        let w1_hi = match self.kind {
            UopKind::DmaLoad | UopKind::DmaStore => u32::from(self.stride),
            _ => u32::from(self.k_off),
        };
        [
            (self.kind as u32)
                | (u32::from(self.dst) << 8)
                | (u32::from(self.src) << 16)
                | (u32::from(self.flags) << 24),
            u32::from(self.k_t) | (w1_hi << 16),
            u32::from(self.m_off) | (u32::from(self.n_off) << 16),
            u32::from(self.m_t)
                | (u32::from(self.n_t) << 8)
                | (u32::from(self.vec_op) << 16)
                | (u32::from(self.shift) << 20),
            self.len,
            self.ext_addr,
        ]
    }

    /// Decode 6 little-endian u32 words into a `MicroOp`.
    pub fn from_words(w: [u32; UOP_WORDS]) -> Result<Self> {
        let kind = UopKind::from_u8((w[0] & 0xff) as u8)?;
        let dst = (w[0] >> 8) as u8;
        let src = (w[0] >> 16) as u8;
        let flags = (w[0] >> 24) as u8;
        let k_t = w[1] as u16;
        let w1_hi = (w[1] >> 16) as u16;
        // `w1[16:32]` is `k_off` for COMPUTE_TILE and the DMA row `stride`
        // for the DMA ops.
        let (k_off, stride) = match kind {
            UopKind::DmaLoad | UopKind::DmaStore => (0, w1_hi),
            _ => (w1_hi, 0),
        };
        let m_off = w[2] as u16;
        let n_off = (w[2] >> 16) as u16;
        let m_t = w[3] as u8;
        let n_t = (w[3] >> 8) as u8;
        let vec_op = ((w[3] >> 16) as u8) & 0xf;
        let shift = ((w[3] >> 20) as u8) & 0x1f;
        let len = w[4];
        let ext_addr = w[5];

        if dst >= BANK_COUNT {
            bail!("uop bank id {dst} out of range");
        }
        if src >= BANK_COUNT {
            bail!("uop bank id {src} out of range");
        }
        if w[3] >> 25 != 0 {
            bail!("uop reserved bits must be zero, got {}", w[3] >> 25);
        }
        if ext_addr & 0x3 != 0 {
            bail!("uop ext_addr {ext_addr:#x} not 4-byte aligned");
        }
        let _ = vec_op; // validated by the consumer (VecKind::from_u8 at decode time)

        Ok(MicroOp {
            kind,
            dst,
            src,
            flags,
            k_t,
            k_off,
            stride,
            m_off,
            n_off,
            m_t,
            n_t,
            vec_op,
            shift,
            len,
            ext_addr,
        })
    }

    /// Decode and validate a VEC_POST op's `vec_op` field.
    pub fn vec_kind(&self) -> Result<VecKind> {
        if self.kind != UopKind::VecPost {
            bail!("uop {:?} is not VEC_POST", self.kind);
        }
        VecKind::from_u8(self.vec_op)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_all_kinds() {
        let ops = vec![
            MicroOp::dma_load(BANK_A0, 0x1000, 4096),
            MicroOp::dma_store(BANK_C1, 0x20_0000, 8192),
            MicroOp::compute(BANK_C0, true, 128, 64, 256, 8, 8, 64),
            MicroOp::compute(BANK_C1, false, 0, 0, 0, 4, 4, 3),
            MicroOp::vec_post(BANK_C0, BANK_C1, VecKind::SwiGLU, 0, 32, 128),
            MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::Softmax, 14, 32, 64),
            MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::Softmax, 31, 32, 64), // 5-bit max
            MicroOp::vec_post(BANK_A0, BANK_A0, VecKind::ScaleShift, 13, 32, 64),
            MicroOp::vec_post(BANK_C1, BANK_A0, VecKind::Extend, 0, 32, 8),
            MicroOp::self_test(),
            MicroOp::harvest(),
            MicroOp::nop(),
            MicroOp::halt(),
        ];
        for op in ops {
            let back = MicroOp::from_words(op.to_words()).expect("decodes");
            assert_eq!(op, back, "round trip for {op:?}");
        }
    }

    #[test]
    fn word_layout_bits() {
        let op = MicroOp::compute(BANK_C0, true, 1, 2, 3, 4, 5, 6);
        let w = op.to_words();
        assert_eq!(
            w[0],
            (2 | ((BANK_C0 as u32) << 8)) | ((FLAG_ZERO_ACC as u32) << 24)
        );
        assert_eq!(w[1], 6 | ((3u32) << 16));
        assert_eq!(w[2], 1 | ((2u32) << 16));
        assert_eq!(w[3], 4 | ((5u32) << 8));
        assert_eq!(w[4], 0);
        assert_eq!(w[5], 0);
    }

    #[test]
    fn rejects_bad_words() {
        let mut w = MicroOp::nop().to_words();
        w[0] |= 8; // invalid op kind
        assert!(MicroOp::from_words(w).is_err());

        let mut w = MicroOp::nop().to_words();
        w[0] |= 7 << 8; // bank id out of range
        assert!(MicroOp::from_words(w).is_err());

        let mut w = MicroOp::nop().to_words();
        w[3] |= 1 << 25; // reserved bits (shift is now 5 bits, w3[24:20])
        assert!(MicroOp::from_words(w).is_err());
        // A 5-bit-max shift is valid and round-trips.
        let op = MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::Softmax, 31, 4, 4);
        assert_eq!(MicroOp::from_words(op.to_words()).expect("decodes"), op);

        let mut w = MicroOp::nop().to_words();
        w[5] = 0x1; // unaligned ext addr
        assert!(MicroOp::from_words(w).is_err());
    }

    #[test]
    fn dma_stride_round_trip() {
        // A strided A-load (16-byte sub-rows of a 64-byte-wide region) and a
        // strided C-store (16-word sub-rows of a 64-word Int32 region).
        let ops = vec![
            MicroOp::dma_load_shape(BANK_A0, 0x1000, 16, 16, 64),
            MicroOp::dma_store_shape(BANK_C0, 0x2000, 16, 16, 256),
            MicroOp::dma_load_shape(BANK_W0, 0, 8, 8, 8), // contiguous: stride == cols
        ];
        for op in ops {
            let back = MicroOp::from_words(op.to_words()).expect("decodes");
            assert_eq!(op, back, "round trip for {op:?}");
        }
        // The stride round-trips and the compute k_off is independent of it.
        let ld = MicroOp::dma_load_shape(BANK_A0, 0, 16, 16, 64);
        assert_eq!(ld.stride, 64);
        assert_eq!(ld.k_off, 0);
        let comp = MicroOp::compute(BANK_C0, true, 1, 2, 3, 4, 5, 6);
        assert_eq!(comp.k_off, 3);
        assert_eq!(comp.stride, 0);
    }

    #[test]
    fn vec_kind_validation() {
        let op = MicroOp::vec_post(BANK_C0, BANK_C1, VecKind::Silu, 0, 4, 4);
        assert_eq!(op.vec_kind().expect("vec"), VecKind::Silu);
        let bad = MicroOp::nop();
        assert!(bad.vec_kind().is_err());
        // corrupt the vec_op field to an invalid selector
        let mut w = op.to_words();
        w[3] = (w[3] & 0xffff) | (0xa << 16);
        let bad = MicroOp::from_words(w).expect("decodes (kind is valid)");
        assert!(bad.vec_kind().is_err());
    }
}
