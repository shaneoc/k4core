//! The resolved concrete microarchitecture (`HwConfig`).

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::Precision;

/// Summary of the DSE result, serialized alongside the config.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DseSummary {
    /// Predicted total model latency (cycles).
    pub total_cycles: u64,
    /// Estimated die area of the selected configuration (mm²).
    pub area_mm2: f64,
    /// Effective throughput (TOPS).
    pub tops: f64,
    /// Effective energy efficiency (TOPS/W).
    pub tops_per_w: f64,
}

impl Default for DseSummary {
    fn default() -> Self {
        DseSummary {
            total_cycles: 0,
            area_mm2: 0.0,
            tops: 0.0,
            tops_per_w: 0.0,
        }
    }
}

/// Resolved NPU microarchitecture parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HwConfig {
    pub model: String,
    pub tech: String,

    /// Systolic array shape (rows × cols).
    pub pe_rows: u32,
    pub pe_cols: u32,
    /// Weight precision of the whole array (MVP: one mode per build).
    pub precision: Precision,

    /// Double-buffered scratchpad capacities (KiB).
    pub weight_sram_kb: u32,
    pub act_sram_kb: u32,
    pub acc_sram_kb: u32,

    /// Off-chip DMA bus width (bits): 32 | 64 | 128 | 256 | 512.
    pub dma_bus_bits: u32,
    /// Vector post-processing pipe width (lanes of 32-bit data).
    pub vector_lanes: u32,
    /// Streaming FIFO depth between banks and array/pipe (power of two).
    pub fifo_depth: u32,

    /// Yield-hardening spares.
    pub spare_pe_cols: u32,
    pub spare_sram_rows: u32,

    /// DSE result (filled by the solver; defaults for hand-built configs).
    #[serde(default)]
    pub dse: DseSummary,
}

impl HwConfig {
    pub fn validate(&self) -> Result<()> {
        if self.pe_rows == 0 || self.pe_cols == 0 {
            bail!("pe_rows/pe_cols must be > 0");
        }
        match self.dma_bus_bits {
            32 | 64 | 128 | 256 | 512 => {}
            other => bail!("dma_bus_bits must be one of 32, 64, 128, 256, 512; got {other}"),
        }
        if self.fifo_depth < 2 || self.fifo_depth & (self.fifo_depth - 1) != 0 {
            bail!(
                "fifo_depth must be a power of two >= 2, got {}",
                self.fifo_depth
            );
        }
        for (name, kb) in [
            ("weight_sram_kb", self.weight_sram_kb),
            ("act_sram_kb", self.act_sram_kb),
            ("acc_sram_kb", self.acc_sram_kb),
        ] {
            if kb == 0 {
                bail!("{name} must be > 0");
            }
        }
        if self.vector_lanes == 0 {
            bail!("vector_lanes must be > 0");
        }
        Ok(())
    }

    // ---- derived hardware geometry (single source of truth) ----
    //
    // SRAM banks are slice-organized: W-bank has `pe_cols + spare_pe_cols`
    // slices (one per *physical* array column — spare columns carry their own
    // B-column; a logical column reads the physical one `col_map` selects),
    // A-bank has `pe_rows` slices (one per array row, each an A-row across K),
    // C-bank has `pe_cols` slices (one per logical array column, each a
    // C-column across M).

    /// Number of physical array columns (logical + spares).
    pub fn phys_cols(&self) -> u32 {
        self.pe_cols + self.spare_pe_cols
    }

    /// Maximum K-tile depth the W-bank supports.
    pub fn w_slice_depth(&self) -> u32 {
        let bits = u64::from(self.weight_sram_kb) * 1024 * 8;
        let per = u64::from(self.phys_cols()) * u64::from(self.precision.weight_bits());
        (bits / per).max(1) as u32
    }

    /// Maximum K-tile depth the A-bank supports (Int8 activations).
    pub fn a_slice_depth(&self) -> u32 {
        let bits = u64::from(self.act_sram_kb) * 1024 * 8;
        let per = u64::from(self.pe_rows) * 8;
        (bits / per).max(1) as u32
    }

    /// Maximum M-tile depth the C-bank supports (Int32 accumulators).
    pub fn c_slice_depth(&self) -> u32 {
        let bits = u64::from(self.acc_sram_kb) * 1024 * 8;
        let per = u64::from(self.pe_cols) * 32;
        (bits / per).max(1) as u32
    }

    /// Total SRAM capacity in bits (for area/energy accounting).
    pub fn sram_total_bits(&self) -> u64 {
        u64::from(self.weight_sram_kb + self.act_sram_kb + self.acc_sram_kb) * 1024 * 8
    }

    pub fn to_toml(&self) -> Result<String> {
        Ok(toml::to_string_pretty(self)?)
    }

    pub fn from_toml(text: &str) -> Result<Self> {
        let cfg: HwConfig = toml::from_str(text)?;
        cfg.validate()?;
        Ok(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> HwConfig {
        HwConfig {
            model: "m".into(),
            tech: "t".into(),
            pe_rows: 8,
            pe_cols: 8,
            precision: Precision::Int8,
            weight_sram_kb: 32,
            act_sram_kb: 32,
            acc_sram_kb: 16,
            dma_bus_bits: 128,
            vector_lanes: 8,
            fifo_depth: 16,
            spare_pe_cols: 1,
            spare_sram_rows: 1,
            dse: DseSummary::default(),
        }
    }

    #[test]
    fn toml_round_trip() {
        let c = cfg();
        let out = c.to_toml().expect("serializes");
        let back = HwConfig::from_toml(&out).expect("round trip");
        assert_eq!(c, back);
    }

    #[test]
    fn slice_depths() {
        let c = cfg();
        // W: 32KiB*8 / ((8+1) cols * 8b) = 262144/72 = 3640 (spare column
        // carries its own B slice, so the depth shrinks accordingly)
        assert_eq!(c.w_slice_depth(), 3640);
        // A: 32KiB*8 / (8 rows * 8b) = 4096
        assert_eq!(c.a_slice_depth(), 4096);
        // C: 16KiB*8 / (8 cols * 32b) = 131072/256 = 512
        assert_eq!(c.c_slice_depth(), 512);
        assert_eq!(c.phys_cols(), 9);
    }

    #[test]
    fn validation() {
        let mut c = cfg();
        assert!(c.validate().is_ok());

        c.fifo_depth = 12;
        assert!(c.validate().is_err());

        let mut c = cfg();
        c.dma_bus_bits = 96;
        assert!(c.validate().is_err());

        let mut c = cfg();
        c.weight_sram_kb = 0;
        assert!(c.validate().is_err());
    }
}
