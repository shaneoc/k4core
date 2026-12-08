//! Silicon & PDK constraints (tech.toml).

use serde::{Deserialize, Serialize};

use crate::Precision;

/// Technology + PDK description. All areas in µm², all energies in pJ.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TechSpec {
    pub name: String,

    /// Die area budget in mm².
    pub max_die_area_mm2: f64,
    /// Target clock frequency in MHz.
    pub target_freq_mhz: f64,
    /// Off-chip bandwidth in GB/s.
    pub offchip_bw_gbps: f64,

    /// Area of an Int8 MAC PE (µm²).
    pub pe_area_um2: f64,
    /// Area of an Int4 MAC PE (µm²).
    pub pe_area_int4_um2: f64,
    /// Area of a multiplierless ternary add/sub/skip PE (µm²).
    pub pe_area_ternary_um2: f64,

    /// Energy per MAC (pJ) for each PE flavor.
    pub pe_energy_pj: f64,
    pub pe_energy_int4_pj: f64,
    pub pe_energy_ternary_pj: f64,

    /// SRAM macro area per KiB (µm²/KiB) → bit area = value / 8192.
    pub sram_area_per_kib_um2: f64,
    /// Energy per 32-bit SRAM access, read or write (pJ).
    pub sram_access_energy_pj: f64,

    /// Standard-cell area (µm²) for a NAND2-equivalent gate; used to cost
    /// vector-pipe lanes, FIFOs, and router overhead.
    pub std_cell_area_um2: f64,
    /// Off-chip DRAM energy per byte moved (pJ/byte).
    pub offchip_byte_energy_pj: f64,

    /// Fraction of the die that logic can occupy (0..1);
    /// `die_area = raw_area / routing_utilization`.
    pub routing_utilization: f64,
    /// Extra area fraction carried by spare PE columns / SRAM rows
    /// (yield hardening), e.g. 0.05 = 5% overhead.
    pub spare_overhead_factor: f64,
}

impl TechSpec {
    /// SRAM bit-cell area in µm².
    pub fn sram_bit_area_um2(&self) -> f64 {
        self.sram_area_per_kib_um2 / 8192.0
    }

    /// PE area for the given precision (µm²).
    pub fn pe_area(&self, p: Precision) -> f64 {
        match p {
            Precision::Int8 => self.pe_area_um2,
            Precision::Int4 => self.pe_area_int4_um2,
            Precision::Ternary => self.pe_area_ternary_um2,
        }
    }

    /// Energy per MAC for the given precision (pJ).
    pub fn pe_energy(&self, p: Precision) -> f64 {
        match p {
            Precision::Int8 => self.pe_energy_pj,
            Precision::Int4 => self.pe_energy_int4_pj,
            Precision::Ternary => self.pe_energy_ternary_pj,
        }
    }

    /// Off-chip bytes per cycle at the target frequency.
    pub fn offchip_bytes_per_cycle(&self) -> f64 {
        // GB/s * 1e9 / 8 / (MHz * 1e6)
        self.offchip_bw_gbps * 125.0 / self.target_freq_mhz
    }

    /// Die area budget in µm².
    pub fn max_die_area_um2(&self) -> f64 {
        self.max_die_area_mm2 * 1_000_000.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOML: &str = r#"
name = "sky130_small"
max_die_area_mm2 = 4.0
target_freq_mhz = 100.0
offchip_bw_gbps = 4.0
pe_area_um2 = 120.0
pe_area_int4_um2 = 45.0
pe_area_ternary_um2 = 25.0
pe_energy_pj = 4.0
pe_energy_int4_pj = 1.5
pe_energy_ternary_pj = 0.8
sram_area_per_kib_um2 = 3000.0
sram_access_energy_pj = 2.0
std_cell_area_um2 = 2.0
offchip_byte_energy_pj = 5.0
routing_utilization = 0.7
spare_overhead_factor = 0.05
"#;

    #[test]
    fn toml_round_trip() {
        let t: TechSpec = toml::from_str(TOML).expect("parses");
        assert!((t.sram_bit_area_um2() - 3000.0 / 8192.0).abs() < 1e-12);
        assert!((t.max_die_area_um2() - 4_000_000.0).abs() < 1e-9);
        // 4 GB/s at 100 MHz: 4e9/8/1e8 = 5 bytes/cycle
        assert!((t.offchip_bytes_per_cycle() - 5.0).abs() < 1e-12);
        assert!((t.pe_area(Precision::Ternary) - 25.0).abs() < 1e-12);

        let out = toml::to_string_pretty(&t).expect("serializes");
        let reparsed: TechSpec = toml::from_str(&out).expect("round trip");
        assert_eq!(t, reparsed);
    }
}
