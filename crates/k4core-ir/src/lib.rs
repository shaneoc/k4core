//! k4core shared IR.
//!
//! This crate is the single source of truth for everything that must agree
//! bit-for-bit across the golden model, the generated RTL, and the DSE cost
//! model:
//!
//! - [`model`]: `ModelGraph` / `LayerSpec` / `Precision` (model.toml).
//! - [`gguf`]: the GGUF v3 reader — model/weight extraction from `.gguf`
//!   files (zero-dependency binary parser).
//! - [`tech`]: `TechSpec` (tech.toml) — silicon & PDK constraints.
//! - [`hw_config`]: `HwConfig` — the resolved microarchitecture.
//! - [`fp`]: fixed-point spec (LUTs, `isqrt`, reciprocal, quantization).
//! - [`microcode`]: the 192-bit microcode word encoding.
//! - [`rng`]: seeded xorshift RNG for deterministic test data.
//! - [`tiling`]: tile-fit rules and matmul tiling (shared by DSE & compiler).

pub mod fp;
pub mod gguf;
pub mod hw_config;
pub mod microcode;
pub mod model;
pub mod rng;
pub mod tech;
pub mod tiling;

pub use gguf::{GgufFile, GgufModel, GgufTensor, GgufVocab};
pub use hw_config::{DseSummary, HwConfig, HwConstraints};
pub use model::{
    LayerSpec, ModelFile, ModelGraph, ModelMeta, Precision, pack_weights, packed_row_bytes,
    unpack_weights,
};
pub use tech::TechSpec;
