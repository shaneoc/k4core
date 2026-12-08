//! Model topology graph (model.toml / JSON IR).

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// Compute precision for weights.
///
/// `Ternary` weights are {-1, 0, +1} and map to multiplierless add/sub/skip
/// PEs in silicon; they are stored packed in 8 bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "PascalCase")]
pub enum Precision {
    #[default]
    Int8,
    Int4,
    Ternary,
}

impl Precision {
    /// Storage width of a weight element in bits.
    pub fn weight_bits(self) -> u32 {
        match self {
            Precision::Int8 => 8,
            Precision::Int4 => 4,
            Precision::Ternary => 8,
        }
    }

    /// Canonical name (for reports / RTL identifiers).
    pub fn name(self) -> &'static str {
        match self {
            Precision::Int8 => "int8",
            Precision::Int4 => "int4",
            Precision::Ternary => "ternary",
        }
    }
}

/// A single layer of the model graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "PascalCase")]
pub enum LayerSpec {
    /// C(m×n) = A(m×k) · B(k×n).
    MatMul {
        m: u32,
        n: u32,
        k: u32,
        weight: Precision,
        act: Precision,
    },
    /// Self-attention block: d = d_model, heads, d_head = d / heads.
    ///
    /// Lowers to QKV projections + per-head (QK^T, softmax, PV) + output
    /// projection (see `docs/architecture.md` §5.1).
    FusedAttention {
        m: u32,
        d: u32,
        heads: u32,
        weight: Precision,
        act: Precision,
    },
    /// Row-wise RMS normalization (input = output = m×n, Int8 domain).
    RmsNorm { m: u32, n: u32 },
    /// SwiGLU feed-forward: input m×2n, output m×n.
    SwiGLU {
        m: u32,
        n: u32,
        weight: Precision,
        act: Precision,
    },
    /// Row-wise softmax (Int32 in, Int8 out after quantization).
    Softmax { m: u32, n: u32 },
}

impl LayerSpec {
    /// Shape (rows, cols) of the layer's input tensor.
    pub fn input_shape(&self) -> (u32, u32) {
        match self {
            LayerSpec::MatMul { m, k, .. } => (*m, *k),
            LayerSpec::FusedAttention { m, d, .. } => (*m, *d),
            LayerSpec::RmsNorm { m, n } => (*m, *n),
            LayerSpec::SwiGLU { m, n, .. } => (*m, 2 * n),
            LayerSpec::Softmax { m, n } => (*m, *n),
        }
    }

    /// Shape (rows, cols) of the layer's output tensor.
    pub fn output_shape(&self) -> (u32, u32) {
        match self {
            LayerSpec::MatMul { m, n, .. } => (*m, *n),
            LayerSpec::FusedAttention { m, d, .. } => (*m, *d),
            LayerSpec::RmsNorm { m, n } => (*m, *n),
            LayerSpec::SwiGLU { m, n, .. } => (*m, *n),
            LayerSpec::Softmax { m, n } => (*m, *n),
        }
    }

    /// MAC count contributed by this layer (for TOPS accounting).
    pub fn mac_count(&self) -> u64 {
        match self {
            LayerSpec::MatMul { m, n, k, .. } => u64::from(*m) * u64::from(*n) * u64::from(*k),
            LayerSpec::FusedAttention { m, d, heads, .. } => {
                let (m, d, h) = (u64::from(*m), u64::from(*d), u64::from(*heads));
                4 * m * d * d + 2 * m * m * d * h / h
            }
            LayerSpec::SwiGLU { m, n, .. } => {
                let (m, n) = (u64::from(*m), u64::from(*n));
                2 * (m * n * 2 * n)
            }
            _ => 0,
        }
    }

    /// Structural validation (shapes positive, attention divisible, etc.).
    pub fn validate(&self) -> Result<()> {
        let check = |name: &str, v: u32| {
            if v == 0 {
                bail!("layer {}: dimension `{name}` must be > 0", self.kind_name());
            }
            Ok(())
        };
        match self {
            LayerSpec::MatMul {
                m,
                n,
                k,
                weight: _,
                act,
            } => {
                check("m", *m)?;
                check("n", *n)?;
                check("k", *k)?;
                check_act(*act)?;
                Ok(())
            }
            LayerSpec::FusedAttention {
                m, d, heads, act, ..
            } => {
                check("m", *m)?;
                check("d", *d)?;
                check("heads", *heads)?;
                if d % heads != 0 {
                    bail!("FusedAttention: d ({d}) must be divisible by heads ({heads})");
                }
                check_act(*act)?;
                Ok(())
            }
            LayerSpec::RmsNorm { m, n } | LayerSpec::Softmax { m, n } => {
                check("m", *m)?;
                check("n", *n)?;
                Ok(())
            }
            LayerSpec::SwiGLU { m, n, act, .. } => {
                check("m", *m)?;
                check("n", *n)?;
                check_act(*act)?;
                Ok(())
            }
        }
    }

    fn kind_name(&self) -> &'static str {
        match self {
            LayerSpec::MatMul { .. } => "MatMul",
            LayerSpec::FusedAttention { .. } => "FusedAttention",
            LayerSpec::RmsNorm { .. } => "RmsNorm",
            LayerSpec::SwiGLU { .. } => "SwiGLU",
            LayerSpec::Softmax { .. } => "Softmax",
        }
    }
}

fn check_act(act: Precision) -> Result<()> {
    if act != Precision::Int8 {
        bail!(
            "activation precision must be Int8 in the MVP (got {:?}); \
             low-precision activations are a phase-2 feature",
            act
        );
    }
    Ok(())
}

/// A named, seeded model graph (one `[[model]]` entry in model.toml).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelGraph {
    pub name: String,
    pub seed: u64,
    pub layers: Vec<LayerSpec>,
}

impl ModelGraph {
    pub fn validate(&self) -> Result<()> {
        if self.layers.is_empty() {
            bail!("model `{}` has no layers", self.name);
        }
        for (i, layer) in self.layers.iter().enumerate() {
            layer.validate().map_err(|e| {
                anyhow::anyhow!("model `{}` layer {} ({e})", self.name, i, e = e.to_string())
            })?;
        }
        Ok(())
    }

    /// Total MACs across all layers (TOPS numerator).
    pub fn mac_count(&self) -> u64 {
        self.layers.iter().map(LayerSpec::mac_count).sum()
    }

    /// Shape of the model input (first layer's input).
    pub fn input_shape(&self) -> (u32, u32) {
        self.layers.first().map_or((0, 0), LayerSpec::input_shape)
    }

    /// Shape of the model output (last layer's output).
    pub fn output_shape(&self) -> (u32, u32) {
        self.layers.last().map_or((0, 0), LayerSpec::output_shape)
    }
}

/// Optional top-level metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// The full model file: metadata + one or more model graphs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<ModelMeta>,
    /// TOML: `[[model]]` array entries.
    #[serde(default, rename = "model", skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<ModelGraph>,
}

impl ModelFile {
    pub fn from_toml(text: &str) -> Result<Self> {
        let file: ModelFile = toml::from_str(text)?;
        file.validate()?;
        Ok(file)
    }

    pub fn to_toml(&self) -> Result<String> {
        Ok(toml::to_string_pretty(self)?)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let file: ModelFile = serde_json::from_str(text)?;
        file.validate()?;
        Ok(file)
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    fn validate(&self) -> Result<()> {
        if self.models.is_empty() {
            bail!("model file contains no [[model]] entries");
        }
        let mut seen = std::collections::HashSet::new();
        for model in &self.models {
            model.validate()?;
            if !seen.insert(model.name.as_str()) {
                bail!("duplicate model name `{}`", model.name);
            }
        }
        Ok(())
    }

    /// Look a model up by name, or take the first one when `name` is `None`.
    pub fn get(&self, name: Option<&str>) -> Result<&ModelGraph> {
        match name {
            None => self
                .models
                .first()
                .ok_or_else(|| anyhow::anyhow!("model file has no models")),
            Some(n) => self
                .models
                .iter()
                .find(|m| m.name == n)
                .ok_or_else(|| anyhow::anyhow!("model `{n}` not found in file")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOML: &str = r#"
[meta]
description = "unit test model"

[[model]]
name = "tiny_int8"
seed = 7

  [[model.layers]]
  kind = "RmsNorm"
  m = 32
  n = 64

  [[model.layers]]
  kind = "FusedAttention"
  m = 32
  d = 64
  heads = 2
  weight = "Int8"
  act = "Int8"

  [[model.layers]]
  kind = "SwiGLU"
  m = 32
  n = 128
  weight = "Ternary"
  act = "Int8"

[[model]]
name = "tiny_ternary"
seed = 9

  [[model.layers]]
  kind = "MatMul"
  m = 8
  n = 8
  k = 8
  weight = "Ternary"
  act = "Int8"
"#;

    #[test]
    fn toml_round_trip() {
        let file = ModelFile::from_toml(TOML).expect("parses");
        assert_eq!(file.models.len(), 2);
        assert_eq!(
            file.get(Some("tiny_ternary"))
                .expect("by name")
                .layers
                .len(),
            1
        );
        assert_eq!(file.get(None).expect("default").name, "tiny_int8");

        let out = file.to_toml().expect("serializes");
        let reparsed = ModelFile::from_toml(&out).expect("round trip");
        assert_eq!(file, reparsed);
    }

    #[test]
    fn json_round_trip() {
        let file = ModelFile::from_toml(TOML).expect("parses");
        let js = file.to_json().expect("serializes");
        let reparsed = ModelFile::from_json(&js).expect("round trip");
        assert_eq!(file, reparsed);
    }

    #[test]
    fn validation_rejects_bad_models() {
        let bad = r#"
[[model]]
name = "bad"
seed = 1
  [[model.layers]]
  kind = "FusedAttention"
  m = 32
  d = 64
  heads = 5
  weight = "Int8"
  act = "Int8"
"#;
        assert!(ModelFile::from_toml(bad).is_err());

        let bad2 = r#"
[[model]]
name = "bad2"
seed = 1
  [[model.layers]]
  kind = "MatMul"
  m = 4
  n = 4
  k = 0
  weight = "Int8"
  act = "Int8"
"#;
        assert!(ModelFile::from_toml(bad2).is_err());

        let bad3 = r#"
[[model]]
name = "bad3"
seed = 1
  [[model.layers]]
  kind = "MatMul"
  m = 4
  n = 4
  k = 4
  weight = "Int8"
  act = "Int4"
"#;
        assert!(ModelFile::from_toml(bad3).is_err());
    }

    #[test]
    fn shapes_and_macs() {
        let g = ModelGraph {
            name: "g".into(),
            seed: 1,
            layers: vec![
                LayerSpec::RmsNorm { m: 32, n: 64 },
                LayerSpec::FusedAttention {
                    m: 32,
                    d: 64,
                    heads: 2,
                    weight: Precision::Int8,
                    act: Precision::Int8,
                },
                LayerSpec::SwiGLU {
                    m: 32,
                    n: 128,
                    weight: Precision::Ternary,
                    act: Precision::Int8,
                },
            ],
        };
        g.validate().expect("valid");
        assert_eq!(g.input_shape(), (32, 64));
        assert_eq!(g.output_shape(), (32, 128));
        // FA: 4*m*d*d + 2*m*m*d = 4*32*64*64 + 2*32*32*64 = 524288 + 131072
        // SwiGLU: 4*m*n*n = 4*32*128*128 = 2097152
        assert_eq!(g.mac_count(), 524288 + 131072 + 2097152);
        assert_eq!(Precision::Ternary.weight_bits(), 8);
    }
}
