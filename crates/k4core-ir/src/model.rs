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
    ///
    /// `kv_heads` (optional, defaults to `heads`) enables grouped-query
    /// attention: K/V are projected to `kv_heads` head groups and head `h`
    /// attends to group `h / (heads / kv_heads)`. `rope_dim` (optional,
    /// defaults to the full `d_head`) enables RoPE on the Q and K heads
    /// right before the QK^T; `rope_dim` is even and ≤ `d_head` (partial
    /// RoPE leaves the trailing dims untouched).
    FusedAttention {
        m: u32,
        d: u32,
        heads: u32,
        weight: Precision,
        act: Precision,
        #[serde(default)]
        kv_heads: Option<u32>,
        #[serde(default)]
        rope_dim: Option<u32>,
    },
    /// Row-wise RMS normalization (input = output = m×n, Int8 domain).
    RmsNorm { m: u32, n: u32 },
    /// Row-wise L2 normalization (input = output = m×n, Int8 domain):
    /// each row is scaled to unit L2 length in the `ir::fp::l2norm_row`
    /// fixed point (the coarse Int8 image of `x / ||x||`).
    L2Norm { m: u32, n: u32 },
    /// SwiGLU feed-forward: input m×2n, output m×n.
    SwiGLU {
        m: u32,
        n: u32,
        weight: Precision,
        act: Precision,
    },
    /// Row-wise softmax (Int32 in, Int8 out after quantization).
    Softmax { m: u32, n: u32 },
    /// Squared-ReLU feed-forward (BitNet-style): `H = relu2(X·W_up)` with
    /// `W_up` (k×n), then `Y = H·W_down` with `W_down` (n×k). Input m×k,
    /// output m×k (residual-friendly). `weight` may be `Ternary`.
    Relu2FFN {
        m: u32,
        n: u32,
        k: u32,
        weight: Precision,
        act: Precision,
    },
    /// Standalone rotary position embedding over the `heads` heads of the
    /// m×d activation (d_head = d / heads): each head's adjacent pairs
    /// (2i, 2i+1) with 2i < `rope_dim` are rotated by the position angle
    /// `theta_i * (row + pos_offset)`. `rope_dim` is even and ≤ d_head.
    RoPE {
        m: u32,
        d: u32,
        heads: u32,
        rope_dim: u32,
        pos_offset: u32,
    },
    /// Gated DeltaNet (linear attention) block: `d` = d_model, `heads`,
    /// `d_head = d / heads`.
    ///
    /// A recurrent linear-attention layer that replaces self-attention in
    /// the hybrid transformer blocks (Qwen3-Next / Qwen3.8). Per head, a
    /// `d_head × d_head` Int8 state `S` (transposed, zero-initialized,
    /// pinned in an A bank) evolves over the `m` steps:
    /// `k̂ = L2norm(k)`; `p = S·k̂`; `e = p − v`; `S ← S − e·k̂ᵀ` (the
    /// delta / rank-1 correction); `S ← S ⊙ γ` (the scalar gated decay,
    /// `γ = u/128 < 1` with `u` from one seeded Int8 draw per layer, baked
    /// into the decay `Scale` shift); `o = S·q`.
    /// q/k/v are each projected from the input (width `d`) to `d_head`
    /// per head. The per-step body runs in one hardware loop
    /// (`LOOP_BEGIN(m)`); see `docs/architecture.md` §5.1.
    GatedDeltaNet {
        m: u32,
        d: u32,
        heads: u32,
        weight: Precision,
        act: Precision,
    },
    /// Save the current activation to residual slot `slot` (shape-
    /// preserving; the slot is resolved against the running shape in
    /// [`ModelGraph::validate`]).
    ResidualSave { slot: u32 },
    /// Add the activation saved in residual slot `slot` to the current one,
    /// in place: `cur = clamp8(cur + saved)`. Slot-only (shape-preserving);
    /// the slot must have been saved earlier at the same (m, n) shape.
    ResidualAdd { slot: u32 },
}

impl LayerSpec {
    /// Shape (rows, cols) of the layer's input tensor. `(0, 0)` for
    /// shape-preserving layers (residuals), whose shape is the running
    /// shape of the graph.
    pub fn input_shape(&self) -> (u32, u32) {
        match self {
            LayerSpec::MatMul { m, k, .. } => (*m, *k),
            LayerSpec::FusedAttention { m, d, .. } => (*m, *d),
            LayerSpec::GatedDeltaNet { m, d, .. } => (*m, *d),
            LayerSpec::RmsNorm { m, n } | LayerSpec::L2Norm { m, n } => (*m, *n),
            LayerSpec::SwiGLU { m, n, .. } => (*m, 2 * n),
            LayerSpec::Softmax { m, n } => (*m, *n),
            LayerSpec::Relu2FFN { m, k, .. } => (*m, *k),
            LayerSpec::RoPE { m, d, .. } => (*m, *d),
            LayerSpec::ResidualSave { .. } | LayerSpec::ResidualAdd { .. } => (0, 0),
        }
    }

    /// Shape (rows, cols) of the layer's output tensor. `(0, 0)` for
    /// shape-preserving layers (residuals).
    pub fn output_shape(&self) -> (u32, u32) {
        match self {
            LayerSpec::MatMul { m, n, .. } => (*m, *n),
            LayerSpec::FusedAttention { m, d, .. } => (*m, *d),
            LayerSpec::GatedDeltaNet { m, d, .. } => (*m, *d),
            LayerSpec::RmsNorm { m, n } | LayerSpec::L2Norm { m, n } => (*m, *n),
            LayerSpec::SwiGLU { m, n, .. } => (*m, *n),
            LayerSpec::Softmax { m, n } => (*m, *n),
            LayerSpec::Relu2FFN { m, k, .. } => (*m, *k),
            LayerSpec::RoPE { m, d, .. } => (*m, *d),
            LayerSpec::ResidualSave { .. } | LayerSpec::ResidualAdd { .. } => (0, 0),
        }
    }

    /// MAC count contributed by this layer (for TOPS accounting).
    pub fn mac_count(&self) -> u64 {
        match self {
            LayerSpec::MatMul { m, n, k, .. } => u64::from(*m) * u64::from(*n) * u64::from(*k),
            LayerSpec::FusedAttention {
                m,
                d,
                heads,
                kv_heads,
                ..
            } => {
                let (m, d) = (u64::from(*m), u64::from(*d));
                let kv = u64::from(kv_heads.unwrap_or(*heads));
                // Q (m×d) + O (m×d) projections at full width; K/V at the
                // grouped width kv_heads·d_h; QK^T + PV at 2·m²·d.
                let d_h = d / u64::from(*heads);
                2 * m * d * (d + kv * d_h) + 2 * m * m * d
            }
            LayerSpec::GatedDeltaNet { m, d, heads, .. } => {
                let (m, d) = (u64::from(*m), u64::from(*d));
                let d_h = d / u64::from(*heads);
                // Per head: the q/k/v projections (3·m·d·d_h, k = d), the
                // per-step pred / rank-1 / out matmuls (3·d_h² each over m
                // steps -> 3·m·d_h²), and the output projection
                // (m·d·d_h, k = d_h). Over all heads (heads·d_h = d):
                // 3·m·d² + 3·m·d·d_h + m·d² = m·d·(4·d + 3·d_h).
                m * d * (4 * d + 3 * d_h)
            }
            LayerSpec::SwiGLU { m, n, .. } => {
                let (m, n) = (u64::from(*m), u64::from(*n));
                2 * (m * n * 2 * n)
            }
            LayerSpec::Relu2FFN { m, n, k, .. } => {
                let (m, n, k) = (u64::from(*m), u64::from(*n), u64::from(*k));
                2 * m * n * k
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
                m,
                d,
                heads,
                act,
                kv_heads,
                rope_dim,
                weight: _,
            } => {
                check("m", *m)?;
                check("d", *d)?;
                check("heads", *heads)?;
                if d % heads != 0 {
                    bail!("FusedAttention: d ({d}) must be divisible by heads ({heads})");
                }
                let d_h = d / heads;
                if let Some(kvh) = *kv_heads {
                    check("kv_heads", kvh)?;
                    if kvh > *heads || *heads % kvh != 0 {
                        bail!(
                            "FusedAttention: kv_heads ({kvh}) must divide heads ({heads}) \
                             and be <= it"
                        );
                    }
                }
                if let Some(rd) = *rope_dim {
                    check("rope_dim", rd)?;
                    if rd % 2 != 0 || rd > d_h {
                        bail!("FusedAttention: rope_dim ({rd}) must be even and <= d_head ({d_h})");
                    }
                    check_rope_dh("FusedAttention", *d, *heads)?;
                }
                check_act(*act)?;
                Ok(())
            }
            LayerSpec::GatedDeltaNet {
                m,
                d,
                heads,
                weight: _,
                act,
            } => {
                check("m", *m)?;
                check("d", *d)?;
                check("heads", *heads)?;
                if d % heads != 0 {
                    bail!("GatedDeltaNet: d ({d}) must be divisible by heads ({heads})");
                }
                check_act(*act)?;
                Ok(())
            }
            LayerSpec::RmsNorm { m, n }
            | LayerSpec::L2Norm { m, n }
            | LayerSpec::Softmax { m, n } => {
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
            LayerSpec::Relu2FFN { m, n, k, act, .. } => {
                check("m", *m)?;
                check("n", *n)?;
                check("k", *k)?;
                check_act(*act)?;
                Ok(())
            }
            LayerSpec::RoPE {
                m,
                d,
                heads,
                rope_dim,
                pos_offset: _,
            } => {
                check("m", *m)?;
                check("d", *d)?;
                check("heads", *heads)?;
                if d % heads != 0 {
                    bail!("RoPE: d ({d}) must be divisible by heads ({heads})");
                }
                let d_h = d / heads;
                if *rope_dim % 2 != 0 || *rope_dim > d_h {
                    bail!("RoPE: rope_dim ({rope_dim}) must be even and <= d_head ({d_h})");
                }
                check_rope_dh("RoPE", *d, *heads)?;
                Ok(())
            }
            LayerSpec::ResidualSave { slot: _ } | LayerSpec::ResidualAdd { slot: _ } => {
                // Slot liveness and shape matching are graph-level checks
                // (ModelGraph::validate).
                Ok(())
            }
        }
    }

    fn kind_name(&self) -> &'static str {
        match self {
            LayerSpec::MatMul { .. } => "MatMul",
            LayerSpec::FusedAttention { .. } => "FusedAttention",
            LayerSpec::GatedDeltaNet { .. } => "GatedDeltaNet",
            LayerSpec::RmsNorm { .. } => "RmsNorm",
            LayerSpec::L2Norm { .. } => "L2Norm",
            LayerSpec::SwiGLU { .. } => "SwiGLU",
            LayerSpec::Softmax { .. } => "Softmax",
            LayerSpec::Relu2FFN { .. } => "Relu2FFN",
            LayerSpec::RoPE { .. } => "RoPE",
            LayerSpec::ResidualSave { .. } => "ResidualSave",
            LayerSpec::ResidualAdd { .. } => "ResidualAdd",
        }
    }
}

/// RoPE geometry: the FREQ ROM covers `d_h in {2, 4, ..., 128}` (class
/// `log2(d_h/2)`), so `d_head` must be a power of two in that range.
fn check_rope_dh(kind: &str, d: u32, heads: u32) -> Result<()> {
    let d_h = d / heads;
    if !d_h.is_power_of_two() || d_h > 128 {
        bail!(
            "{kind}: d_head ({d_h}) must be a power of two in 2..=128 \
             (the RoPE FREQ ROM's coverage)"
        );
    }
    Ok(())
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
        let wrap = |i: usize, e: anyhow::Error| {
            anyhow::anyhow!("model `{}` layer {} ({})", self.name, i, e.to_string())
        };
        // Forward walk over the running (rows, cols) shape: residual
        // slots are saved against the running shape and a ResidualAdd
        // must find its slot alive at the same shape. The walk starts at
        // the model input's shape (the first shaped layer's input — a
        // leading ResidualSave pins the raw input, the pre-norm pattern).
        let mut running = self.input_shape();
        let mut slots: std::collections::BTreeMap<u32, (u32, u32)> =
            std::collections::BTreeMap::new();
        for (i, layer) in self.layers.iter().enumerate() {
            layer.validate().map_err(|e| wrap(i, e))?;
            match layer {
                LayerSpec::ResidualSave { slot } => {
                    if running == (0, 0) {
                        return Err(wrap(
                            i,
                            anyhow::anyhow!(
                                "ResidualSave {slot} precedes any shaped layer — \
                             the model input shape comes from the first \
                             shaped layer"
                            ),
                        ));
                    }
                    if slots.insert(*slot, running).is_some() {
                        return Err(wrap(i, anyhow::anyhow!("duplicate residual slot {slot}")));
                    }
                }
                LayerSpec::ResidualAdd { slot } => {
                    let saved = slots.get(slot).ok_or_else(|| {
                        anyhow::anyhow!("ResidualAdd {slot} before a ResidualSave of that slot")
                    })?;
                    if running == (0, 0) || *saved != running {
                        return Err(wrap(
                            i,
                            anyhow::anyhow!(
                                "ResidualAdd {slot}: saved shape {saved:?} does not match \
                             the current shape {running:?}"
                            ),
                        ));
                    }
                    slots.remove(slot);
                }
                _ => {}
            }
            let out = layer.output_shape();
            if out != (0, 0) {
                running = out;
            }
        }
        Ok(())
    }

    /// Total MACs across all layers (TOPS numerator).
    pub fn mac_count(&self) -> u64 {
        self.layers.iter().map(LayerSpec::mac_count).sum()
    }

    /// Shape of the model input: the first shaped layer's input (residual
    /// layers are shape-preserving and carry no shape of their own).
    pub fn input_shape(&self) -> (u32, u32) {
        self.layers
            .iter()
            .find_map(|l| {
                let s = l.input_shape();
                (s != (0, 0)).then_some(s)
            })
            .unwrap_or((0, 0))
    }

    /// Shape of the model output: the forward running shape (the last
    /// shaped layer's output).
    pub fn output_shape(&self) -> (u32, u32) {
        let mut s = (0u32, 0u32);
        for l in &self.layers {
            let o = l.output_shape();
            if o != (0, 0) {
                s = o;
            }
        }
        s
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
                    kv_heads: None,
                    rope_dim: None,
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

    #[test]
    fn gqa_macs_and_validation() {
        // GQA heads=4, kv_heads=2, d=64 (d_h=16, kv_d=32):
        // 2*m*d*(d+kv_d) + 2*m*m*d = 2*32*64*96 + 2*32*32*64
        let l = LayerSpec::FusedAttention {
            m: 32,
            d: 64,
            heads: 4,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: Some(2),
            rope_dim: Some(16),
        };
        l.validate().expect("valid");
        assert_eq!(l.mac_count(), 2 * 32 * 64 * 96 + 2 * 32 * 32 * 64);
        // kv_heads must divide heads
        let bad = LayerSpec::FusedAttention {
            m: 32,
            d: 64,
            heads: 4,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: Some(3),
            rope_dim: None,
        };
        assert!(bad.validate().is_err());
        // rope_dim must be even and <= d_h
        let bad2 = LayerSpec::FusedAttention {
            m: 32,
            d: 64,
            heads: 4,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: None,
            rope_dim: Some(18),
        };
        assert!(bad2.validate().is_err());
    }

    #[test]
    fn residuals_validate_slots() {
        // A full pre-norm-style block with two residual slots.
        let g = ModelGraph {
            name: "r".into(),
            seed: 1,
            layers: vec![
                LayerSpec::RmsNorm { m: 32, n: 64 },
                LayerSpec::ResidualSave { slot: 0 },
                LayerSpec::FusedAttention {
                    m: 32,
                    d: 64,
                    heads: 2,
                    weight: Precision::Int8,
                    act: Precision::Int8,
                    kv_heads: None,
                    rope_dim: None,
                },
                LayerSpec::ResidualAdd { slot: 0 },
                LayerSpec::ResidualSave { slot: 1 },
                LayerSpec::MatMul {
                    m: 32,
                    n: 64,
                    k: 64,
                    weight: Precision::Int8,
                    act: Precision::Int8,
                },
                LayerSpec::ResidualAdd { slot: 1 },
            ],
        };
        g.validate().expect("valid");
        assert_eq!(g.input_shape(), (32, 64));
        assert_eq!(g.output_shape(), (32, 64));

        // Use-before-save
        let bad = ModelGraph {
            name: "b".into(),
            seed: 1,
            layers: vec![
                LayerSpec::RmsNorm { m: 32, n: 64 },
                LayerSpec::ResidualAdd { slot: 0 },
            ],
        };
        assert!(bad.validate().is_err());
        // Shape mismatch between save and add
        let bad2 = ModelGraph {
            name: "b2".into(),
            seed: 1,
            layers: vec![
                LayerSpec::RmsNorm { m: 32, n: 64 },
                LayerSpec::ResidualSave { slot: 0 },
                LayerSpec::MatMul {
                    m: 32,
                    n: 128,
                    k: 64,
                    weight: Precision::Int8,
                    act: Precision::Int8,
                },
                LayerSpec::ResidualAdd { slot: 0 },
            ],
        };
        assert!(bad2.validate().is_err());
        // Leading ResidualSave pins the raw input (the pre-norm pattern):
        // valid as long as a shaped layer follows (input shape 32x64).
        let lead = ModelGraph {
            name: "l".into(),
            seed: 1,
            layers: vec![
                LayerSpec::ResidualSave { slot: 0 },
                LayerSpec::RmsNorm { m: 32, n: 64 },
                LayerSpec::ResidualAdd { slot: 0 },
            ],
        };
        lead.validate().expect("leading save valid");
        assert_eq!(lead.input_shape(), (32, 64));
        // A residual-only model has no shaped layer (no input shape).
        let bad3 = ModelGraph {
            name: "b3".into(),
            seed: 1,
            layers: vec![LayerSpec::ResidualSave { slot: 0 }],
        };
        assert!(bad3.validate().is_err());
    }

    #[test]
    fn relu2_and_rope_layers() {
        let ffn = LayerSpec::Relu2FFN {
            m: 32,
            n: 128,
            k: 64,
            weight: Precision::Ternary,
            act: Precision::Int8,
        };
        ffn.validate().expect("valid");
        assert_eq!(ffn.input_shape(), (32, 64));
        assert_eq!(ffn.output_shape(), (32, 64));
        assert_eq!(ffn.mac_count(), 2 * 32 * 128 * 64);

        let rope = LayerSpec::RoPE {
            m: 32,
            d: 64,
            heads: 4,
            rope_dim: 8, // partial RoPE (d_h = 16)
            pos_offset: 5,
        };
        rope.validate().expect("valid");
        assert_eq!(rope.mac_count(), 0);
        let bad = LayerSpec::RoPE {
            m: 32,
            d: 64,
            heads: 4,
            rope_dim: 20,
            pos_offset: 5,
        };
        assert!(bad.validate().is_err());
    }
}
