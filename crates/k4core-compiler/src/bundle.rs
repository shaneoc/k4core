//! `.k4core-bin` — the compiled model bundle (doc §5.4): a single
//! self-contained artifact with everything a run needs — the resolved
//! [`HwConfig`], the [`ModelGraph`], the off-chip [`TensorPlan`], the uop
//! stream, the input embeddings, and the staged off-chip image.
//!
//! # Container layout (little-endian, hand-rolled)
//!
//! ```text
//! magic      9 bytes: "K4COREBIN"
//! version    u32 = 1
//! count      u32: the section count
//! sections   count x (kind u32 | byte_len u64 | payload)
//! ```
//!
//! | kind | section       | payload                                            |
//! |------|---------------|----------------------------------------------------|
//! | 1    | `hw_config`   | JSON (`HwConfig`)                                  |
//! | 2    | `model_graph` | JSON (`ModelGraph`)                                |
//! | 3    | `tensor_plan` | JSON (`TensorPlan`)                                |
//! | 4    | `uops`        | u32 count + `count * UOP_WORDS` LE u32 words       |
//! | 5    | `embeddings`  | the input tensor values, `rows * cols` i8 bytes    |
//! | 6    | `weights`     | the staged off-chip image (`ext_len` bytes)        |
//!
//! The `weights` payload is exactly what [`crate::golden::fill_ext`]
//! writes (the input draws + the `weight_draw` blocks, packed at each
//! layer's weight precision) — the image is the authoritative weight
//! source for a run. The format supports staging a GGUF-extracted
//! bundle's requantized tensors into the same image instead; that lands
//! together with an image-aware golden (today the golden consumes the
//! seed draws). Unknown section kinds are skipped on load (forward
//! compatibility).
//!
//! # Load-time checks
//!
//! The [`Program`] is **not** stored: it is a pure function of the graph
//! ([`crate::lowering::lower`]), so the loader recomputes it and verifies
//! the stored plan against `build_plan(program, cfg)` (catching
//! version/semantic drift), re-decodes and verifies the uop stream
//! (`Schedule::verify`), and bounds-checks every section against the
//! recomputed shapes.

use std::path::Path;

use anyhow::{Result, ensure};
use k4core_ir::microcode::{MicroOp, UOP_WORDS};
use k4core_ir::{HwConfig, ModelGraph};

use crate::golden::{fill_ext, input_values};
use crate::plan::{TensorPlan, build_plan};
use crate::program::Program;
use crate::scheduler::{Schedule, est_cycles};

/// The bundle magic: the ASCII bytes `K4COREBIN`.
pub const BUNDLE_MAGIC: [u8; 9] = *b"K4COREBIN";
/// The only supported bundle version.
pub const BUNDLE_VERSION: u32 = 1;

// Section kinds (u32 tags in the container).
const SEC_HW_CONFIG: u32 = 1;
const SEC_MODEL_GRAPH: u32 = 2;
const SEC_TENSOR_PLAN: u32 = 3;
const SEC_UOPS: u32 = 4;
const SEC_EMBEDDINGS: u32 = 5;
const SEC_WEIGHTS: u32 = 6;

/// The off-chip image length for a plan: `total_bytes` rounded up to a
/// 64-byte beat (the widest bus's beat granularity — the harness `ext`
/// size every run stages into).
pub fn ext_len(plan: &TensorPlan) -> usize {
    ((plan.total_bytes as usize) + 63) & !63
}

/// A compiled model artifact: everything a run needs, in one file.
///
/// [`Bundle::build`] snapshots the staged off-chip image from the golden
/// staging (the `.toml` path: input draws + `weight_draw` blocks); the
/// image is the authoritative weight source for a loaded bundle, so a
/// GGUF-extracted bundle can stage requantized weights into it instead.
#[derive(Debug, Clone)]
pub struct Bundle {
    /// The resolved microarchitecture the bundle was compiled for.
    pub cfg: HwConfig,
    /// The model graph (provenance; the `Program` is recomputed from it).
    pub graph: ModelGraph,
    /// The lowered program (recomputed from [`Bundle::graph`] on load).
    pub program: Program,
    /// The off-chip tensor plan (region addresses).
    pub plan: TensorPlan,
    /// The boot-loadable uop stream.
    pub uops: Vec<MicroOp>,
    /// The input tensor values (`rows * cols` i8 bytes, row-major) — the
    /// token embeddings a `serve` run feeds the model.
    pub embeddings: Vec<u8>,
    /// The staged off-chip image (`ext_len(&plan)` bytes): what the
    /// harness `ext` holds at start (input + weight regions staged,
    /// A/CSlot scratch zero).
    pub ext_image: Vec<u8>,
}

impl Bundle {
    /// The one-call path (the CLI `compile` flow): lower -> plan ->
    /// schedule -> bundle.
    pub fn compile(cfg: &HwConfig, graph: &ModelGraph) -> Result<Bundle> {
        let program = crate::lowering::lower(graph)?;
        let (plan, sched) = crate::Compiler::schedule(&program, cfg)?;
        Bundle::build(cfg, graph, &program, &plan, &sched.uops)
    }

    /// Bundle compiled artifacts: verifies the config/graph/plan/uops,
    /// snapshots the embeddings, and stages the off-chip image exactly as
    /// [`fill_ext`] writes it.
    pub fn build(
        cfg: &HwConfig,
        graph: &ModelGraph,
        program: &Program,
        plan: &TensorPlan,
        uops: &[MicroOp],
    ) -> Result<Bundle> {
        cfg.validate()?;
        graph.validate()?;
        // The stored plan must be the plan the compiler derives (the
        // load-time drift guard runs the same check).
        let derived = build_plan(program, cfg)?;
        ensure!(
            derived == *plan,
            "the plan does not match build_plan(program, cfg)"
        );
        // Verify the uop stream before bundling it.
        Schedule {
            uops: uops.to_vec(),
            est_cycles: est_cycles(uops, cfg),
        }
        .verify(cfg)?;

        let embeddings = input_values(program)?
            .into_iter()
            .map(|v| v as i8 as u8)
            .collect();
        let mut ext_image = vec![0u8; ext_len(plan)];
        fill_ext(&mut ext_image, program, plan)?;

        Ok(Bundle {
            cfg: cfg.clone(),
            graph: graph.clone(),
            program: program.clone(),
            plan: plan.clone(),
            uops: uops.to_vec(),
            embeddings,
            ext_image,
        })
    }

    /// Serialize to `.k4core-bin` bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut sections: Vec<(u32, Vec<u8>)> = Vec::with_capacity(6);
        sections.push((
            SEC_HW_CONFIG,
            serde_json::to_vec(&self.cfg).map_err(|e| anyhow::anyhow!("hw_config: {e}"))?,
        ));
        sections.push((
            SEC_MODEL_GRAPH,
            serde_json::to_vec(&self.graph).map_err(|e| anyhow::anyhow!("model_graph: {e}"))?,
        ));
        sections.push((
            SEC_TENSOR_PLAN,
            serde_json::to_vec(&self.plan).map_err(|e| anyhow::anyhow!("tensor_plan: {e}"))?,
        ));
        // The uop stream: a u32 count + the LE 32-bit words.
        let mut uops = Vec::with_capacity(self.uops.len() * UOP_WORDS * 4 + 4);
        uops.extend_from_slice(&(self.uops.len() as u32).to_le_bytes());
        for op in &self.uops {
            for w in op.to_words() {
                uops.extend_from_slice(&w.to_le_bytes());
            }
        }
        sections.push((SEC_UOPS, uops));
        sections.push((SEC_EMBEDDINGS, self.embeddings.clone()));
        sections.push((SEC_WEIGHTS, self.ext_image.clone()));

        let mut out = Vec::new();
        out.extend_from_slice(&BUNDLE_MAGIC);
        out.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
        out.extend_from_slice(&(sections.len() as u32).to_le_bytes());
        for (kind, payload) in &sections {
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            out.extend_from_slice(payload);
        }
        Ok(out)
    }

    /// Parse a `.k4core-bin` blob: every section is bounds-checked, the
    /// `Program` is recomputed from the stored graph, and the stored plan
    /// and uop stream are verified against it.
    pub fn from_bytes(bytes: &[u8]) -> Result<Bundle> {
        let mut r = Reader::new(bytes);
        let mut magic = [0u8; 9];
        magic.copy_from_slice(r.take(9)?);
        ensure!(
            magic == BUNDLE_MAGIC,
            "not a .k4core-bin bundle (bad magic {magic:?})"
        );
        let version = r.u32()?;
        ensure!(
            version == BUNDLE_VERSION,
            "unsupported bundle version {version} (only v{BUNDLE_VERSION} is supported)"
        );
        let count = r.u32()?;
        ensure!(
            (count as usize) <= bytes.len(),
            "implausible bundle section count {count} (file {} bytes)",
            bytes.len()
        );

        let mut hw_config: Option<&[u8]> = None;
        let mut model_graph: Option<&[u8]> = None;
        let mut tensor_plan: Option<&[u8]> = None;
        let mut uops_blob: Option<&[u8]> = None;
        let mut embeddings: Option<&[u8]> = None;
        let mut weights: Option<&[u8]> = None;
        for _ in 0..count {
            let kind = r.u32()?;
            let len = r.u64()?;
            let payload = r.take(len as usize)?;
            let slot = match kind {
                SEC_HW_CONFIG => &mut hw_config,
                SEC_MODEL_GRAPH => &mut model_graph,
                SEC_TENSOR_PLAN => &mut tensor_plan,
                SEC_UOPS => &mut uops_blob,
                SEC_EMBEDDINGS => &mut embeddings,
                SEC_WEIGHTS => &mut weights,
                // Unknown section: skip (forward compatibility).
                _ => continue,
            };
            ensure!(slot.is_none(), "duplicate bundle section {kind}");
            *slot = Some(payload);
        }

        let cfg: HwConfig = serde_json::from_slice(
            hw_config.ok_or_else(|| anyhow::anyhow!("bundle has no hw_config section"))?,
        )
        .map_err(|e| anyhow::anyhow!("hw_config section: {e}"))?;
        cfg.validate()?;
        let graph: ModelGraph = serde_json::from_slice(
            model_graph.ok_or_else(|| anyhow::anyhow!("bundle has no model_graph section"))?,
        )
        .map_err(|e| anyhow::anyhow!("model_graph section: {e}"))?;
        graph.validate()?;
        let plan: TensorPlan = serde_json::from_slice(
            tensor_plan.ok_or_else(|| anyhow::anyhow!("bundle has no tensor_plan section"))?,
        )
        .map_err(|e| anyhow::anyhow!("tensor_plan section: {e}"))?;

        // Recompute the Program from the graph (the lowering is a pure
        // function) and verify the stored plan against it.
        let program = crate::lowering::lower(&graph)?;
        let derived = build_plan(&program, &cfg)?;
        ensure!(
            derived == plan,
            "bundle plan does not match the recomputed program (config/version drift?)"
        );

        // The uop stream: count + LE words, re-decoded and verified.
        let ub = uops_blob.ok_or_else(|| anyhow::anyhow!("bundle has no uops section"))?;
        let mut ur = Reader::new(ub);
        let n = ur.u32()?;
        ensure!(
            (n as usize)
                .checked_mul(UOP_WORDS)
                .and_then(|w| w.checked_mul(4))
                .is_some_and(|bytes| bytes <= ub.len() - 4),
            "uops section: {n} uops do not fit in {} bytes",
            ub.len()
        );
        let mut uops = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let mut words = [0u32; UOP_WORDS];
            for w in words.iter_mut() {
                *w = ur.u32()?;
            }
            uops.push(MicroOp::from_words(words)?);
        }
        Schedule {
            uops: uops.clone(),
            est_cycles: est_cycles(&uops, &cfg),
        }
        .verify(&cfg)?;

        // The embeddings: the recomputed input tensor's values.
        let in_t = program.tensor(program.input)?;
        let emb = embeddings.ok_or_else(|| anyhow::anyhow!("bundle has no embeddings section"))?;
        ensure!(
            emb.len() == (in_t.rows * in_t.cols) as usize,
            "embeddings section has {} bytes, expected {} (the input tensor's {}x{})",
            emb.len(),
            (in_t.rows * in_t.cols) as usize,
            in_t.rows,
            in_t.cols
        );

        // The staged off-chip image.
        let img = weights.ok_or_else(|| anyhow::anyhow!("bundle has no weights section"))?;
        ensure!(
            img.len() == ext_len(&plan),
            "weights section has {} bytes, expected {} (the plan's {}-byte image)",
            img.len(),
            ext_len(&plan),
            plan.total_bytes
        );

        Ok(Bundle {
            cfg,
            graph,
            program,
            plan,
            uops,
            embeddings: emb.to_vec(),
            ext_image: img.to_vec(),
        })
    }

    /// Write the bundle to `path`.
    pub fn to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let bytes = self.to_bytes()?;
        std::fs::write(path, bytes).map_err(|e| anyhow::anyhow!("writing {}: {e}", path.display()))
    }

    /// Read a bundle from `path`.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Bundle> {
        let path = path.as_ref();
        let bytes =
            std::fs::read(path).map_err(|e| anyhow::anyhow!("reading {}: {e}", path.display()))?;
        Self::from_bytes(&bytes).map_err(|e| anyhow::anyhow!("parsing {}: {e}", path.display()))
    }
}

// ---------------------------------------------------------------------------
// Little-endian section reader
// ---------------------------------------------------------------------------

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Reader { b, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.b.len())
            .ok_or_else(|| anyhow::anyhow!("unexpected end of bundle at offset {}", self.pos))?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Ok(u64::from_le_bytes(a))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden::run as golden_run;
    use crate::plan::RegionLayout;
    use k4core_arch::harness::Harness;
    use k4core_ir::model::LayerSpec;
    use k4core_ir::rng::XorShift64;

    /// The compiler e2e config: 8x8 Int8, 1 KiB scratchpads (short MBIST),
    /// 64-bit bus, 8 lanes.
    fn cfg() -> HwConfig {
        HwConfig {
            model: "bundle-test".into(),
            tech: "t".into(),
            pe_rows: 8,
            pe_cols: 8,
            precision: k4core_ir::Precision::Int8,
            weight_sram_kb: 1,
            act_sram_kb: 1,
            acc_sram_kb: 1,
            dma_bus_bits: 64,
            vector_lanes: 8,
            fifo_depth: 16,
            spare_pe_cols: 1,
            spare_sram_rows: 1,
            dse: Default::default(),
        }
    }

    fn graph(layers: Vec<LayerSpec>) -> ModelGraph {
        ModelGraph {
            name: "bundle".into(),
            seed: 7,
            layers,
        }
    }

    fn test_graph() -> ModelGraph {
        graph(vec![
            LayerSpec::MatMul {
                m: 8,
                n: 8,
                k: 8,
                weight: k4core_ir::Precision::Int8,
                act: k4core_ir::Precision::Int8,
            },
            LayerSpec::RmsNorm { m: 8, n: 8 },
        ])
    }

    fn compile_bundle() -> Bundle {
        Bundle::compile(&cfg(), &test_graph()).expect("compiles")
    }

    #[test]
    fn round_trip() {
        let b = compile_bundle();
        let bytes = b.to_bytes().expect("serializes");

        // The magic + version + section count.
        assert_eq!(&bytes[..9], &BUNDLE_MAGIC);
        assert_eq!(
            u32::from_le_bytes(bytes[9..13].try_into().expect("4 bytes")),
            1
        );
        assert_eq!(
            u32::from_le_bytes(bytes[13..17].try_into().expect("4 bytes")),
            6
        );

        let back = Bundle::from_bytes(&bytes).expect("round trip");
        assert_eq!(back.cfg, b.cfg);
        assert_eq!(back.graph, b.graph);
        assert_eq!(back.plan, b.plan);
        assert_eq!(back.uops, b.uops);
        assert_eq!(back.embeddings, b.embeddings);
        assert_eq!(back.ext_image, b.ext_image);
        // The Program is recomputed from the graph — it must match the
        // one the bundle was built from.
        assert_eq!(back.program, b.program);
    }

    /// The `.toml` path: the staged image is exactly what `fill_ext`
    /// writes (input draws + `weight_draw` blocks), and the embeddings are
    /// the seeded input draws.
    #[test]
    fn staged_image_matches_fill_ext() {
        let b = compile_bundle();
        let mut expected = vec![0u8; ext_len(&b.plan)];
        fill_ext(&mut expected, &b.program, &b.plan).expect("fills");
        assert_eq!(b.ext_image, expected);

        let vals = input_values(&b.program).expect("input values");
        let emb: Vec<u8> = vals.into_iter().map(|v| v as i8 as u8).collect();
        assert_eq!(b.embeddings, emb);
        // ... and the draws match the raw RNG convention (guards drift).
        let mut rng = XorShift64::new(b.program.seed);
        for (i, e) in b.embeddings.iter().enumerate() {
            assert_eq!((*e as i8) as i32, rng.int8(), "embeddings[{i}]");
        }
    }

    /// A loaded bundle runs bit-exact on the full-NPU harness: the output
    /// region matches `golden::run` element for element.
    #[test]
    fn bundle_runs_bit_exact() {
        let b = compile_bundle();
        let back = Bundle::from_bytes(&b.to_bytes().expect("bytes")).expect("load");

        let mut h =
            Harness::new(&back.cfg, back.uops.len() as u32, ext_len(&back.plan)).expect("harness");
        h.ext.copy_from_slice(&back.ext_image);
        h.load_program(&back.uops).expect("load_program");
        h.start().expect("start");
        h.run_to_halt(1_000_000).expect("halts");

        let golden = golden_run(&back.program).expect("golden");
        let out = back
            .program
            .tensor(back.program.output)
            .expect("output tensor");
        let region = back
            .plan
            .region(back.program.output)
            .expect("output region");
        let mut idx = 0usize;
        for r in 0..out.rows {
            for c in 0..out.cols {
                let off = region.elem_off(&back.cfg, r, c) as usize;
                let got = match out.domain {
                    crate::program::Domain::C => i32::from_le_bytes([
                        h.ext[off],
                        h.ext[off + 1],
                        h.ext[off + 2],
                        h.ext[off + 3],
                    ]),
                    crate::program::Domain::A8 => h.ext[off] as i8 as i32,
                    crate::program::Domain::W => panic!("weight output"),
                };
                assert_eq!(got, golden[idx], "output[{r}][{c}]");
                idx += 1;
            }
        }
        // The output region is staged (C or A8 domain, never a weight).
        assert!(matches!(
            region.layout,
            RegionLayout::CSlot | RegionLayout::ASlot | RegionLayout::Dense
        ));
    }

    #[test]
    fn file_round_trip() {
        let dir = std::env::temp_dir().join(format!("k4core_bundle_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("model.k4core-bin");
        let b = compile_bundle();
        b.to_file(&path).expect("write");
        let back = Bundle::from_file(&path).expect("read");
        assert_eq!(back.uops, b.uops);
        assert_eq!(back.ext_image, b.ext_image);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn container_errors() {
        let bytes = compile_bundle().to_bytes().expect("bytes");

        // Bad magic.
        let mut bad = bytes.clone();
        bad[0] ^= 0xFF;
        let err = Bundle::from_bytes(&bad).expect_err("bad magic").to_string();
        assert!(err.contains("bad magic"), "{err}");

        // Bad version.
        let mut bad = bytes.clone();
        bad[9..13].copy_from_slice(&2u32.to_le_bytes());
        let err = Bundle::from_bytes(&bad)
            .expect_err("bad version")
            .to_string();
        assert!(err.contains("version"), "{err}");

        // Truncated (header only / mid-weights).
        assert!(Bundle::from_bytes(&bytes[..17]).is_err());
        let weights_start = section_payload_start(&bytes, SEC_WEIGHTS);
        let mut short = bytes.clone();
        short.truncate(weights_start + 8);
        assert!(Bundle::from_bytes(&short).is_err());

        // A bundle missing the weights section entirely (it is the last
        // one): drop the section and fix the count.
        let mut missing = bytes[..weights_start - 12].to_vec();
        missing[13..17].copy_from_slice(&5u32.to_le_bytes());
        let err = Bundle::from_bytes(&missing)
            .expect_err("missing weights")
            .to_string();
        assert!(err.contains("weights"), "{err}");
    }

    /// The byte offset of a section's payload (its kind u32 + len u64 sit
    /// right before it).
    fn section_payload_start(bytes: &[u8], kind: u32) -> usize {
        let mut pos = 17;
        let count = u32::from_le_bytes(bytes[13..17].try_into().expect("4 bytes")) as usize;
        for _ in 0..count {
            let k = u32::from_le_bytes(bytes[pos..pos + 4].try_into().expect("4 bytes"));
            let len =
                u64::from_le_bytes(bytes[pos + 4..pos + 12].try_into().expect("8 bytes")) as usize;
            if k == kind {
                return pos + 12;
            }
            pos += 12 + len;
        }
        panic!("section {kind} not found");
    }

    #[test]
    fn plan_drift_is_detected() {
        // A bundle whose stored plan disagrees with the recomputed one
        // (config/version drift) fails to load.
        let mut b = compile_bundle();
        b.plan.total_bytes = b.plan.total_bytes.wrapping_add(64);
        let err = Bundle::from_bytes(&b.to_bytes().expect("bytes"))
            .expect_err("drift")
            .to_string();
        assert!(err.contains("plan does not match"), "{err}");
    }

    #[test]
    fn corrupt_uop_is_detected() {
        // Flip a bit in the uop payload: the word decode or the schedule
        // verify must reject it.
        let b = compile_bundle();
        let mut bytes = b.to_bytes().expect("bytes");
        let start = section_payload_start(&bytes, SEC_UOPS);
        // Skip the u32 count, flip a bit in the first uop's first word.
        bytes[start + 4] ^= 0x01;
        assert!(Bundle::from_bytes(&bytes).is_err());
    }

    #[test]
    fn empty_uop_stream_is_rejected() {
        // A bundle with zero uops fails Schedule::verify ("empty schedule").
        let b = compile_bundle();
        let mut bytes = b.to_bytes().expect("bytes");
        let start = section_payload_start(&bytes, SEC_UOPS);
        bytes[start..start + 4].copy_from_slice(&0u32.to_le_bytes());
        let err = Bundle::from_bytes(&bytes)
            .expect_err("empty uops")
            .to_string();
        assert!(
            err.contains("empty schedule") || err.contains("uops"),
            "{err}"
        );
    }
}
