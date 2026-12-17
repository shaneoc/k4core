//! DSE on the repository model files (AGENTS.md): the fast
//! `model_transformer_block.toml` (m=32, d=64) and the DSE-only
//! `model_transformer_medium.toml` (m=256, d=512).

use std::path::PathBuf;

use sdac_dse::explore;
use sdac_ir::TechSpec;
use sdac_ir::model::ModelFile;

fn repo_file(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(name)
}

fn tech(max_die_area_mm2: f64) -> TechSpec {
    let text = std::fs::read_to_string(repo_file("tech.toml")).expect("tech.toml");
    let mut t: TechSpec = toml::from_str(&text).expect("parses");
    t.max_die_area_mm2 = max_die_area_mm2;
    t
}

#[test]
fn transformer_block_dse() {
    let text = std::fs::read_to_string(repo_file("model_transformer_block.toml")).expect("reads");
    let file = ModelFile::from_toml(&text).expect("parses");
    let model = file.get(Some("transformer_block")).expect("model");
    let t = tech(4.0);

    let r = explore(model, &t, None).expect("feasible");
    // Every (pe_rows >= 16, pe_cols >= 16) grid point is feasible: d_h = 16
    // needs pe_rows/pe_cols >= 16 (the QKV output width), m = 32 rides the
    // single-block fast path when min(pe_rows, pe_cols) >= 32 and the Flash
    // Attention tiling otherwise (doc §2.2). The sweep still selects the
    // 64x64 shape — the largest array amortizes the per-tile k-sweep and
    // the n=64 widths fit bank-wide without n/m tiling.
    assert_eq!(r.selected.config.pe_rows, 64, "64x64 wins the cycle sweep");
    assert_eq!(r.selected.config.pe_cols, 64, "n=64 fits bank-wide");
    assert!(r.candidates_feasible > 0);
    assert!(r.candidates_feasible < r.candidates_total);
    assert!(r.rejected_fit > 0, "smaller PE shapes must be rejected");
    // Every layer got a roofline row.
    assert_eq!(r.selected.rows.len(), model.layers.len());
    // The selection is within budget and the DSE summary is filled.
    let cfg = &r.selected.config;
    assert!(cfg.validate().is_ok());
    assert!((cfg.dse.area_mm2 - r.selected.area.die / 1e6).abs() < 1e-12);
    assert!(cfg.dse.area_mm2 <= t.max_die_area_mm2 + 1e-9);
    assert!(cfg.dse.tops > 0.0 && cfg.dse.tops_per_w > 0.0);
    // The report round-trips.
    let js = r.to_json().expect("json");
    let md = r.to_markdown();
    assert!(md.contains("FusedAttention"));
    assert!(js.contains("\"transformer_block\""));
}

#[test]
fn transformer_medium_dse() {
    let text = std::fs::read_to_string(repo_file("model_transformer_medium.toml")).expect("reads");
    let file = ModelFile::from_toml(&text).expect("parses");
    let model = file.get(Some("transformer_medium")).expect("model");

    // 16 mm² budget: feasible; RmsNorm{256,64} forces c_depth >= 256, which
    // at pe_cols=64 (c_depth = acc_kb*4) means acc_sram_kb >= 64.
    let r = explore(model, &tech(16.0), None).expect("feasible at 16 mm²");
    assert_eq!(r.selected.config.pe_rows, 64, "k=64 needs pe_rows=64");
    assert_eq!(r.selected.config.pe_cols, 64, "n=64 needs pe_cols=64");
    assert!(
        r.selected.config.acc_sram_kb >= 64,
        "c_depth >= 256 needs acc_sram_kb >= 64, got {}",
        r.selected.config.acc_sram_kb
    );
    assert_eq!(r.selected.rows.len(), 8);
    assert!(r.tops > 0.0);

    // 1 mm² budget: the wide RmsNorm changes the shape. RmsNorm{256,64}
    // with pe_cols=32 now runs the per-row multi-strip protocol (n=64 >
    // pe_cols) instead of forcing the old bank-wide c_depth >= 256
    // (acc_sram_kb >= 64), so a small C scratchpad suffices. The sweep
    // selects 64x32 (~0.79 mm² die): pe_rows=64 amortizes the matmul
    // k-sweep and the n=64 stages n-tile at pe_cols=32.
    let r1 = explore(model, &tech(1.0), None).expect("feasible at 1 mm²");
    assert_eq!(
        r1.selected.config.pe_rows, 64,
        "64 rows amortize the k-sweep"
    );
    assert_eq!(r1.selected.config.pe_cols, 32, "n=64 n-tiles at pe_cols=32");
    assert!(
        r1.selected.area.die / 1e6 <= 1.0 + 1e-9,
        "within the 1 mm² budget"
    );
}

#[test]
fn transformer_block_dse_pinned_shape() {
    // Pinning the PE shape collapses the sweep to that shape (m=32, d=64
    // fits pe_rows=32/pe_cols=64: the fit notes of the block model).
    let text = std::fs::read_to_string(repo_file("model_transformer_block.toml")).expect("reads");
    let file = ModelFile::from_toml(&text).expect("parses");
    let model = file.get(Some("transformer_block")).expect("model");
    let t = tech(4.0);
    let c = sdac_ir::HwConstraints {
        pe_rows: Some(32),
        pe_cols: Some(64),
        ..Default::default()
    };
    let r = explore(model, &t, Some(&c)).expect("feasible at 32x64");
    // 1 pe shape x 6^3 sram x 5 bus.
    assert_eq!(r.candidates_total, 1080);
    assert_eq!(r.selected.config.pe_rows, 32);
    assert_eq!(r.selected.config.pe_cols, 64);
    assert!(r.candidates_feasible > 0);
}
