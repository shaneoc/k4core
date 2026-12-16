//! `k4core` — the command-line interface (doc §7).
//!
//! ```text
//! k4core dse --model <model.toml> --tech <tech.toml> --out <hw_config.toml>
//!               [--model-name NAME]
//!     # writes hw_config.toml + <out>.report.json + <out>.report.md
//! k4core gen --config <hw_config.toml> --out-dir <build_rtl/> [--uops N]
//!     # DSE-free: builds the NPU DAG, emits *.sv + arch_summary.md
//! k4core sim --model <model.toml> --tech <tech.toml> [--model-name NAME]
//!     # dse -> arch build -> compile -> golden -> CycleSim -> bit-exact verify
//!     # prints: total cycles, DSE prediction, utilization %, TOPS, TOPS/W
//! ```

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use k4core_compiler::{Compiler, fill_ext, golden_run};
use k4core_dse::{energy_pj, explore, tops};
use k4core_ir::model::{ModelFile, ModelGraph};
use k4core_ir::{HwConfig, TechSpec};

#[derive(Parser)]
#[command(
    name = "k4core",
    about = "workload- and PDK-driven AI-accelerator ASIC generator + cycle-accurate simulator"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Design-space exploration: sweep the candidate grid and write the
    /// selected config + JSON/Markdown reports.
    Dse {
        /// Model file (model.toml)
        #[arg(long)]
        model: PathBuf,
        /// Technology file (tech.toml)
        #[arg(long)]
        tech: PathBuf,
        /// Output path for hw_config.toml (reports go to <out>.report.*)
        #[arg(long)]
        out: PathBuf,
        /// Model name within the file (default: the first model)
        #[arg(long)]
        model_name: Option<String>,
    },
    /// Emit the RTL for a config (DSE-free).
    Gen {
        /// hw_config.toml
        #[arg(long)]
        config: PathBuf,
        /// Output directory for the emitted *.sv + arch_summary.md
        #[arg(long)]
        out_dir: PathBuf,
        /// Uop ROM depth for the emitted top (default 256)
        #[arg(long, default_value_t = 256u32)]
        uops: u32,
    },
    /// Full flow: dse -> arch build -> compile -> golden -> CycleSim ->
    /// bit-exact verification.
    Sim {
        /// Model file (model.toml)
        #[arg(long)]
        model: PathBuf,
        /// Technology file (tech.toml)
        #[arg(long)]
        tech: PathBuf,
        /// Model name within the file (default: the first model)
        #[arg(long)]
        model_name: Option<String>,
        /// Use this hw_config.toml directly instead of running the DSE
        /// (a test-scale config keeps the MBIST self-test sweep short)
        #[arg(long)]
        config: Option<PathBuf>,
        /// Simulation cycle cap (default 20M)
        #[arg(long, default_value_t = 20_000_000u64)]
        cap: u64,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Dse {
            model,
            tech,
            out,
            model_name,
        } => cmd_dse(&model, &tech, &out, model_name.as_deref()),
        Cmd::Gen {
            config,
            out_dir,
            uops,
        } => cmd_gen(&config, &out_dir, uops),
        Cmd::Sim {
            model,
            tech,
            model_name,
            config,
            cap,
        } => cmd_sim(&model, &tech, model_name.as_deref(), config.as_deref(), cap),
    }
}

// ---- shared loading --------------------------------------------------------

fn load_model(path: &Path) -> Result<ModelFile> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading model file {}", path.display()))?;
    ModelFile::from_toml(&text).with_context(|| format!("parsing model file {}", path.display()))
}

fn load_tech(path: &Path) -> Result<TechSpec> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading tech file {}", path.display()))?;
    toml::from_str(&text).with_context(|| format!("parsing tech file {}", path.display()))
}

fn load_model_graph(path: &Path, name: Option<&str>) -> Result<ModelGraph> {
    Ok(load_model(path)?.get(name)?.clone())
}

/// `<out>.report.<ext>` alongside `out` (hw_config.toml -> hw_config.report.json).
fn report_path(out: &Path, ext: &str) -> PathBuf {
    let file = out
        .file_name()
        .map(|f| f.to_os_string())
        .unwrap_or_default();
    let stem = file
        .to_str()
        .map(|s| match s.rfind('.') {
            Some(i) => s[..i].to_string(),
            None => s.to_string(),
        })
        .unwrap_or_else(|| "report".into());
    out.with_file_name(format!("{stem}.report.{ext}"))
}

// ---- dse -------------------------------------------------------------------

fn cmd_dse(model: &Path, tech: &Path, out: &Path, name: Option<&str>) -> Result<()> {
    let graph = load_model_graph(model, name)?;
    let t: TechSpec = load_tech(tech)?;
    let report =
        explore(&graph, &t, None).with_context(|| format!("DSE for model `{}`", graph.name))?;

    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    std::fs::write(out, report.selected.config.to_toml()?)
        .with_context(|| format!("writing {}", out.display()))?;
    let jpath = report_path(out, "json");
    std::fs::write(&jpath, report.to_json()?)
        .with_context(|| format!("writing {}", jpath.display()))?;
    let mpath = report_path(out, "md");
    let md = report.to_markdown();
    std::fs::write(&mpath, md).with_context(|| format!("writing {}", mpath.display()))?;

    let c = &report.selected.config;
    println!(
        "DSE `{}` on `{}`: selected {}x{} PEs, {}+{}+{} KiB SRAM, {}-bit bus",
        graph.name,
        t.name,
        c.pe_rows,
        c.pe_cols,
        c.weight_sram_kb,
        c.act_sram_kb,
        c.acc_sram_kb,
        c.dma_bus_bits
    );
    println!(
        "  cycles={}  area={:.3} mm²  TOPS={:.4}  TOPS/W={:.2}  ({} of {} candidates feasible)",
        report.selected.total_cycles,
        c.dse.area_mm2,
        report.tops,
        report.tops_per_w,
        report.candidates_feasible,
        report.candidates_total
    );
    println!(
        "  wrote {}, {}, {}",
        out.display(),
        jpath.display(),
        mpath.display()
    );
    Ok(())
}

// ---- gen -------------------------------------------------------------------

fn cmd_gen(config: &Path, out_dir: &Path, uops: u32) -> Result<()> {
    let text = std::fs::read_to_string(config)
        .with_context(|| format!("reading config {}", config.display()))?;
    let cfg = HwConfig::from_toml(&text)
        .with_context(|| format!("parsing config {}", config.display()))?;

    std::fs::create_dir_all(out_dir).with_context(|| format!("creating {}", out_dir.display()))?;

    let mut ctx = k4core_hdl::Context::new();
    k4core_arch::build_npu(&mut ctx, &cfg, uops).context("building the NPU DAG")?;
    ctx.check().context("checking the NPU DAG")?;
    let files = k4core_hdl::sv::emit_sv(&ctx, out_dir).context("emitting SystemVerilog")?;

    let summary = arch_summary(&cfg, uops, &files);
    let spath = out_dir.join("arch_summary.md");
    std::fs::write(&spath, summary).with_context(|| format!("writing {}", spath.display()))?;

    // Optional lint gate (skipped with a notice when Verilator is absent).
    match Command::new("verilator").arg("--version").output() {
        Ok(o) if o.status.success() => {
            let lint = Command::new("verilator")
                .args(["--lint-only", "-Wall", "--sv"])
                .args(&files)
                .output()
                .context("running verilator")?;
            if !lint.status.success() {
                eprintln!("{}", String::from_utf8_lossy(&lint.stderr));
                bail!("verilator --lint-only -Wall --sv failed on the emitted RTL");
            }
            println!("  verilator --lint-only -Wall --sv: clean");
        }
        _ => eprintln!("verilator not found on PATH; skipping the lint gate"),
    }

    println!(
        "gen `{}`: {}x{} PEs, {}+{}+{} KiB SRAM, {}-bit bus, {}-uop ROM -> {} .sv files in {}",
        cfg.model,
        cfg.pe_rows,
        cfg.pe_cols,
        cfg.weight_sram_kb,
        cfg.act_sram_kb,
        cfg.acc_sram_kb,
        cfg.dma_bus_bits,
        uops,
        files.len(),
        out_dir.display()
    );
    Ok(())
}

/// The human-readable summary next to the emitted RTL.
fn arch_summary(cfg: &HwConfig, uops: u32, files: &[std::path::PathBuf]) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "# k4core architecture summary — `{}`\n\n",
        cfg.model
    ));
    s.push_str(&format!("- tech: `{}`\n", cfg.tech));
    s.push_str(&format!(
        "- PE array: {}x{} Int{} ({} physical columns with {} spares)\n",
        cfg.pe_rows,
        cfg.pe_cols,
        cfg.precision.name(),
        cfg.phys_cols(),
        cfg.spare_pe_cols
    ));
    s.push_str(&format!(
        "- SRAM: {} + {} + {} KiB (W/A/C), slice depths {} / {} / {}\n",
        cfg.weight_sram_kb,
        cfg.act_sram_kb,
        cfg.acc_sram_kb,
        cfg.w_slice_depth(),
        cfg.a_slice_depth(),
        cfg.c_slice_depth()
    ));
    s.push_str(&format!(
        "- DMA bus: {} bits; vector pipe: {} lanes; FIFO depth: {}\n",
        cfg.dma_bus_bits, cfg.vector_lanes, cfg.fifo_depth
    ));
    s.push_str(&format!("- uop ROM: {} entries x 192 bits\n\n", uops));
    s.push_str("Emitted files:\n\n");
    for f in files {
        s.push_str(&format!(
            "- `{}`\n",
            f.file_name().unwrap_or_default().to_string_lossy()
        ));
    }
    s
}

// ---- sim -------------------------------------------------------------------

fn cmd_sim(
    model: &Path,
    tech: &Path,
    name: Option<&str>,
    config: Option<&Path>,
    cap: u64,
) -> Result<()> {
    let graph = load_model_graph(model, name)?;
    let t: TechSpec = load_tech(tech)?;

    // 1. Select the HwConfig: from the DSE, or a user-pinned config file
    //    (pinning a small array keeps the MBIST self-test sweep short).
    let (cfg, dse_cycles) = match config {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("reading config {}", path.display()))?;
            let cfg = HwConfig::from_toml(&text)
                .with_context(|| format!("parsing config {}", path.display()))?;
            cfg.validate()
                .with_context(|| format!("config {} is invalid", path.display()))?;
            (cfg, None)
        }
        None => {
            let report = explore(&graph, &t, None)
                .with_context(|| format!("DSE for model `{}`", graph.name))?;
            (
                report.selected.config.clone(),
                Some(report.selected.total_cycles),
            )
        }
    };

    // 2. Compile: Program + plan + uop schedule.
    let program = Compiler::lower(&graph)?;
    let (plan, sched) = Compiler::schedule(&program, &cfg)?;

    // 3. Golden reference.
    let golden = golden_run(&program)?;

    // 4. Cycle-accurate simulation of the full NPU.
    let ext_len = (plan.total_bytes as usize).next_multiple_of(4).max(4);
    let mut h = k4core_arch::Harness::new(&cfg, sched.uops.len() as u32, ext_len)?;
    fill_ext(&mut h.ext, &program, &plan)?;
    h.load_program(&sched.uops)?;
    let t0 = std::time::Instant::now();
    h.start()?;
    h.run_to_halt(cap).context("simulation did not halt")?;
    let sim_secs = t0.elapsed().as_secs_f64();
    let stats = h.stats()?;

    // 5. Bit-exact output check (hard error at the first divergence).
    check_output(&h, &program, &plan, &golden)?;

    // 6. Report.
    let freq = t.target_freq_mhz * 1e6;
    let secs = stats.cycles as f64 / freq;
    let tops = tops(stats.cycles, stats.macs, &t);
    let energy = energy_pj(
        &k4core_dse::Candidate {
            config: cfg.clone(),
            area: k4core_dse::area(&cfg, &t),
            rows: Vec::new(),
            total_cycles: stats.cycles,
            dma_bytes: stats.dma_bytes,
        },
        stats.macs,
        &t,
    );
    let tops_per_w = if energy > 0.0 && secs > 0.0 {
        tops / (energy * 1e-12 / secs)
    } else {
        0.0
    };
    let util = 100.0 * stats.array_cycles as f64 / stats.cycles.max(1) as f64;

    println!(
        "sim `{}`: BIT-EXACT vs golden ({} elements)",
        graph.name,
        golden.len()
    );
    let dse_label = match dse_cycles {
        Some(c) => format!("DSE prediction {c}, "),
        None => String::from(""),
    };
    println!(
        "  total cycles: {}   ({dse_label}compiler est {})",
        stats.cycles, sched.est_cycles
    );
    let sim_cps = if sim_secs > 0.0 {
        stats.cycles as f64 / sim_secs
    } else {
        f64::INFINITY
    };
    println!(
        "  sim speed: {:.0} cycles/s   ({:.2} s wall for the run window, backend: {})",
        sim_cps,
        sim_secs,
        h.backend_name()
    );
    println!(
        "  array utilization: {:.1}%   ({} array cycles)",
        util, stats.array_cycles
    );
    println!(
        "  dma bytes: {}   sram accesses: {}   effective MACs: {}",
        stats.dma_bytes, stats.sram_accesses, stats.macs
    );
    println!(
        "  TOPS: {:.4}   energy: {:.3} nJ/run   TOPS/W: {:.2}",
        tops,
        energy * 1e-9,
        tops_per_w
    );
    Ok(())
}

/// Read the model output back from off-chip memory and compare bit-for-bit
/// against the golden run (doc §7: mismatch = hard error, first offset).
fn check_output(
    h: &k4core_arch::Harness,
    program: &k4core_compiler::program::Program,
    plan: &k4core_compiler::plan::TensorPlan,
    golden: &[i32],
) -> Result<()> {
    let out = program.output;
    let tensor = &program.tensors[out as usize];
    let (m, n) = (tensor.rows, tensor.cols);
    let region = plan
        .region(out)
        .ok_or_else(|| anyhow::anyhow!("output tensor {out} has no off-chip region"))?;
    let mut got = vec![0i32; (m * n) as usize];
    for i in 0..m {
        for j in 0..n {
            let pos = region.ext_addr + i * region.stride;
            let v = match region.layout {
                k4core_compiler::plan::RegionLayout::CSlot => h.ext_word(pos + j * 4) as i32,
                k4core_compiler::plan::RegionLayout::ASlot
                | k4core_compiler::plan::RegionLayout::Dense => {
                    let byte = h.ext.get(pos as usize + j as usize).copied().unwrap_or(0);
                    byte as i8 as i32
                }
                k4core_compiler::plan::RegionLayout::HeadSliced { .. } => {
                    bail!("the model output cannot be a HeadSliced region")
                }
            };
            got[i as usize * n as usize + j as usize] = v;
        }
    }
    for (i, (g, w)) in got.iter().zip(golden.iter()).enumerate() {
        if g != w {
            bail!(
                "output mismatch at element {} (row {}, col {}): hw={} golden={}",
                i,
                i as u32 / n,
                i as u32 % n,
                g,
                w
            );
        }
    }
    Ok(())
}
