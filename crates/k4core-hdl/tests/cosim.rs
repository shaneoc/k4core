//! Co-simulation: CycleSim vs Verilator (`verilator --cc --exe --build`).
//!
//! Builds the emitted SystemVerilog into an executable C++ testbench with
//! per-cycle u64 stimulus, runs it, and compares the printed trace (sampled
//! after each posedge) cycle-for-cycle against `CycleSim`. The build runs
//! with `-Wall -Werror-lint`, so this also enforces the RTL lint gate on the
//! emitted design.
//!
//! The test harness is strict: when Verilator is not on `PATH` the tests
//! **fail** with install/opt-out instructions, unless
//! `K4CORE_ALLOW_NO_VERILATOR` is set to a non-empty value other than `0`
//! (which skips with a notice). The `k4core` binary itself stays lenient.

use std::collections::BTreeMap;
use std::process::Command;

use k4core_hdl::Word;
use k4core_hdl::cosim::CosimSpec;
use k4core_hdl::ir::{Context, FifoWires};
use k4core_hdl::sim::CycleSim;
use k4core_hdl::sv::emit_sv;
use k4core_ir::rng::XorShift64;

/// True when the operator has opted the RTL gates out: `K4CORE_ALLOW_NO_VERILATOR`
/// is set to a non-empty value that is not `0` (an empty value or `0` does
/// **not** opt out — the gates stay strict by default).
fn verilator_opted_out() -> bool {
    std::env::var("K4CORE_ALLOW_NO_VERILATOR").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// Fail with the install/opt-out instructions.
fn fail_no_verilator(why: &str) -> ! {
    panic!(
        "verilator {why}; the RTL co-simulation gate cannot run.\n\
         Install Verilator (https://verilator.org) and retry, or set\n\
         K4CORE_ALLOW_NO_VERILATOR=1 to skip the RTL gate tests."
    );
}

/// Probe for a usable Verilator. Returns the version string when present.
/// When absent: skips (returns `None`) if `K4CORE_ALLOW_NO_VERILATOR` is set
/// to an opt-out value, otherwise fails the test with instructions.
fn probe_verilator() -> Option<String> {
    let out = match Command::new("verilator").arg("--version").output() {
        Ok(o) => o,
        Err(e) => {
            if verilator_opted_out() {
                eprintln!(
                    "verilator not found on PATH ({e}); skipping co-simulation test (K4CORE_ALLOW_NO_VERILATOR set)"
                );
                return None;
            }
            fail_no_verilator(&format!("not found on PATH ({e})"));
        }
    };
    if !out.status.success() {
        if verilator_opted_out() {
            eprintln!(
                "verilator --version failed; skipping co-simulation test (K4CORE_ALLOW_NO_VERILATOR set)"
            );
            return None;
        }
        fail_no_verilator("`--version` exited with an error status");
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

type TraceLine = (u32, BTreeMap<String, u64>);

/// Emit the design, generate + build + run the co-simulation binary, and
/// return its parsed trace. `tag` keeps parallel tests' workdirs apart.
fn verilator_trace(ctx: &Context, spec: &CosimSpec, tag: &str) -> Vec<TraceLine> {
    spec.check().expect("cosim spec valid");
    let work = std::env::temp_dir().join(format!("k4core_cosim_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).expect("create workdir");

    let sv_dir = work.join("sv");
    let files = emit_sv(ctx, &sv_dir).expect("emit sv");
    let main = work.join("main.cpp");
    std::fs::write(&main, spec.main_cpp()).expect("write main.cpp");

    // Stage 1: the lint gate. `--lint-only` exits nonzero on any `-Wall`
    // warning, so this enforces the RTL conventions on the emitted design.
    let mut cmd = Command::new("verilator");
    cmd.arg("--lint-only")
        .arg("-Wall")
        .arg("--sv")
        .arg("--top-module")
        .arg(spec.top.as_str());
    for f in &files {
        cmd.arg(f);
    }
    let out = cmd.output().expect("run verilator lint");
    if !out.status.success() {
        panic!(
            "verilator --lint-only failed\n--- stdout ---\n{}\n--- stderr ---\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Stage 2: co-simulation build (warnings non-fatal here; the gate above
    // already proved the design is -Wall clean).
    let obj = work.join("obj");
    let mut cmd = Command::new("verilator");
    cmd.arg("--cc")
        .arg("--exe")
        .arg("--build")
        .arg("-Wall")
        .arg("--top-module")
        .arg(spec.top.as_str())
        .arg("-Mdir")
        .arg(obj.display().to_string());
    for f in &files {
        cmd.arg(f);
    }
    cmd.arg(&main);
    let out = cmd.output().expect("run verilator");
    if !out.status.success() {
        panic!(
            "verilator build failed\n--- stdout ---\n{}\n--- stderr ---\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let bin = obj.join(format!("V{}", spec.top));
    let out = Command::new(&bin).output().expect("run cosim binary");
    if !out.status.success() {
        panic!(
            "cosim binary failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let mut lines = Vec::new();
    for line in text.lines() {
        let rest = line.strip_prefix("CYC ").unwrap_or(line);
        let mut cols = rest.split_whitespace();
        let cyc = cols.next().and_then(|c| c.parse::<u32>().ok()).unwrap_or(0);
        let mut m = BTreeMap::new();
        for c in cols {
            if let Some((k, v)) = c.split_once('=') {
                m.insert(
                    k.to_string(),
                    u64::from_str_radix(v, 16).unwrap_or(u64::MAX),
                );
            }
        }
        lines.push((cyc, m));
    }
    lines
}

/// `sim_trace`: per cycle, (name, value) pairs in the order they were read.
fn compare(sim_trace: &[Vec<(String, u64)>], vtr: &[TraceLine], name: &str) {
    assert_eq!(vtr.len(), sim_trace.len(), "{name}: trace length");
    for (i, (_, m)) in vtr.iter().enumerate() {
        for (k, v) in &sim_trace[i] {
            let got = m.get(k.as_str()).copied().unwrap_or(u64::MAX);
            assert_eq!(
                got, *v,
                "{name}: output `{k}` @ cycle {i}: verilator {got:#x} vs sim {v:#x}"
            );
        }
    }
}

/// Build the FIFO co-simulation top: 16-bit stream FIFO, depth 4.
fn fifo_top() -> Context {
    let mut ctx = Context::new();
    {
        let mut b = ctx.build("cosim_fifo_top");
        b.input("clk", 1).expect("clk");
        b.input("rst_n", 1).expect("rst");
        let in_valid = b.input("in_valid", 1).expect("in_valid");
        let in_data = b.input("in_data", 16).expect("in_data");
        let out_ready = b.input("out_ready", 1).expect("out_ready");
        let o_valid = b.output("out_valid", 1).expect("out_valid");
        let o_data = b.output("out_data", 16).expect("out_data");
        let f = b
            .fifo(
                "u_fifo",
                4,
                16,
                FifoWires {
                    in_valid,
                    in_data,
                    out_ready,
                },
            )
            .expect("fifo");
        b.drive_output(o_valid, &f.out_valid()).expect("drive");
        b.drive_output(o_data, &f.out_data()).expect("drive");
    }
    ctx
}

#[test]
fn cosim_fifo_backpressure() {
    let Some(version) = probe_verilator() else {
        return;
    };
    eprintln!("co-sim FIFO with {version}");
    let ctx = fifo_top();
    let mut sim = CycleSim::new(&ctx, "cosim_fifo_top").expect("sim");
    let cycles = 512;
    let mut rng = XorShift64::new(0x000C_0FEE_F00D);
    let mut sim_trace: Vec<Vec<(String, u64)>> = Vec::new();
    let mut rst = Vec::new();
    let mut ivs = Vec::new();
    let mut datas = Vec::new();
    let mut ods = Vec::new();
    for _ in 0..cycles {
        let iv = u64::from(rng.next_u64() & 3 != 0);
        let data = rng.next_u64() & 0xFFFF;
        let od = u64::from(rng.next_u64() & 7 != 0);
        sim.set_input_u64("rst_n", 1).expect("rst");
        sim.set_input_u64("in_valid", iv).expect("iv");
        sim.set_input_u64("in_data", data).expect("data");
        sim.set_input_u64("out_ready", od).expect("od");
        sim.step();
        sim_trace.push(vec![
            (
                "out_valid".into(),
                sim.output("out_valid").expect("v").as_u64(),
            ),
            (
                "out_data".into(),
                sim.output("out_data").expect("d").as_u64(),
            ),
        ]);
        rst.push(1);
        ivs.push(iv);
        datas.push(data);
        ods.push(od);
    }
    let mut spec = CosimSpec::new("cosim_fifo_top");
    spec.add_input("rst_n", 1, rst);
    spec.add_input("in_valid", 1, ivs);
    spec.add_input("in_data", 16, datas);
    spec.add_input("out_ready", 1, ods);
    spec.add_output("out_valid", 1);
    spec.add_output("out_data", 16);
    let vtr = verilator_trace(&ctx, &spec, "fifo_bp");
    compare(&sim_trace, &vtr, "fifo");
}

/// Build the arithmetic co-simulation top: signed 16x16 -> 32 mul feeding a
/// 32-bit accumulator (`acc <= acc + a*b`), plus a mux-selected pass-through.
fn arith_top() -> Context {
    let mut ctx = Context::new();
    {
        let mut b = ctx.build("cosim_arith_top");
        b.input("clk", 1).expect("clk");
        b.input("rst_n", 1).expect("rst");
        let a = b.input("a", 16).expect("a");
        let bb = b.input("b", 16).expect("b");
        let sel = b.input("sel", 1).expect("sel");
        let o32 = b.output("acc", 32).expect("acc");
        let o16 = b.output("hi16", 16).expect("hi16");
        let sa = b.sign_ext("sa", &a, 32).expect("sa");
        let sb = b.sign_ext("sb", &bb, 32).expect("sb");
        let m = b.mul("m", &sa, &sb).expect("m");
        let zero = b.const_("z0", Word::from_u64(0, 32)).expect("z0");
        let p = b.mux("p", &sel, &m, &zero).expect("p");
        // true accumulator: acc <= acc + p
        let acc = b
            .reg_rmw_add("accq", &p, Word::from_u64(0, 32))
            .expect("acc");
        let hi = b.slice("hi", &acc, 16, 32).expect("hi");
        let hiq = b
            .reg("hi_q", &hi, Word::from_u64(0, 16), None)
            .expect("hiq");
        b.drive_output(o32, &acc).expect("d");
        b.drive_output(o16, &hiq).expect("d");
    }
    ctx
}

#[test]
fn cosim_signed_arith() {
    let Some(version) = probe_verilator() else {
        return;
    };
    eprintln!("co-sim arith with {version}");
    let ctx = arith_top();
    let mut sim = CycleSim::new(&ctx, "cosim_arith_top").expect("sim");
    let cycles = 256;
    let mut rng = XorShift64::new(0xA11CE5);
    let mut sim_trace: Vec<Vec<(String, u64)>> = Vec::new();
    let mut rst = Vec::new();
    let mut as_ = Vec::new();
    let mut bs = Vec::new();
    let mut sels = Vec::new();
    // golden: plain i32 accumulator
    let mut gold = 0i32;
    for _ in 0..cycles {
        let a = (rng.next_u64() % 0x10000) as i16;
        let bb = (rng.next_u64() % 0x10000) as i16;
        let sel = u64::from(rng.next_u64() % 3 != 0); // ~2/3 accumulate
        sim.set_input_u64("rst_n", 1).expect("rst");
        sim.set_input_u64("a", a as u16 as u64).expect("a");
        sim.set_input_u64("b", bb as u16 as u64).expect("b");
        sim.set_input_u64("sel", sel).expect("sel");
        sim.step();
        if sel == 1 {
            gold = gold.wrapping_add((a as i32) * (bb as i32));
        }
        let acc = sim.output("acc").expect("acc").as_u64();
        let hi16 = sim.output("hi16").expect("hi").as_u64();
        sim_trace.push(vec![("acc".into(), acc), ("hi16".into(), hi16)]);
        assert_eq!(acc as i32, gold, "golden accumulator mismatch");
        rst.push(1);
        as_.push(a as u16 as u64);
        bs.push(bb as u16 as u64);
        sels.push(sel);
    }
    let mut spec = CosimSpec::new("cosim_arith_top");
    spec.add_input("rst_n", 1, rst);
    spec.add_input("a", 16, as_);
    spec.add_input("b", 16, bs);
    spec.add_input("sel", 1, sels);
    spec.add_output("acc", 32);
    spec.add_output("hi16", 16);
    let vtr = verilator_trace(&ctx, &spec, "arith");
    compare(&sim_trace, &vtr, "arith");
}

/// Build the bitwise co-simulation top: And/Or/Xor/Not/Shr over 16-bit
/// inputs, each result registered before driving a top output (the IR
/// requires registered output boundaries). This is the RTL-side coverage
/// for the bitwise op set — the NPU's control logic exercises And/Or/Not
/// transitively, but `Xor` and the standalone `Shr` path have no other
/// Verilator coverage.
fn bitwise_top() -> Context {
    let mut ctx = Context::new();
    {
        let mut b = ctx.build("cosim_bitwise_top");
        b.input("clk", 1).expect("clk");
        b.input("rst_n", 1).expect("rst");
        let a = b.input("a", 16).expect("a");
        let bb = b.input("b", 16).expect("b");
        let amt = b.input("amt", 8).expect("amt");
        let outs = [
            ("o_and", 16),
            ("o_or", 16),
            ("o_xor", 16),
            ("o_not", 16),
            ("o_shr", 16),
        ];
        let mut oid = Vec::with_capacity(outs.len());
        for (n, w) in outs {
            oid.push((n, b.output(n, w).expect("output")));
        }
        // `n_` prefixes: `and`/`or`/`xor`/`not` are reserved SV keywords.
        let and = b.and_("n_and", &a, &bb).expect("and");
        let or = b.or_("n_or", &a, &bb).expect("or");
        let xor = b.xor("n_xor", &a, &bb).expect("xor");
        let not = b.not_("n_not", &a).expect("not");
        let shr = b.shr("n_shr", &a, &amt).expect("shr");
        let q_and = b
            .reg("q_and", &and, Word::from_u64(0, 16), None)
            .expect("reg");
        let q_or = b
            .reg("q_or", &or, Word::from_u64(0, 16), None)
            .expect("reg");
        let q_xor = b
            .reg("q_xor", &xor, Word::from_u64(0, 16), None)
            .expect("reg");
        let q_not = b
            .reg("q_not", &not, Word::from_u64(0, 16), None)
            .expect("reg");
        let q_shr = b
            .reg("q_shr", &shr, Word::from_u64(0, 16), None)
            .expect("reg");
        let drivers = [&q_and, &q_or, &q_xor, &q_not, &q_shr];
        for ((n, o), d) in oid.iter().zip(drivers) {
            b.drive_output(*o, d)
                .unwrap_or_else(|e| panic!("drive {n}: {e}"));
        }
    }
    ctx
}

#[test]
fn cosim_bitwise_ops() {
    let Some(version) = probe_verilator() else {
        return;
    };
    eprintln!("co-sim bitwise with {version}");
    let ctx = bitwise_top();
    let mut sim = CycleSim::new(&ctx, "cosim_bitwise_top").expect("sim");
    let cycles = 256;
    let mut rng = XorShift64::new(0xB17E_5123_DEAD_BEEF);
    let mut sim_trace: Vec<Vec<(String, u64)>> = Vec::new();
    let mut rsts = Vec::new();
    let mut as_ = Vec::new();
    let mut bs = Vec::new();
    let mut amts = Vec::new();
    for _ in 0..cycles {
        let a = (rng.next_u64() & 0xFFFF) as u16;
        let bb = (rng.next_u64() & 0xFFFF) as u16;
        // The full 8-bit amount range: in-range shifts (0..15), the exact
        // width boundary (16), and past it (17..255) — the latter two must
        // shift to zero in both backends and in the RTL (`>>` semantics).
        let amt = (rng.next_u64() & 0xFF) as u8;
        sim.set_input_u64("rst_n", 1).expect("rst");
        sim.set_input_u64("a", u64::from(a)).expect("a");
        sim.set_input_u64("b", u64::from(bb)).expect("b");
        sim.set_input_u64("amt", u64::from(amt)).expect("amt");
        sim.step();
        // golden: the registered outputs reflect this cycle's inputs after
        // the step (same convention as the arith co-sim above).
        let e_shr = if u32::from(amt) >= 16 {
            0
        } else {
            u32::from(a) >> u32::from(amt)
        };
        let exp = [
            ("o_and", u64::from(a & bb)),
            ("o_or", u64::from(a | bb)),
            ("o_xor", u64::from(a ^ bb)),
            ("o_not", u64::from(!a)),
            ("o_shr", u64::from(e_shr)),
        ];
        let mut row = Vec::new();
        for (n, e) in exp {
            let got = sim.output(n).expect(n).as_u64();
            assert_eq!(got & 0xFFFF, e, "golden {n} mismatch");
            row.push((n.into(), got));
        }
        sim_trace.push(row);
        rsts.push(1);
        as_.push(u64::from(a));
        bs.push(u64::from(bb));
        amts.push(u64::from(amt));
    }
    let mut spec = CosimSpec::new("cosim_bitwise_top");
    spec.add_input("rst_n", 1, rsts);
    spec.add_input("a", 16, as_);
    spec.add_input("b", 16, bs);
    spec.add_input("amt", 8, amts);
    spec.add_output("o_and", 16);
    spec.add_output("o_or", 16);
    spec.add_output("o_xor", 16);
    spec.add_output("o_not", 16);
    spec.add_output("o_shr", 16);
    let vtr = verilator_trace(&ctx, &spec, "bitwise");
    compare(&sim_trace, &vtr, "bitwise");
}

#[test]
fn cosim_spec_validation() {
    let mut spec = CosimSpec::new("top");
    assert!(spec.check().is_err(), "needs stimulus");
    spec.add_input("clk", 1, vec![0; 4]);
    assert!(spec.check().is_err(), "clk is driven by the testbench");
    spec.add_input("rst_n", 1, vec![1; 4]);
    spec.add_input("x", 65, vec![0; 4]);
    assert!(spec.check().is_err(), "width > 64");
    spec.add_input("x", 8, vec![0; 3]);
    assert!(spec.check().is_err(), "length mismatch");
    spec.inputs.clear();
    spec.add_input("rst_n", 1, vec![1; 4]);
    spec.add_input("x", 8, vec![0; 4]);
    spec.add_output("bad name", 8);
    assert!(spec.check().is_err(), "bad output name");
}

/// Smoke: the generated main.cpp is valid C++ for a minimal design (compiles
/// through Verilator) even when only checking the lint/build path.
#[test]
fn cosim_driver_compiles_minimal() {
    let Some(_version) = probe_verilator() else {
        return;
    };
    let ctx = fifo_top();
    let cycles = 16;
    let mut spec = CosimSpec::new("cosim_fifo_top");
    spec.add_input("rst_n", 1, vec![1; cycles]);
    spec.add_input("in_valid", 1, vec![0; cycles]);
    spec.add_input("in_data", 16, vec![0; cycles]);
    spec.add_input("out_ready", 1, vec![1; cycles]);
    spec.add_output("out_valid", 1);
    let vtr = verilator_trace(&ctx, &spec, "minimal");
    assert_eq!(vtr.len(), cycles, "one line per cycle");
    for (_c, m) in &vtr {
        assert_eq!(m.get("out_valid").copied().unwrap_or(1), 0, "empty fifo");
    }
}
