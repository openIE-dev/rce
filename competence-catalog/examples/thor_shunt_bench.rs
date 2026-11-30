//! Live physical hardware DC shunt (`TI INA3221` + `TI INA238`) benchmark for RCE workloads.
//! On NVIDIA Jetson AGX Thor (`aarch64-linux`), captures real `measured_j` receipts across:
//!   1. G0 hash-indexed competence lookup (`150,000` batches x `1,000` lookups = `150,000,000` hits)
//!   2. Sovereign 3-ISA + standalone `RISC-V RV64IM ELF64` binary compilation (`20,000` acts)
//!   3. `RepoFormJepa` verified multi-function call-graph synthesis (`25` cold acts)
//!   4. `500 Hz` (`2,000 us` deadline) closed-loop actuator HiL certification (`25` acts)

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::Duration;

use competence_catalog::compiler::{Arch, Target};
use competence_catalog::energy::measure_shunt_window_settled;
use competence_catalog::form_jepa::IntentSpec;
use competence_catalog::hil_mujoco::synthesize_and_certify_actuator_cell;
use competence_catalog::kernel::compile_program;
use competence_catalog::repo_jepa::RepoFormJepa;
use competence_catalog::riscv::emit_elf64_linux;
use serde_json::json;

fn main() {
    let hwmon = Path::new("/sys/class/hwmon");
    let settle = Duration::from_millis(2200);
    let idle = Duration::from_millis(400);

    // 1. G0 hash-indexed lookup (150,000 batches x 1,000 lookups = 150M lookups, ~1.3s window)
    let mut table: HashMap<u64, u64> = HashMap::with_capacity(4096);
    for k in 0..4096u64 {
        table.insert(k.wrapping_mul(0x9E37_79B9_7F4A_7C15), k * 3 + 1);
    }
    let mut acc = 0u64;
    let r_g0 = measure_shunt_window_settled(hwmon, "g0_lookup_batch_1000", 150_000, settle, idle, || {
        for k in 0..1000u64 {
            let key = (k & 4095).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            acc = acc.wrapping_add(*table.get(&key).unwrap_or(&0));
        }
        std::hint::black_box(acc);
    })
    .expect("ina3221/ina238 shunt measurement for G0");

    // 2. Sovereign 3-ISA + RV64IM ELF64 compile (20,000 acts, ~1.2s window)
    let prog = "fn fib(n) { if n < 2 { return n; } let x = fib(n - 1); let y = fib(n - 2); return x + y; } return fib(a + 4);";
    let r_compile = measure_shunt_window_settled(hwmon, "sovereign_compile_3isa_elf64", 20_000, settle, idle, || {
        let a64 = compile_program(prog, &Target { arch: Arch::Arm64, has_fma: true }).unwrap();
        let x86 = compile_program(prog, &Target { arch: Arch::X86, has_fma: false }).unwrap();
        let rv = compile_program(prog, &Target { arch: Arch::RiscV, has_fma: false }).unwrap();
        let elf = emit_elf64_linux(&rv, [2, 3, 4]).unwrap();
        std::hint::black_box((a64.len(), x86.len(), elf.len()));
    })
    .expect("shunt measurement for sovereign compile");

    // 3. RepoFormJepa verified multi-function call-graph synthesis (25 cold acts, ~4s window)
    let probes = vec![
        (BTreeMap::from([("a".into(), 10i128), ("b".into(), 3i128)]), 20),
        (BTreeMap::from([("a".into(), 3i128), ("b".into(), 10i128)]), 20),
        (BTreeMap::from([("a".into(), 5i128), ("b".into(), 2i128)]), 9),
        (BTreeMap::from([("a".into(), 4i128), ("b".into(), 4i128)]), 0),
    ];
    let spec = IntentSpec::new(
        "compute capped L1 distance scaled by 3 with ceiling 20",
        "ALWAYS THE SYSTEM SHALL SATISFY result >= 0",
        probes,
    );
    let r_jepa = measure_shunt_window_settled(hwmon, "repo_form_jepa_callgraph_synth", 25, settle, idle, || {
        let mut rjepa = RepoFormJepa::new();
        let res = rjepa.propose_repo_module(&spec).unwrap().unwrap();
        std::hint::black_box(res.structural_key);
    })
    .expect("shunt measurement for RepoFormJepa");

    // 4. 500 Hz closed-loop physical control + ISO/TS 15066 + EU 2023/1230 certification (25 acts, ~4.4s window)
    let mjcf = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/mujoco/rce_actuator_cell/model.xml");
    let r_ctrl = measure_shunt_window_settled(hwmon, "hil_500hz_actuator_cert", 25, settle, idle, || {
        let bundle = synthesize_and_certify_actuator_cell(&mjcf, None).unwrap();
        std::hint::black_box(bundle.max_force_n);
    })
    .expect("shunt measurement for 500Hz control");

    let out = json!({
        "host": "thor-aarch64-tegra",
        "kernel": "Linux 6.8.12-1021-tegra aarch64",
        "evidence_class": "measured_j",
        "shunt_topology": {
            "primary_module_shunt": "TI INA3221 (/sys/class/hwmon/hwmon5: VDD_GPU + VDD_CPU_SOC_MSS + VIN_SYS_5V0)",
            "carrier_board_shunt": "TI INA238 (/sys/class/hwmon/hwmon6: VIN_CARRIER_TOTAL, reported separately, never summed with INA3221)"
        },
        "falsifier6_threshold_pct": 5.0,
        "governor_settle_ms": 2200,
        "idle_window_ms": 400,
        "receipts": [r_g0, r_compile, r_jepa, r_ctrl],
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}
