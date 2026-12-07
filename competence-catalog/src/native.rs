//! Verification only: run emitted functions on the host CPU. Never part of the compile path.
//!
//! Each case's assembly (a leaf from `compiler::compile` or a whole program from
//! `kernel::compile_stmt`) becomes one global function `int f(int a, int b, int c)` in a single
//! assembly file, with its labels renamed so cases cannot collide. A generated C driver calls
//! every requested `(case, a, b, c)` row and prints each `int` result, flushing per row so a
//! crash points at its row; the system C compiler (`cc`) links the two. Thousands of cases cost
//! one compiler run.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::compiler::Arch;

/// The ISA this process runs on, if the code generator targets it.
pub fn host_arch() -> Option<Arch> {
    if cfg!(target_arch = "aarch64") {
        Some(Arch::Arm64)
    } else if cfg!(target_arch = "x86_64") {
        Some(Arch::X86)
    } else {
        None
    }
}

/// One function to run natively and the arguments to call it with.
pub struct NativeCase {
    pub asm: String,
    pub probes: Vec<[i32; 3]>,
}

fn symbol(i: usize) -> String {
    if cfg!(target_os = "macos") { format!("_rce_case{i}") } else { format!("rce_case{i}") }
}

/// Prefix every label `asm` defines with `P{case}_`, at definitions and branch targets.
fn rename_labels(asm: &str, case: usize, out: &mut String) {
    let defined: BTreeSet<&str> =
        asm.lines().filter_map(|l| l.trim().strip_suffix(':')).map(str::trim).collect();
    for line in asm.lines() {
        let t = line.trim();
        if let Some(name) = t.strip_suffix(':') {
            let _ = writeln!(out, "P{case}_{}:", name.trim());
            continue;
        }
        // Branch and call targets are always the last operand.
        match t.rsplit_once([' ', ',']) {
            Some((head, last)) if defined.contains(last.trim()) => {
                let sep = &t[head.len()..head.len() + 1];
                let _ = writeln!(out, "    {head}{sep}P{case}_{}", last.trim());
            }
            _ => {
                let _ = writeln!(out, "    {t}");
            }
        }
    }
}

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// Run every case on the host CPU. Returns, per case, the results for its probes in order.
/// Errors when the host cannot execute `arch`, when no C toolchain is installed, or when the
/// binary fails (the message names the row it was on).
pub fn run_batch(arch: Arch, cases: &[NativeCase]) -> Result<Vec<Vec<i32>>, String> {
    if host_arch() != Some(arch) {
        return Err(format!("this host cannot execute {arch:?} code"));
    }
    let dir = std::env::temp_dir().join(format!(
        "rce_native_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let result = run_in(&dir, arch, cases);
    let _ = std::fs::remove_dir_all(&dir);
    result
}

fn run_in(dir: &std::path::Path, arch: Arch, cases: &[NativeCase]) -> Result<Vec<Vec<i32>>, String> {
    let total_asm: usize = cases.iter().map(|c| c.asm.len() + 64).sum();
    let mut s = String::with_capacity(total_asm + 64);
    if arch == Arch::X86 {
        s.push_str(".intel_syntax noprefix\n");
    }
    s.push_str(".text\n");
    for (i, c) in cases.iter().enumerate() {
        let sym = symbol(i);
        let _ = writeln!(s, ".globl {sym}\n.p2align 4\n{sym}:");
        rename_labels(&c.asm, i, &mut s);
    }
    let rows: usize = cases.iter().map(|c| c.probes.len()).sum();
    let mut d = String::with_capacity(rows * 24 + cases.len() * 48 + 512);
    d.push_str("#include <stdio.h>\ntypedef int (*F)(int, int, int);\n");
    for i in 0..cases.len() {
        let _ = writeln!(d, "extern int rce_case{i}(int, int, int);");
    }
    d.push_str("static const F fs[] = {\n");
    for i in 0..cases.len() {
        let _ = writeln!(d, "rce_case{i},");
    }
    d.push_str("};\nstatic const int T[][4] = {\n");
    for (i, c) in cases.iter().enumerate() {
        for p in &c.probes {
            let _ = writeln!(d, "{{{i},{},{},{}}},", p[0], p[1], p[2]);
        }
    }
    d.push_str(
        "{-1,0,0,0}};\nint main(void) {\n  for (unsigned i = 0; T[i][0] >= 0; i++) {\n    \
         printf(\"%d\\n\", fs[T[i][0]](T[i][1], T[i][2], T[i][3]));\n    fflush(stdout);\n  }\n  \
         return 0;\n}\n",
    );
    let (sp, cp, bin) = (dir.join("cases.s"), dir.join("driver.c"), dir.join("cases"));
    std::fs::write(&sp, s).map_err(|e| e.to_string())?;
    std::fs::write(&cp, d).map_err(|e| e.to_string())?;
    let cc = std::process::Command::new("cc")
        .args(["-O0", "-w", "-o"])
        .arg(&bin)
        .arg(&cp)
        .arg(&sp)
        .output()
        .map_err(|e| format!("no system C compiler: {e}"))?;
    if !cc.status.success() {
        return Err(format!("cc failed: {}", String::from_utf8_lossy(&cc.stderr)));
    }
    let run = std::process::Command::new(&bin).output().map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&run.stdout);
    let got: Vec<i32> = text.lines().filter_map(|l| l.trim().parse().ok()).collect();
    if !run.status.success() || got.len() != rows {
        let (mut case, mut left) = (0, got.len());
        while case < cases.len() && left >= cases[case].probes.len() {
            left -= cases[case].probes.len();
            case += 1;
        }
        return Err(format!(
            "native run stopped after {} of {rows} rows ({}): at case {case}, probe {left}",
            got.len(),
            run.status
        ));
    }
    let mut it = got.into_iter();
    Ok(cases.iter().map(|c| it.by_ref().take(c.probes.len()).collect()).collect())
}

#[cfg(test)]
mod tests {
    use super::rename_labels;

    #[test]
    fn labels_are_renamed_at_definitions_and_targets_only() {
        let mut out = String::new();
        rename_labels("    b.eq L0\n    mov w0, #1\nL0:\n    bl fn_f\nfn_f:\n    ret\n", 7, &mut out);
        assert_eq!(out, "    b.eq P7_L0\n    mov w0, #1\nP7_L0:\n    bl P7_fn_f\nP7_fn_f:\n    ret\n");
        let mut x = String::new();
        rename_labels("    je L1\n    mov eax, 0\nL1:\n", 0, &mut x);
        assert!(x.contains("je P0_L1") && x.contains("P0_L1:"));
    }
}
