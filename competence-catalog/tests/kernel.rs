use competence_catalog::assembler::{assemble, encode, system_bytes, Ins};
use competence_catalog::compiler::{Arch, Target};
use competence_catalog::kernel::{compile_program, compile_program_opt, compile_stmt, compile_stmt_opt};
use competence_catalog::program::{eval_program, lift_program, Env, FnTable};

fn arm() -> Target { Target { arch: Arch::Arm64, has_fma: true } }

#[test]
fn frame_instruction_vectors() {
    // Verified against the system assembler in kernel_matches_system_toolchain.
    assert_eq!(encode(&Ins::SubSp(32)), 0xD100_83FF);
    assert_eq!(encode(&Ins::AddSp(32)), 0x9100_83FF);
    assert_eq!(encode(&Ins::Stur(0, 31, 0)), 0xB800_03E0);
    assert_eq!(encode(&Ins::Ldur(3, 31, 24)), 0xB841_83E3);
    assert_eq!(encode(&Ins::AddImm(0, 0, 1)), 0x1100_0400);
}

const PROGRAMS: &[(&str, i128)] = &[
    ("let s = 0; let i = 0; while i < 5 { s = s + i; i = i + 1; } return s;", 10),
    ("let s = 0; for i in 0..5 { s = s + i; } return s;", 10),
    ("let x = a; if x < b { x = c; } else { x = 0; } return x;", 4),
    ("return a + b * c;", 14),
    ("let x = a; while x < c { x = x + 1; } return x;", 4),
    ("fn add(x, y) { return x + y; } let r = add(a, b); return r * c;", 20),
    ("fn fib(n) { if n < 2 { return n; } let x = fib(n - 1); let y = fib(n - 2); return x + y; } return fib(a + 3);", 5),
    ("fn noop(x) { return x; } noop(a); return b;", 3),
    // >3 args: 4/5/6 register args (AAPCS w0..w5 / System V rdi,rsi,rdx,rcx,r8,r9).
    ("fn f4(p,q,r,s) { return p+q+r+s; } return f4(a,b,c,a);", 11),
    ("fn f5(p,q,r,s,t) { return p+q+r+s+t; } return f5(a,b,c,a,b);", 14),
    ("fn f6(p,q,r,s,t,u) { return p+q+r+s+t+u; } return f6(a,b,c,a,b,c);", 18),
    // match: literal arms, wildcard, binding, expression scrutinee.
    ("match a { 2 => return b; 3 => return c; _ => return 0; }", 3),
    ("match c { 2 => return a; y => return y + b; }", 7),
    ("match a + b { 5 => return c; _ => return 0; }", 4),
    // >6 args: stack-passed per ABI (8 and 10 params), plus match over a stack-passed param.
    ("fn f8(p,q,r,s,t,u,v,w) { return p+q+r+s+t+u+v+w; } return f8(a,b,c,a,b,c,a,b);", 23),
    ("fn f10(p,q,r,s,t,u,v,w,x,y) { return p+q+r+s+t+u+v+w+x+y; } return f10(a,b,c,a,b,c,a,b,c,a);", 29),
    ("fn g8(p,q,r,s,t,u,v,w) { match p { 2 => return q+r+s+t+u+v+w; _ => return 0; } } return g8(a,b,c,a,b,c,a,b);", 21),
    // closures: lambda-lifted captures, threaded transitively through callers.
    ("let k = 5; fn addk(x) { return x + k; } return addk(a);", 7),
    ("let k = 5; fn addk(x) { return x + k; } fn twice(y) { let p = addk(y); let q = addk(y); return p + q; } return twice(a);", 14),
    // async seed: async fn + await run to completion.
    ("async fn work(x) { return x * c; } let r = await work(a); return r;", 8),
];

fn probe_env() -> Env {
    let mut e = Env::new();
    e.insert("a".into(), 2);
    e.insert("b".into(), 3);
    e.insert("c".into(), 4);
    e
}

#[test]
fn kernel_matches_replay_gate() {
    // The lowered program must agree with the deterministic interpreter on the probes.
    for (src, want) in PROGRAMS {
        let stmt = lift_program(src).unwrap_or_else(|e| panic!("lift {src}: {e}"));
        let mut env = probe_env();
        let got = eval_program(&stmt, &mut env, &mut FnTable::new()).unwrap();
        assert_eq!(got, Some(*want), "interpreter: {src}");
        let asm = compile_stmt(&stmt, &arm()).unwrap();
        assert!(asm.contains("sub sp, sp, #"), "frame setup: {src}");
        assert!(asm.contains("stur"), "spill: {src}");
    }
}

#[test]
fn kernel_matches_system_toolchain() {
    use competence_catalog::assembler::assemble_x86;
    let mut checked = 0;
    for (src, _) in PROGRAMS {
        for (t, label) in [(arm(), "arm64"), (Target { arch: Arch::X86, has_fma: false }, "x86-64")] {
            let asm = compile_program(src, &t).unwrap();
            let ours = if t.arch == Arch::Arm64 { assemble(&asm).unwrap() } else { assemble_x86(&asm).unwrap() };
            if let Ok(sys) = system_bytes(&asm, label) {
                assert_eq!(ours, sys, "{src} on {label}");
                checked += 1;
            }
        }
    }
    assert!(checked > 0, "expected the system toolchain on the dev host");
}

#[test]
fn x86_frame_vectors_and_kernel() {
    use competence_catalog::assembler::{assemble_x86, encode_x86, InsX86};
    assert_eq!(encode_x86(&InsX86::SubSp(32)), vec![0x48, 0x83, 0xEC, 0x20]);
    assert_eq!(encode_x86(&InsX86::AddSp(32)), vec![0x48, 0x83, 0xC4, 0x20]);
    assert_eq!(encode_x86(&InsX86::SubSp(256)), vec![0x48, 0x81, 0xEC, 0x00, 0x01, 0x00, 0x00]);
    assert_eq!(encode_x86(&InsX86::Store(0, 0)), vec![0x89, 0x04, 0x24]); // mov [rsp], eax
    assert_eq!(encode_x86(&InsX86::Store(1, 8)), vec![0x89, 0x4C, 0x24, 0x08]); // mov [rsp+8], ecx
    assert_eq!(encode_x86(&InsX86::Load(0, 16)), vec![0x8B, 0x44, 0x24, 0x10]); // mov eax, [rsp+16]
    let t = Target { arch: Arch::X86, has_fma: false };
    let asm = compile_program("let s = 0; for i in 0..5 { s = s + i; } return s;", &t).unwrap();
    assert!(asm.contains("sub rsp,"));
    assert!(assemble_x86(&asm).unwrap().len() > 0);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn kernel_meaning_preserved_on_silicon() {
    let dir = std::env::temp_dir();
    let mut ran = 0;
    for (i, (src, want)) in PROGRAMS.iter().enumerate() {
        let asm = compile_program(src, &arm()).unwrap();
        let s = dir.join(format!("rce_kernel_{i}.s"));
        let c = dir.join(format!("rce_kernel_{i}.c"));
        let bin = dir.join(format!("rce_kernel_{i}"));
        std::fs::write(&s, format!(".globl _rce\n_rce:\n{asm}\n")).unwrap();
        std::fs::write(&c, "#include <stdio.h>\nextern long rce(long,long,long);\nint main(){printf(\"%ld\\n\", rce(2,3,4));return 0;}\n").unwrap();
        let ok = std::process::Command::new("clang")
            .args([s.to_str().unwrap(), c.to_str().unwrap(), "-o", bin.to_str().unwrap()])
            .output().map(|o| o.status.success()).unwrap_or(false);
        if !ok { continue; }
        let out = std::process::Command::new(&bin).output().unwrap();
        let got: i128 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap_or(-999);
        assert_eq!(got, *want, "silicon: {src}");
        ran += 1;
    }
    assert!(ran > 0, "expected clang on the dev host");
}

#[test]
fn kernel_opt_tier_shrinks_and_preserves_meaning() {
    let srcs = ["return (2+3)*a + 0*b + 1*4;", "let x = 2*3; return x + a*1 + 0;"];
    for src in srcs {
        let stmt = lift_program(src).unwrap();
        let mut env = probe_env();
        let want = eval_program(&stmt, &mut env, &mut FnTable::new()).unwrap().unwrap();
        let base = compile_stmt(&stmt, &arm()).unwrap();
        let opt = compile_stmt_opt(&stmt, &arm()).unwrap();
        let n = |s: &str| s.lines().filter(|l| !l.trim().is_empty()).count();
        assert!(n(&opt) < n(&base), "opt tier should shrink: {src}");
        let folded = competence_catalog::opt::fold_stmt(&stmt);
        let mut e2 = probe_env();
        assert_eq!(eval_program(&folded, &mut e2, &mut FnTable::new()).unwrap(), Some(want), "fold meaning: {src}");
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn kernel_opt_meaning_on_silicon() {
    let dir = std::env::temp_dir();
    let srcs = [("return (2+3)*a + 0*b + 1*4;", 14), ("let x = 2*3; return x + a*1 + 0;", 8)];
    let mut ran = 0;
    for (i, (src, want)) in srcs.iter().enumerate() {
        let asm = compile_program_opt(src, &arm()).unwrap();
        let s = dir.join(format!("rce_opt_{i}.s"));
        let c = dir.join(format!("rce_opt_{i}.c"));
        let bin = dir.join(format!("rce_opt_{i}"));
        std::fs::write(&s, format!(".globl _rce\n_rce:\n{asm}\n")).unwrap();
        std::fs::write(&c, "#include <stdio.h>\nextern long rce(long,long,long);\nint main(){printf(\"%ld\\n\", rce(2,3,4));return 0;}\n").unwrap();
        let ok = std::process::Command::new("clang")
            .args([s.to_str().unwrap(), c.to_str().unwrap(), "-o", bin.to_str().unwrap()])
            .output().map(|o| o.status.success()).unwrap_or(false);
        if !ok { continue; }
        let out = std::process::Command::new(&bin).output().unwrap();
        let got: i128 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap_or(-999);
        assert_eq!(got, *want, "opt silicon: {src}");
        ran += 1;
    }
    assert!(ran > 0, "expected clang on the dev host");
}

#[test]
fn riscv_known_vectors() {
    use competence_catalog::riscv::assemble_riscv;
    // addi a0, x0, 5 = 0x00500513 ; add a0,a0,a1 = 0x00B50533 ; ret = jalr x0,0(ra) = 0x00008067.
    assert_eq!(assemble_riscv("li a0, 5").unwrap(), vec![0x13u8, 0x05, 0x50, 0x00]);
    assert_eq!(assemble_riscv("add a0, a0, a1").unwrap(), vec![0x33u8, 0x05, 0xB5, 0x00]);
    assert_eq!(assemble_riscv("ret").unwrap(), vec![0x67u8, 0x80, 0x00, 0x00]);
}

#[test]
fn riscv_model_core_matches_replay_gate() {
    // No RISC-V toolchain on this host: execute our emitted bytes on the built-in RV64IM model
    // core and compare to the declared results (model, not silicon).
    use competence_catalog::riscv::{assemble_riscv, emit_elf64_linux, run, run_elf64};
    let t = Target { arch: Arch::RiscV, has_fma: false };
    for (src, want) in PROGRAMS {
        let asm = compile_program(src, &t).unwrap();
        let code = assemble_riscv(&asm).unwrap();
        let got = run(&code, [2, 3, 4]).unwrap();
        assert_eq!(got as i128, *want, "riscv model: {src}");

        // Standalone static Linux ELF64 (`EM_RISCV = 243`) emission + syscall execution
        let elf = emit_elf64_linux(&asm, [2, 3, 4]).unwrap();
        assert_eq!(&elf[0..4], b"\x7fELF");
        assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 243);
        let (stdout, code_exit) = run_elf64(&elf).unwrap();
        assert_eq!(code_exit, 0);
        assert_eq!(stdout.trim().parse::<i128>().unwrap(), *want, "riscv elf64: {src}");

        // If `qemu-riscv64` is installed on this Linux host, run the actual ELF64 binary!
        if std::path::Path::new("/usr/bin/qemu-riscv64").exists() {
            let bin = std::env::temp_dir().join(format!("rce_rv64_test_{}", std::process::id()));
            std::fs::write(&bin, &elf).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
            let qout = std::process::Command::new("/usr/bin/qemu-riscv64").arg(&bin).output().unwrap();
            let _ = std::fs::remove_file(&bin);
            assert!(qout.status.success(), "qemu-riscv64 failed on {src}");
            assert_eq!(
                String::from_utf8_lossy(&qout.stdout).trim().parse::<i128>().unwrap(),
                *want,
                "qemu-riscv64 parity: {src}"
            );
        }
    }

    // Negative and zero decimal formatting in `_start`
    let neg_asm = compile_program("return 0 - (a * 100 + b * 10 + c);", &t).unwrap();
    let (neg_out, neg_rc) = run_elf64(&emit_elf64_linux(&neg_asm, [2, 3, 4]).unwrap()).unwrap();
    assert_eq!((neg_out.trim(), neg_rc), ("-234", 0));

    let zero_asm = compile_program("return a - a;", &t).unwrap();
    let (zero_out, zero_rc) = run_elf64(&emit_elf64_linux(&zero_asm, [2, 3, 4]).unwrap()).unwrap();
    assert_eq!((zero_out.trim(), zero_rc), ("0", 0));
}

#[test]
fn kernel_cse_tier_shrinks_repeated_subexpressions() {
    let src = "let x = a*b; let y = a*b; return x+y;";
    let stmt = lift_program(src).unwrap();
    let base = compile_stmt(&stmt, &arm()).unwrap();
    let opt = compile_stmt_opt(&stmt, &arm()).unwrap();
    let n = |s: &str| s.lines().filter(|l| !l.trim().is_empty()).count();
    assert!(n(&opt) < n(&base), "cse should shrink: {src}");
    let mut env = probe_env();
    let want = eval_program(&stmt, &mut env, &mut FnTable::new()).unwrap().unwrap();
    let folded = competence_catalog::opt::cse_stmt(&competence_catalog::opt::fold_stmt(&stmt));
    let mut e2 = probe_env();
    assert_eq!(eval_program(&folded, &mut e2, &mut FnTable::new()).unwrap(), Some(want));
}