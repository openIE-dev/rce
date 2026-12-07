//! Property tests: random IR — expressions and whole kernel programs — compiled for every
//! backend, run on the RV64 model core and natively on the host ISA, and compared with the
//! interpreter; plus the parallel-move resolver on random move sets.

use competence_catalog::assembler::{assemble, assemble_x86};
use competence_catalog::canonical::emit;
use competence_catalog::compiler::{compile, Arch, Target};
use competence_catalog::irgen::{eval_expr_checked, eval_program_checked, expr, program, render, Bytes};
use competence_catalog::kernel::compile_stmt;
use competence_catalog::lut_emit::Stmt;
use competence_catalog::native::{host_arch, run_batch, NativeCase};
use competence_catalog::parmove::{sequentialize, simulate};
use competence_catalog::program::{eval_program, free_vars, Env, FnTable};
use competence_catalog::riscv::{assemble_riscv, run};
use proptest::collection::vec;
use proptest::prelude::*;
use rce_spec_check::ast::Expr;

const NAMES: [&str; 3] = ["a", "b", "c"];

fn all_targets() -> [Target; 4] {
    [
        Target { arch: Arch::Arm64, has_fma: true },
        Target { arch: Arch::Arm64, has_fma: false },
        Target { arch: Arch::X86, has_fma: false },
        Target { arch: Arch::RiscV, has_fma: false },
    ]
}

fn env(p: [i64; 3]) -> Env {
    let mut e = Env::new();
    for (n, v) in NAMES.into_iter().zip(p) {
        e.insert(n.into(), v as i128);
    }
    e
}

fn probes() -> impl Strategy<Value = Vec<[i64; 3]>> {
    vec([-20i64..=20, -20i64..=20, -20i64..=20], 2..6)
}

fn assembles(arch: Arch, asm: &str) -> Result<(), String> {
    match arch {
        Arch::Arm64 => assemble(asm).map(drop),
        Arch::X86 => assemble_x86(asm).map(drop),
        Arch::RiscV => assemble_riscv(asm).map(drop),
    }
}

/// Compile `e`; `None` when the only obstacle is a folded constant the target cannot hold.
fn compiled(e: &Expr, t: &Target) -> Result<Option<String>, TestCaseError> {
    match compile(e, t) {
        Ok(asm) => {
            assembles(t.arch, &asm).map_err(|m| TestCaseError::fail(format!("{} on {:?}: {m}\n{asm}", emit(e), t.arch)))?;
            Ok(Some(asm))
        }
        Err(m) if m.contains("does not fit") => Ok(None),
        Err(m) => Err(TestCaseError::fail(format!("{} on {:?}: {m}", emit(e), t.arch))),
    }
}

fn compiled_program(p: &Stmt, t: &Target) -> Result<String, TestCaseError> {
    let asm = compile_stmt(p, t).map_err(|m| TestCaseError::fail(format!("{} on {:?}: {m}", render(p), t.arch)))?;
    assembles(t.arch, &asm).map_err(|m| TestCaseError::fail(format!("{} on {:?}: {m}\n{asm}", render(p), t.arch)))?;
    Ok(asm)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 4000, ..ProptestConfig::default() })]

    #[test]
    fn expressions_compile_assemble_and_agree_on_rv64(bytes in vec(any::<u8>(), 0..160), ps in probes()) {
        let e = expr(&mut Bytes::new(&bytes), &NAMES, 6, true);
        for t in all_targets() {
            let Some(asm) = compiled(&e, &t)? else { continue };
            if t.arch != Arch::RiscV {
                continue;
            }
            let code = assemble_riscv(&asm).unwrap();
            for &p in &ps {
                if let Some(w) = eval_expr_checked(&e, &env(p)) {
                    prop_assert_eq!(run(&code, p), Ok(w as i64), "{} at {:?}\n{}", emit(&e), p, asm);
                }
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 1500, ..ProptestConfig::default() })]

    #[test]
    fn programs_compile_assemble_and_agree_on_rv64(bytes in vec(any::<u8>(), 0..320), ps in probes()) {
        let p = program(&mut Bytes::new(&bytes));
        let mut rv = String::new();
        for t in all_targets() {
            let asm = compiled_program(&p, &t)?;
            if t.arch == Arch::RiscV {
                rv = asm;
            }
        }
        let code = assemble_riscv(&rv).unwrap();
        for &abc in &ps {
            let Some(w) = eval_program_checked(&p, abc.map(i128::from)) else { continue };
            // The range-checked reference is the interpreter wherever it answers.
            let official = eval_program(&p, &mut env(abc), &mut FnTable::new());
            prop_assert_eq!(official, Ok(Some(w)), "reference vs interpreter: {}", render(&p));
            prop_assert_eq!(run(&code, abc), Ok(w as i64), "{} at {:?}\n{}", render(&p), abc, rv);
        }
    }

    #[test]
    fn parallel_moves_resolve(moves in vec((0usize..8, 0usize..8), 0..10)) {
        let mut seen = [false; 8];
        let mv: Vec<(usize, usize)> = moves.into_iter().filter(|&(d, _)| !std::mem::replace(&mut seen[d], true)).collect();
        let seq = sequentialize(&mv, 8).unwrap();
        let before: Vec<i64> = (0..9).map(|v| 100 + v).collect();
        let mut regs = before.clone();
        simulate(&mut regs, &seq);
        for &(d, s) in &mv {
            prop_assert_eq!(regs[d], before[s], "{:?} via {:?}", mv, seq);
        }
        for r in 0..8 {
            if !mv.iter().any(|&(d, _)| d == r) {
                prop_assert_eq!(regs[r], before[r], "{:?} via {:?}", mv, seq);
            }
        }
        let real = mv.iter().filter(|(d, s)| d != s).count();
        prop_assert!(seq.len() <= real + real / 2, "{:?} took {} moves", mv, seq.len());
    }
}

proptest! {
    // Each case is one batch (one native binary) of random expressions and programs.
    #![proptest_config(ProptestConfig { cases: 24, ..ProptestConfig::default() })]

    #[test]
    fn expressions_and_programs_agree_natively(
        exprs in vec((vec(any::<u8>(), 0..160), probes()), 40..90),
        progs in vec((vec(any::<u8>(), 0..320), probes()), 15..40),
    ) {
        let Some(arch) = host_arch() else { return Ok(()) };
        let targets: Vec<Target> = all_targets().into_iter().filter(|t| t.arch == arch).collect();
        let mut cases = Vec::new();
        let mut expect: Vec<(String, Vec<i32>)> = Vec::new();
        for t in &targets {
            for (bytes, ps) in &exprs {
                let e = expr(&mut Bytes::new(bytes), &NAMES, 6, true);
                let Some(asm) = compiled(&e, t)? else { continue };
                let (mut probes, mut wants) = (Vec::new(), Vec::new());
                for &p in ps {
                    if let Some(w) = eval_expr_checked(&e, &env(p)) {
                        probes.push(p.map(|v| v as i32));
                        wants.push(w as i32);
                    }
                }
                expect.push((format!("{} (fma={}) at {probes:?}\n{asm}", emit(&e), t.has_fma), wants));
                cases.push(NativeCase { asm, probes });
            }
            for (bytes, ps) in &progs {
                let p = program(&mut Bytes::new(bytes));
                let asm = compiled_program(&p, t)?;
                let (mut probes, mut wants) = (Vec::new(), Vec::new());
                for &abc in ps {
                    if let Some(w) = eval_program_checked(&p, abc.map(i128::from)) {
                        probes.push(abc.map(|v| v as i32));
                        wants.push(w as i32);
                    }
                }
                expect.push((format!("{} (fma={}) at {probes:?}\n{asm}", render(&p), t.has_fma), wants));
                cases.push(NativeCase { asm, probes });
            }
        }
        let got = run_batch(arch, &cases).map_err(TestCaseError::fail)?;
        for ((label, wants), g) in expect.iter().zip(got) {
            prop_assert_eq!(&g, wants, "{:?}: {}", arch, label);
        }
    }
}

/// The properties above are not vacuous: across 3,000 pseudo-random inputs, most generated
/// expressions and programs are defined (in `i32`) on most probes, programs exercise calls,
/// stack-passed arguments and captures, and every one of them compiles for every target.
#[test]
fn generators_reach_the_interesting_cases() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut rand_bytes = |n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 24) as u8
            })
            .collect()
    };
    let probes = [[3i64, -4, 7], [-9, 2, 5], [0, 11, -6]];
    let (mut e_defined, mut p_defined, mut calls, mut stack_args, mut captures) = (0, 0, 0, 0, 0);
    let n = 3000;
    for _ in 0..n {
        let e = expr(&mut Bytes::new(&rand_bytes(160)), &NAMES, 6, true);
        e_defined += probes.iter().filter(|&&p| eval_expr_checked(&e, &env(p)).is_some()).count();
        let p = program(&mut Bytes::new(&rand_bytes(320)));
        p_defined += probes.iter().filter(|&&abc| eval_program_checked(&p, abc.map(i128::from)).is_some()).count();
        let src = render(&p);
        let Stmt::Seq(items) = &p else { unreachable!() };
        let arity_of = |f: &str| items.iter().find_map(|s| match s { Stmt::LetFn(n, ps, _) if n == f => Some(ps.len()), _ => None });
        let mut called = Vec::new();
        for s in items.iter() {
            match s {
                Stmt::Call(f, _) | Stmt::LetCall(_, f, _) => called.push(f.as_str()),
                Stmt::LetFn(_, _, body) => {
                    if let Stmt::Seq(b) = body.as_ref() {
                        for x in b {
                            if let Stmt::LetCall(_, f, _) = x {
                                called.push(f.as_str());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        calls += usize::from(!called.is_empty());
        stack_args += usize::from(called.iter().any(|f| arity_of(f).is_some_and(|k| k > 6)));
        captures += usize::from(items.iter().any(|s| match s {
            Stmt::LetFn(_, ps, body) => free_vars(body).iter().any(|v| !ps.contains(v)),
            _ => false,
        }));
        for t in all_targets() {
            assert!(compile_stmt(&p, &t).is_ok(), "{}", src);
        }
    }
    let total = (n * probes.len()) as f64;
    println!(
        "expressions defined on {:.0}% of probes, programs on {:.0}%; programs with calls {calls}, calling a 7+-parameter function {stack_args}, with a capturing function {captures} (of {n})",
        100.0 * e_defined as f64 / total,
        100.0 * p_defined as f64 / total
    );
    assert!(e_defined as f64 > 0.5 * total);
    assert!(p_defined as f64 > 0.4 * total);
    assert!(calls > n / 4 && stack_args > n / 20 && captures > n / 10);
}
