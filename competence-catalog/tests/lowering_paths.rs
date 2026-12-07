//! Cleanroom's expression-lowering path enumeration (`rceforge::computation_manifold::
//! enumerate_lowering_paths`, 7,080 trees) as an oracle for every backend. Before the register
//! allocation fix, 3,641 of these paths disagreed with the IR interpreter on the RV64 model core
//! (the result register `a0` was written before parameter `a`, which arrives in `a0`, was read:
//! `(a + 3)` at `a = -7` gave 6), and logical `&&`/`||` were lowered as bitwise and/or.

use competence_catalog::assembler::{assemble, assemble_x86, system_bytes};
use competence_catalog::compiler::{compile, Arch, Target};
use competence_catalog::native::{host_arch, run_batch, NativeCase};
use competence_catalog::program::{eval_expr_env, Env};
use competence_catalog::riscv::{assemble_riscv, run};
use rce_spec_check::ast::Expr;

const PROBES: [(i64, i64); 6] = [(-7, 3), (5, -2), (0, 4), (13, 13), (-1, -1), (9, 0)];

/// The enumeration exactly as Cleanroom builds it: the 4 leaves `a`, `b`, `3`, `-2`; negation
/// of a leaf; every binary operator over two leaves; negation of each depth-2 tree; and depth-3
/// trees joining a depth-2 tree with a variable leaf on either side under 8 operators.
fn enumerate() -> Vec<Expr> {
    let leaves: Vec<Expr> = vec![
        Expr::Name("a".into(), 0),
        Expr::Name("b".into(), 0),
        Expr::Int(3, 0),
        Expr::Neg(Box::new(Expr::Int(2, 0)), 0),
    ];
    let ops = ["+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!=", "&&", "||"];
    let deep_ops = ["+", "-", "*", "/", "%", "<", "==", "&&"];
    let bin = |op: &str, x: &Expr, y: &Expr| Expr::Bin(op.to_string(), Box::new(x.clone()), Box::new(y.clone()), 0);
    let mut trees: Vec<Expr> = leaves.clone();
    trees.extend(leaves.iter().map(|l| Expr::Neg(Box::new(l.clone()), 0)));
    let mut d2 = Vec::new();
    for op in ops {
        for x in &leaves {
            for y in &leaves {
                d2.push(bin(op, x, y));
            }
        }
    }
    trees.extend(d2.iter().cloned());
    trees.extend(d2.iter().map(|e| Expr::Neg(Box::new(e.clone()), 0)));
    for op in deep_ops {
        for e in &d2 {
            for v in &leaves[..2] {
                trees.push(bin(op, e, v));
                trees.push(bin(op, v, e));
            }
        }
    }
    trees
}

fn want(e: &Expr, a: i64, b: i64) -> Option<i64> {
    let mut env = Env::new();
    env.insert("a".into(), a as i128);
    env.insert("b".into(), b as i128);
    eval_expr_env(e, &env).and_then(|v| i64::try_from(v).ok())
}

#[test]
fn enumeration_matches_cleanroom_count() {
    let d2 = 13 * 16;
    assert_eq!(enumerate().len(), 4 + 4 + d2 + d2 + 8 * d2 * 2 * 2);
    assert_eq!(enumerate().len(), 7080);
}

#[test]
fn every_enumerated_path_agrees_on_the_rv64_model_core() {
    let t = Target { arch: Arch::RiscV, has_fma: false };
    let (mut verified, mut undefined) = (0usize, 0usize);
    let mut mismatches = Vec::new();
    for e in enumerate() {
        let asm = compile(&e, &t).unwrap_or_else(|err| panic!("{}: {err}", competence_catalog::canonical::emit(&e)));
        let code = assemble_riscv(&asm).unwrap();
        let mut defined = 0;
        let mut ok = true;
        for &(a, b) in &PROBES {
            let Some(w) = want(&e, a, b) else { continue };
            defined += 1;
            let got = run(&code, [a, b, 0]);
            if got != Ok(w) {
                ok = false;
                if mismatches.len() < 10 {
                    mismatches.push(format!("{} at a={a}, b={b}: IR {w}, RV64 {got:?}", competence_catalog::canonical::emit(&e)));
                }
            }
        }
        if !ok {
            continue;
        }
        if defined > 0 { verified += 1 } else { undefined += 1 }
    }
    assert!(mismatches.is_empty(), "{mismatches:#?}");
    assert_eq!(verified + undefined, 7080);
    println!("RV64 model core: {verified} of 7080 paths verified, {undefined} undefined on every probe, 0 mismatched");
}

fn targets(arch: Arch) -> Vec<Target> {
    match arch {
        Arch::Arm64 => vec![Target { arch, has_fma: true }, Target { arch, has_fma: false }],
        _ => vec![Target { arch, has_fma: false }],
    }
}

#[test]
fn every_enumerated_path_assembles_with_the_own_assemblers() {
    for e in enumerate() {
        for t in targets(Arch::Arm64) {
            assemble(&compile(&e, &t).unwrap()).unwrap();
        }
        assemble_x86(&compile(&e, &Target { arch: Arch::X86, has_fma: false }).unwrap()).unwrap();
    }
}

#[test]
fn own_assemblers_match_the_system_assembler_on_a_sample_of_paths() {
    // Verification only (system assembler + otool, where installed): every 97th path.
    let mut checked = 0;
    for e in enumerate().iter().step_by(97) {
        for (t, label) in [(Target { arch: Arch::Arm64, has_fma: true }, "arm64"), (Target { arch: Arch::X86, has_fma: false }, "x86-64")] {
            let asm = compile(e, &t).unwrap();
            let ours = if t.arch == Arch::Arm64 { assemble(&asm).unwrap() } else { assemble_x86(&asm).unwrap() };
            if let Ok(sys) = system_bytes(&asm, label) {
                assert_eq!(ours, sys, "{} on {label}:\n{asm}", competence_catalog::canonical::emit(e));
                checked += 1;
            }
        }
    }
    println!("system-assembler cross-check: {checked} paths");
}

#[test]
fn every_enumerated_path_agrees_natively() {
    let Some(arch) = host_arch() else { return };
    let trees = enumerate();
    for t in targets(arch) {
        let mut cases = Vec::with_capacity(trees.len());
        let mut wants = Vec::with_capacity(trees.len());
        for e in &trees {
            let mut probes = Vec::new();
            let mut w = Vec::new();
            for &(a, b) in &PROBES {
                if let Some(v) = want(e, a, b) {
                    probes.push([a as i32, b as i32, 0]);
                    w.push(v);
                }
            }
            cases.push(NativeCase { asm: compile(e, &t).unwrap(), probes });
            wants.push(w);
        }
        let got = run_batch(arch, &cases).expect("native run");
        let mut mismatches = Vec::new();
        let mut verified = 0;
        for (i, (g, w)) in got.iter().zip(&wants).enumerate() {
            if g.iter().map(|&v| v as i64).eq(w.iter().copied()) {
                verified += usize::from(!w.is_empty());
            } else if mismatches.len() < 10 {
                mismatches.push(format!("{}: native {g:?}, IR {w:?}", competence_catalog::canonical::emit(&trees[i])));
            }
        }
        assert!(mismatches.is_empty(), "{arch:?} fma={}: {mismatches:#?}", t.has_fma);
        println!("{arch:?} (fma={}) native: {verified} of 7080 paths verified, 0 mismatched", t.has_fma);
    }
}
