//! Regression tests for the argument-register clobber and its neighbours, on every backend:
//! the RV64 model core everywhere, the host ISA natively, and the own assemblers for all.

use competence_catalog::assembler::{assemble, assemble_x86};
use competence_catalog::compiler::{compile, Arch, Target};
use competence_catalog::kernel::compile_stmt;
use competence_catalog::lift::lift_expr;
use competence_catalog::native::{host_arch, run_batch, NativeCase};
use competence_catalog::program::{eval_expr_env, eval_program, lift_program, Env, FnTable};
use competence_catalog::riscv::{assemble_riscv, run};

const ARCHES: [Arch; 3] = [Arch::Arm64, Arch::X86, Arch::RiscV];

/// (label, assembly per arch in `ARCHES` order, probes, expected value per probe).
type Case = (String, [String; 3], Vec<[i64; 3]>, Vec<i64>);

fn env(abc: [i64; 3]) -> Env {
    let mut e = Env::new();
    for (n, v) in ["a", "b", "c"].into_iter().zip(abc) {
        e.insert(n.into(), v as i128);
    }
    e
}

fn assembles(arch: Arch, asm: &str) {
    match arch {
        Arch::Arm64 => drop(assemble(asm).unwrap_or_else(|e| panic!("{e}\n{asm}"))),
        Arch::X86 => drop(assemble_x86(asm).unwrap_or_else(|e| panic!("{e}\n{asm}"))),
        Arch::RiscV => drop(assemble_riscv(asm).unwrap_or_else(|e| panic!("{e}\n{asm}"))),
    }
}

/// Check compiled cases `(label, asm per arch, probes, expected per probe)` on the RV64 model and
/// natively; every asm must also assemble with our own assembler.
fn check(cases: &[Case]) {
    for (label, asms, probes, wants) in cases {
        for (arch, asm) in ARCHES.iter().zip(asms) {
            assembles(*arch, asm);
        }
        let code = assemble_riscv(&asms[2]).unwrap();
        for (p, w) in probes.iter().zip(wants) {
            assert_eq!(run(&code, *p), Ok(*w), "RV64 {label} at {p:?}:\n{}", asms[2]);
        }
    }
    let Some(arch) = host_arch() else { return };
    let i = ARCHES.iter().position(|&a| a == arch).unwrap();
    let native: Vec<NativeCase> = cases
        .iter()
        .map(|(_, asms, probes, _)| NativeCase {
            asm: asms[i].clone(),
            probes: probes.iter().map(|p| p.map(|v| v as i32)).collect(),
        })
        .collect();
    let got = run_batch(arch, &native).expect("native run");
    for ((label, asms, probes, wants), g) in cases.iter().zip(got) {
        let g: Vec<i64> = g.into_iter().map(i64::from).collect();
        assert_eq!(&g, wants, "{arch:?} {label} at {probes:?}:\n{}", asms[i]);
    }
}

const PROBES: [[i64; 3]; 5] = [[-7, 3, 5], [2, 3, 4], [5, -2, 9], [13, 13, -1], [-1, 6, 7]];

fn expr_cases(srcs: &[&str]) -> Vec<Case> {
    srcs.iter()
        .map(|src| {
            let e = lift_expr(src).unwrap();
            let asms = ARCHES.map(|arch| compile(&e, &Target { arch, has_fma: true }).unwrap());
            let (mut probes, mut wants) = (Vec::new(), Vec::new());
            for p in PROBES {
                if let Some(v) = eval_expr_env(&e, &env(p)) {
                    probes.push(p);
                    wants.push(v as i64);
                }
            }
            assert!(!probes.is_empty(), "{src} is undefined on every probe");
            (src.to_string(), asms, probes, wants)
        })
        .collect()
}

#[test]
fn a_plus_3_at_minus_7_is_minus_4() {
    // Cleanroom's report: RV64 returned 6 (a0 := 3 before a was read from a0, then 3 + 3).
    let e = lift_expr("a + 3").unwrap();
    let code = assemble_riscv(&compile(&e, &Target { arch: Arch::RiscV, has_fma: false }).unwrap()).unwrap();
    assert_eq!(run(&code, [-7, 3, 0]), Ok(-4));
    check(&expr_cases(&["a + 3", "3 + a", "a - 3", "3 - a", "a * 3 + a"]));
}

#[test]
fn parameter_registers_survive_every_write() {
    check(&expr_cases(&[
        // Result register = a's register on ARM64/RV64: everything that writes it early.
        "b + a",
        "b - a",
        "b * a + a",
        "(b + 3) * a",
        "c * (a + b) - a",
        "(a + b) * (a - b) + c * a",
        "-a + a * b",
        "c - b - a",
        // x86-64: idiv writes eax and edx (edx carries c); setcc writes al.
        "a + b / 3",
        "c + a / b",
        "c + a % b",
        "a % b",
        "c * 2 + (a < b) + c",
        "a + (a < b)",
        "(a == c) + (b != c) * c",
        "a / b + c % b + c",
    ]));
}

#[test]
fn logical_operators_are_logical_not_bitwise() {
    // 5 && -2 is 1 (bitwise 5 & -2 = 4); -7 || 3 is 1 (bitwise -5).
    check(&expr_cases(&["a && b", "a || b", "b && c", "(a < b) && c", "a && (b - b)", "(a - a) || (c - c)"]));
}

/// `(a*b) - ((b*c) - ((c*a) - ...))`: each left operand is a computed value that stays live while
/// the right side is evaluated, so left-first evaluation holds one temporary per level (`-` is
/// not commutative, so canonicalization cannot move the deep side first).
fn deep(levels: usize) -> String {
    let lefts = ["(a*b)", "(b*c)", "(c*a)"];
    (0..levels).fold("(a - c)".to_string(), |acc, k| format!("({} - {acc})", lefts[k % 3]))
}

#[test]
fn deep_expressions_spill_instead_of_wrapping_onto_live_registers() {
    // Deeper than any temporary pool (x86-64 has four here), so held values spill to the stack
    // and come back; before the fix the register index wrapped around onto eax / a0.
    let d = deep(20);
    let wide = "((a+b)*(b+c)+(c+a)*(a-b))*((a-c)*(b-a)+(c*b)-(a*c)) + ((b*b-c)*(a+c)-(b-a)*(c+c))";
    let (div, rem) = (format!("{d} / (b - a)"), format!("(a < b) + {d} % c"));
    check(&expr_cases(&[d.as_str(), wide, div.as_str(), rem.as_str()]));
    let spills = |arch: Arch| {
        let asm = compile(&lift_expr(&d).unwrap(), &Target { arch, has_fma: false }).unwrap();
        match arch {
            Arch::Arm64 => asm.contains("stur"),
            Arch::X86 => asm.contains("mov [rsp+"),
            Arch::RiscV => asm.contains("sd "),
        }
    };
    assert!(ARCHES.into_iter().all(spills), "all three ISAs should spill at depth 20");
    // The kernel loads names into registers too: deep expressions inside frames.
    let p1 = format!("let x = {d}; return x - {};", deep(5));
    let p2 = format!("fn f(p, q) {{ return p * 2 - q; }} return f({}, {});", deep(18), deep(7));
    check(&program_cases(&[p1.as_str(), p2.as_str()]));
}

fn program_cases(srcs: &[&str]) -> Vec<Case> {
    srcs.iter()
        .map(|src| {
            let stmt = lift_program(src).unwrap_or_else(|e| panic!("lift {src}: {e}"));
            let asms = ARCHES.map(|arch| compile_stmt(&stmt, &Target { arch, has_fma: true }).unwrap_or_else(|e| panic!("{src}: {e}")));
            let (mut probes, mut wants) = (Vec::new(), Vec::new());
            for p in PROBES {
                if let Ok(Some(v)) = eval_program(&stmt, &mut env(p), &mut FnTable::new()) {
                    probes.push(p);
                    wants.push(v as i64);
                }
            }
            assert!(!probes.is_empty(), "{src} returns nothing on every probe");
            (src.to_string(), asms, probes, wants)
        })
        .collect()
}

#[test]
fn argument_permutation_cycles() {
    check(&program_cases(&[
        // The swap f(b, a), 3-cycles and a 6-register rotation.
        "fn f(x, y) { return x * 10 + y; } return f(b, a);",
        "fn g(x, y, z) { return x * 100 + y * 10 + z; } return g(b, c, a);",
        "fn g(x, y, z) { return x * 100 + y * 10 + z; } return g(c, a, b);",
        "fn h(p, q, r, s, t, u) { return p - q * 2 + r * 3 - s * 5 + t * 7 - u * 11; } return h(c, a, b, b, c, a);",
        // Stack-passed arguments permuted with register-passed ones.
        "fn s8(p, q, r, s, t, u, v, w) { return p + q * 2 + r * 3 + s * 4 + t * 5 + u * 6 + v * 7 + w * 8; } return s8(c, b, a, c, b, a, c, b);",
        "fn s9(p, q, r, s, t, u, v, w, x) { return p * 9 - x + (q - w) * 3 + r * s - t + u * v; } return s9(c, b + 1, a, a - c, b, c * 2, a, b, c - a);",
        // A swap inside a function whose own parameters arrived the other way round.
        "fn f(x, y) { return x * 10 + y; } fn sw(x, y) { let r = f(y, x); return r; } return sw(a, b);",
        // Recursion that swaps its arguments on every call.
        "fn gcd(x, y) { if y == 0 { return x; } let r = gcd(y, x % y); return r; } return gcd(a * 6, b * 4);",
        // Captures lead the argument list: permutation behind lifted captures.
        "let k = c; fn f(x, y) { return x * 10 + y + k * 100; } return f(b, a);",
        "let k = c; fn f(x, y) { return x * 10 + y + k * 100; } fn g(x, y) { let r = f(y, x); return r + k; } return g(a, b);",
        // Argument expressions that need temporaries while earlier arguments wait in registers.
        "fn f(x, y, z) { return x * 100 + y * 10 + z; } return f(c * (a + b) - a, (b - c) * (a + c), a * b - c);",
        "fn f(x, y) { return x * 10 + y; } let p = f(a + b, a - b); let q = f(p, a); return q;",
    ]));
}

#[test]
fn rv64_branches_beyond_4_kib_are_relaxed_not_truncated() {
    // Found by the codegen fuzz target: a 2,000-instruction expression whose `beqz` targets were
    // more than 4 KiB away, silently truncated by the assembler. Forward and backward far
    // branches must both land.
    let mut fwd = String::from("li a2, 0\nbeqz a0, FAR\n");
    for _ in 0..3000 {
        fwd.push_str("addi a2, a2, 1\n");
    }
    fwd.push_str("FAR:\nmv a0, a2\nret\n");
    let code = assemble_riscv(&fwd).unwrap();
    assert_eq!(run(&code, [0, 0, 0]), Ok(0));
    assert_eq!(run(&code, [1, 0, 0]), Ok(3000));
    // Backward: a counted loop whose body is larger than the branch reach.
    let mut back = String::from("li a2, 0\nTOP:\n");
    for _ in 0..1500 {
        back.push_str("addi a2, a2, 1\n");
    }
    back.push_str("addi a0, a0, -1\nbnez a0, TOP\nmv a0, a2\nret\n");
    assert_eq!(run(&assemble_riscv(&back).unwrap(), [3, 0, 0]), Ok(4500));
}
