use competence_catalog::compiler::{Arch, Target};
use competence_catalog::kernel::compile_expr_stats;
use competence_catalog::lift::lift_expr;
use competence_catalog::program::{eval_expr_env, Env};
use competence_catalog::symbolic::symbolically_equivalent;

fn arm() -> Target { Target { arch: Arch::Arm64, has_fma: true } }

fn probe() -> Env {
    let mut e = Env::new();
    e.insert("a".into(), 2);
    e.insert("b".into(), 3);
    e.insert("c".into(), 4);
    e
}

#[test]
fn rational_fragment_unbounded_equivalence() {
    // Division identities decided for ALL inputs (where defined), no testing.
    assert_eq!(symbolically_equivalent("(a+b)/c", "a/c+b/c"), Some(true));
    assert_eq!(symbolically_equivalent("a/b", "(a*c)/(b*c)"), Some(true));
    assert_eq!(symbolically_equivalent("(a*a-b*b)/(a-b)", "a+b"), Some(true));
    assert_eq!(symbolically_equivalent("a/b", "b/a"), Some(false));
    // Polynomial fragment still decided.
    assert_eq!(symbolically_equivalent("(a+b)*(a-b)", "a*a-b*b"), Some(true));
    // Outside the rational fragment -> None (bounded fallback).
    assert_eq!(symbolically_equivalent("sin(a)", "sin(a)"), None);
}

const EXPRS: &[&str] = &[
    "a+(b+(c+(a+(b+c))))",
    "a*(b*(c*(a*(b*c))))",
    "(a+b)*(c+(a+b))",
    "a+(b*c)+(c+(a*b))",
];

#[test]
fn sethi_ullman_reduces_register_pressure() {
    let mut strict = 0;
    for s in EXPRS {
        let e = lift_expr(s).unwrap();
        let base = compile_expr_stats(&e, &arm(), false).unwrap();
        let su = compile_expr_stats(&e, &arm(), true).unwrap();
        assert!(su.1 <= base.1, "pressure must not grow: {s}");
        if su.1 < base.1 { strict += 1; }
    }
    assert!(strict > 0, "Sethi-Ullman should strictly reduce pressure on a right-heavy tree");
}

#[cfg(target_arch = "aarch64")]
#[test]
fn sethi_ullman_meaning_on_silicon() {
    use competence_catalog::assembler::assemble;
    let dir = std::env::temp_dir();
    let mut ran = 0;
    for (i, s) in EXPRS.iter().enumerate() {
        let e = lift_expr(s).unwrap();
        let want = eval_expr_env(&e, &probe()).unwrap();
        let (asm, _) = compile_expr_stats(&e, &arm(), true).unwrap();
        let bytes = assemble(&asm).unwrap();
        assert!(!bytes.is_empty());
        let sf = dir.join(format!("rce_su_{i}.s"));
        let cf = dir.join(format!("rce_su_{i}.c"));
        let bin = dir.join(format!("rce_su_{i}"));
        std::fs::write(&sf, format!(".globl _rce\n_rce:\n{asm}\n")).unwrap();
        std::fs::write(&cf, "#include <stdio.h>\nextern long rce(long,long,long);\nint main(){printf(\"%ld\\n\", rce(2,3,4));return 0;}\n").unwrap();
        let ok = std::process::Command::new("clang")
            .args([sf.to_str().unwrap(), cf.to_str().unwrap(), "-o", bin.to_str().unwrap()])
            .output().map(|o| o.status.success()).unwrap_or(false);
        if !ok { continue; }
        let out = std::process::Command::new(&bin).output().unwrap();
        let got: i128 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap_or(-999);
        assert_eq!(got, want, "su silicon: {s}");
        ran += 1;
    }
    assert!(ran > 0, "expected clang on the dev host");
}