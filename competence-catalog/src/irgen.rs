//! Verification only: byte-driven IR generation for property tests and fuzzing, plus a
//! range-checked reference evaluator. Never part of the compile path.
//!
//! The generators read decisions from a byte string, so a property-test strategy or a fuzzer
//! input of any length maps to a program, and shrinking the bytes (shorter, smaller) shrinks the
//! program: an exhausted or zero byte always picks the simplest choice.
//!
//! The reference evaluator agrees with `program::eval_expr_env` / `program::eval_program` (it
//! applies their operators to the computed operand values) but also extends them to the
//! expression forms the code generator compiles and the interpreter does not evaluate (`Bool`,
//! `Not`, `If`), and it answers `None` whenever any intermediate value leaves `i32`: there, 32-bit
//! machine arithmetic and the unbounded interpreter legitimately differ.

use std::collections::BTreeMap;

use rce_spec_check::ast::Expr;

use crate::lut_emit::Stmt;
use crate::program::{eval_expr_env, Env};

/// A cursor over generator decisions. Past the end every decision reads as zero.
pub struct Bytes<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bytes<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Bytes { data, pos: 0 }
    }

    fn next(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    fn below(&mut self, n: u8) -> u8 {
        self.next() % n
    }
}

/// Every binary operator the code generator lowers.
pub const OPS: [&str; 13] = ["+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!=", "&&", "||"];
/// Constants outside MOVZ/MOVN reach (they take a MOVZ+MOVK pair on ARM64).
const WIDE: [i128; 6] = [65536, -65537, 123_456, -70_000, 100_000, -1_000_000];

fn bx(e: Expr) -> Box<Expr> {
    Box::new(e)
}

/// An expression over `names` with at most `depth` operator levels. `rich` adds the forms the
/// interpreter cannot evaluate but the code generator compiles (`Bool`, `Not`, `If`) and wide
/// constants.
pub fn expr(b: &mut Bytes, names: &[&str], depth: u32, rich: bool) -> Expr {
    let kind = if depth == 0 { 0 } else { b.below(10) };
    match kind {
        5 | 6 => {
            let op = OPS[b.below(5) as usize];
            Expr::Bin(op.into(), bx(expr(b, names, depth - 1, rich)), bx(expr(b, names, depth - 1, rich)), 0)
        }
        7 => {
            let op = OPS[5 + b.below(8) as usize];
            Expr::Bin(op.into(), bx(expr(b, names, depth - 1, rich)), bx(expr(b, names, depth - 1, rich)), 0)
        }
        8 => Expr::Neg(bx(expr(b, names, depth - 1, rich)), 0),
        9 if rich => match b.below(3) {
            0 => Expr::Not(bx(expr(b, names, depth - 1, rich)), 0),
            1 => Expr::Bool(b.below(2) == 1, 0),
            _ => Expr::If(
                bx(expr(b, names, depth - 1, rich)),
                bx(expr(b, names, depth - 1, rich)),
                bx(expr(b, names, depth - 1, rich)),
                0,
            ),
        },
        _ => {
            let pick = b.next();
            match pick % 8 {
                0..=3 if !names.is_empty() => Expr::Name(names[(pick / 8) as usize % names.len()].into(), 0),
                7 if rich => Expr::Int(WIDE[(pick / 8) as usize % WIDE.len()], 0),
                _ => Expr::Int((pick / 8 % 19) as i128 - 9, 0),
            }
        }
    }
}

fn name(n: &str) -> Expr {
    Expr::Name(n.into(), 0)
}

/// A kernel program over a, b, c: lets, local functions (one to eight params, so stack-passed
/// arguments occur; captured outer names; calls to earlier functions with arbitrary argument
/// expressions, permutations included), calls, assignments, bounded `for` loops, `if`, and a
/// final return. Loops are bounded and functions only call earlier ones, so every program
/// terminates.
pub fn program(b: &mut Bytes) -> Stmt {
    let mut items = Vec::new();
    let mut vars: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    for i in 0..b.below(3) {
        let e = expr(b, &refs(&vars), 2, false);
        let v = format!("v{i}");
        items.push(Stmt::Let(v.clone(), e));
        vars.push(v);
    }
    let mut fns: Vec<(String, usize)> = Vec::new();
    for i in 0..b.below(4) {
        let arity = 1 + b.below(8) as usize;
        let params: Vec<String> = (0..arity).map(|k| format!("p{i}_{k}")).collect();
        let mut scope = params.clone();
        if b.below(2) == 1 {
            scope.extend(vars.iter().cloned()); // captured outer names (lambda-lifted)
        }
        let mut body = Vec::new();
        let l0 = format!("l{i}_0");
        body.push(Stmt::Let(l0.clone(), expr(b, &refs(&scope), 2, false)));
        scope.push(l0);
        if b.below(2) == 1 {
            let c = expr(b, &refs(&scope), 1, false);
            let r = expr(b, &refs(&scope), 2, false);
            body.push(Stmt::If(c, Box::new(Stmt::Return(r)), Box::new(Stmt::Seq(Vec::new()))));
        }
        if !fns.is_empty() && b.below(2) == 1 {
            let (g, n) = fns[b.below(fns.len() as u8) as usize].clone();
            let args = (0..n).map(|_| expr(b, &refs(&scope), 1, false)).collect();
            let l1 = format!("l{i}_1");
            body.push(Stmt::LetCall(l1.clone(), g, args));
            scope.push(l1);
        }
        body.push(Stmt::Return(expr(b, &refs(&scope), 2, false)));
        let f = format!("f{i}");
        items.push(Stmt::LetFn(f.clone(), params, Box::new(Stmt::Seq(body))));
        fns.push((f, arity));
    }
    let mut fresh = 0;
    for _ in 0..1 + b.below(4) {
        match b.below(5) {
            0 | 1 if !fns.is_empty() => {
                let (g, n) = fns[b.below(fns.len() as u8) as usize].clone();
                let args = (0..n).map(|_| expr(b, &refs(&vars), 1, false)).collect();
                if b.below(4) == 0 {
                    items.push(Stmt::Call(g, args));
                } else {
                    let r = format!("r{fresh}");
                    fresh += 1;
                    items.push(Stmt::LetCall(r.clone(), g, args));
                    vars.push(r);
                }
            }
            2 => {
                let v = vars[b.below(vars.len() as u8) as usize].clone();
                items.push(Stmt::Assign(v, expr(b, &refs(&vars), 2, false)));
            }
            3 => {
                let acc = vars[b.below(vars.len() as u8) as usize].clone();
                let it = format!("it{fresh}");
                fresh += 1;
                let mut inner = refs(&vars);
                inner.push(&it);
                let step = expr(b, &inner, 1, false);
                let hi = Expr::Int(b.below(4) as i128, 0);
                let upd = Stmt::Assign(acc.clone(), Expr::Bin("+".into(), bx(name(&acc)), bx(step), 0));
                items.push(Stmt::For(it, Expr::Int(0, 0), hi, Box::new(Stmt::Seq(vec![upd]))));
            }
            _ => {
                let v = vars[b.below(vars.len() as u8) as usize].clone();
                let c = expr(b, &refs(&vars), 1, false);
                let t = Stmt::Assign(v.clone(), expr(b, &refs(&vars), 1, false));
                let f = Stmt::Assign(v, expr(b, &refs(&vars), 1, false));
                items.push(Stmt::If(c, Box::new(t), Box::new(f)));
            }
        }
    }
    items.push(Stmt::Return(expr(b, &refs(&vars), 2, false)));
    Stmt::Seq(items)
}

fn refs(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

fn in_i32(v: i128) -> Option<i128> {
    (i32::MIN as i128..=i32::MAX as i128).contains(&v).then_some(v)
}

/// The value of `e` under `env`, or `None` when it is undefined or any intermediate leaves
/// `i32`. Operators are the interpreter's (`eval_expr_env` applied to the operand values).
pub fn eval_expr_checked(e: &Expr, env: &Env) -> Option<i128> {
    use Expr::{Bin, Bool, If, Int, Name, Neg, Not};
    let lit = |v: i128| Int(v, 0);
    let v = match e {
        Int(n, _) => *n,
        Bool(b, _) => *b as i128,
        Name(n, _) => *env.get(n)?,
        Neg(a, _) => eval_expr_env(&Neg(bx(lit(eval_expr_checked(a, env)?)), 0), env)?,
        Not(a, _) => (eval_expr_checked(a, env)? == 0) as i128,
        If(c, t, f, _) => {
            if eval_expr_checked(c, env)? != 0 { eval_expr_checked(t, env)? } else { eval_expr_checked(f, env)? }
        }
        Bin(op, l, r, _) => {
            let x = eval_expr_checked(l, env)?;
            let y = eval_expr_checked(r, env)?;
            eval_expr_env(&Bin(op.clone(), bx(lit(x)), bx(lit(y)), 0), env)?
        }
        _ => return None,
    };
    in_i32(v)
}

enum Flow {
    Next,
    Ret(i128),
}

type Fns<'s> = BTreeMap<&'s str, (&'s [String], &'s Stmt)>;

fn exec<'s>(s: &'s Stmt, env: &mut Env, fns: &mut Fns<'s>, depth: u32) -> Option<Flow> {
    if depth > 64 {
        return None;
    }
    match s {
        Stmt::Let(n, e) | Stmt::Assign(n, e) => {
            let v = eval_expr_checked(e, env)?;
            env.insert(n.clone(), v);
        }
        Stmt::Return(e) => return Some(Flow::Ret(eval_expr_checked(e, env)?)),
        Stmt::If(c, t, f) => {
            let branch = if eval_expr_checked(c, env)? != 0 { t } else { f };
            return exec(branch, env, fns, depth);
        }
        Stmt::For(n, lo, hi, body) => {
            let (lo, hi) = (eval_expr_checked(lo, env)?, eval_expr_checked(hi, env)?);
            for i in lo..hi {
                env.insert(n.clone(), i);
                if let Flow::Ret(v) = exec(body, env, fns, depth)? {
                    return Some(Flow::Ret(v));
                }
            }
        }
        Stmt::LetFn(n, params, body) => {
            fns.insert(n.as_str(), (params.as_slice(), body.as_ref()));
        }
        Stmt::Call(f, args) | Stmt::LetCall(_, f, args) => {
            let &(params, body) = fns.get(f.as_str())?;
            let mut callee = env.clone();
            for (p, a) in params.iter().zip(args) {
                let v = eval_expr_checked(a, env)?;
                callee.insert(p.clone(), v);
            }
            let Flow::Ret(v) = exec(body, &mut callee, &mut fns.clone(), depth + 1)? else { return None };
            if let Stmt::LetCall(n, ..) = s {
                env.insert(n.clone(), v);
            }
        }
        Stmt::Seq(v) => {
            for x in v {
                if let Flow::Ret(r) = exec(x, env, fns, depth)? {
                    return Some(Flow::Ret(r));
                }
            }
        }
        _ => return None,
    }
    Some(Flow::Next)
}

/// The value `program` returns for parameters `abc`, or `None` when it does not return, is
/// undefined, or any intermediate leaves `i32`.
pub fn eval_program_checked(program: &Stmt, abc: [i128; 3]) -> Option<i128> {
    let mut env = Env::new();
    for (n, v) in ["a", "b", "c"].into_iter().zip(abc) {
        env.insert(n.into(), v);
    }
    match exec(program, &mut env, &mut Fns::new(), 0)? {
        Flow::Ret(v) => Some(v),
        Flow::Next => None,
    }
}

/// Program source for a generated program (diagnostics; the kernel test syntax).
pub fn render(s: &Stmt) -> String {
    let mut out = String::new();
    render_into(s, &mut out);
    out
}

fn render_into(s: &Stmt, out: &mut String) {
    use crate::canonical::emit;
    let list = |args: &[Expr]| args.iter().map(emit).collect::<Vec<_>>().join(", ");
    match s {
        Stmt::Let(n, e) => out.push_str(&format!("let {n} = {}; ", emit(e))),
        Stmt::Assign(n, e) => out.push_str(&format!("{n} = {}; ", emit(e))),
        Stmt::Return(e) => out.push_str(&format!("return {}; ", emit(e))),
        Stmt::If(c, t, f) => {
            out.push_str(&format!("if {} {{ ", emit(c)));
            render_into(t, out);
            out.push_str("} else { ");
            render_into(f, out);
            out.push_str("} ");
        }
        Stmt::For(n, lo, hi, b) => {
            out.push_str(&format!("for {n} in {}..{} {{ ", emit(lo), emit(hi)));
            render_into(b, out);
            out.push_str("} ");
        }
        Stmt::LetFn(n, ps, b) => {
            out.push_str(&format!("fn {n}({}) {{ ", ps.join(", ")));
            render_into(b, out);
            out.push_str("} ");
        }
        Stmt::Call(f, args) => out.push_str(&format!("{f}({}); ", list(args))),
        Stmt::LetCall(n, f, args) => out.push_str(&format!("let {n} = {f}({}); ", list(args))),
        Stmt::Seq(v) => v.iter().for_each(|x| render_into(x, out)),
        _ => out.push_str("<stmt> "),
    }
}

/// The code-generator properties the `codegen` fuzz target checks, for one input: the bytes
/// decode to probe values, a rich expression and a kernel program; compiling either for any
/// target must succeed (an expression may be refused only for a folded constant the target
/// cannot hold), the output must assemble with our own assembler, and the RV64 build must agree
/// with the range-checked reference wherever that is defined. `Err` describes the violation.
pub fn check_codegen(data: &[u8]) -> Result<(), String> {
    use crate::compiler::{compile, Arch, Target};
    use crate::riscv::{assemble_riscv, run};
    let (head, rest) = data.split_at(data.len().min(3));
    let abc: [i64; 3] = [0, 1, 2].map(|i| head.get(i).map_or(1, |&b| (b as i8 as i64) % 16));
    let mut env = Env::new();
    for (n, v) in ["a", "b", "c"].into_iter().zip(abc) {
        env.insert(n.into(), v as i128);
    }
    let mut bytes = Bytes::new(rest);
    let e = expr(&mut bytes, &["a", "b", "c"], 8, true);
    let p = program(&mut bytes);
    let want_e = eval_expr_checked(&e, &env);
    let want_p = eval_program_checked(&p, abc.map(i128::from));
    let assembles = |arch: Arch, asm: &str| match arch {
        Arch::Arm64 => crate::assembler::assemble(asm).map(drop),
        Arch::X86 => crate::assembler::assemble_x86(asm).map(drop),
        Arch::RiscV => assemble_riscv(asm).map(drop),
    };
    let shown = crate::canonical::emit(&e);
    for (arch, has_fma) in [(Arch::Arm64, true), (Arch::Arm64, false), (Arch::X86, false), (Arch::RiscV, false)] {
        let t = Target { arch, has_fma };
        match compile(&e, &t) {
            Ok(asm) => {
                assembles(arch, &asm).map_err(|m| format!("{arch:?} output of {shown} does not assemble: {m}\n{asm}"))?;
                if let (Arch::RiscV, Some(w)) = (arch, want_e) {
                    let got = run(&assemble_riscv(&asm)?, abc);
                    if got != Ok(w as i64) {
                        return Err(format!("RV64 {shown} at {abc:?}: got {got:?}, reference {w}\n{asm}"));
                    }
                }
            }
            Err(m) if m.contains("does not fit") => {}
            Err(m) => return Err(format!("{shown} refused on {arch:?}: {m}")),
        }
        let asm = compile_stmt_checked(&p, &t)?;
        assembles(arch, &asm).map_err(|m| format!("{arch:?} output of {} does not assemble: {m}\n{asm}", render(&p)))?;
        if let (Arch::RiscV, Some(w)) = (arch, want_p) {
            let got = run(&assemble_riscv(&asm)?, abc);
            if got != Ok(w as i64) {
                return Err(format!("RV64 {} at {abc:?}: got {got:?}, reference {w}\n{asm}", render(&p)));
            }
        }
    }
    Ok(())
}

fn compile_stmt_checked(p: &Stmt, t: &crate::compiler::Target) -> Result<String, String> {
    crate::kernel::compile_stmt(p, t).map_err(|m| format!("{} refused on {:?}: {m}", render(p), t.arch))
}
