//! Optimizing tier 1 — a deterministic constant-folding / algebraic-identity pass over the
//! canonical Stmt, run before kernel lowering. Meaning-preserving by construction (folds only
//! closed integer subexpressions and identities); the replay gate and silicon cross-check remain
//! the admission/verification authority. Deeper tiers (CSE, DAG scheduling, register allocation)
//! are the next breadth.

use std::collections::BTreeMap;

use rce_spec_check::ast::Expr;

use crate::lut_emit::Stmt;

/// Fold closed integer arithmetic and identities; recurse structurally otherwise.
pub fn fold_expr(e: &Expr) -> Expr {
    use Expr::*;
    match e {
        Bin(op, l, r, sp) => {
            let l = fold_expr(l);
            let r = fold_expr(r);
            if let (Int(a, _), Int(b, _)) = (&l, &r) {
                let v = match op.as_str() {
                    "+" => a.checked_add(*b),
                    "-" => a.checked_sub(*b),
                    "*" => a.checked_mul(*b),
                    "/" => if *b != 0 { a.checked_div(*b) } else { Option::None },
                    "%" => if *b != 0 { a.checked_rem(*b) } else { Option::None },
                    "==" => Some((*a == *b) as i128),
                    "!=" => Some((*a != *b) as i128),
                    "<" => Some((*a < *b) as i128),
                    ">" => Some((*a > *b) as i128),
                    "<=" => Some((*a <= *b) as i128),
                    ">=" => Some((*a >= *b) as i128),
                    _ => Option::None,
                };
                if let Some(v) = v { return Int(v, *sp); }
            }
            match op.as_str() {
                "+" | "-" if matches!(r, Int(0, _)) => return l,
                "*" if matches!(r, Int(1, _)) => return l,
                "*" if matches!(l, Int(1, _)) => return r,
                "*" if matches!(r, Int(0, _)) || matches!(l, Int(0, _)) => return Int(0, *sp),
                "/" if matches!(r, Int(1, _)) => return l,
                _ => {}
            }
            Bin(op.clone(), Box::new(l), Box::new(r), *sp)
        }
        Neg(a, sp) => {
            let a = fold_expr(a);
            if let Int(v, _) = a {
                if let Some(n) = v.checked_neg() { return Int(n, *sp); }
            }
            Neg(Box::new(a), *sp)
        }
        Not(a, sp) => {
            let a = fold_expr(a);
            if let Int(v, _) = a { return Int((v == 0) as i128, *sp); }
            Not(Box::new(a), *sp)
        }
        If(c, th, el, sp) => {
            let c = fold_expr(c);
            if let Int(v, _) = c {
                return if v != 0 { fold_expr(th) } else { fold_expr(el) };
            }
            If(Box::new(c), Box::new(fold_expr(th)), Box::new(fold_expr(el)), *sp)
        }
        other => other.clone(),
    }
}

/// Fold every expression in a statement, recursing through all control flow and fn bodies.
pub fn fold_stmt(s: &Stmt) -> Stmt {
    match s {
        Stmt::Let(n, e) => Stmt::Let(n.clone(), fold_expr(e)),
        Stmt::Assign(n, e) => Stmt::Assign(n.clone(), fold_expr(e)),
        Stmt::Return(e) => Stmt::Return(fold_expr(e)),
        Stmt::If(c, t, e) => Stmt::If(fold_expr(c), Box::new(fold_stmt(t)), Box::new(fold_stmt(e))),
        Stmt::While(c, b) => Stmt::While(fold_expr(c), Box::new(fold_stmt(b))),
        Stmt::For(n, lo, hi, b) => Stmt::For(n.clone(), fold_expr(lo), fold_expr(hi), Box::new(fold_stmt(b))),
        Stmt::Match(sc, arms) => Stmt::Match(
            fold_expr(sc),
            arms.iter().map(|(p, b)| (p.clone(), Box::new(fold_stmt(b)))).collect(),
        ),
        Stmt::LetFn(n, p, b) => Stmt::LetFn(n.clone(), p.clone(), Box::new(fold_stmt(b))),
        Stmt::AsyncFn(n, p, b) => Stmt::AsyncFn(n.clone(), p.clone(), Box::new(fold_stmt(b))),
        Stmt::Call(f, a) => Stmt::Call(f.clone(), a.iter().map(fold_expr).collect()),
        Stmt::LetCall(n, f, a) => Stmt::LetCall(n.clone(), f.clone(), a.iter().map(fold_expr).collect()),
        Stmt::Await(b) => Stmt::Await(Box::new(fold_stmt(b))),
        Stmt::Seq(v) => Stmt::Seq(v.iter().map(fold_stmt).collect()),
        other => other.clone(),
    }
}

/// Optimizing tier 2 — local common-subexpression elimination over straight-line let sequences.
/// A let whose (folded) expression was already computed since the last side effect reuses the
/// earlier binding. The seen-table is reset at any assign/call/control flow so a value is never
/// reused across a possible mutation. Meaning-preserving; the replay gate remains the authority.
pub fn cse_stmt(s: &Stmt) -> Stmt {
    match s {
        Stmt::Seq(v) => {
            let mut seen: BTreeMap<String, String> = BTreeMap::new();
            let mut out = Vec::new();
            for st in v {
                match st {
                    Stmt::Let(n, e) => {
                        let key = format!("{:?}", e);
                        if let Some(prev) = seen.get(&key) {
                            out.push(Stmt::Let(n.clone(), Expr::Name(prev.clone(), 0)));
                        } else {
                            seen.insert(key, n.clone());
                            out.push(Stmt::Let(n.clone(), e.clone()));
                        }
                    }
                    Stmt::Assign(..) | Stmt::Call(..) | Stmt::LetCall(..) | Stmt::If(..)
                    | Stmt::While(..) | Stmt::For(..) | Stmt::Match(..) | Stmt::Await(..) => {
                        seen.clear();
                        out.push(cse_stmt(st));
                    }
                    other => out.push(cse_stmt(other)),
                }
            }
            Stmt::Seq(out)
        }
        Stmt::If(c, t, e) => Stmt::If(c.clone(), Box::new(cse_stmt(t)), Box::new(cse_stmt(e))),
        Stmt::While(c, b) => Stmt::While(c.clone(), Box::new(cse_stmt(b))),
        Stmt::For(n, lo, hi, b) => Stmt::For(n.clone(), lo.clone(), hi.clone(), Box::new(cse_stmt(b))),
        Stmt::LetFn(n, p, b) => Stmt::LetFn(n.clone(), p.clone(), Box::new(cse_stmt(b))),
        Stmt::AsyncFn(n, p, b) => Stmt::AsyncFn(n.clone(), p.clone(), Box::new(cse_stmt(b))),
        Stmt::Match(sc, arms) => Stmt::Match(sc.clone(), arms.iter().map(|(p, b)| (p.clone(), Box::new(cse_stmt(b)))).collect()),
        Stmt::Await(b) => Stmt::Await(Box::new(cse_stmt(b))),
        other => other.clone(),
    }
}