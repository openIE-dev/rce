//! Optimizing tier 1 — a deterministic constant-folding / algebraic-identity pass over the
//! canonical Stmt, run before kernel lowering. Meaning-preserving by construction (folds only
//! closed integer subexpressions and identities); the replay gate and silicon cross-check remain
//! the admission/verification authority. Deeper tiers (CSE, DAG scheduling, register allocation)
//! are the next breadth.

use std::collections::BTreeMap;
use std::collections::HashMap;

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

/// Optimizing tier 4 — DAG-aware global register allocation (beyond trees). Hash-cons the
/// expression into a DAG so shared subexpressions are one node; a list schedule (children before
/// parents) plus last-use liveness gives the peak concurrent live values, and a linear-scan budget
/// K spills exactly max(0, peak-K). On shared DAGs this is strictly below the tree Ershov bound.
#[derive(Clone)]
enum DNode { Leaf, Un(usize), Bin(usize, usize) }

fn dag(e: &Expr) -> Vec<DNode> {
    fn build(e: &Expr, nodes: &mut Vec<DNode>, memo: &mut HashMap<String, usize>) -> usize {
        let k = crate::library::key(e);
        if let Some(&i) = memo.get(&k) { return i; }
        let node = match e {
            Expr::Bin(_, l, r, _) => {
                let a = build(l, nodes, memo);
                let b = build(r, nodes, memo);
                DNode::Bin(a, b)
            }
            Expr::Neg(a, _) => DNode::Un(build(a, nodes, memo)),
            _ => DNode::Leaf,
        };
        let i = nodes.len();
        nodes.push(node);
        memo.insert(k, i);
        i
    }
    let mut nodes = Vec::new();
    let mut memo = HashMap::new();
    build(e, &mut nodes, &mut memo);
    nodes
}

fn children(n: &DNode) -> Vec<usize> {
    match n {
        DNode::Leaf => vec![],
        DNode::Un(a) => vec![*a],
        DNode::Bin(a, b) => if a == b { vec![*a] } else { vec![*a, *b] },
    }
}

/// Peak concurrent live values under the list schedule (the global register demand).
pub fn dag_peak(e: &Expr) -> usize {
    let nodes = dag(e);
    let n = nodes.len();
    let mut last_use = vec![0usize; n];
    for (i, node) in nodes.iter().enumerate() {
        for c in children(node) { last_use[c] = last_use[c].max(i); }
    }
    let mut live = 0usize;
    let mut peak = 0usize;
    for (i, node) in nodes.iter().enumerate() {
        live += 1;
        peak = peak.max(live);
        for c in children(node) {
            if last_use[c] == i { live -= 1; }
        }
    }
    peak
}

/// Tree (Sethi-Ullman / Ershov) pressure, for comparison against the DAG bound.
pub fn tree_pressure(e: &Expr) -> usize {
    match e {
        Expr::Bin(op, l, r, _) if matches!(op.as_str(), "+" | "-" | "*") => {
            let a = tree_pressure(l);
            let b = tree_pressure(r);
            if a == b { a + 1 } else { a.max(b) }
        }
        Expr::Neg(a, _) => tree_pressure(a),
        _ => 1,
    }
}

/// Linear-scan spills for a register budget K on the DAG schedule.
pub fn linear_scan_spills(e: &Expr, k: usize) -> usize {
    dag_peak(e).saturating_sub(k)
}

fn ranges(e: &Expr) -> (Vec<DNode>, Vec<usize>) {
    let nodes = dag(e);
    let n = nodes.len();
    let mut last = vec![0usize; n];
    for (i, node) in nodes.iter().enumerate() {
        for c in children(node) { last[c] = last[c].max(i); }
    }
    (nodes, last)
}

/// Global graph-coloring allocation over the interference graph of DAG live ranges. Live ranges
/// on a linear schedule form an interval graph (perfect), so greedy-by-start coloring is optimal:
/// chromatic number = peak live. Returns spills for a K-color budget (nodes needing color >= K).
pub fn graph_color_spills(e: &Expr, k: usize) -> usize {
    let (nodes, last) = ranges(e);
    let mut end: Vec<usize> = Vec::new();
    let mut spills = 0;
    for i in 0..nodes.len() {
        let mut c = 0;
        while c < end.len() && end[c] >= i { c += 1; }
        if c == end.len() { end.push(0); }
        end[c] = last[i];
        if c >= k { spills += 1; }
    }
    spills
}

/// The chromatic number of the interference graph (= peak live for interval graphs).
pub fn chromatic(e: &Expr) -> usize {
    let (nodes, last) = ranges(e);
    let mut end: Vec<usize> = Vec::new();
    for i in 0..nodes.len() {
        let mut c = 0;
        while c < end.len() && end[c] >= i { c += 1; }
        if c == end.len() { end.push(0); }
        end[c] = last[i];
    }
    end.len()
}

/// Latency/height-priority list scheduler: repeatedly emit the ready node (all children scheduled)
/// with the greatest critical-path height, so long dependency chains start early. Returns a valid
/// topological order of the DAG.
pub fn list_schedule(e: &Expr) -> Vec<usize> {
    let nodes = dag(e);
    let n = nodes.len();
    let mut height = vec![0usize; n];
    for i in 0..n {
        height[i] = 1 + children(&nodes[i]).iter().map(|c| height[*c]).max().unwrap_or(0);
    }
    let mut done = vec![false; n];
    let mut order = Vec::new();
    for _ in 0..n {
        let mut best: Option<usize> = None;
        for i in 0..n {
            if !done[i] && children(&nodes[i]).iter().all(|c| done[*c]) {
                if best.map(|b| height[i] > height[b]).unwrap_or(true) { best = Some(i); }
            }
        }
        let i = best.expect("DAG has a cycle");
        done[i] = true;
        order.push(i);
    }
    order
}

/// Number of distinct DAG nodes (shared subexpressions counted once).
pub fn dag_size(e: &Expr) -> usize {
    dag(e).len()
}

/// Calibrated per-node latency from the Horowitz/Agner prior (costdata): mul=3, add/sub=1.
fn lat_op(op: &str) -> u32 {
    let t = crate::costdata::horowitz_table();
    let want = match op {
        "*" => crate::placement::Prim::Mul,
        _ => crate::placement::Prim::Add,
    };
    t.iter().find(|c| c.prim == want).map(|c| c.latency_cycles).unwrap_or(1)
}

fn dag_lat(e: &Expr) -> (Vec<DNode>, Vec<u32>) {
    fn build(e: &Expr, nodes: &mut Vec<DNode>, lat: &mut Vec<u32>, memo: &mut HashMap<String, usize>) -> usize {
        let k = crate::library::key(e);
        if let Some(&i) = memo.get(&k) { return i; }
        let (node, l) = match e {
            Expr::Bin(op, a, b, _) => {
                let x = build(a, nodes, lat, memo);
                let y = build(b, nodes, lat, memo);
                (DNode::Bin(x, y), lat_op(op))
            }
            Expr::Neg(a, _) => (DNode::Un(build(a, nodes, lat, memo)), 1),
            _ => (DNode::Leaf, 1),
        };
        let i = nodes.len();
        nodes.push(node);
        lat.push(l);
        memo.insert(k, i);
        i
    }
    let mut nodes = Vec::new();
    let mut lat = Vec::new();
    let mut memo = HashMap::new();
    build(e, &mut nodes, &mut lat, &mut memo);
    (nodes, lat)
}

/// Latency-aware (critical-path) list scheduler: priority = calibrated latency height, so long
/// mul chains start early. Returns a topological order.
pub fn latency_schedule(e: &Expr) -> Vec<usize> {
    let (nodes, lat) = dag_lat(e);
    let n = nodes.len();
    let mut h = vec![0u32; n];
    for i in 0..n {
        h[i] = lat[i] + children(&nodes[i]).iter().map(|c| h[*c]).max().unwrap_or(0);
    }
    let mut done = vec![false; n];
    let mut order = Vec::new();
    for _ in 0..n {
        let mut best: Option<usize> = None;
        for i in 0..n {
            if !done[i] && children(&nodes[i]).iter().all(|c| done[*c]) {
                if best.map(|b| h[i] > h[b]).unwrap_or(true) { best = Some(i); }
            }
        }
        let i = best.expect("DAG has a cycle");
        done[i] = true;
        order.push(i);
    }
    order
}

/// Single-issue makespan (cycles) of a schedule under calibrated latencies: one node issues per
/// cycle, a node starts no earlier than its cycle slot and all children's finishes.
pub fn schedule_makespan(e: &Expr, order: &[usize]) -> u32 {
    let (nodes, lat) = dag_lat(e);
    let mut finish = vec![0u32; nodes.len()];
    let mut makespan = 0u32;
    for (cycle, &i) in order.iter().enumerate() {
        let ready = children(&nodes[i]).iter().map(|c| finish[*c]).max().unwrap_or(0);
        let start = (cycle as u32).max(ready);
        finish[i] = start + lat[i];
        makespan = makespan.max(finish[i]);
    }
    makespan
}

/// Modulo-scheduling minimum initiation interval: max(resource bound ceil(uops/width), recurrence
/// bound). A loop-carried recurrence of distance 1 and latency L forces II >= L, so pipelining
/// cannot beat the recurrence — the honest bound on software pipelining.
pub fn modulo_mii(total_uops: usize, issue_width: usize, rec_bound: usize) -> usize {
    let res = (total_uops + issue_width - 1) / issue_width.max(1);
    res.max(rec_bound)
}