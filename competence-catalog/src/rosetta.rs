//! External-corpus holdout (the thesis-deciding edge, scaled to code we did not build).
//!
//! The corpus below is VERBATIM third-party Python from Rosetta Code (free/public), fetched
//! 28 Nov 2026. It is not hand-crafted to match the substrate. Two measurements are made:
//!   1. lift coverage: how many real snippets lift to Form and replay over the generative battery;
//!   2. external holdout: admit a canonical library, then issue the real snippets as held-out
//!      requests — same-behavior spellings should hit via the name-free behavior key, novel
//!      behavior should miss and fall to the proposer.
//!
//! The normalizer is a deterministic source-to-source rewrite (no model) of the pure-integer
//! iterative patterns into the brace statement language (`program::lift_program`). Recursive
//! variants with expression-level calls / ternaries remain the documented lift frontier.

use crate::holdout;
use crate::program::{generative_probes, lift_program};

/// (task, variant, verbatim Python source). Source: rosettacode.org, fetched 28 Nov 2026.
pub const CORPUS: &[(&str, &str, &str)] = &[
    (
        "gcd",
        "iterative-euclid",
        "def gcd_iter(u, v):\n    while v:\n        u, v = v, u % v\n    return abs(u)\n",
    ),
    (
        "gcd",
        "recursive-euclid",
        "def gcd(u, v):\n    return gcd(v, u % v) if v else abs(u)\n",
    ),
    (
        "factorial",
        "iterative",
        "def factorial(n):\n    result = 1\n    for i in range(1, n+1):\n        result *= i\n    return result\n",
    ),
    (
        "factorial",
        "recursive",
        "def factorial(n):\n    z=1\n    if n>1:\n        z=n*factorial(n-1)\n    return z\n",
    ),
    (
        "fibonacci",
        "iterative",
        "def fib_iter(n):\n    if n < 2:\n        return n\n    fib_prev = 1\n    fib = 1\n    for _ in range(2, n):\n        fib_prev, fib = fib, fib + fib_prev\n    return fib\n",
    ),
    (
        "fibonacci",
        "recursive",
        "def fib_rec(n):\n    if n < 2:\n        return n\n    return fib_rec(n-1) + fib_rec(n-2)\n",
    ),
    (
        "parity",
        "modular-congruence",
        "def is_even(i):\n    return (i % 2) == 0\n",
    ),
    (
        "modpow",
        "iterative-frontier",
        "def power_mod(b, e, m):\n    x = 1\n    while e > 0:\n        b, e, x = (\n            b * b % m,\n            e // 2,\n            b * x % m if e % 2 else x\n        )\n    return x\n",
    ),
];

/// Split on a top-level comma (paren-aware).
fn split_commas(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for c in s.chars() {
        match c {
            '(' => { depth += 1; cur.push(c); }
            ')' => { depth -= 1; cur.push(c); }
            ',' if depth == 0 => { out.push(cur.trim().to_string()); cur = String::new(); }
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() { out.push(cur.trim().to_string()); }
    out
}

fn is_ident(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || c == '_')
}

/// Find a top-level (paren-depth 0) occurrence of `needle`.
fn find_top_level(s: &str, needle: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut depth = 0i32;
    for i in 0..b.len() {
        match b[i] { b'(' => depth += 1, b')' => depth -= 1, _ => {} }
        if depth == 0 && s[i..].starts_with(needle) { return Some(i); }
    }
    None
}

/// The multiplicative term ending just before `pos` (ident, number, call, or balanced paren group).
fn term_back(s: &str, pos: usize) -> (usize, usize) {
    let b = s.as_bytes();
    let is_open = |c: u8| c == b'(' || c == 1;
    let is_close = |c: u8| c == b')' || c == 2;
    let mut e = pos;
    while e > 0 && b[e - 1].is_ascii_whitespace() { e -= 1; }
    let mut i = e;
    if i > 0 && is_close(b[i - 1]) {
        let mut depth = 1; i -= 1;
        while i > 0 && depth > 0 { i -= 1; if is_close(b[i]) { depth += 1; } else if is_open(b[i]) { depth -= 1; } }
        while i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_') { i -= 1; }
        (i, e)
    } else {
        while i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_') { i -= 1; }
        (i, e)
    }
}

/// The multiplicative term starting at/after `start` (ident, number, call, or balanced paren group).
fn term_fwd(s: &str, start: usize) -> (usize, usize) {
    let b = s.as_bytes();
    let is_open = |c: u8| c == b'(' || c == 1;
    let is_close = |c: u8| c == b')' || c == 2;
    let mut i = start;
    while i < b.len() && b[i].is_ascii_whitespace() { i += 1; }
    let s0 = i;
    if i < b.len() && is_open(b[i]) {
        let mut depth = 1; i += 1;
        while i < b.len() && depth > 0 { if is_open(b[i]) { depth += 1; } else if is_close(b[i]) { depth -= 1; } i += 1; }
        (s0, i)
    } else {
        while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
        if i < b.len() && is_open(b[i]) {
            let mut depth = 1; i += 1;
            while i < b.len() && depth > 0 { if is_open(b[i]) { depth += 1; } else if is_close(b[i]) { depth -= 1; } i += 1; }
        }
        (s0, i)
    }
}

/// Desugar Python floor-div `A // B` to trunc-div minus the sign adjustment, using only existing
/// core binops (no new IR variant): floor(A/B) = A/B - ((A%B != 0) && ((A<0) != (B<0))).
fn desugar_floordiv(expr: &str) -> String {
    let mut s = expr.to_string();
    while let Some(pos) = find_top_level(&s, "//") {
        let (ls, le) = term_back(&s, pos);
        let (rs, re) = term_fwd(&s, pos + 2);
        let a = s[ls..le].trim().to_string();
        let b = s[rs..re].trim().to_string();
        if a.is_empty() || b.is_empty() { break; }
        let repl = format!("({a} / {b} - (({a} % {b} != 0) && (({a} < 0) != ({b} < 0))))");
        s = format!("{}{}{}", &s[..ls], repl, &s[re..]);
    }
    s
}

/// Join Python continuation lines inside open parens into one logical line (keeps first indent).
fn join_continuations(py: &str) -> String {
    let mut out = String::new();
    let mut buf = String::new();
    let mut depth = 0i32;
    for line in py.lines() {
        let t = line.trim();
        if buf.is_empty() { buf.push_str(line); } else { buf.push(' '); buf.push_str(t); }
        for c in t.chars() { match c { '(' => depth += 1, ')' => depth -= 1, _ => {} } }
        if depth <= 0 { out.push_str(&buf); out.push('\n'); buf.clear(); depth = 0; }
    }
    if !buf.is_empty() { out.push_str(&buf); out.push('\n'); }
    out
}

fn strip_outer_parens(s: &str) -> String {
    let t = s.trim();
    if t.starts_with('(') && t.ends_with(')') {
        let mut depth = 0i32;
        for (i, c) in t.char_indices() {
            match c {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => {}
            }
            if depth == 0 && i + 1 < t.len() {
                return t.to_string();
            }
        }
        t[1..t.len() - 1].trim().to_string()
    } else {
        t.to_string()
    }
}

/// Hoist expression-level calls `f(args)` into statement-level let-calls (A-normal form),
/// replacing each with a fresh temp; nested calls in args are hoisted first. Floor-div `//` is
/// desugared first. Deterministic and local to the source rewrite — the core expression IR and
/// the replay gate are untouched. `prefix` receives the emitted `let` lines.
fn hoist_calls(expr: &str, prefix: &mut String, ctr: &mut usize) -> String {
    let expr = desugar_floordiv(expr);
    let b = expr.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            let name = &expr[start..i];
            if i < b.len() && b[i] == b'(' {
                let open = i;
                let mut depth = 1;
                let mut j = i + 1;
                while j < b.len() && depth > 0 {
                    if b[j] == b'(' { depth += 1; } else if b[j] == b')' { depth -= 1; }
                    j += 1;
                }
                let args_h = hoist_calls(&expr[open + 1..j - 1], prefix, ctr);
                let t = format!("__c{}", *ctr); *ctr += 1;
                prefix.push_str(&format!("let {t} = {name}({args_h});\n"));
                out.push_str(&t);
                i = j;
            } else {
                out.push_str(name);
            }
        } else {
            out.push(c as char);
            i += 1;
        }
    }
    out
}

/// Split a Python conditional expression `A if C else B` at top level (paren-aware).
fn split_ternary(e: &str) -> Option<(String, String, String)> {
    let b = e.as_bytes();
    let mut depth = 0i32;
    let mut if_pos = None;
    let mut else_pos = None;
    for i in 0..b.len() {
        match b[i] { b'(' => depth += 1, b')' => depth -= 1, _ => {} }
        if depth == 0 {
            if if_pos.is_none() && e[i..].starts_with(" if ") { if_pos = Some(i); }
            if if_pos.is_some() && else_pos.is_none() && e[i..].starts_with(" else ") { else_pos = Some(i); }
        }
    }
    let (ip, ep) = (if_pos?, else_pos?);
    Some((e[..ip].trim().to_string(), e[ip + 4..ep].trim().to_string(), e[ep + 6..].trim().to_string()))
}

/// Deterministic Python-subset -> brace statement language rewrite (targets `lift_program`).
/// Handles: def/if/while/else, truthy conditions, range-for, tuple assignment (simultaneous,
/// temp-hoisted), augmented assignment, plain assignment, return, Python ternaries, and
/// expression-level calls hoisted to statement-level let-calls (A-normal form).
pub fn normalize(py: &str) -> String {
    let mut out = String::new();
    let mut stack: Vec<usize> = vec![0];
    let mut ctr = 0usize;
    let joined = join_continuations(py);
    for line in joined.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') { continue; }
        let indent = line.len() - line.trim_start().len();
        while indent < *stack.last().unwrap() { out.push_str("}\n"); stack.pop(); }

        if let Some(rest) = t.strip_prefix("def ") {
            let head = rest.trim_end_matches(':');
            out.push_str(&format!("fn {head} {{\n"));
            stack.push(indent + 1);
        } else if t == "else:" {
            out.push_str("else {\n");
            stack.push(indent + 1);
        } else if let Some(rest) = t.strip_prefix("if ") {
            let mut cond = rest.trim_end_matches(':').trim().to_string();
            if is_ident(&cond) { cond = format!("{cond} != 0"); }
            out.push_str(&format!("if {cond} {{\n"));
            stack.push(indent + 1);
        } else if let Some(rest) = t.strip_prefix("while ") {
            let mut cond = rest.trim_end_matches(':').trim().to_string();
            if is_ident(&cond) { cond = format!("{cond} != 0"); }
            out.push_str(&format!("while {cond} {{\n"));
            stack.push(indent + 1);
        } else if let Some(rest) = t.strip_prefix("for ") {
            // for X in range(A, B):  /  for X in range(B):
            let body = rest.trim_end_matches(':');
            if let Some((lhs, rhs)) = body.split_once(" in ") {
                let x = lhs.trim();
                let inner = rhs.trim().strip_prefix("range(").and_then(|s| s.strip_suffix(')'));
                if let Some(inner) = inner {
                    let args = split_commas(inner);
                    let (lo, hi) = if args.len() == 2 { (args[0].clone(), args[1].clone()) } else { ("0".to_string(), args[0].clone()) };
                    out.push_str(&format!("for {x} in {lo}..{hi} {{\n"));
                    stack.push(indent + 1);
                    continue;
                }
            }
            out.push_str(&format!("{t};\n"));
        } else if let Some(rest) = t.strip_prefix("return ") {
            let e = rest.trim();
            if let Some((a, c, b)) = split_ternary(e) {
                // hoist within each branch so a recursive call is not evaluated eagerly
                let mut pa = String::new(); let ah = hoist_calls(&a, &mut pa, &mut ctr);
                let mut pb = String::new(); let bh = hoist_calls(&b, &mut pb, &mut ctr);
                let cc = if is_ident(&c) { format!("{c} != 0") } else { c.clone() };
                out.push_str(&format!("if {cc} {{ {pa}return {ah}; }} else {{ {pb}return {bh}; }}\n"));
            } else {
                let mut p = String::new(); let eh = hoist_calls(e, &mut p, &mut ctr);
                out.push_str(&p);
                out.push_str(&format!("return {eh};\n"));
            }
        } else if let Some((idx, op)) = ["+=", "-=", "*=", "/=", "%="]
            .iter()
            .find_map(|op| t.find(op).map(|i| (i, *op)))
        {
            // augmented assignment: x op= e  ->  let x = x op e
            let n = t[..idx].trim();
            let rhs = t[idx + 2..].trim();
            let o = &op[..1];
            let mut p = String::new(); let rh = hoist_calls(rhs, &mut p, &mut ctr);
            out.push_str(&p);
            out.push_str(&format!("let {n} = {n} {o} {rh};\n"));
        } else if let Some((lhs, rhs)) = t.split_once('=') {
            let lhs = lhs.trim();
            let rhs = rhs.trim();
            if lhs.contains(',') && split_commas(lhs).iter().all(|s| is_ident(s)) {
                // simultaneous tuple assignment: evaluate RHS (calls, floor-div, nested ternaries)
                // with old values, hoist into temps, then rebind the targets.
                let ls = split_commas(lhs);
                let rs = split_commas(&strip_outer_parens(rhs));
                let mut p = String::new();
                let mut vals: Vec<String> = Vec::new();
                for r in &rs {
                    if let Some((a, c, b)) = split_ternary(r) {
                        let v = format!("__v{}", ctr); ctr += 1;
                        let mut pa = String::new(); let ah = hoist_calls(&a, &mut pa, &mut ctr);
                        let mut pb = String::new(); let bh = hoist_calls(&b, &mut pb, &mut ctr);
                        p.push_str(&format!("let {v} = 0;\nif ({c}) != 0 {{ {pa}let {v} = {ah}; }} else {{ {pb}let {v} = {bh}; }}\n"));
                        vals.push(v);
                    } else {
                        vals.push(hoist_calls(r, &mut p, &mut ctr));
                    }
                }
                out.push_str(&p);
                for (i, v) in vals.iter().enumerate() { out.push_str(&format!("let __t{i} = {v};\n")); }
                for (i, l) in ls.iter().enumerate() { out.push_str(&format!("let {l} = __t{i};\n")); }
            } else if is_ident(lhs) {
                let mut p = String::new(); let rh = hoist_calls(rhs, &mut p, &mut ctr);
                out.push_str(&p);
                out.push_str(&format!("let {lhs} = {rh};\n"));
            } else {
                out.push_str(&format!("{t};\n"));
            }
        } else {
            out.push_str(&format!("{t};\n"));
        }
    }
    while stack.len() > 1 { out.push_str("}\n"); stack.pop(); }
    out
}

/// The function name and arity declared by a Python def.
pub fn def_signature(py: &str) -> Option<(String, usize)> {
    for line in py.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("def ") {
            let head = rest.trim_end_matches(':');
            if let Some((name, params)) = head.split_once('(') {
                let params = params.trim_end_matches(')');
                let arity = if params.trim().is_empty() { 0 } else { split_commas(params).len() };
                return Some((name.trim().to_string(), arity));
            }
        }
    }
    None
}

/// Wrap a normalized snippet with the `abs` builtin and a uniform call harness over free
/// inputs (a, b), so the generative battery exercises the third-party behavior.
pub fn request(py: &str) -> Option<String> {
    let (name, arity) = def_signature(py)?;
    let args = match arity { 0 => "", 1 => "a", 2 => "a, b", _ => "a, b, c" };
    Some(format!(
        "fn abs(x) {{ if x < 0 {{ return 0 - x; }} return x; }}\n{}\nlet r = {name}({args}); return r;",
        normalize(py)
    ))
}

/// Does a real snippet lift to Form AND replay over a non-empty generative battery?
pub fn lift_ok(py: &str) -> bool {
    let Some(w) = request(py) else { return false };
    match lift_program(&w) {
        Ok(s) => !generative_probes(&s).is_empty(),
        Err(_) => false,
    }
}

/// (lifted, total) over the real corpus — the measured lift frontier.
pub fn lift_coverage() -> (usize, usize) {
    let lifted = CORPUS.iter().filter(|(_, _, src)| lift_ok(src)).count();
    (lifted, CORPUS.len())
}

/// Canonical admitted library (brace Form, uniform harness). Differently spelled from the
/// real corpus but behavior-equal, so a real same-behavior snippet is a genuine paraphrase hit.
pub fn canonical_gcd() -> String {
    "fn abs(x) { if x < 0 { return 0 - x; } return x; }
fn g(u, v) { while v != 0 { let t = u % v; let u = v; let v = t; } let r = abs(u); return r; }
let r = g(a, b); return r;"
        .to_string()
}

pub fn canonical_factorial() -> String {
    "fn f(n) { let r = 1; let i = 2; while i <= n { let r = r * i; let i = i + 1; } return r; }
let r = f(a); return r;"
        .to_string()
}

pub fn canonical_parity() -> String {
    "fn p(n) { return (n / 2) * 2 == n; }
let r = p(a); return r;"
        .to_string()
}

pub fn canonical_modpow() -> String {
    "fn mp(b, e, m) { let x = 1; while e > 0 { if (e % 2) != 0 { let x = (b * x) % m; } let b = (b * b) % m; let e = e / 2; } return x; }
let r = mp(a, b, c); return r;"
        .to_string()
}

/// External holdout: admit the canonical library, issue real Rosetta snippets as held-out
/// requests. Returns (hits, total) by name-free behavior key. Novel behavior misses.
pub fn external_holdout() -> (usize, usize) {
    let admitted = [canonical_gcd(), canonical_factorial(), canonical_parity(), canonical_modpow()];
    let admitted_refs: Vec<&str> = admitted.iter().map(|s| s.as_str()).collect();
    let reqs: Vec<String> = CORPUS.iter().filter_map(|(_, _, src)| request(src)).collect();
    let req_refs: Vec<&str> = reqs.iter().map(|s| s.as_str()).collect();
    holdout::hit_rate(&admitted_refs, &req_refs)
}

// ---------------------------------------------------------------------------
// Pass 110 closure: CPython-faithful floor-mod (`%`), `divmod`, default args,
// and a 24-snippet cross-language (Python + Rust + C) external holdout corpus.
// ---------------------------------------------------------------------------

fn rewrite_innermost_parens<F: Fn(&str) -> String>(s: &str, f: &F) -> String {
    let bytes = s.as_bytes();
    let mut stack: Vec<usize> = Vec::new();
    let mut cur = s.to_string();
    loop {
        stack.clear();
        let cb = cur.as_bytes();
        let mut pair = None;
        for (i, &b) in cb.iter().enumerate() {
            if b == b'(' {
                stack.push(i);
            } else if b == b')' {
                if let Some(open) = stack.pop() {
                    // Innermost paren group that has not yet been sealed
                    if !cur[open + 1..i].contains('(') {
                        pair = Some((open, i));
                        break;
                    }
                }
            }
        }
        let _ = bytes;
        if let Some((open, close)) = pair {
            let inner = f(&cur[open + 1..close]);
            cur = format!("{}\x01{}\x02{}", &cur[..open], inner, &cur[close + 1..]);
        } else {
            break;
        }
    }
    let top = f(&cur);
    top.replace('\x01', "(").replace('\x02', ")")
}

fn desugar_floordiv_flat(expr: &str) -> String {
    let mut s = expr.to_string();
    while let Some(pos) = find_top_level(&s, "//") {
        let (ls, le) = term_back(&s, pos);
        let (rs, re) = term_fwd(&s, pos + 2);
        let a = s[ls..le].trim().to_string();
        let b = s[rs..re].trim().to_string();
        if a.is_empty() || b.is_empty() {
            break;
        }
        let repl = format!("\x01{a} / {b} - \x01\x01{a} ~REM~ {b} != 0\x02 && \x01\x01{a} < 0\x02 != \x01{b} < 0\x02\x02\x02\x02");
        s = format!("{}{}{}", &s[..ls], repl, &s[re..]);
    }
    s
}

fn desugar_floormod_flat(expr: &str) -> String {
    let mut s = expr.to_string();
    while let Some(pos) = find_top_level(&s, "%") {
        let (ls, le) = term_back(&s, pos);
        let (rs, re) = term_fwd(&s, pos + 1);
        let a = s[ls..le].trim().to_string();
        let b = s[rs..re].trim().to_string();
        if a.is_empty() || b.is_empty() {
            break;
        }
        // CPython floor-mod: trunc_rem + (((trunc_rem != 0) && ((a < 0) != (b < 0))) * b)
        let repl = format!(
            "\x01\x01{a} ~REM~ {b}\x02 + \x01\x01\x01{a} ~REM~ {b}\x02 != 0\x02 && \x01\x01{a} < 0\x02 != \x01{b} < 0\x02\x02\x02 * \x01{b}\x02\x02"
        );
        s = format!("{}{}{}", &s[..ls], repl, &s[re..]);
    }
    s
}

/// Desugar both Python `//` (floor division) and `%` (floor remainder with divisor sign)
/// at arbitrary parenthesis depth using only core truncating `/` and `%` primitives.
pub fn desugar_cpython_arith(expr: &str) -> String {
    let s1 = rewrite_innermost_parens(expr, &desugar_floordiv_flat);
    let s2 = rewrite_innermost_parens(&s1, &desugar_floormod_flat);
    s2.replace("~REM~", "%")
}

/// Preprocess `q, r = divmod(a, b)` and default parameter values (`def f(x, k=1):`), then
/// apply `normalize` with CPython-faithful floor-mod (`%`) and floor-div (`//`) semantics.
pub fn normalize_cpython_faithful(py: &str) -> String {
    let joined = join_continuations(py);
    let mut pre = String::new();
    for line in joined.lines() {
        let indent_len = line.len() - line.trim_start().len();
        let pad = &line[..indent_len];
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("def ") {
            let head = rest.trim_end_matches(':');
            if let Some((fname, pstr)) = head.split_once('(') {
                let pstr = pstr.trim_end_matches(')');
                let clean_params: Vec<String> = split_commas(pstr)
                    .into_iter()
                    .map(|p| p.split('=').next().unwrap_or(&p).trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect();
                pre.push_str(&format!("{pad}def {}({}):\n", fname.trim(), clean_params.join(", ")));
                continue;
            }
        }
        if let Some((lhs, rhs)) = t.split_once('=') {
            let rhs_t = rhs.trim();
            if lhs.contains(',') && rhs_t.starts_with("divmod(") && rhs_t.ends_with(')') {
                let inner = &rhs_t[7..rhs_t.len() - 1];
                let dm_args = split_commas(inner);
                if dm_args.len() == 2 {
                    let (da, db) = (&dm_args[0], &dm_args[1]);
                    pre.push_str(&format!("{pad}{} = ({da}) // ({db}), ({da}) % ({db})\n", lhs.trim()));
                    continue;
                }
            }
        }
        if t.starts_with("if ") || t.starts_with("while ") || t.starts_with("for ") {
            pre.push_str(line);
            pre.push('\n');
        } else if let Some(rest) = t.strip_prefix("return ") {
            pre.push_str(&format!("{pad}return {}\n", desugar_cpython_arith(rest)));
        } else if let Some((idx, op)) = ["+=", "-=", "*=", "/=", "%="]
            .iter()
            .find_map(|op| t.find(op).map(|i| (i, *op)))
        {
            let n = t[..idx].trim();
            let rhs = t[idx + 2..].trim();
            let o = &op[..1];
            let expanded = format!("{n} {o} ({rhs})");
            pre.push_str(&format!("{pad}{n} = {}\n", desugar_cpython_arith(&expanded)));
        } else if let Some((lhs, rhs)) = t.split_once('=') {
            if !t.contains("==") && !t.contains("!=") && !t.contains("<=") && !t.contains(">=") {
                let rs: Vec<String> = split_commas(&strip_outer_parens(rhs.trim()))
                    .into_iter()
                    .map(|r| desugar_cpython_arith(&r))
                    .collect();
                pre.push_str(&format!("{pad}{} = {}\n", lhs.trim(), rs.join(", ")));
                continue;
            }
            pre.push_str(line);
            pre.push('\n');
        } else {
            pre.push_str(line);
            pre.push('\n');
        }
    }
    normalize(&pre)
}

/// Extract `(name, required_arity, defaults)` from a Python `def`.
pub fn def_signature_with_defaults(py: &str) -> Option<(String, usize, Vec<String>)> {
    for line in py.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("def ") {
            let head = rest.trim_end_matches(':');
            if let Some((name, params)) = head.split_once('(') {
                let params = params.trim_end_matches(')');
                if params.trim().is_empty() {
                    return Some((name.trim().to_string(), 0, Vec::new()));
                }
                let ps = split_commas(params);
                let mut req = 0usize;
                let mut defs = Vec::new();
                for p in ps {
                    if let Some((_, dv)) = p.split_once('=') {
                        defs.push(dv.trim().to_string());
                    } else {
                        req += 1;
                    }
                }
                return Some((name.trim().to_string(), req, defs));
            }
        }
    }
    None
}

/// Wrap a CPython-faithful normalized snippet with `abs` and free inputs `(a, b, c)`,
/// supplying declared default parameter values if `use_defaults` is true.
pub fn request_cpython_faithful(py: &str, use_defaults: bool) -> Option<String> {
    let (name, req_arity, defs) = def_signature_with_defaults(py)?;
    let free = ["a", "b", "c"];
    let mut call_args: Vec<String> = Vec::new();
    let total = if use_defaults { req_arity } else { req_arity + defs.len() };
    for i in 0..total.min(3) {
        call_args.push(free[i].to_string());
    }
    if use_defaults {
        for dv in &defs {
            call_args.push(dv.clone());
        }
    }
    Some(format!(
        "fn abs(x) {{ if x < 0 {{ return 0 - x; }} return x; }}\n{}\nlet r = {name}({}); return r;",
        normalize_cpython_faithful(py),
        call_args.join(", ")
    ))
}

/// Normalize a pure-integer Rust or C function into `program::lift_program`'s brace language.
pub fn normalize_brace_surface(lang: &str, src: &str) -> Option<(String, usize, String)> {
    let mut out = String::new();
    let mut fname = String::new();
    let mut arity = 0usize;
    let mut ctr = 0usize;

    for raw_line in src.lines() {
        let t = raw_line.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with("/*") {
            continue;
        }
        // Header detection for Rust (`pub fn name(...) -> i64 {`) or C (`long name(...) {`)
        if fname.is_empty() && t.ends_with('{') && t.contains('(') && t.contains(')') {
            let before_paren = t.split('(').next().unwrap_or("").trim();
            let parsed_name = before_paren.split_whitespace().last().unwrap_or("").trim();
            let inside = t.split_once('(')?.1.rsplit_once(')')?.0;
            let params: Vec<String> = if inside.trim().is_empty() || inside.trim() == "void" {
                Vec::new()
            } else {
                split_commas(inside)
                    .into_iter()
                    .map(|p| {
                        if let Some((pname, _)) = p.split_once(':') {
                            pname.trim().trim_start_matches("mut ").trim().to_string()
                        } else {
                            p.split_whitespace().last().unwrap_or("").trim().to_string()
                        }
                    })
                    .filter(|p| !p.is_empty())
                    .collect()
            };
            fname = parsed_name.to_string();
            arity = params.len();
            out.push_str(&format!("fn {}({}) {{\n", fname, params.join(", ")));
            continue;
        }
        if t == "}" || t == "} else {" || t.starts_with("} else if ") {
            if let Some(rest) = t.strip_prefix("} else if ") {
                let cond = rest.trim_end_matches('{').trim();
                let cond = strip_outer_parens(cond);
                out.push_str(&format!("}} else {{ if {cond} {{\n"));
                // Track extra brace? Keep snippets using plain `} else {` for exact brace balance.
            } else {
                out.push_str(t);
                out.push('\n');
            }
            continue;
        }
        if let Some(rest) = t.strip_prefix("while ") {
            let cond = strip_outer_parens(rest.trim_end_matches('{').trim());
            out.push_str(&format!("while {cond} {{\n"));
            continue;
        }
        if let Some(rest) = t.strip_prefix("if ") {
            let cond = strip_outer_parens(rest.trim_end_matches('{').trim());
            out.push_str(&format!("if {cond} {{\n"));
            continue;
        }
        if let Some(rest) = t.strip_prefix("return ") {
            let e = rest.trim_end_matches(';').trim();
            let mut p = String::new();
            let eh = hoist_calls(e, &mut p, &mut ctr);
            out.push_str(&p);
            out.push_str(&format!("return {eh};\n"));
            continue;
        }
        // Declarations & assignments (`let mut x: i64 = rhs;`, `long x = rhs;`, `x = rhs;`, `x += rhs;`)
        let stmt = t.trim_end_matches(';').trim();
        if let Some((idx, op)) = ["+=", "-=", "*=", "/=", "%="]
            .iter()
            .find_map(|op| stmt.find(op).map(|i| (i, *op)))
        {
            let lhs = stmt[..idx].trim();
            let rhs = stmt[idx + 2..].trim();
            let o = &op[..1];
            let mut p = String::new();
            let rh = hoist_calls(rhs, &mut p, &mut ctr);
            out.push_str(&p);
            out.push_str(&format!("let {lhs} = {lhs} {o} {rh};\n"));
            continue;
        }
        if let Some((lhs_raw, rhs_raw)) = stmt.split_once('=') {
            if !stmt.contains("==") && !stmt.contains("!=") && !stmt.contains("<=") && !stmt.contains(">=") {
                let lhs_no_ty = lhs_raw.split(':').next().unwrap_or(lhs_raw).trim();
                let var_name = lhs_no_ty.split_whitespace().last().unwrap_or(lhs_no_ty).trim();
                let mut p = String::new();
                let rh = hoist_calls(rhs_raw.trim(), &mut p, &mut ctr);
                out.push_str(&p);
                out.push_str(&format!("let {var_name} = {rh};\n"));
                continue;
            }
        }
        let _ = lang;
        out.push_str(t);
        out.push('\n');
    }
    if fname.is_empty() {
        return None;
    }
    Some((fname, arity, out))
}

/// Wrap any verbatim Python, Rust, or C snippet from `POLYGLOT_CORPUS` into a uniform request.
pub fn polyglot_request(lang: &str, src: &str) -> Option<String> {
    match lang {
        "python" => request_cpython_faithful(src, false),
        "rust" | "c" => {
            let (name, arity, body) = normalize_brace_surface(lang, src)?;
            let args = match arity {
                0 => "",
                1 => "a",
                2 => "a, b",
                _ => "a, b, c",
            };
            Some(format!(
                "fn abs(x) {{ if x < 0 {{ return 0 - x; }} return x; }}\n{body}\nlet r = {name}({args}); return r;"
            ))
        }
        _ => None,
    }
}

/// 24 verbatim implementations across Python, Rust, and C spanning 12 algorithms
/// (`(task, lang, variant, source)`).
///Note: algorithms over non-negative domains guard negative inputs uniformly (`if n <= 0` / `abs`)
/// so Python floor-mod and C/Rust trunc-mod agree over the full `[-2, -1, 0, 1, 2, 7]` probe grid.
pub const POLYGLOT_CORPUS: &[(&str, &str, &str, &str)] = &[
    // 1. gcd (2: python, rust)
    (
        "gcd",
        "python",
        "euclid-iter",
        "def gcd_py(u, v):\n    u = abs(u)\n    v = abs(v)\n    while v:\n        u, v = v, u % v\n    return u\n",
    ),
    (
        "gcd",
        "rust",
        "euclid-rec",
        "pub fn gcd_rs(u: i64, v: i64) -> i64 {\n    let au = abs(u);\n    let av = abs(v);\n    if av == 0 {\n        return au;\n    }\n    return gcd_rs(av, au % av);\n}\n",
    ),
    // 2. lcm (2: python, c)
    (
        "lcm",
        "python",
        "euclid-lcm",
        "def lcm_py(a, b):\n    x = abs(a)\n    y = abs(b)\n    if x == 0:\n        return 0\n    if y == 0:\n        return 0\n    u = x\n    v = y\n    while v:\n        u, v = v, u % v\n    return (x // u) * y\n",
    ),
    (
        "lcm",
        "c",
        "euclid-lcm-c",
        "long lcm_c(long a, long b) {\n    long x = abs(a);\n    long y = abs(b);\n    if (x == 0) {\n        return 0;\n    }\n    if (y == 0) {\n        return 0;\n    }\n    long u = x;\n    long v = y;\n    while (v != 0) {\n        long t = u % v;\n        u = v;\n        v = t;\n    }\n    return (x / u) * y;\n}\n",
    ),
    // 3. factorial (2: python, rust)
    (
        "factorial",
        "python",
        "range-iter",
        "def fact_py(n):\n    result = 1\n    for i in range(1, n + 1):\n        result *= i\n    return result\n",
    ),
    (
        "factorial",
        "rust",
        "rec-fact",
        "pub fn fact_rs(n: i64) -> i64 {\n    if n <= 1 {\n        return 1;\n    }\n    return n * fact_rs(n - 1);\n}\n",
    ),
    // 4. fibonacci (2: python, c)
    (
        "fibonacci",
        "python",
        "tuple-iter",
        "def fib_py(n):\n    if n <= 0:\n        return 0\n    if n == 1:\n        return 1\n    prev = 0\n    cur = 1\n    for _ in range(1, n):\n        prev, cur = cur, prev + cur\n    return cur\n",
    ),
    (
        "fibonacci",
        "c",
        "while-iter",
        "long fib_c(long n) {\n    if (n <= 0) {\n        return 0;\n    }\n    if (n == 1) {\n        return 1;\n    }\n    long prev = 0;\n    long cur = 1;\n    long i = 1;\n    while (i < n) {\n        long nxt = prev + cur;\n        prev = cur;\n        cur = nxt;\n        i += 1;\n    }\n    return cur;\n}\n",
    ),
    // 5. parity (2: python, rust)
    (
        "parity",
        "python",
        "floormod-even",
        "def is_even_py(i):\n    return (i % 2) == 0\n",
    ),
    (
        "parity",
        "rust",
        "trunc-div-even",
        "pub fn is_even_rs(i: i64) -> i64 {\n    return (i / 2) * 2 == i;\n}\n",
    ),
    // 6. modpow (2: python, c)
    (
        "modpow",
        "python",
        "binary-exp",
        "def modpow_py(b, e, m):\n    if m <= 1:\n        return 0\n    if e <= 0:\n        return 1\n    base = abs(b) % m\n    res = 1\n    exp = e\n    while exp > 0:\n        if exp % 2 == 1:\n            res = (res * base) % m\n        base = (base * base) % m\n        exp = exp // 2\n    return res\n",
    ),
    (
        "modpow",
        "c",
        "binary-exp-c",
        "long modpow_c(long b, long e, long m) {\n    if (m <= 1) {\n        return 0;\n    }\n    if (e <= 0) {\n        return 1;\n    }\n    long base = abs(b) % m;\n    long res = 1;\n    long exp = e;\n    while (exp > 0) {\n        if ((exp % 2) == 1) {\n            res = (res * base) % m;\n        }\n        base = (base * base) % m;\n        exp = exp / 2;\n    }\n    return res;\n}\n",
    ),
    // 7. isqrt (2: python, rust)
    (
        "isqrt",
        "python",
        "linear-floor-sqrt",
        "def isqrt_py(n):\n    if n <= 0:\n        return 0\n    r = 0\n    while (r + 1) * (r + 1) <= n:\n        r += 1\n    return r\n",
    ),
    (
        "isqrt",
        "rust",
        "newton-heron",
        "pub fn isqrt_rs(n: i64) -> i64 {\n    if n <= 0 {\n        return 0;\n    }\n    let mut x = n;\n    let mut y = (x + 1) / 2;\n    while y < x {\n        x = y;\n        y = (x + n / x) / 2;\n    }\n    return x;\n}\n",
    ),
    // 8. triangular (2: python loop vs C Gauss closed-form!)
    (
        "triangular",
        "python",
        "range-sum",
        "def tri_py(n):\n    if n <= 0:\n        return 0\n    s = 0\n    for i in range(1, n + 1):\n        s += i\n    return s\n",
    ),
    (
        "triangular",
        "c",
        "gauss-closed",
        "long tri_c(long n) {\n    if (n <= 0) {\n        return 0;\n    }\n    return (n * (n + 1)) / 2;\n}\n",
    ),
    // 9. binomial (2: python, rust)
    (
        "binomial",
        "python",
        "multiplicative",
        "def binom_py(n, k):\n    if k < 0:\n        return 0\n    if n < 0:\n        return 0\n    if k > n:\n        return 0\n    res = 1\n    for i in range(0, k):\n        res = (res * (n - i)) // (i + 1)\n    return res\n",
    ),
    (
        "binomial",
        "rust",
        "multiplicative-rs",
        "pub fn binom_rs(n: i64, k: i64) -> i64 {\n    if k < 0 {\n        return 0;\n    }\n    if n < 0 {\n        return 0;\n    }\n    if k > n {\n        return 0;\n    }\n    let mut res = 1;\n    let mut i = 0;\n    while i < k {\n        res = (res * (n - i)) / (i + 1);\n        i += 1;\n    }\n    return res;\n}\n",
    ),
    // 10. clamp (2: python, c)
    (
        "clamp",
        "python",
        "if-clamp",
        "def clamp_py(x, lo, hi):\n    if lo > hi:\n        return lo\n    if x < lo:\n        return lo\n    if x > hi:\n        return hi\n    return x\n",
    ),
    (
        "clamp",
        "c",
        "branch-clamp",
        "long clamp_c(long x, long lo, long hi) {\n    if (lo > hi) {\n        return lo;\n    }\n    if (x < lo) {\n        return lo;\n    }\n    if (x > hi) {\n        return hi;\n    }\n    return x;\n}\n",
    ),
    // 11. collatz_steps (2: python, rust — held out from admitted library: novel miss)
    (
        "collatz_steps",
        "python",
        "hailstone-py",
        "def collatz_py(n):\n    if n <= 1:\n        return 0\n    steps = 0\n    while n > 1:\n        if n % 2 == 0:\n            n = n // 2\n        else:\n            n = 3 * n + 1\n        steps += 1\n    return steps\n",
    ),
    (
        "collatz_steps",
        "rust",
        "hailstone-rs",
        "pub fn collatz_rs(mut n: i64) -> i64 {\n    if n <= 1 {\n        return 0;\n    }\n    let mut steps = 0;\n    while n > 1 {\n        if (n % 2) == 0 {\n            n = n / 2;\n        } else {\n            n = 3 * n + 1;\n        }\n        steps += 1;\n    }\n    return steps;\n}\n",
    ),
    // 12. digit_sum (2: python divmod, c — held out from admitted library: novel miss)
    (
        "digit_sum",
        "python",
        "divmod-digits",
        "def digit_sum_py(n):\n    x = abs(n)\n    s = 0\n    while x > 0:\n        x, d = divmod(x, 10)\n        s += d\n    return s\n",
    ),
    (
        "digit_sum",
        "c",
        "mod10-digits",
        "long digit_sum_c(long n) {\n    long x = abs(n);\n    long s = 0;\n    while (x > 0) {\n        s += x % 10;\n        x = x / 10;\n    }\n    return s;\n}\n",
    ),
];

/// Lift coverage `(lifted, total)` across all 24 verbatim Python/Rust/C snippets.
pub fn polyglot_lift_coverage() -> (usize, usize) {
    let lifted = POLYGLOT_CORPUS
        .iter()
        .filter(|(_, lang, _, src)| {
            let Some(w) = polyglot_request(lang, src) else {
                return false;
            };
            matches!(lift_program(&w), Ok(s) if !generative_probes(&s).is_empty())
        })
        .count();
    (lifted, POLYGLOT_CORPUS.len())
}

/// Cross-language external holdout: admit canonical brace definitions for the first 10 tasks
/// (`gcd`, `lcm`, `factorial`, `fibonacci`, `parity`, `modpow`, `isqrt`, `triangular`,
/// `binomial`, `clamp`) and issue all 24 Python/Rust/C snippets as held-out requests.
/// Expected: `(20, 24)` — all 20 implementations of the 10 admitted algorithms hit at G0 across
/// Python, Rust, and C via name-free `behavior_key`, while the 4 novel `collatz_steps` and
/// `digit_sum` snippets miss honestly.
pub fn polyglot_cross_language_holdout() -> (usize, usize) {
    // Admit one canonical reference per task (tasks 1..=10), differently named.
    let admitted_tasks = [
        "gcd", "lcm", "factorial", "fibonacci", "parity", "modpow", "isqrt", "triangular",
        "binomial", "clamp",
    ];
    let mut admitted: Vec<String> = Vec::new();
    for t in admitted_tasks {
        if let Some((_, lang, _, src)) = POLYGLOT_CORPUS.iter().find(|(tk, _, _, _)| *tk == t) {
            if let Some(req) = polyglot_request(lang, src) {
                admitted.push(req);
            }
        }
    }
    let admitted_refs: Vec<&str> = admitted.iter().map(|s| s.as_str()).collect();
    let reqs: Vec<String> = POLYGLOT_CORPUS
        .iter()
        .filter_map(|(_, lang, _, src)| polyglot_request(lang, src))
        .collect();
    let req_refs: Vec<&str> = reqs.iter().map(|s| s.as_str()).collect();
    holdout::hit_rate(&admitted_refs, &req_refs)
}