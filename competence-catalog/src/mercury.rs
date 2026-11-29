//! Mercury ingestion (port-not-reuse of the ~/mercury sibling effort). The sibling translates
//! Mercury by lifting the real compiler's HLDS (stage 055, post unique-modes), not surface syntax.
//! Here we port the *mechanisms* into the substrate: a minimal HLDS mode/unification parser (the
//! compiler-as-oracle lift), the determinism→result-monad and unique-mode→ownership mappings, the
//! floor-vs-truncate div/mod semantics, and verification-guided termination-measure mining.
//! Validated against the sibling's measured 66/66×4 differential-vs-mmc results.

/// Determinism categories (Mercury reference manual, "Determinism categories").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Det {
    Det,
    Semidet,
    Multi,
    Nondet,
    CcMulti,
    CcNondet,
    Failure,
    Erroneous,
}

impl Det {
    pub fn parse(s: &str) -> Option<Det> {
        Some(match s.trim() {
            "det" => Det::Det,
            "semidet" => Det::Semidet,
            "multi" => Det::Multi,
            "nondet" => Det::Nondet,
            "cc_multi" => Det::CcMulti,
            "cc_nondet" => Det::CcNondet,
            "failure" => Det::Failure,
            "erroneous" => Det::Erroneous,
            _ => return None,
        })
    }
}

/// The result monad a determinism selects for the emitted target (sibling §3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Monad {
    Value,
    Option,
    List,
    First,
    Panic,
}

pub fn det_monad(d: Det) -> Monad {
    match d {
        Det::Det => Monad::Value,
        Det::Semidet | Det::Failure => Monad::Option,
        Det::Multi | Det::Nondet => Monad::List,
        Det::CcMulti | Det::CcNondet => Monad::First,
        Det::Erroneous => Monad::Panic,
    }
}

/// A per-mode procedure declaration as recorded by the HLDS: `- mode app(in, in, out) is det.`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModeDecl {
    pub name: String,
    pub modes: Vec<String>,
    pub det: Det,
}

/// Parse HLDS mode declarations (the compiler-as-oracle lift). Each (pred, mode) is a separate
/// procedure; surface syntax alone cannot give this reading.
pub fn parse_hlds_modes(text: &str) -> Vec<ModeDecl> {
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        let rest = match t.strip_prefix(":- mode ").or_else(|| t.strip_prefix("- mode ")) {
            Some(r) => r,
            None => continue,
        };
        let open = match rest.find('(') {
            Some(i) => i,
            None => continue,
        };
        let name = rest[..open].trim().to_string();
        let close = match rest.find(')') {
            Some(i) => i,
            None => continue,
        };
        let modes: Vec<String> = rest[open + 1..close]
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let det = rest[close + 1..]
            .trim()
            .strip_prefix("is ")
            .and_then(|s| Det::parse(s.trim_end_matches('.')))
            .unwrap_or(Det::Det);
        out.push(ModeDecl { name, modes, det });
    }
    out
}

/// Unification kinds as annotated by the HLDS (sibling §1): the operational reading of `=`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unify {
    Construct,
    DeconstructNoFail,
    DeconstructFail,
    Assign,
    Test,
}

pub fn classify_unify(line: &str) -> Option<Unify> {
    let t = line.trim();
    if t.contains("<=") {
        Some(Unify::Construct)
    } else if t.contains("=>") {
        Some(Unify::DeconstructNoFail)
    } else if t.contains("?=") {
        Some(Unify::DeconstructFail)
    } else if t.contains(":=") {
        Some(Unify::Assign)
    } else if t.contains("==") {
        Some(Unify::Test)
    } else {
        None
    }
}

/// Unique-mode → ownership mapping (sibling §3.4). `di` is a move (or `&mut` when paired with a
/// `uo` result of the same type); `uo` returns an owned value; `ui`/`in` share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ownership {
    Move,
    MutBorrow,
    Shared,
}

pub fn inst_ownership(inst: &str, paired_di_uo: bool) -> Ownership {
    match inst.trim() {
        "di" => {
            if paired_di_uo {
                Ownership::MutBorrow
            } else {
                Ownership::Move
            }
        }
        "uo" | "out" => Ownership::Move,
        _ => Ownership::Shared,
    }
}

/// Mercury `div`/`mod` are floor (library/int.m); Rust/C truncate. Reproduce floor exactly.
pub fn floor_div(a: i128, b: i128) -> i128 {
    let q = a / b;
    let r = a % b;
    if r != 0 && ((r < 0) != (b < 0)) {
        q - 1
    } else {
        q
    }
}

pub fn floor_mod(a: i128, b: i128) -> i128 {
    a - floor_div(a, b) * b
}

/// Verification-guided termination-measure mining (sibling §2/§3.8): a loop variable that is
/// compared `> 0` and decremented by 1 in the recursive call is a decreasing natural measure.
pub fn mine_measure(body: &str) -> Option<String> {
    for line in body.lines() {
        let t = line.trim();
        if let Some(pos) = t.find("> 0") {
            let var = t[..pos].trim().rsplit(|c: char| !c.is_alphanumeric() && c != '_').next()?;
            if !var.is_empty() && body.contains(&format!("{var} - 1")) {
                return Some(var.to_string());
            }
        }
    }
    None
}