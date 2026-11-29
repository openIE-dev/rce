//! Symbolic canonical equivalence — unbounded-domain equivalence on the
//! arithmetic fragment.
//!
//! Bounded exhaustive equivalence (semantic.rs) is complete only on a finite
//! domain. For the polynomial fragment of arithmetic, a *canonical algebraic
//! form* gives equivalence for ALL inputs: expand an expression to a sorted sum
//! of monomials (a polynomial over the variables), and two expressions are
//! symbolically equivalent iff their canonical polynomials are identical. This
//! proves associativity, commutativity and distributivity identities without
//! testing any inputs — `(a+b)+c ≡ a+(b+c)`, `a*(b+c) ≡ a*b+a*c`,
//! `(a+b)*(a-b) ≡ a*a-b*b` — for every integer assignment.
//!
//! This is a decision procedure for polynomial identity (undecidable in full
//! generality, decidable on this fragment), the tractable core of unbounded
//! equivalence. Non-polynomial constructs (division, comparison, calls) fall
//! back to bounded equivalence.

use std::collections::BTreeMap;

use rce_spec_check::ast::Expr;

/// A polynomial: monomial (sorted variable list, with multiplicity) → coefficient.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Poly {
    terms: BTreeMap<Vec<String>, i128>,
}

impl Poly {
    fn constant(n: i128) -> Poly {
        let mut p = Poly::default();
        if n != 0 {
            p.terms.insert(vec![], n);
        }
        p
    }

    fn var(x: &str) -> Poly {
        let mut p = Poly::default();
        p.terms.insert(vec![x.to_string()], 1);
        p
    }

    fn add(&self, other: &Poly) -> Poly {
        let mut out = self.clone();
        for (m, c) in &other.terms {
            let e = out.terms.entry(m.clone()).or_insert(0);
            *e += c;
            if *e == 0 {
                out.terms.remove(m);
            }
        }
        out
    }

    fn neg(&self) -> Poly {
        let mut out = Poly::default();
        for (m, c) in &self.terms {
            out.terms.insert(m.clone(), -c);
        }
        out
    }

    fn mul(&self, other: &Poly) -> Poly {
        let mut out = Poly::default();
        for (m1, c1) in &self.terms {
            for (m2, c2) in &other.terms {
                let mut m = m1.clone();
                m.extend(m2.iter().cloned());
                m.sort();
                let e = out.terms.entry(m).or_insert(0);
                *e += c1 * c2;
            }
        }
        out.terms.retain(|_, c| *c != 0);
        out
    }

    /// The canonical string: sorted monomials with coefficients.
    pub fn canonical(&self) -> String {
        if self.terms.is_empty() {
            return "0".into();
        }
        let mut parts = Vec::new();
        for (m, c) in &self.terms {
            let monomial = if m.is_empty() {
                String::new()
            } else {
                m.join("*")
            };
            parts.push(format!("{c}*{monomial}"));
        }
        parts.join("+")
    }
}

/// Expand an expression to a polynomial, or None if it is outside the polynomial
/// fragment (division, comparison, calls, etc.).
pub fn to_poly(e: &Expr) -> Option<Poly> {
    use Expr::*;
    match e {
        Int(n, _) => Some(Poly::constant(*n)),
        Name(x, _) => Some(Poly::var(x)),
        Neg(a, _) => Some(to_poly(a)?.neg()),
        Bin(op, a, b, _) => {
            let pa = to_poly(a)?;
            let pb = to_poly(b)?;
            match op.as_str() {
                "+" => Some(pa.add(&pb)),
                "-" => Some(pa.add(&pb.neg())),
                "*" => Some(pa.mul(&pb)),
                _ => Option::None,
            }
        }
        _ => Option::None,
    }
}

/// Expand to a rational function (numerator, denominator) over the polynomial ring, or None if
/// outside the rational fragment. Denominators are kept symbolic; the identity holds wherever
/// both sides are defined (nonzero denominators).
pub fn to_rational(e: &Expr) -> Option<(Poly, Poly)> {
    use Expr::*;
    match e {
        Int(n, _) => Some((Poly::constant(*n), Poly::constant(1))),
        Name(x, _) => Some((Poly::var(x), Poly::constant(1))),
        Neg(a, _) => { let (n, d) = to_rational(a)?; Some((n.neg(), d)) }
        Bin(op, a, b, _) => {
            let (na, da) = to_rational(a)?;
            let (nb, db) = to_rational(b)?;
            match op.as_str() {
                "+" => Some((na.mul(&db).add(&nb.mul(&da)), da.mul(&db))),
                "-" => Some((na.mul(&db).add(&nb.mul(&da).neg()), da.mul(&db))),
                "*" => Some((na.mul(&nb), da.mul(&db))),
                "/" => Some((na.mul(&db), da.mul(&nb))),
                _ => Option::None,
            }
        }
        _ => Option::None,
    }
}

/// Rational-fragment unbounded equivalence: na/da ≡ nb/db iff na*db == nb*da (cross-multiplication),
/// for every integer assignment where both denominators are nonzero. Decidable, no testing.
pub fn rationally_equivalent(a: &str, b: &str) -> Option<bool> {
    let (na, da) = to_rational(&parse(a).ok()?)?;
    let (nb, db) = to_rational(&parse(b).ok()?)?;
    Some(na.mul(&db) == nb.mul(&da))
}

/// A transcendental term (exp/log homomorphism fragment).
#[derive(Clone)]
enum T {
    Var(String),
    Int(i128),
    Add(Box<T>, Box<T>),
    Sub(Box<T>, Box<T>),
    Mul(Box<T>, Box<T>),
    Div(Box<T>, Box<T>),
    Neg(Box<T>),
    Exp(Box<T>),
    Log(Box<T>),
    Sin(Box<T>),
    Cos(Box<T>),
}

struct TP<'a> { s: &'a [u8], i: usize }
impl<'a> TP<'a> {
    fn ws(&mut self) { while self.i < self.s.len() && (self.s[self.i] as char).is_whitespace() { self.i += 1; } }
    fn peek(&mut self) -> Option<char> { self.ws(); self.s.get(self.i).map(|b| *b as char) }
    fn expr(&mut self) -> Option<T> {
        let mut a = self.term()?;
        loop {
            match self.peek() {
                Some('+') => { self.i += 1; a = T::Add(Box::new(a), Box::new(self.term()?)); }
                Some('-') => { self.i += 1; a = T::Sub(Box::new(a), Box::new(self.term()?)); }
                _ => return Some(a),
            }
        }
    }
    fn term(&mut self) -> Option<T> {
        let mut a = self.factor()?;
        loop {
            match self.peek() {
                Some('*') => { self.i += 1; a = T::Mul(Box::new(a), Box::new(self.factor()?)); }
                Some('/') => { self.i += 1; a = T::Div(Box::new(a), Box::new(self.factor()?)); }
                _ => return Some(a),
            }
        }
    }
    fn factor(&mut self) -> Option<T> {
        if self.peek() == Some('-') { self.i += 1; return Some(T::Neg(Box::new(self.factor()?))); }
        self.atom()
    }
    fn atom(&mut self) -> Option<T> {
        match self.peek()? {
            '(' => { self.i += 1; let e = self.expr()?; if self.peek() != Some(')') { return None; } self.i += 1; Some(e) }
            c if c.is_ascii_digit() => {
                let st = self.i;
                while self.peek().map(|c| c.is_ascii_digit()).unwrap_or(false) { self.i += 1; }
                let n = String::from_utf8_lossy(&self.s[st..self.i]).parse().ok()?;
                Some(T::Int(n))
            }
            c if c.is_alphabetic() => {
                let st = self.i;
                while self.peek().map(|c| c.is_alphanumeric()).unwrap_or(false) { self.i += 1; }
                let name = String::from_utf8_lossy(&self.s[st..self.i]).into_owned();
                if matches!(name.as_str(), "exp" | "log" | "sin" | "cos") {
                    if self.peek() != Some('(') { return None; }
                    self.i += 1;
                    let e = self.expr()?;
                    if self.peek() != Some(')') { return None; }
                    self.i += 1;
                    Some(match name.as_str() {
                        "exp" => T::Exp(Box::new(e)),
                        "log" => T::Log(Box::new(e)),
                        "sin" => T::Sin(Box::new(e)),
                        _ => T::Cos(Box::new(e)),
                    })
                } else {
                    Some(T::Var(name))
                }
            }
            _ => None,
        }
    }
}

fn tparse(src: &str) -> Option<T> {
    let mut p = TP { s: src.as_bytes(), i: 0 };
    let t = p.expr()?;
    p.ws();
    if p.i != p.s.len() { return None; }
    Some(t)
}

/// Normalize to outer * exp(inner) with outer/inner polynomials, using the exp-homomorphism
/// (exp(x+y)=exp x·exp y) and exp/log cancellation. Outside this fragment -> None.
fn to_trans(t: &T) -> Option<(Poly, Poly)> {
    match t {
        T::Var(x) => Some((Poly::var(x), Poly::default())),
        T::Int(n) => Some((Poly::constant(*n), Poly::default())),
        T::Neg(a) => { let (o, e) = to_trans(a)?; Some((o.neg(), e)) }
        T::Add(a, b) | T::Sub(a, b) => {
            let (o1, e1) = to_trans(a)?;
            let (o2, e2) = to_trans(b)?;
            if e1 != e2 { return Option::None; }
            Some((if matches!(t, T::Add(..)) { o1.add(&o2) } else { o1.add(&o2.neg()) }, e1))
        }
        T::Mul(a, b) => {
            let (o1, e1) = to_trans(a)?;
            let (o2, e2) = to_trans(b)?;
            Some((o1.mul(&o2), e1.add(&e2)))
        }
        T::Exp(a) => { let (o, e) = to_trans(a)?; if e == Poly::default() { Some((Poly::constant(1), o)) } else { Option::None } }
        T::Log(a) => { let (o, e) = to_trans(a)?; if o == Poly::constant(1) { Some((e, Poly::default())) } else { Option::None } }
        T::Sin(_) | T::Cos(_) | T::Div(..) => Option::None,
    }
}

/// Trig fragment via Weierstrass (tan half-angle) substitution: for angle var x, t = tan(x/2),
/// sin x = 2t/(1+t^2), cos x = (1-t^2)/(1+t^2). Expressions rational in sin/cos of var angles become
/// rational functions in the t-atoms, decided by cross-multiplication. Outside -> None.
fn to_trig(t: &T) -> Option<(Poly, Poly)> {
    fn tatom(x: &str) -> Poly { Poly::var(&format!("t#{x}")) }
    fn angle(t: &T) -> Option<String> {
        match t { T::Var(x) => Some(x.clone()), _ => Option::None }
    }
    match t {
        T::Int(n) => Some((Poly::constant(*n), Poly::constant(1))),
        T::Neg(a) => { let (n, d) = to_trig(a)?; Some((n.neg(), d)) }
        T::Sin(a) => {
            let x = angle(a)?;
            let t = tatom(&x);
            let one = Poly::constant(1);
            Some((t.add(&t), one.add(&t.mul(&t))))
        }
        T::Cos(a) => {
            let x = angle(a)?;
            let t = tatom(&x);
            let one = Poly::constant(1);
            Some((one.add(&t.mul(&t).neg()), one.add(&t.mul(&t))))
        }
        T::Add(a, b) => {
            let (n1, d1) = to_trig(a)?;
            let (n2, d2) = to_trig(b)?;
            Some((n1.mul(&d2).add(&n2.mul(&d1)), d1.mul(&d2)))
        }
        T::Sub(a, b) => {
            let (n1, d1) = to_trig(a)?;
            let (n2, d2) = to_trig(b)?;
            Some((n1.mul(&d2).add(&n2.mul(&d1).neg()), d1.mul(&d2)))
        }
        T::Mul(a, b) => {
            let (n1, d1) = to_trig(a)?;
            let (n2, d2) = to_trig(b)?;
            Some((n1.mul(&n2), d1.mul(&d2)))
        }
        T::Div(a, b) => {
            let (n1, d1) = to_trig(a)?;
            let (n2, d2) = to_trig(b)?;
            Some((n1.mul(&d2), d1.mul(&n2)))
        }
        _ => Option::None,
    }
}

/// Trig-fragment unbounded equivalence (tan half-angle -> rational): equal for all inputs where
/// defined. Outside the fragment -> None (bounded fallback).
pub fn trig_equivalent(a: &str, b: &str) -> Option<bool> {
    let (n1, d1) = to_trig(&tparse(a)?)?;
    let (n2, d2) = to_trig(&tparse(b)?)?;
    Some(n1.mul(&d2) == n2.mul(&d1))
}

/// Which decidable fragment (if any) decides this expression for all inputs.
pub fn fragment_of(src: &str) -> Option<&'static str> {
    if to_poly(&parse(src).ok()?).is_some() {
        return Some("polynomial");
    }
    if to_rational(&parse(src).ok()?).is_some() {
        return Some("rational");
    }
    if let Some(t) = tparse(src) {
        if to_trans(&t).is_some() {
            return Some("explog");
        }
        if to_trig(&t).is_some() {
            return Some("trig");
        }
    }
    None
}

/// Numeric evaluation of a transcendental term (for bounded sampling outside the decidable
/// fragments). None where undefined (log of non-positive, division by zero).
fn eval_t(t: &T, env: &std::collections::HashMap<String, f64>) -> Option<f64> {
    Some(match t {
        T::Var(x) => *env.get(x)?,
        T::Int(n) => *n as f64,
        T::Neg(a) => -eval_t(a, env)?,
        T::Add(a, b) => eval_t(a, env)? + eval_t(b, env)?,
        T::Sub(a, b) => eval_t(a, env)? - eval_t(b, env)?,
        T::Mul(a, b) => eval_t(a, env)? * eval_t(b, env)?,
        T::Div(a, b) => {
            let d = eval_t(b, env)?;
            if d == 0.0 { return None; }
            eval_t(a, env)? / d
        }
        T::Exp(a) => eval_t(a, env)?.exp(),
        T::Log(a) => {
            let v = eval_t(a, env)?;
            if v <= 0.0 { return None; }
            v.ln()
        }
        T::Sin(a) => eval_t(a, env)?.sin(),
        T::Cos(a) => eval_t(a, env)?.cos(),
    })
}

/// Bounded sampling equivalence for the (undecidable) general transcendental case: compare over a
/// finite grid where both sides are defined. A finite check, NOT an all-inputs proof — labelled.
pub fn bounded_equivalent(a: &str, b: &str) -> Option<bool> {
    let ta = tparse(a)?;
    let tb = tparse(b)?;
    let grid = [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0];
    let mut checked = 0;
    for x in grid {
        for y in grid {
            let mut env = std::collections::HashMap::new();
            env.insert("a".to_string(), x);
            env.insert("b".to_string(), y);
            env.insert("c".to_string(), x + y);
            if let (Some(u), Some(v)) = (eval_t(&ta, &env), eval_t(&tb, &env)) {
                if (u - v).abs() > 1e-9 {
                    return Some(false);
                }
                checked += 1;
            }
        }
    }
    if checked == 0 {
        None
    } else {
        Some(true)
    }
}

/// Total equivalence entry: symbolic (all-inputs) on a decidable fragment, else bounded sampling
/// (finite, labelled) for the undecidable general case. Returns (equal, method).
pub fn equivalent(a: &str, b: &str) -> Option<(bool, &'static str)> {
    if let Some(v) = symbolically_equivalent(a, b) {
        return Some((v, "symbolic"));
    }
    bounded_equivalent(a, b).map(|v| (v, "bounded"))
}

/// Transcendental-fragment unbounded equivalence (exp/log homomorphism + cancellation): equal for
/// all inputs where defined. Outside the fragment -> None (bounded fallback).
pub fn transcendently_equivalent(a: &str, b: &str) -> Option<bool> {
    let (o1, e1) = to_trans(&tparse(a)?)?;
    let (o2, e2) = to_trans(&tparse(b)?)?;
    Some(o1 == o2 && e1 == e2)
}

fn parse(src: &str) -> Result<Expr, String> {
    let toks = rce_spec_check::parse::lex(src).map_err(|e| e.to_string())?;
    let mut p = rce_spec_check::parse::Parser::new(toks);
    p.expr().map_err(|e| format!("{e:?}"))
}

/// The canonical polynomial form of an arithmetic expression.
pub fn canonical_poly(src: &str) -> Result<String, String> {
    let e = parse(src)?;
    let p = to_poly(&e).ok_or_else(|| "outside the polynomial fragment".to_string())?;
    Ok(p.canonical())
}

/// Symbolic (unbounded) equivalence on the polynomial fragment: two expressions
/// are equal for ALL integer assignments iff their canonical polynomials match.
/// Returns None if either is outside the fragment (fall back to bounded testing).
pub fn symbolically_equivalent(a: &str, b: &str) -> Option<bool> {
    if let (Some(pa), Some(pb)) = (to_poly(&parse(a).ok()?), to_poly(&parse(b).ok()?)) {
        return Some(pa == pb);
    }
    // Beyond the polynomial fragment: decide the rational fragment (division) symbolically.
    if let Some(v) = rationally_equivalent(a, b) { return Some(v); }
    // Beyond rational: the exp/log homomorphism transcendental fragment.
    if let Some(v) = transcendently_equivalent(a, b) { return Some(v); }
    // Trig rational in sin/cos: tan half-angle -> rational fragment.
    trig_equivalent(a, b)
}
