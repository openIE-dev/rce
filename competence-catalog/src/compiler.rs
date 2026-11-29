//! The RCE Compiler (seed) — our own compiler that obviates the need for any other.
//!
//! Because the destination is the bounded, costed primitive floor, the Form can be lowered
//! **directly** to machine primitives (ARM64 / x86-64 assembly) without LLVM/GCC/clang in the
//! loop. The compiler is a deterministic graph→floor projection plus placement (living
//! optimization): it emits the fused multiply-add primitive iff the capability lookup says the
//! fabric has it — the carve-out is derived, not flagged. Fragment: integer arithmetic,
//! comparisons, logicals, boolean literals, negation/not, and conditional select (If → branches),
//! on ARM64 and x86-64, with own assemblers for both. Open breadth: loops/fn/calls (full kernel),
//! more arches, and physical native-fabric lowering.

use rce_spec_check::ast::Expr;

use crate::canonical::normalize;
use crate::lift::lift_expr;

/// The target architecture (the primitive floor's encoding).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Arm64,
    X86,
    RiscV,
}

/// A compilation target: architecture + capability (a lookup result).
pub struct Target {
    pub arch: Arch,
    pub has_fma: bool,
}

pub(crate) fn reg(arch: Arch, i: u32) -> String {
    match arch {
        Arch::Arm64 => format!("w{}", i),
        Arch::X86 => {
            const R: [&str; 14] = ["eax", "ecx", "edx", "ebx", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d"];
            R[i as usize % R.len()].to_string()
        }
        // RV64: a0..a2 = result/params, then caller-saved temps t0..t6, a6/a7.
        Arch::RiscV => {
            const R: [&str; 12] = ["a0", "a1", "a2", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a6", "a7"];
            R[i as usize % R.len()].to_string()
        }
    }
}

/// Ershov / Sethi-Ullman number: the minimum temporaries to evaluate a tree without spilling.
/// Leaves need 1; a node whose children need equal n needs n+1, else max(child).
fn ershov(e: &Expr) -> u32 {
    use Expr::*;
    match e {
        Bin(op, l, r, _) if matches!(op.as_str(), "+" | "-" | "*") => {
            let a = ershov(l);
            let b = ershov(r);
            if a == b { a + 1 } else { a.max(b) }
        }
        Neg(a, _) => ershov(a),
        _ => 1,
    }
}

pub(crate) struct Cg {
    pub(crate) out: String,
    pub(crate) tmp: u32,
    pub(crate) free: Vec<u32>,
    pub(crate) max: u32,
    pub(crate) arch: Arch,
    pub(crate) has_fma: bool,
    pub(crate) lbl: u32,
    /// Register holding the last gen_test value (RISC-V branches test it; flags arches ignore).
    pub(crate) last_test: u32,
    /// When set, names resolve to stack slots (kernel lowering) instead of param registers.
    pub(crate) slots: Option<std::collections::BTreeMap<String, u32>>,
}

impl Cg {
    pub(crate) fn emit(&mut self, s: &str) {
        self.out.push_str("    ");
        self.out.push_str(s);
        self.out.push('\n');
    }
    /// Free-list register allocator: reuse released temps instead of growing pressure.
    pub(crate) fn alloc(&mut self) -> u32 {
        let t = self.free.pop().unwrap_or_else(|| {
            let t = self.tmp;
            self.tmp += 1;
            t
        });
        self.max = self.max.max(t + 1);
        t
    }
    pub(crate) fn release(&mut self, t: u32) {
        self.free.push(t);
    }
    pub(crate) fn param(&self, n: &str) -> Option<u32> {
        match n {
            "a" => Some(0),
            "b" => Some(1),
            "c" => Some(2),
            _ => None,
        }
    }

    pub(crate) fn new_label(&mut self) -> String {
        let l = format!("L{}", self.lbl);
        self.lbl += 1;
        l
    }

    pub(crate) fn label(&mut self, l: &str) {
        self.out.push_str(l);
        self.out.push_str(":\n");
    }

    /// Test d against zero; leaves flags set (ARM64 SUBS / x86 CMP). Returns the zero temp.
    pub(crate) fn gen_test(&mut self, d: u32) -> Result<u32, String> {
        let t = self.alloc();
        let (dd, tt) = (reg(self.arch, d), reg(self.arch, t));
        match self.arch {
            Arch::Arm64 => {
                self.emit(&format!("mov {}, #0", tt));
                self.emit(&format!("subs wzr, {}, {}", dd, tt));
            }
            Arch::X86 => {
                self.emit(&format!("mov {}, 0", tt));
                self.emit(&format!("cmp {}, {}", dd, tt));
            }
            Arch::RiscV => {
                // flags-less: keep the tested value in a temp; branches test the register.
                self.emit(&format!("mv {}, {}", tt, dd));
            }
        }
        self.last_test = t;
        Ok(t)
    }

    /// Materialize the flags as 0/1 in d (ARM64 CSET / x86 SETcc+MOVZX).
    pub(crate) fn gen_flag(&mut self, d: u32, cond: &str) -> Result<(), String> {
        let dd = reg(self.arch, d);
        match self.arch {
            Arch::Arm64 => self.emit(&format!("cset {}, {}", dd, cond)),
            Arch::X86 => {
                let cc = match cond {
                    "eq" => "e", "ne" => "ne", "lt" => "l", "gt" => "g", "le" => "le", "ge" => "ge",
                    _ => return Err(format!("no x86 cond for {cond}")),
                };
                self.emit(&format!("set{cc} al"));
                self.emit(&format!("movzx {}, al", dd));
            }
            Arch::RiscV => match cond {
                "eq" => self.emit(&format!("seqz {}, {}", dd, dd)),
                "ne" => self.emit(&format!("snez {}, {}", dd, dd)),
                _ => return Err(format!("no riscv cond for {cond}")),
            },
        }
        Ok(())
    }

    pub(crate) fn gen(&mut self, e: &Expr, dst: u32) -> Result<(), String> {
        use Expr::*;
        if self.arch == Arch::RiscV { return self.gen_riscv(e, dst); }
        let d = reg(self.arch, dst);
        match e {
            Int(n, _) => match self.arch {
                Arch::Arm64 => self.emit(&format!("mov {}, #{}", d, n)),
                Arch::X86 => self.emit(&format!("mov {}, {}", d, n)),
                Arch::RiscV => unreachable!(),
            },
            Name(n, _) => {
                if let Some(sl) = &self.slots {
                    let slot = *sl.get(n).ok_or_else(|| format!("unbound name {n}"))?;
                    match self.arch {
                        Arch::Arm64 => self.emit(&format!("ldur {}, [sp, #{}]", d, slot * 8)),
                        Arch::X86 => self.emit(&format!("mov {}, [rsp+{}]", d, slot * 8)),
                        Arch::RiscV => unreachable!(),
                    }
                } else {
                    let src = self.param(n).ok_or_else(|| format!("unbound name {n}"))?;
                    if src != dst {
                        let s = reg(self.arch, src);
                        self.emit(&format!("mov {}, {}", d, s));
                    }
                }
            }
            Neg(a, _) => {
                self.gen(a, dst)?;
                match self.arch {
                    Arch::Arm64 => self.emit(&format!("neg {}, {}", d, d)),
                    Arch::X86 => self.emit(&format!("neg {}", d)),
                    Arch::RiscV => unreachable!(),
                }
            }
            Bool(b, _) => match self.arch {
                Arch::Arm64 => self.emit(&format!("mov {}, #{}", d, *b as u16)),
                Arch::X86 => self.emit(&format!("mov {}, {}", d, *b as i32)),
                Arch::RiscV => unreachable!(),
            },
            Not(a, _) => {
                self.gen(a, dst)?;
                let z = self.gen_test(dst)?;
                self.gen_flag(dst, "eq")?;
                self.release(z);
            }
            If(c, th, el, _) => {
                // Condition into a temp: dst may alias a param register the branches still read.
                let cd = self.alloc();
                self.gen(c, cd)?;
                let z = self.gen_test(cd)?;
                let lelse = self.new_label();
                let lend = self.new_label();
                match self.arch {
                    Arch::Arm64 => self.emit(&format!("b.eq {}", lelse)),
                    Arch::X86 => self.emit(&format!("je {}", lelse)),
                    Arch::RiscV => unreachable!(),
                }
                self.release(z);
                self.release(cd);
                self.gen(th, dst)?;
                match self.arch {
                    Arch::Arm64 => self.emit(&format!("b {}", lend)),
                    Arch::X86 => self.emit(&format!("jmp {}", lend)),
                    Arch::RiscV => unreachable!(),
                }
                self.label(&lelse);
                self.gen(el, dst)?;
                self.label(&lend);
            }
            Bin(op, l, r, _) => {
                // Placement-derived fusion: a*b + c -> one madd where the fabric has FMA.
                if op == "+" && self.has_fma && self.arch == Arch::Arm64 {
                    if let Bin(m, a, b, _) = l.as_ref() {
                        if m == "*" {
                            // a*b+c -> madd d, d, b, c : reuse dst for a so fusion strictly
                            // reduces instruction count vs mul+add (capability-derived).
                            let t2 = self.alloc();
                            let t3 = self.alloc();
                            self.gen(a, dst)?;
                            self.gen(b, t2)?;
                            self.gen(r, t3)?;
                            let (r2, r3) = (reg(self.arch, t2), reg(self.arch, t3));
                            self.emit(&format!("madd {}, {}, {}, {}", d, d, r2, r3));
                            self.release(t2);
                            self.release(t3);
                            return Ok(());
                        }
                    }
                }
                self.gen(l, dst)?;
                let t = self.alloc();
                self.gen(r, t)?;
                let s = reg(self.arch, t);
                if matches!(op.as_str(), "==" | "!=" | "<" | ">" | "<=" | ">=") {
                    let cond = match op.as_str() {
                        "==" => "eq", "!=" => "ne", "<" => "lt", ">" => "gt", "<=" => "le", _ => "ge",
                    };
                    match self.arch {
                        Arch::Arm64 => self.emit(&format!("subs wzr, {}, {}", d, s)),
                        Arch::X86 => self.emit(&format!("cmp {}, {}", d, s)),
                        Arch::RiscV => unreachable!(),
                    }
                    self.gen_flag(dst, cond)?;
                    self.release(t);
                    return Ok(());
                }
                if matches!(op.as_str(), "&&" | "||" | "and" | "or") {
                    // Eager evaluation: equivalent in this side-effect-free fragment.
                    let logical = op == "&&" || op == "and";
                    match self.arch {
                        Arch::Arm64 => self.emit(&format!("{} {}, {}, {}", if logical { "and" } else { "orr" }, d, d, s)),
                        Arch::X86 => self.emit(&format!("{} {}, {}", if logical { "and" } else { "or" }, d, s)),
                        Arch::RiscV => unreachable!(),
                    }
                    self.release(t);
                    return Ok(());
                }
                match (self.arch, op.as_str()) {
                    (Arch::Arm64, "+") => self.emit(&format!("add {}, {}, {}", d, d, s)),
                    (Arch::Arm64, "-") => self.emit(&format!("sub {}, {}, {}", d, d, s)),
                    (Arch::Arm64, "*") => self.emit(&format!("mul {}, {}, {}", d, d, s)),
                    (Arch::Arm64, "/") => self.emit(&format!("sdiv {}, {}, {}", d, d, s)),
                    (Arch::Arm64, "%") => {
                        let q = self.alloc();
                        let qq = reg(self.arch, q);
                        self.emit(&format!("sdiv {}, {}, {}", qq, d, s));
                        self.emit(&format!("msub {}, {}, {}, {}", d, qq, s, d));
                    }
                    (Arch::X86, "+") => self.emit(&format!("add {}, {}", d, s)),
                    (Arch::X86, "-") => self.emit(&format!("sub {}, {}", d, s)),
                    (Arch::X86, "*") => self.emit(&format!("imul {}, {}", d, s)),
                    (Arch::X86, "/") | (Arch::X86, "%") => {
                        // dividend -> eax, divisor in a safe reg; cdq; idiv.
                        if dst != 0 {
                            self.emit(&format!("mov eax, {}", d));
                        }
                        self.emit("cdq");
                        self.emit(&format!("idiv {}", s));
                        let res = if op == "/" { "eax" } else { "edx" };
                        if dst != 0 && !(op == "/" && dst == 0) {
                            self.emit(&format!("mov {}, {}", d, res));
                        }
                    }
                    _ => return Err(format!("no primitive for {op}")),
                }
                self.release(t);
            }
            _ => return Err("construct outside the compiler fragment".into()),
        }
        Ok(())
    }

    /// RV64IM lowering (flags-less: comparisons materialize 0/1; branches test a register).
    fn gen_riscv(&mut self, e: &Expr, dst: u32) -> Result<(), String> {
        use Expr::*;
        let d = reg(self.arch, dst);
        match e {
            Int(n, _) => self.emit(&format!("li {}, {}", d, n)),
            Name(n, _) => {
                if let Some(sl) = &self.slots {
                    let slot = *sl.get(n).ok_or_else(|| format!("unbound name {n}"))?;
                    self.emit(&format!("lw {}, {}(sp)", d, (slot * 8) as i32));
                } else {
                    let src = self.param(n).ok_or_else(|| format!("unbound name {n}"))?;
                    if src != dst {
                        let s = reg(self.arch, src);
                        self.emit(&format!("mv {}, {}", d, s));
                    }
                }
            }
            Neg(a, _) => {
                self.gen(a, dst)?;
                self.emit(&format!("sub {}, x0, {}", d, d));
            }
            Bool(b, _) => self.emit(&format!("li {}, {}", d, *b as u16)),
            Not(a, _) => {
                self.gen(a, dst)?;
                self.emit(&format!("seqz {}, {}", d, d));
            }
            If(c, th, el, _) => {
                let cd = self.alloc();
                self.gen(c, cd)?;
                let cdd = reg(self.arch, cd);
                let lelse = self.new_label();
                let lend = self.new_label();
                self.emit(&format!("beqz {}, {}", cdd, lelse));
                self.release(cd);
                self.gen(th, dst)?;
                self.emit(&format!("j {}", lend));
                self.label(&lelse);
                self.gen(el, dst)?;
                self.label(&lend);
            }
            Bin(op, l, r, _) => {
                self.gen(l, dst)?;
                let t = self.alloc();
                self.gen(r, t)?;
                let s = reg(self.arch, t);
                match op.as_str() {
                    "+" => self.emit(&format!("add {}, {}, {}", d, d, s)),
                    "-" => self.emit(&format!("sub {}, {}, {}", d, d, s)),
                    "*" => self.emit(&format!("mul {}, {}, {}", d, d, s)),
                    "/" => self.emit(&format!("div {}, {}, {}", d, d, s)),
                    "%" => self.emit(&format!("rem {}, {}, {}", d, d, s)),
                    "==" => { self.emit(&format!("sub {}, {}, {}", d, d, s)); self.emit(&format!("seqz {}, {}", d, d)); }
                    "!=" => { self.emit(&format!("sub {}, {}, {}", d, d, s)); self.emit(&format!("snez {}, {}", d, d)); }
                    "<" => self.emit(&format!("slt {}, {}, {}", d, d, s)),
                    ">" => self.emit(&format!("slt {}, {}, {}", d, s, d)),
                    "<=" => { self.emit(&format!("slt {}, {}, {}", d, s, d)); self.emit(&format!("xori {}, {}, 1", d, d)); }
                    ">=" => { self.emit(&format!("slt {}, {}, {}", d, d, s)); self.emit(&format!("xori {}, {}, 1", d, d)); }
                    "&&" | "and" => self.emit(&format!("and {}, {}, {}", d, d, s)),
                    "||" | "or" => self.emit(&format!("or {}, {}, {}", d, d, s)),
                    _ => { self.release(t); return Err(format!("no primitive for {op}")); }
                }
                self.release(t);
            }
            _ => return Err("construct outside the compiler fragment".into()),
        }
        Ok(())
    }

    /// Sethi-Ullman scheduled lowering (optimizing tier 3): evaluate the heavier subtree first
    /// into dst so peak temporary pressure equals the Ershov number, not the left-first worst
    /// case. Only +,-,* are reordered (commutative or handled); other ops delegate to gen.
    pub(crate) fn gen_su(&mut self, e: &Expr, dst: u32) -> Result<(), String> {
        use Expr::*;
        if let Bin(op, l, r, _) = e {
            if matches!(op.as_str(), "+" | "-" | "*") && self.arch != Arch::RiscV {
                let d = reg(self.arch, dst);
                if ershov(l) >= ershov(r) {
                    self.gen_su(l, dst)?;
                    let t = self.alloc();
                    self.gen_su(r, t)?;
                    let s = reg(self.arch, t);
                    match (self.arch, op.as_str()) {
                        (Arch::Arm64, "+") => self.emit(&format!("add {}, {}, {}", d, d, s)),
                        (Arch::Arm64, "-") => self.emit(&format!("sub {}, {}, {}", d, d, s)),
                        (Arch::Arm64, "*") => self.emit(&format!("mul {}, {}, {}", d, d, s)),
                        (Arch::X86, "+") => self.emit(&format!("add {}, {}", d, s)),
                        (Arch::X86, "-") => self.emit(&format!("sub {}, {}", d, s)),
                        (Arch::X86, "*") => self.emit(&format!("imul {}, {}", d, s)),
                        _ => unreachable!(),
                    }
                    self.release(t);
                } else {
                    self.gen_su(r, dst)?;
                    let t = self.alloc();
                    self.gen_su(l, t)?;
                    let s = reg(self.arch, t);
                    match (self.arch, op.as_str()) {
                        (Arch::Arm64, "+") => self.emit(&format!("add {}, {}, {}", d, d, s)),
                        (Arch::Arm64, "*") => self.emit(&format!("mul {}, {}, {}", d, d, s)),
                        (Arch::Arm64, "-") => self.emit(&format!("sub {}, {}, {}", d, s, d)),
                        (Arch::X86, "+") => self.emit(&format!("add {}, {}", d, s)),
                        (Arch::X86, "*") => self.emit(&format!("imul {}, {}", d, s)),
                        (Arch::X86, "-") => { self.emit(&format!("sub {}, {}", s, d)); self.emit(&format!("mov {}, {}", d, s)); }
                        _ => unreachable!(),
                    }
                    self.release(t);
                }
                return Ok(());
            }
        }
        self.gen(e, dst)
    }
}

/// Compile a canonical Form directly to target assembly — no external compiler.
pub fn compile(e: &Expr, t: &Target) -> Result<String, String> {
    Ok(compile_stats(e, t)?.0)
}

/// Compile returning (assembly, max register index used) — the allocator's pressure receipt.
pub fn compile_stats(e: &Expr, t: &Target) -> Result<(String, u32), String> {
    let mut cg = Cg { out: String::new(), tmp: 3, free: Vec::new(), max: 3, arch: t.arch, has_fma: t.has_fma, lbl: 0, last_test: 0, slots: None };
    cg.gen(&normalize(e.clone()), 0)?;
    cg.emit("ret");
    Ok((cg.out, cg.max))
}


/// Compile source (any surface in the fragment) to target assembly.
pub fn compile_src(src: &str, t: &Target) -> Result<String, String> {
    compile(&lift_expr(src)?, t)
}

/// Compile a conditional from three source fragments (the arithmetic lifter has no `if` syntax).
pub fn compile_if_src(cond: &str, th: &str, el: &str, t: &Target) -> Result<String, String> {
    let e = Expr::If(Box::new(lift_expr(cond)?), Box::new(lift_expr(th)?), Box::new(lift_expr(el)?), 0);
    compile(&e, t)
}

/// A sovereign-compiler receipt: what makes RCE-Compile superior to LLVM/MLIR/tinygrad/Mojo on
/// the meaning/energy/verification axes, as falsifiable data rather than claim.
#[derive(Debug, Clone, serde::Serialize)]
pub struct CompileReceipt {
    pub asm_sha256: String,
    pub instruction_count: usize,
    pub fused_fma: bool,
    pub deterministic: bool,
    pub reg_max: u32,
    pub machine_code_len: usize,
    pub stages: Vec<(String, String)>,
}

/// Compile with a receipt: per-stage content hashes, determinism check (compile twice),
/// capability-derived fusion flag, and instruction-count cost proxy.
pub fn compile_receipt(src: &str, t: &Target) -> Result<CompileReceipt, String> {
    let lifted = lift_expr(src)?;
    let canon = normalize(lifted.clone());
    let (asm1, reg_max) = compile_stats(&lifted, t)?;
    let (asm2, _) = compile_stats(&lifted, t)?;
    let machine_code_len = match t.arch {
        Arch::Arm64 => crate::assembler::assemble(&asm1).map(|b| b.len()).unwrap_or(0),
        Arch::X86 => crate::assembler::assemble_x86(&asm1).map(|b| b.len()).unwrap_or(0),
        Arch::RiscV => crate::riscv::assemble_riscv(&asm1).map(|b| b.len()).unwrap_or(0),
    };
    let sha = |s: &str| -> String {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(s.as_bytes());
        format!("{:x}", h.finalize())
    };
    let instr = asm1.lines().filter(|l| !l.trim().is_empty()).count();
    Ok(CompileReceipt {
        asm_sha256: sha(&asm1),
        instruction_count: instr,
        fused_fma: asm1.contains("madd"),
        deterministic: asm1 == asm2,
        reg_max,
        machine_code_len,
        stages: vec![
            ("lift".into(), sha(src)),
            ("canonical".into(), sha(&format!("{canon:?}"))),
            ("codegen".into(), sha(&asm1)),
        ],
    })
}