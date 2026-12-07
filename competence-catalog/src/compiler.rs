//! The RCE Compiler (seed) — our own compiler that obviates the need for any other.
//!
//! Because the destination is the bounded, costed primitive floor, the Form can be lowered
//! **directly** to machine primitives (ARM64 / x86-64 / RV64IM assembly) without LLVM/GCC/clang
//! in the loop. The compiler is a deterministic graph→floor projection plus placement (living
//! optimization): it emits the fused multiply-add primitive iff the capability lookup says the
//! fabric has it — the carve-out is derived, not flagged. Fragment: integer arithmetic,
//! comparisons, logicals, boolean literals, negation/not, and conditional select (If → branches),
//! with own assemblers for all three ISAs. The full kernel (loops, functions, calls) is in
//! `kernel`, built on the code generator here.
//!
//! # Calling convention and register model
//!
//! A compiled expression is an ABI-conforming leaf function `int rce(int a, int b, int c)`:
//! parameters arrive in the first three argument registers (AAPCS64 `w0..w2`, System V
//! `edi, esi, edx`, RISC-V `a0..a2`) and the result leaves in the result register (`w0`, `eax`,
//! `a0`). On ARM64 and RISC-V the result register *is* parameter `a`'s register, so the code
//! generator never allocates a live parameter's register: parameters are read where they
//! arrived, every intermediate lives in a caller-saved temporary, and the result register is
//! written once, by the final (parallel) move, after the last parameter read. A parameter whose
//! register the instruction selection itself writes (x86-64 `cdq`/`idiv` write `edx`, which
//! carries `c`) is moved to a temporary by the entry parallel move before any instruction runs.
//! When the temporaries run out, the oldest value waiting for its consumer is spilled to a stack
//! slot and reloaded when consumed, so depth never fails or wraps around onto a live register.
//! Arithmetic is 32-bit two's complement on ARM64/x86-64 and 64-bit on RV64; all three agree with
//! the IR interpreter wherever every intermediate fits in `i32`.

use std::collections::BTreeMap;
use std::fmt;
use std::fmt::Write as _;

use rce_spec_check::ast::Expr;

use crate::canonical::normalize;
use crate::lift::lift_expr;
use crate::parmove::sequentialize;

/// The target architecture (the primitive floor's encoding).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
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

/// One architecture's register file as the code generator sees it.
pub(crate) struct RegFile {
    /// 32-bit register names, by index.
    names: &'static [&'static str],
    /// ABI argument registers 0..6 (AAPCS64 w0-w5, System V edi/esi/edx/ecx/r8d/r9d, RISC-V
    /// a0-a5).
    pub(crate) args: [u8; 6],
    /// ABI result register.
    pub(crate) result: u8,
    /// Never allocated: breaks parallel-move cycles, shuttles stack-passed arguments, and holds
    /// single-sequence intermediates (the ARM64 `%` quotient, a logical-and operand).
    pub(crate) scratch: u8,
    /// Caller-saved registers the allocator may hand out, in preference order. Fixed-use
    /// registers (x86-64 eax/edx, written by `idiv`/`cdq`/`setcc`), callee-saved registers, the
    /// platform register (x18), the link register and the scratch register are absent.
    pool: &'static [u8],
}

const ARM_NAMES: [&str; 31] = [
    "w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9", "w10", "w11", "w12", "w13", "w14",
    "w15", "w16", "w17", "w18", "w19", "w20", "w21", "w22", "w23", "w24", "w25", "w26", "w27",
    "w28", "w29", "w30",
];
const X86_NAMES: [&str; 16] = [
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d",
    "r13d", "r14d", "r15d",
];
const RV_NAMES: [&str; 15] =
    ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "t0", "t1", "t2", "t3", "t4", "t5", "t6"];

const ARM: RegFile = RegFile {
    names: &ARM_NAMES,
    args: [0, 1, 2, 3, 4, 5],
    result: 0,
    scratch: 17,
    pool: &[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 0, 1, 2],
};
const EAX: u8 = 0;
const EDX: u8 = 2;
const X86: RegFile = RegFile {
    names: &X86_NAMES,
    args: [7, 6, 2, 1, 8, 9],
    result: EAX,
    scratch: 10,
    pool: &[1, 8, 9, 11, 6, 7],
};
const RV: RegFile = RegFile {
    names: &RV_NAMES,
    args: [0, 1, 2, 3, 4, 5],
    result: 0,
    scratch: 14,
    pool: &[8, 9, 10, 11, 12, 13, 3, 4, 5, 6, 7, 0, 1, 2],
};

impl Arch {
    pub(crate) fn regs(self) -> &'static RegFile {
        match self {
            Arch::Arm64 => &ARM,
            Arch::X86 => &X86,
            Arch::RiscV => &RV,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Arch::Arm64 => "ARM64",
            Arch::X86 => "x86-64",
            Arch::RiscV => "RV64",
        }
    }
}

/// The assembly name of register `r`.
pub(crate) fn reg(arch: Arch, r: u8) -> &'static str {
    arch.regs().names[r as usize]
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

/// Mark which of the parameters a, b, c an expression reads.
fn mark_params(e: &Expr, used: &mut [bool; 3]) {
    use Expr::*;
    match e {
        Name(n, _) => match n.as_str() {
            "a" => used[0] = true,
            "b" => used[1] = true,
            "c" => used[2] = true,
            _ => {}
        },
        Bin(_, l, r, _) => {
            mark_params(l, used);
            mark_params(r, used);
        }
        Neg(a, _) | Not(a, _) => mark_params(a, used),
        If(c, t, f, _) => {
            mark_params(c, used);
            mark_params(t, used);
            mark_params(f, used);
        }
        _ => {}
    }
}

fn has_division(e: &Expr) -> bool {
    use Expr::*;
    match e {
        Bin(op, l, r, _) => matches!(op.as_str(), "/" | "%") || has_division(l) || has_division(r),
        Neg(a, _) | Not(a, _) => has_division(a),
        If(c, t, f, _) => has_division(c) || has_division(t) || has_division(f),
        _ => false,
    }
}

/// Frame adjustment instruction (`setup` allocates `n` bytes, otherwise releases them).
pub(crate) fn frame_ins(arch: Arch, n: u32, setup: bool) -> Result<String, String> {
    Ok(match arch {
        Arch::Arm64 => {
            if n > 4095 {
                return Err(format!("frame of {n} bytes exceeds the ARM64 ADD/SUB imm12 range"));
            }
            format!("{} sp, sp, #{n}", if setup { "sub" } else { "add" })
        }
        Arch::X86 => format!("{} rsp, {n}", if setup { "sub" } else { "add" }),
        Arch::RiscV => {
            if n > 2047 {
                return Err(format!("frame of {n} bytes exceeds the RISC-V ADDI imm12 range"));
            }
            format!("addi sp, sp, {}{n}", if setup { "-" } else { "" })
        }
    })
}

/// A computed value: the register holding it, and whether the consumer owns (must release) it.
/// Unowned values are parameters still in their incoming registers: read them, never write.
#[derive(Clone, Copy, Debug)]
pub(crate) struct V {
    pub(crate) reg: u8,
    owned: bool,
}

impl V {
    fn own(reg: u8) -> V {
        V { reg, owned: true }
    }
}

/// A value kept live across the evaluation of a sibling subtree.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Held {
    /// In an allocated register (a spill candidate).
    Reg(u8),
    /// Spilled to spill slot `n`.
    Slot(u32),
    /// A parameter in its incoming register (never spilled, never written).
    Fixed(u8),
}

/// Where names live.
enum Names {
    /// Leaf expression: a, b, c in (or evacuated from) their argument registers.
    Leaf([Option<u8>; 3]),
    /// Kernel frame: every name has a stack slot.
    Frame(BTreeMap<String, u32>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cond {
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
}

impl Cond {
    fn arm(self) -> &'static str {
        match self {
            Cond::Eq => "eq",
            Cond::Ne => "ne",
            Cond::Lt => "lt",
            Cond::Gt => "gt",
            Cond::Le => "le",
            Cond::Ge => "ge",
        }
    }

    fn x86(self) -> &'static str {
        match self {
            Cond::Eq => "e",
            Cond::Ne => "ne",
            Cond::Lt => "l",
            Cond::Gt => "g",
            Cond::Le => "le",
            Cond::Ge => "ge",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Cmp(Cond),
    /// Logical and/or: operands are truthy when nonzero; the result is 0 or 1.
    LAnd,
    LOr,
}

fn op_of(op: &str) -> Option<Op> {
    Some(match op {
        "+" => Op::Add,
        "-" => Op::Sub,
        "*" => Op::Mul,
        "/" => Op::Div,
        "%" => Op::Rem,
        "==" => Op::Cmp(Cond::Eq),
        "!=" => Op::Cmp(Cond::Ne),
        "<" => Op::Cmp(Cond::Lt),
        ">" => Op::Cmp(Cond::Gt),
        "<=" => Op::Cmp(Cond::Le),
        ">=" => Op::Cmp(Cond::Ge),
        "&&" | "and" => Op::LAnd,
        "||" | "or" => Op::LOr,
        _ => return None,
    })
}

pub(crate) struct Cg {
    pub(crate) out: String,
    pub(crate) arch: Arch,
    pub(crate) has_fma: bool,
    pub(crate) lbl: u32,
    /// Highest register index handed out, plus one (the allocator's pressure receipt).
    pub(crate) max: u32,
    /// Free allocatable registers; `pop` yields the next one in pool preference order.
    free: Vec<u8>,
    /// Values kept live across a sibling's evaluation, oldest first (LIFO with evaluation).
    held: Vec<Held>,
    names: Names,
    /// Added to frame-slot offsets while the stack pointer is lowered (outgoing argument area).
    pub(crate) sp_bias: i32,
    /// Frame slot index of spill slot 0.
    spill_base: u32,
    spill_free: Vec<u32>,
    spill_next: u32,
    /// Spill slots the code needs (the frame must reserve this many after `spill_base`).
    pub(crate) spill_high: u32,
}

impl Cg {
    fn with(arch: Arch, has_fma: bool, free: Vec<u8>, names: Names, spill_base: u32, lbl: u32) -> Cg {
        Cg {
            out: String::new(),
            arch,
            has_fma,
            lbl,
            max: 0,
            free,
            held: Vec::new(),
            names,
            sp_bias: 0,
            spill_base,
            spill_free: Vec::new(),
            spill_next: 0,
            spill_high: 0,
        }
    }

    /// Kernel frame: every name lives in a stack slot (`slots`), spill slots follow at
    /// `spill_base`, and the whole caller-saved pool, argument registers included, is free.
    pub(crate) fn frame(arch: Arch, has_fma: bool, slots: BTreeMap<String, u32>, spill_base: u32, lbl: u32) -> Cg {
        let free = arch.regs().pool.iter().rev().copied().collect();
        Cg::with(arch, has_fma, free, Names::Frame(slots), spill_base, lbl)
    }

    /// Leaf expression over a, b, c in their argument registers. Returns the code generator and
    /// the entry parallel move that evacuates parameters from registers the body writes.
    fn leaf(arch: Arch, has_fma: bool, e: &Expr) -> Result<(Cg, Vec<(u8, u8)>), String> {
        let rf = arch.regs();
        let mut used = [false; 3];
        mark_params(e, &mut used);
        let live = |r: u8| (0..3).any(|i| used[i] && rf.args[i] == r);
        let mut pool: Vec<u8> = rf.pool.iter().copied().filter(|&r| !live(r)).collect();
        let clobbered = |r: u8| arch == Arch::X86 && r == EDX && has_division(e);
        let mut loc = [None; 3];
        let mut entry = Vec::new();
        for i in 0..3 {
            if !used[i] {
                continue;
            }
            let r = rf.args[i];
            if clobbered(r) {
                if pool.is_empty() {
                    return Err("no register left to move a parameter out of edx".into());
                }
                let home = pool.remove(0);
                entry.push((home, r));
                loc[i] = Some(home);
            } else {
                loc[i] = Some(r);
            }
        }
        let free = pool.into_iter().rev().collect();
        let mut cg = Cg::with(arch, has_fma, free, Names::Leaf(loc), 0, 0);
        for &(home, _) in &entry {
            cg.note(home);
        }
        Ok((cg, entry))
    }

    pub(crate) fn emit(&mut self, s: &str) {
        self.out.push_str("    ");
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn ins(&mut self, args: fmt::Arguments) {
        self.out.push_str("    ");
        let _ = self.out.write_fmt(args);
        self.out.push('\n');
    }

    fn name(&self, r: u8) -> &'static str {
        reg(self.arch, r)
    }

    fn note(&mut self, r: u8) {
        self.max = self.max.max(r as u32 + 1);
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

    // ---- register allocation --------------------------------------------------------------

    /// A free register; when none is free, spill the oldest held register value.
    pub(crate) fn alloc(&mut self) -> Result<u8, String> {
        if let Some(r) = self.free.pop() {
            self.note(r);
            return Ok(r);
        }
        let i = self.held.iter().position(|h| matches!(h, Held::Reg(_))).ok_or_else(|| {
            format!("register allocation: every {} temporary is in use and none can be spilled", self.arch.label())
        })?;
        let Held::Reg(r) = self.held[i] else { unreachable!() };
        let s = self.spill_slot();
        self.store_spill(r, s)?;
        self.held[i] = Held::Slot(s);
        Ok(r)
    }

    /// `pref` when it is free (an ABI register the value is headed for), else any register.
    fn alloc_pref(&mut self, pref: Option<u8>) -> Result<u8, String> {
        if let Some(p) = pref {
            if let Some(i) = self.free.iter().rposition(|&r| r == p) {
                self.free.remove(i);
                self.note(p);
                return Ok(p);
            }
        }
        self.alloc()
    }

    pub(crate) fn release(&mut self, v: V) {
        if v.owned {
            self.free.push(v.reg);
        }
    }

    /// Return an allocated register to the free pool.
    pub(crate) fn release_reg(&mut self, r: u8) {
        self.free.push(r);
    }

    pub(crate) fn hold(&mut self, v: V) {
        self.held.push(if v.owned { Held::Reg(v.reg) } else { Held::Fixed(v.reg) });
    }

    /// Take back the most recently held value, reloading it if it was spilled.
    pub(crate) fn unhold(&mut self) -> Result<V, String> {
        match self.held.pop().ok_or("register allocation: unbalanced hold")? {
            Held::Reg(r) => Ok(V::own(r)),
            Held::Fixed(r) => Ok(V { reg: r, owned: false }),
            Held::Slot(s) => {
                let r = self.alloc()?;
                self.load_spill(r, s)?;
                self.spill_free.push(s);
                Ok(V::own(r))
            }
        }
    }

    /// Hand the held values to the caller (call lowering places them itself).
    pub(crate) fn take_held(&mut self) -> Vec<Held> {
        std::mem::take(&mut self.held)
    }

    /// Spill every held register value, so two control-flow paths agree on where they live.
    fn flush_held(&mut self) -> Result<(), String> {
        for i in 0..self.held.len() {
            if let Held::Reg(r) = self.held[i] {
                let s = self.spill_slot();
                self.store_spill(r, s)?;
                self.held[i] = Held::Slot(s);
                self.free.push(r);
            }
        }
        Ok(())
    }

    fn spill_slot(&mut self) -> u32 {
        let s = self.spill_free.pop().unwrap_or_else(|| {
            let s = self.spill_next;
            self.spill_next += 1;
            s
        });
        self.spill_high = self.spill_high.max(s + 1);
        s
    }

    pub(crate) fn free_spill(&mut self, s: u32) {
        self.spill_free.push(s);
    }

    fn spill_off(&self, s: u32) -> i32 {
        ((self.spill_base + s) * 8) as i32 + self.sp_bias
    }

    // ---- memory ---------------------------------------------------------------------------

    fn mem(&mut self, store: bool, wide: bool, r: u8, off: i32) -> Result<(), String> {
        let rn = self.name(r);
        match self.arch {
            Arch::Arm64 => {
                if !(-256..=255).contains(&off) {
                    return Err(format!("kernel seed: stack offset {off} exceeds the STUR/LDUR imm9 range"));
                }
                self.ins(format_args!("{} {rn}, [sp, #{off}]", if store { "stur" } else { "ldur" }));
            }
            Arch::X86 => {
                let (sign, mag) = if off < 0 { ('-', -off) } else { ('+', off) };
                if store {
                    self.ins(format_args!("mov [rsp{sign}{mag}], {rn}"));
                } else {
                    self.ins(format_args!("mov {rn}, [rsp{sign}{mag}]"));
                }
            }
            Arch::RiscV => {
                if !(-2048..=2047).contains(&off) {
                    return Err(format!("kernel seed: stack offset {off} exceeds the RISC-V imm12 range"));
                }
                let op = match (store, wide) {
                    (true, true) => "sd",
                    (true, false) => "sw",
                    (false, true) => "ld",
                    (false, false) => "lw",
                };
                self.ins(format_args!("{op} {rn}, {off}(sp)"));
            }
        }
        Ok(())
    }

    fn store_spill(&mut self, r: u8, s: u32) -> Result<(), String> {
        let off = self.spill_off(s);
        self.mem(true, true, r, off)
    }

    pub(crate) fn load_spill(&mut self, r: u8, s: u32) -> Result<(), String> {
        let off = self.spill_off(s);
        self.mem(false, true, r, off)
    }

    /// The frame slot of a kernel name.
    pub(crate) fn var_slot(&self, n: &str) -> Result<u32, String> {
        match &self.names {
            Names::Frame(slots) => slots.get(n).copied().ok_or_else(|| format!("unbound name {n}")),
            Names::Leaf(_) => Err(format!("unbound name {n}")),
        }
    }

    /// Store a 32-bit variable into frame slot `slot`.
    pub(crate) fn store_slot(&mut self, r: u8, slot: u32) -> Result<(), String> {
        let off = (slot * 8) as i32 + self.sp_bias;
        self.mem(true, false, r, off)
    }

    fn load_slot(&mut self, r: u8, slot: u32) -> Result<(), String> {
        let off = (slot * 8) as i32 + self.sp_bias;
        self.mem(false, false, r, off)
    }

    /// Store / load a 32-bit word at `[sp + off]` (no frame bias: outgoing and incoming
    /// argument areas).
    pub(crate) fn store_sp(&mut self, r: u8, off: i32) -> Result<(), String> {
        self.mem(true, false, r, off)
    }

    pub(crate) fn load_sp(&mut self, r: u8, off: i32) -> Result<(), String> {
        self.mem(false, false, r, off)
    }

    pub(crate) fn emit_frame(&mut self, n: u32, setup: bool) -> Result<(), String> {
        let s = frame_ins(self.arch, n, setup)?;
        self.emit(&s);
        Ok(())
    }

    // ---- moves, constants, control flow ---------------------------------------------------

    pub(crate) fn mov(&mut self, d: u8, s: u8) {
        if d == s {
            return;
        }
        let (dn, sn) = (self.name(d), self.name(s));
        match self.arch {
            Arch::Arm64 | Arch::X86 => self.ins(format_args!("mov {dn}, {sn}")),
            Arch::RiscV => self.ins(format_args!("mv {dn}, {sn}")),
        }
    }

    /// Execute the register parallel move `moves` (`(destination, source)` pairs) with the
    /// cycle-breaking resolution of [`crate::parmove::sequentialize`].
    pub(crate) fn parallel_move(&mut self, moves: &[(u8, u8)]) -> Result<(), String> {
        let scratch = self.arch.regs().scratch;
        for (d, s) in sequentialize(moves, scratch)? {
            self.mov(d, s);
        }
        Ok(())
    }

    pub(crate) fn load_imm(&mut self, d: u8, n: i128) -> Result<(), String> {
        let dn = self.name(d);
        match self.arch {
            Arch::Arm64 => {
                let v = i32::try_from(n).map_err(|_| format!("constant {n} does not fit a 32-bit register"))?;
                if (0..=0xffff).contains(&v) {
                    self.ins(format_args!("mov {dn}, #{v}"));
                } else if (-0x1_0000..0).contains(&v) {
                    self.ins(format_args!("movn {dn}, #{}", !v));
                } else {
                    let u = v as u32;
                    self.ins(format_args!("mov {dn}, #{}", u & 0xffff));
                    self.ins(format_args!("movk {dn}, #{}, lsl #16", u >> 16));
                }
            }
            Arch::X86 => {
                let v = i32::try_from(n).map_err(|_| format!("constant {n} does not fit a 32-bit register"))?;
                self.ins(format_args!("mov {dn}, {v}"));
            }
            Arch::RiscV => {
                let v = i64::try_from(n).map_err(|_| format!("constant {n} does not fit a 64-bit register"))?;
                self.ins(format_args!("li {dn}, {v}"));
            }
        }
        Ok(())
    }

    /// Branch to `lbl` when the value in `v` is zero.
    pub(crate) fn branch_if_zero(&mut self, v: V, lbl: &str) {
        let vn = self.name(v.reg);
        match self.arch {
            Arch::Arm64 => {
                self.ins(format_args!("subs wzr, {vn}, wzr"));
                self.ins(format_args!("b.eq {lbl}"));
            }
            Arch::X86 => {
                self.emit("mov eax, 0");
                self.ins(format_args!("cmp {vn}, eax"));
                self.ins(format_args!("je {lbl}"));
            }
            Arch::RiscV => self.ins(format_args!("beqz {vn}, {lbl}")),
        }
    }

    pub(crate) fn jump(&mut self, lbl: &str) {
        match self.arch {
            Arch::Arm64 => self.ins(format_args!("b {lbl}")),
            Arch::X86 => self.ins(format_args!("jmp {lbl}")),
            Arch::RiscV => self.ins(format_args!("j {lbl}")),
        }
    }

    pub(crate) fn call(&mut self, lbl: &str) {
        match self.arch {
            Arch::Arm64 => self.ins(format_args!("bl {lbl}")),
            Arch::X86 => self.ins(format_args!("call {lbl}")),
            Arch::RiscV => self.ins(format_args!("jal ra, {lbl}")),
        }
    }

    // ---- expressions ----------------------------------------------------------------------

    /// Evaluate `e`; `hint` names the register the value is headed for (taken when free).
    pub(crate) fn gen(&mut self, e: &Expr, hint: Option<u8>) -> Result<V, String> {
        use Expr::{Bin, Bool, If, Int, Name, Neg, Not};
        match e {
            Int(n, _) => {
                let d = self.alloc_pref(hint)?;
                self.load_imm(d, *n)?;
                Ok(V::own(d))
            }
            Bool(b, _) => {
                let d = self.alloc_pref(hint)?;
                self.load_imm(d, *b as i128)?;
                Ok(V::own(d))
            }
            Name(n, _) => self.name_value(n, hint),
            Neg(a, _) => {
                let v = self.gen(a, hint)?;
                self.neg(v, hint)
            }
            Not(a, _) => {
                let v = self.gen(a, hint)?;
                self.is_zero(v, hint)
            }
            If(c, t, f, _) => self.gen_if(c, t, f, hint),
            Bin(op, l, r, _) => {
                if let Some(v) = self.try_fma(op, l, r, hint)? {
                    return Ok(v);
                }
                let lv = self.gen(l, hint)?;
                self.hold(lv);
                let rv = self.gen(r, None)?;
                let lv = self.unhold()?;
                self.bin(op, lv, rv, hint)
            }
            _ => Err("construct outside the compiler fragment".into()),
        }
    }

    /// Sethi-Ullman scheduled lowering (optimizing tier 3): evaluate the heavier subtree first,
    /// so peak temporary pressure equals the Ershov number, not the left-first worst case.
    /// Evaluation order is unobservable in this side-effect-free fragment; operands keep their
    /// roles, so every operator may be reordered (only +,-,* are, as before).
    pub(crate) fn gen_su(&mut self, e: &Expr, hint: Option<u8>) -> Result<V, String> {
        if let Expr::Bin(op, l, r, _) = e {
            if matches!(op.as_str(), "+" | "-" | "*") {
                let (lv, rv) = if ershov(l) >= ershov(r) {
                    let lv = self.gen_su(l, hint)?;
                    self.hold(lv);
                    let rv = self.gen_su(r, None)?;
                    (self.unhold()?, rv)
                } else {
                    let rv = self.gen_su(r, None)?;
                    self.hold(rv);
                    let lv = self.gen_su(l, hint)?;
                    let rv = self.unhold()?;
                    (lv, rv)
                };
                return self.bin(op, lv, rv, hint);
            }
        }
        self.gen(e, hint)
    }

    fn name_value(&mut self, n: &str, hint: Option<u8>) -> Result<V, String> {
        match &self.names {
            Names::Leaf(loc) => {
                let i = match n {
                    "a" => 0,
                    "b" => 1,
                    "c" => 2,
                    _ => return Err(format!("unbound name {n}")),
                };
                let r = loc[i].ok_or_else(|| format!("unbound name {n}"))?;
                Ok(V { reg: r, owned: false })
            }
            Names::Frame(slots) => {
                let slot = *slots.get(n).ok_or_else(|| format!("unbound name {n}"))?;
                let d = self.alloc_pref(hint)?;
                self.load_slot(d, slot)?;
                Ok(V::own(d))
            }
        }
    }

    /// The register a one-operand result goes to on a three-address ISA.
    fn dest1(&mut self, v: V, hint: Option<u8>) -> Result<u8, String> {
        if v.owned { Ok(v.reg) } else { self.alloc_pref(hint) }
    }

    /// The register a two-operand result goes to on a three-address ISA.
    fn dest2(&mut self, l: V, r: V, hint: Option<u8>) -> Result<u8, String> {
        if l.owned {
            Ok(l.reg)
        } else if r.owned {
            Ok(r.reg)
        } else {
            self.alloc_pref(hint)
        }
    }

    /// An owned register holding `v` (x86-64 two-address destination).
    fn writable(&mut self, v: V, hint: Option<u8>) -> Result<u8, String> {
        if v.owned {
            return Ok(v.reg);
        }
        let d = self.alloc_pref(hint)?;
        self.mov(d, v.reg);
        Ok(d)
    }

    fn neg(&mut self, v: V, hint: Option<u8>) -> Result<V, String> {
        let vn = self.name(v.reg);
        let d = match self.arch {
            Arch::Arm64 => {
                let d = self.dest1(v, hint)?;
                let dn = self.name(d);
                self.ins(format_args!("neg {dn}, {vn}"));
                d
            }
            Arch::RiscV => {
                let d = self.dest1(v, hint)?;
                let dn = self.name(d);
                self.ins(format_args!("sub {dn}, x0, {vn}"));
                d
            }
            Arch::X86 => {
                let d = self.writable(v, hint)?;
                let dn = self.name(d);
                self.ins(format_args!("neg {dn}"));
                d
            }
        };
        Ok(V::own(d))
    }

    /// Logical not: 1 when `v` is zero, else 0.
    fn is_zero(&mut self, v: V, hint: Option<u8>) -> Result<V, String> {
        let vn = self.name(v.reg);
        let d = self.dest1(v, hint)?;
        let dn = self.name(d);
        match self.arch {
            Arch::Arm64 => {
                self.ins(format_args!("subs wzr, {vn}, wzr"));
                self.ins(format_args!("cset {dn}, eq"));
            }
            Arch::RiscV => self.ins(format_args!("seqz {dn}, {vn}")),
            Arch::X86 => {
                self.emit("mov eax, 0");
                self.ins(format_args!("cmp {vn}, eax"));
                self.emit("sete al");
                self.ins(format_args!("movzx {dn}, al"));
            }
        }
        Ok(V::own(d))
    }

    /// Conditional select. Both paths must leave the value in one register and agree on where
    /// every other live value is, so held values are spilled before the branch and the else
    /// path starts from the allocator state the then path started from.
    fn gen_if(&mut self, c: &Expr, t: &Expr, f: &Expr, hint: Option<u8>) -> Result<V, String> {
        let cv = self.gen(c, None)?;
        self.flush_held()?;
        let lelse = self.new_label();
        let lend = self.new_label();
        self.branch_if_zero(cv, &lelse);
        self.release(cv);
        let snapshot = (self.free.clone(), self.spill_free.clone(), self.spill_next);
        let tv = self.gen(t, hint)?;
        let d = if tv.owned {
            tv.reg
        } else {
            let d = self.alloc_pref(hint)?;
            self.mov(d, tv.reg);
            d
        };
        self.jump(&lend);
        self.label(&lelse);
        (self.free, self.spill_free, self.spill_next) = snapshot;
        let fv = self.gen(f, hint)?;
        if !(fv.owned && fv.reg == d) {
            // Evaluation is balanced, so on this path `d` is free again: claim it.
            let i = self.free.iter().position(|&r| r == d).ok_or("conditional select: join register is busy")?;
            self.free.remove(i);
            self.mov(d, fv.reg);
            self.release(fv);
        }
        self.label(&lend);
        Ok(V::own(d))
    }

    /// ARM64 `a*b + c` -> one `madd` where the fabric has FMA (capability-derived fusion).
    fn try_fma(&mut self, op: &str, l: &Expr, r: &Expr, hint: Option<u8>) -> Result<Option<V>, String> {
        if op != "+" || !self.has_fma || self.arch != Arch::Arm64 {
            return Ok(None);
        }
        let Expr::Bin(m, x, y, _) = l else { return Ok(None) };
        if m != "*" {
            return Ok(None);
        }
        let xv = self.gen(x, hint)?;
        self.hold(xv);
        let yv = self.gen(y, None)?;
        self.hold(yv);
        let zv = self.gen(r, None)?;
        let yv = self.unhold()?;
        let xv = self.unhold()?;
        let d = match [xv, yv, zv].iter().find(|v| v.owned) {
            Some(v) => v.reg,
            None => self.alloc_pref(hint)?,
        };
        let (dn, xn, yn, zn) = (self.name(d), self.name(xv.reg), self.name(yv.reg), self.name(zv.reg));
        self.ins(format_args!("madd {dn}, {xn}, {yn}, {zn}"));
        for v in [xv, yv, zv] {
            if v.owned && v.reg != d {
                self.free.push(v.reg);
            }
        }
        Ok(Some(V::own(d)))
    }

    fn bin(&mut self, op: &str, l: V, r: V, hint: Option<u8>) -> Result<V, String> {
        let op = op_of(op).ok_or_else(|| format!("no primitive for {op}"))?;
        let d = match self.arch {
            Arch::Arm64 => self.bin_arm(op, l, r, hint)?,
            Arch::RiscV => self.bin_rv(op, l, r, hint)?,
            Arch::X86 => self.bin_x86(op, l, r, hint)?,
        };
        for v in [l, r] {
            if v.owned && v.reg != d {
                self.free.push(v.reg);
            }
        }
        Ok(V::own(d))
    }

    fn bin_arm(&mut self, op: Op, l: V, r: V, hint: Option<u8>) -> Result<u8, String> {
        let (ln, rn) = (self.name(l.reg), self.name(r.reg));
        let d = self.dest2(l, r, hint)?;
        let dn = self.name(d);
        let s = self.name(self.arch.regs().scratch);
        match op {
            Op::Add => self.ins(format_args!("add {dn}, {ln}, {rn}")),
            Op::Sub => self.ins(format_args!("sub {dn}, {ln}, {rn}")),
            Op::Mul => self.ins(format_args!("mul {dn}, {ln}, {rn}")),
            Op::Div => self.ins(format_args!("sdiv {dn}, {ln}, {rn}")),
            Op::Rem => {
                self.ins(format_args!("sdiv {s}, {ln}, {rn}"));
                self.ins(format_args!("msub {dn}, {s}, {rn}, {ln}"));
            }
            Op::Cmp(c) => {
                self.ins(format_args!("subs wzr, {ln}, {rn}"));
                self.ins(format_args!("cset {dn}, {}", c.arm()));
            }
            Op::LAnd => {
                self.ins(format_args!("subs wzr, {ln}, wzr"));
                self.ins(format_args!("cset {s}, ne"));
                self.ins(format_args!("subs wzr, {rn}, wzr"));
                self.ins(format_args!("cset {dn}, ne"));
                self.ins(format_args!("and {dn}, {dn}, {s}"));
            }
            Op::LOr => {
                self.ins(format_args!("orr {dn}, {ln}, {rn}"));
                self.ins(format_args!("subs wzr, {dn}, wzr"));
                self.ins(format_args!("cset {dn}, ne"));
            }
        }
        Ok(d)
    }

    fn bin_rv(&mut self, op: Op, l: V, r: V, hint: Option<u8>) -> Result<u8, String> {
        let (ln, rn) = (self.name(l.reg), self.name(r.reg));
        let d = self.dest2(l, r, hint)?;
        let dn = self.name(d);
        let s = self.name(self.arch.regs().scratch);
        match op {
            Op::Add => self.ins(format_args!("add {dn}, {ln}, {rn}")),
            Op::Sub => self.ins(format_args!("sub {dn}, {ln}, {rn}")),
            Op::Mul => self.ins(format_args!("mul {dn}, {ln}, {rn}")),
            Op::Div => self.ins(format_args!("div {dn}, {ln}, {rn}")),
            Op::Rem => self.ins(format_args!("rem {dn}, {ln}, {rn}")),
            Op::Cmp(Cond::Lt) => self.ins(format_args!("slt {dn}, {ln}, {rn}")),
            Op::Cmp(Cond::Gt) => self.ins(format_args!("slt {dn}, {rn}, {ln}")),
            Op::Cmp(Cond::Le) => {
                self.ins(format_args!("slt {dn}, {rn}, {ln}"));
                self.ins(format_args!("xori {dn}, {dn}, 1"));
            }
            Op::Cmp(Cond::Ge) => {
                self.ins(format_args!("slt {dn}, {ln}, {rn}"));
                self.ins(format_args!("xori {dn}, {dn}, 1"));
            }
            Op::Cmp(Cond::Eq) => {
                self.ins(format_args!("sub {dn}, {ln}, {rn}"));
                self.ins(format_args!("seqz {dn}, {dn}"));
            }
            Op::Cmp(Cond::Ne) => {
                self.ins(format_args!("sub {dn}, {ln}, {rn}"));
                self.ins(format_args!("snez {dn}, {dn}"));
            }
            Op::LAnd => {
                self.ins(format_args!("snez {s}, {ln}"));
                self.ins(format_args!("snez {dn}, {rn}"));
                self.ins(format_args!("and {dn}, {dn}, {s}"));
            }
            Op::LOr => {
                self.ins(format_args!("or {dn}, {ln}, {rn}"));
                self.ins(format_args!("snez {dn}, {dn}"));
            }
        }
        Ok(d)
    }

    fn bin_x86(&mut self, op: Op, l: V, r: V, hint: Option<u8>) -> Result<u8, String> {
        let (ln, rn) = (self.name(l.reg), self.name(r.reg));
        match op {
            Op::Add | Op::Mul | Op::LOr => {
                // Commutative: accumulate into whichever operand we own.
                let (d, other) = if l.owned {
                    (l.reg, r.reg)
                } else if r.owned {
                    (r.reg, l.reg)
                } else {
                    let d = self.alloc_pref(hint)?;
                    self.mov(d, l.reg);
                    (d, r.reg)
                };
                let (dn, on) = (self.name(d), self.name(other));
                match op {
                    Op::Add => self.ins(format_args!("add {dn}, {on}")),
                    Op::Mul => self.ins(format_args!("imul {dn}, {on}")),
                    _ => {
                        self.ins(format_args!("or {dn}, {on}"));
                        self.emit("mov eax, 0");
                        self.ins(format_args!("cmp {dn}, eax"));
                        self.emit("setne al");
                        self.ins(format_args!("movzx {dn}, al"));
                    }
                }
                Ok(d)
            }
            Op::Sub => {
                let d = self.writable(l, hint)?;
                let dn = self.name(d);
                self.ins(format_args!("sub {dn}, {rn}"));
                Ok(d)
            }
            Op::Div | Op::Rem => {
                // idiv divides edx:eax: neither is ever allocated, and a parameter arriving in
                // edx was moved out at entry.
                let d = self.dest2(l, r, hint)?;
                let dn = self.name(d);
                self.ins(format_args!("mov eax, {ln}"));
                self.emit("cdq");
                self.ins(format_args!("idiv {rn}"));
                self.ins(format_args!("mov {dn}, {}", if op == Op::Div { "eax" } else { "edx" }));
                Ok(d)
            }
            Op::Cmp(c) => {
                let d = self.dest2(l, r, hint)?;
                let dn = self.name(d);
                self.ins(format_args!("cmp {ln}, {rn}"));
                self.ins(format_args!("set{} al", c.x86()));
                self.ins(format_args!("movzx {dn}, al"));
                Ok(d)
            }
            Op::LAnd => {
                let d = self.dest2(l, r, hint)?;
                let dn = self.name(d);
                let s = self.name(self.arch.regs().scratch);
                self.emit("mov eax, 0");
                self.ins(format_args!("cmp {ln}, eax"));
                self.emit("setne al");
                self.ins(format_args!("movzx {s}, al"));
                self.emit("mov eax, 0");
                self.ins(format_args!("cmp {rn}, eax"));
                self.emit("setne al");
                self.ins(format_args!("movzx {dn}, al"));
                self.ins(format_args!("and {dn}, {s}"));
                Ok(d)
            }
        }
    }
}

/// Compile a canonical Form directly to target assembly — no external compiler.
pub fn compile(e: &Expr, t: &Target) -> Result<String, String> {
    Ok(compile_stats(e, t)?.0)
}

/// Compile returning (assembly, highest register index used + 1) — the allocator's pressure
/// receipt. The output is the leaf function `int rce(int a, int b, int c)` in the target's C ABI.
pub fn compile_stats(e: &Expr, t: &Target) -> Result<(String, u32), String> {
    let e = normalize(e.clone());
    let result = t.arch.regs().result;
    let (mut cg, entry) = Cg::leaf(t.arch, t.has_fma, &e)?;
    cg.parallel_move(&entry)?;
    let v = cg.gen(&e, Some(result))?;
    cg.parallel_move(&[(result, v.reg)])?;
    cg.release(v);
    // Spill slots (if any) sit at [sp + 8*k] in a frame set up around the body.
    let frame = (cg.spill_high * 8).div_ceil(16) * 16;
    let mut out = String::with_capacity(cg.out.len() + 48);
    if frame > 0 {
        out.push_str("    ");
        out.push_str(&frame_ins(t.arch, frame, true)?);
        out.push('\n');
    }
    out.push_str(&cg.out);
    if frame > 0 {
        out.push_str("    ");
        out.push_str(&frame_ins(t.arch, frame, false)?);
        out.push('\n');
    }
    out.push_str("    ret\n");
    Ok((out, cg.max))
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
#[cfg(test)]
mod tests {
    use super::*;

    fn perms6() -> Vec<[usize; 6]> {
        fn go(cur: &mut Vec<usize>, used: &mut [bool; 6], out: &mut Vec<[usize; 6]>) {
            if cur.len() == 6 {
                let mut p = [0; 6];
                p.copy_from_slice(cur);
                out.push(p);
                return;
            }
            for i in 0..6 {
                if !used[i] {
                    used[i] = true;
                    cur.push(i);
                    go(cur, used, out);
                    cur.pop();
                    used[i] = false;
                }
            }
        }
        let mut out = Vec::with_capacity(720);
        go(&mut Vec::new(), &mut [false; 6], &mut out);
        out
    }

    /// Load 1..=6 into the six argument registers, permute them with the code generator's
    /// parallel move (argument k <- argument p[k]), then fold them into the decimal number
    /// d0 d1 d2 d3 d4 d5 and return it.
    fn shuffle_fn(arch: Arch, p: &[usize; 6]) -> String {
        let rf = arch.regs();
        let mut cg = Cg::with(arch, false, Vec::new(), Names::Leaf([None; 3]), 0, 0);
        for (k, &r) in rf.args.iter().enumerate() {
            cg.load_imm(r, k as i128 + 1).unwrap();
        }
        let moves: Vec<(u8, u8)> = (0..6).map(|k| (rf.args[k], rf.args[p[k]])).collect();
        cg.parallel_move(&moves).unwrap();
        let a = |k: usize| reg(arch, rf.args[k]);
        match arch {
            Arch::Arm64 => {
                cg.emit("mov w10, #10");
                cg.emit(&format!("mov w9, {}", a(0)));
                for k in 1..6 {
                    cg.emit("mul w9, w9, w10");
                    cg.emit(&format!("add w9, w9, {}", a(k)));
                }
                cg.emit("mov w0, w9");
            }
            Arch::X86 => {
                cg.emit("mov r11d, 10");
                cg.emit(&format!("mov eax, {}", a(0)));
                for k in 1..6 {
                    cg.emit("imul eax, r11d");
                    cg.emit(&format!("add eax, {}", a(k)));
                }
            }
            Arch::RiscV => {
                cg.emit("li t1, 10");
                cg.emit(&format!("mv t0, {}", a(0)));
                for k in 1..6 {
                    cg.emit("mul t0, t0, t1");
                    cg.emit(&format!("add t0, t0, {}", a(k)));
                }
                cg.emit("mv a0, t0");
            }
        }
        cg.emit("ret");
        cg.out
    }

    fn want(p: &[usize; 6]) -> i64 {
        p.iter().fold(0, |acc, &s| acc * 10 + s as i64 + 1)
    }

    #[test]
    fn every_argument_register_permutation_on_the_rv64_model() {
        for p in perms6() {
            let code = crate::riscv::assemble_riscv(&shuffle_fn(Arch::RiscV, &p)).unwrap();
            assert_eq!(crate::riscv::run(&code, [0, 0, 0]).unwrap(), want(&p), "permutation {p:?}");
        }
    }

    #[test]
    fn every_argument_register_permutation_assembles_on_arm64_and_x86() {
        for p in perms6() {
            crate::assembler::assemble(&shuffle_fn(Arch::Arm64, &p)).unwrap();
            crate::assembler::assemble_x86(&shuffle_fn(Arch::X86, &p)).unwrap();
        }
    }

    #[test]
    fn every_argument_register_permutation_natively() {
        let Some(arch) = crate::native::host_arch() else { return };
        let perms = perms6();
        let cases: Vec<crate::native::NativeCase> = perms
            .iter()
            .map(|p| crate::native::NativeCase { asm: shuffle_fn(arch, p), probes: vec![[0, 0, 0]] })
            .collect();
        let got = crate::native::run_batch(arch, &cases).expect("native run");
        for (p, g) in perms.iter().zip(got) {
            assert_eq!(g[0] as i64, want(p), "{arch:?} permutation {p:?}");
        }
    }

    #[test]
    fn constants_materialize_across_the_32_bit_range() {
        for v in [0i128, 1, 65535, 65536, -1, -2, -65536, -65537, i32::MAX as i128, i32::MIN as i128, 0x1234_5678] {
            let asm = compile(&Expr::Int(v, 0), &Target { arch: Arch::Arm64, has_fma: false }).unwrap();
            crate::assembler::assemble(&asm).unwrap_or_else(|e| panic!("{v}: {e}\n{asm}"));
        }
        assert!(compile(&Expr::Int(1 << 40, 0), &Target { arch: Arch::X86, has_fma: false }).is_err());
    }
}
