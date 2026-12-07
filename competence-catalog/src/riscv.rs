//! Own RV64IM assembler + a bounded RV64IM model core. The assembler encodes the subset the
//! sovereign compiler emits (known-vector tested); the model core executes the emitted bytes so
//! meaning can be checked against the replay gate on hosts without a RISC-V toolchain. This is a
//! MODEL core, not silicon — labelled as such wherever used.

use std::collections::BTreeMap;

fn regnum(s: &str) -> Result<u32, String> {
    let s = s.trim();
    let n = match s {
        "zero" | "x0" => 0,
        "ra" | "x1" => 1,
        "sp" | "x2" => 2,
        "t0" | "x5" => 5,
        "t1" | "x6" => 6,
        "t2" | "x7" => 7,
        "a0" | "x10" => 10,
        "a1" | "x11" => 11,
        "a2" | "x12" => 12,
        "a3" | "x13" => 13,
        "a4" | "x14" => 14,
        "a5" | "x15" => 15,
        "a6" | "x16" => 16,
        "a7" | "x17" => 17,
        "t3" | "x28" => 28,
        "t4" | "x29" => 29,
        "t5" | "x30" => 30,
        "t6" | "x31" => 31,
        _ => {
            if let Some(r) = s.strip_prefix('x') { r.parse::<u32>().map_err(|e| e.to_string())? }
            else { return Err(format!("not a RV register: {s}")); }
        }
    };
    Ok(n)
}

#[derive(Clone)]
enum R {
    Rtype { f7: u32, f3: u32, rd: u32, rs1: u32, rs2: u32 },
    Itype { op: u32, f3: u32, rd: u32, rs1: u32, imm: i32 },
    Stype { f3: u32, rs1: u32, rs2: u32, imm: i32 },
    Btype { f3: u32, rs1: u32, rs2: u32, lbl: String },
    Jtype { rd: u32, lbl: String },
    Lui { rd: u32, imm: u32 },
    Ecall,
}

fn memref(s: &str) -> Result<(u32, i32), String> {
    let s = s.trim();
    let open = s.find('(').ok_or_else(|| format!("bad memref {s}"))?;
    let close = s.find(')').ok_or_else(|| format!("bad memref {s}"))?;
    let off: i32 = s[..open].trim().parse().map_err(|e| format!("bad offset {s}: {e}"))?;
    let base = regnum(&s[open + 1..close])?;
    Ok((base, off))
}

fn emit_li64(rd: u32, v: i64) -> Vec<R> {
    if (-2048..2048).contains(&v) {
        return vec![R::Itype { op: 0x13, f3: 0, rd, rs1: 0, imm: v as i32 }];
    }
    if (i32::MIN as i64..=i32::MAX as i64).contains(&v) {
        let v32 = v as i32;
        let hi = (((v32 as i64 + 0x800) >> 12) as u32) & 0xfffff;
        let lo = v32.wrapping_sub((hi << 12) as i32);
        return vec![
            R::Lui { rd, imm: hi },
            R::Itype { op: 0x13, f3: 0, rd, rs1: rd, imm: lo },
        ];
    }
    let lo12 = ((v << 52) >> 52) as i32; // sign-extended low 12 bits
    let upper = (v.wrapping_sub(lo12 as i64)) >> 12;
    let mut seq = emit_li64(rd, upper);
    seq.push(R::Itype { op: 0x13, f3: 1, rd, rs1: rd, imm: 12 }); // slli rd, rd, 12
    if lo12 != 0 {
        seq.push(R::Itype { op: 0x13, f3: 0, rd, rs1: rd, imm: lo12 });
    }
    seq
}

fn parse_line(line: &str) -> Result<Vec<R>, String> {
    let line = line.trim();
    if line == "ret" {
        return Ok(vec![R::Itype { op: 0x67, f3: 0, rd: 0, rs1: 1, imm: 0 }]);
    }
    if line == "ecall" {
        return Ok(vec![R::Ecall]);
    }
    let (op, rest) = line.split_once(' ').ok_or_else(|| format!("bad line {line}"))?;
    let a: Vec<&str> = rest.split(',').map(|s| s.trim()).collect();
    let r = |i: usize| regnum(a[i]);
    let imm = |i: usize| a[i].parse::<i32>().map_err(|e| e.to_string());
    let imm64 = |i: usize| a[i].parse::<i64>().map_err(|e| e.to_string());
    Ok(match op {
        "li" => emit_li64(r(0)?, imm64(1)?),
        "mv" => vec![R::Itype { op: 0x13, f3: 0, rd: r(0)?, rs1: r(1)?, imm: 0 }],
        "addi" => vec![R::Itype { op: 0x13, f3: 0, rd: r(0)?, rs1: r(1)?, imm: imm(2)? }],
        "xori" => vec![R::Itype { op: 0x13, f3: 4, rd: r(0)?, rs1: r(1)?, imm: imm(2)? }],
        "andi" => vec![R::Itype { op: 0x13, f3: 7, rd: r(0)?, rs1: r(1)?, imm: imm(2)? }],
        "ori" => vec![R::Itype { op: 0x13, f3: 6, rd: r(0)?, rs1: r(1)?, imm: imm(2)? }],
        "slli" => vec![R::Itype { op: 0x13, f3: 1, rd: r(0)?, rs1: r(1)?, imm: imm(2)? & 0x3f }],
        "srli" => vec![R::Itype { op: 0x13, f3: 5, rd: r(0)?, rs1: r(1)?, imm: imm(2)? & 0x3f }],
        "srai" => vec![R::Itype { op: 0x13, f3: 5, rd: r(0)?, rs1: r(1)?, imm: 0x400 | (imm(2)? & 0x3f) }],
        "seqz" => vec![R::Itype { op: 0x13, f3: 3, rd: r(0)?, rs1: r(1)?, imm: 1 }],
        "snez" => vec![R::Rtype { f7: 0, f3: 3, rd: r(0)?, rs1: 0, rs2: r(1)? }],
        "slt" => vec![R::Rtype { f7: 0, f3: 2, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "sltu" => vec![R::Rtype { f7: 0, f3: 3, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "add" => vec![R::Rtype { f7: 0, f3: 0, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "sub" => vec![R::Rtype { f7: 0x20, f3: 0, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "sll" => vec![R::Rtype { f7: 0, f3: 1, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "xor" => vec![R::Rtype { f7: 0, f3: 4, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "srl" => vec![R::Rtype { f7: 0, f3: 5, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "sra" => vec![R::Rtype { f7: 0x20, f3: 5, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "and" => vec![R::Rtype { f7: 0, f3: 7, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "or" => vec![R::Rtype { f7: 0, f3: 6, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "mul" => vec![R::Rtype { f7: 1, f3: 0, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "div" => vec![R::Rtype { f7: 1, f3: 4, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "divu" => vec![R::Rtype { f7: 1, f3: 5, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "rem" => vec![R::Rtype { f7: 1, f3: 6, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "remu" => vec![R::Rtype { f7: 1, f3: 7, rd: r(0)?, rs1: r(1)?, rs2: r(2)? }],
        "lb" => { let (b, o) = memref(a[1])?; vec![R::Itype { op: 0x03, f3: 0, rd: r(0)?, rs1: b, imm: o }] }
        "lbu" => { let (b, o) = memref(a[1])?; vec![R::Itype { op: 0x03, f3: 4, rd: r(0)?, rs1: b, imm: o }] }
        "lw" => { let (b, o) = memref(a[1])?; vec![R::Itype { op: 0x03, f3: 2, rd: r(0)?, rs1: b, imm: o }] }
        "ld" => { let (b, o) = memref(a[1])?; vec![R::Itype { op: 0x03, f3: 3, rd: r(0)?, rs1: b, imm: o }] }
        "sb" => { let (b, o) = memref(a[1])?; vec![R::Stype { f3: 0, rs1: b, rs2: r(0)?, imm: o }] }
        "sw" => { let (b, o) = memref(a[1])?; vec![R::Stype { f3: 2, rs1: b, rs2: r(0)?, imm: o }] }
        "sd" => { let (b, o) = memref(a[1])?; vec![R::Stype { f3: 3, rs1: b, rs2: r(0)?, imm: o }] }
        "beq" => vec![R::Btype { f3: 0, rs1: r(0)?, rs2: r(1)?, lbl: a[2].into() }],
        "bne" => vec![R::Btype { f3: 1, rs1: r(0)?, rs2: r(1)?, lbl: a[2].into() }],
        "blt" => vec![R::Btype { f3: 4, rs1: r(0)?, rs2: r(1)?, lbl: a[2].into() }],
        "bge" => vec![R::Btype { f3: 5, rs1: r(0)?, rs2: r(1)?, lbl: a[2].into() }],
        "bltu" => vec![R::Btype { f3: 6, rs1: r(0)?, rs2: r(1)?, lbl: a[2].into() }],
        "bgeu" => vec![R::Btype { f3: 7, rs1: r(0)?, rs2: r(1)?, lbl: a[2].into() }],
        "beqz" => vec![R::Btype { f3: 0, rs1: r(0)?, rs2: 0, lbl: a[1].into() }],
        "bnez" => vec![R::Btype { f3: 1, rs1: r(0)?, rs2: 0, lbl: a[1].into() }],
        "j" => vec![R::Jtype { rd: 0, lbl: a[0].into() }],
        "jal" => vec![R::Jtype { rd: r(0)?, lbl: a[1].into() }],
        "jalr" => vec![R::Itype { op: 0x67, f3: 0, rd: r(0)?, rs1: r(1)?, imm: imm(2)? }],
        _ => return Err(format!("unknown riscv op {op}")),
    })
}

fn enc_r(f7: u32, f3: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x33
}
fn enc_i(op: u32, f3: u32, rd: u32, rs1: u32, imm: i32) -> u32 {
    (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op
}
fn enc_s(f3: u32, rs1: u32, rs2: u32, imm: i32) -> u32 {
    let i = imm as u32;
    (((i >> 5) & 0x7f) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((i & 0x1f) << 7) | 0x23
}
fn enc_b(f3: u32, rs1: u32, rs2: u32, imm: i32) -> u32 {
    let i = imm as u32;
    (((i >> 12) & 1) << 31) | (((i >> 5) & 0x3f) << 25) | (rs2 << 20) | (rs1 << 15)
        | (f3 << 12) | (((i >> 1) & 0xf) << 8) | (((i >> 11) & 1) << 7) | 0x63
}
fn enc_j(rd: u32, imm: i32) -> u32 {
    let i = imm as u32;
    (((i >> 20) & 1) << 31) | (((i >> 1) & 0x3ff) << 21) | (((i >> 11) & 1) << 20)
        | (((i >> 12) & 0xff) << 12) | (rd << 7) | 0x6f
}

/// Assemble RISC-V text to little-endian machine code. Labels resolve in two passes plus branch
/// relaxation: a conditional branch reaches +/-4 KiB, so one whose label is farther becomes the
/// inverted branch over a `jal x0, label` (+/-1 MiB). Long forms only grow the code, so the
/// layout is iterated to a fixed point; a jump out of `jal` range is an error, never truncated.
pub fn assemble_riscv(asm: &str) -> Result<Vec<u8>, String> {
    let mut prog: Vec<R> = Vec::new();
    let mut labels: BTreeMap<String, usize> = BTreeMap::new();
    for line in asm.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('.') { continue; }
        if let Some(name) = t.strip_suffix(':') {
            labels.insert(name.trim().to_string(), prog.len());
            continue;
        }
        prog.extend(parse_line(t)?);
    }
    let target = |lbl: &str| labels.get(lbl).copied().ok_or_else(|| format!("undefined label {lbl}"));
    // Byte address of every instruction (and of the end, where a trailing label points).
    let layout = |long: &[bool]| -> Vec<i64> {
        let mut addr = Vec::with_capacity(prog.len() + 1);
        let mut at = 0i64;
        for &l in long {
            addr.push(at);
            at += if l { 8 } else { 4 };
        }
        addr.push(at);
        addr
    };
    let mut long = vec![false; prog.len()];
    loop {
        let addr = layout(&long);
        let mut changed = false;
        for (i, ins) in prog.iter().enumerate() {
            if let R::Btype { lbl, .. } = ins {
                let off = addr[target(lbl)?] - addr[i];
                if !long[i] && !(-4096..4096).contains(&off) {
                    long[i] = true;
                    changed = true;
                }
            }
        }
        if !changed { break; }
    }
    let addr = layout(&long);
    let jal_off = |from: i64, lbl: &str| -> Result<i32, String> {
        let off = addr[target(lbl)?] - from;
        if !(-(1 << 20)..(1 << 20)).contains(&off) {
            return Err(format!("jump to {lbl} ({off} bytes) is out of JAL range"));
        }
        Ok(off as i32)
    };
    let mut out = Vec::with_capacity(addr[prog.len()] as usize);
    for (i, ins) in prog.iter().enumerate() {
        let w = match ins {
            R::Rtype { f7, f3, rd, rs1, rs2 } => enc_r(*f7, *f3, *rd, *rs1, *rs2),
            R::Itype { op, f3, rd, rs1, imm } => enc_i(*op, *f3, *rd, *rs1, *imm),
            R::Stype { f3, rs1, rs2, imm } => enc_s(*f3, *rs1, *rs2, *imm),
            R::Lui { rd, imm } => (imm << 12) | (rd << 7) | 0x37,
            R::Ecall => 0x0000_0073,
            R::Btype { f3, rs1, rs2, lbl } if long[i] => {
                // Inverted condition (beq<->bne, blt<->bge, bltu<->bgeu) skips the jump.
                out.extend_from_slice(&enc_b(*f3 ^ 1, *rs1, *rs2, 8).to_le_bytes());
                enc_j(0, jal_off(addr[i] + 4, lbl)?)
            }
            R::Btype { f3, rs1, rs2, lbl } => enc_b(*f3, *rs1, *rs2, (addr[target(lbl)?] - addr[i]) as i32),
            R::Jtype { rd, lbl } => enc_j(*rd, jal_off(addr[i], lbl)?),
        };
        out.extend_from_slice(&w.to_le_bytes());
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Bounded RV64IM model core (verification only; not silicon).
// ---------------------------------------------------------------------------

fn rd_mem(mem: &BTreeMap<u64, u8>, addr: u64, n: usize) -> u64 {
    let mut v = 0u64;
    for k in 0..n { v |= (*mem.get(&(addr + k as u64)).unwrap_or(&0) as u64) << (8 * k); }
    v
}
fn wr_mem(mem: &mut BTreeMap<u64, u8>, addr: u64, n: usize, v: u64) {
    for k in 0..n { mem.insert(addr + k as u64, ((v >> (8 * k)) & 0xff) as u8); }
}
fn sx(v: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((v << shift) as i64) >> shift
}

/// Execute emitted RV64IM bytes with a0..a2 = args; returns a0 at the outermost ret.
pub fn run(code: &[u8], args: [i64; 3]) -> Result<i64, String> {
    let mut reg = [0i64; 32];
    let mut mem: BTreeMap<u64, u8> = BTreeMap::new();
    reg[2] = 0x80000; // sp
    reg[10] = args[0]; reg[11] = args[1]; reg[12] = args[2];
    reg[1] = 0; // ra sentinel: outermost ret halts
    let mut pc: u64 = 0;
    for _ in 0..1_000_000 {
        if pc as usize + 4 > code.len() { return Err("pc out of range".into()); }
        let w = u32::from_le_bytes([code[pc as usize], code[pc as usize + 1], code[pc as usize + 2], code[pc as usize + 3]]);
        let op = w & 0x7f;
        let rd = ((w >> 7) & 31) as usize;
        let f3 = (w >> 12) & 7;
        let rs1 = ((w >> 15) & 31) as usize;
        let rs2 = ((w >> 20) & 31) as usize;
        let f7 = w >> 25;
        let imm_i = sx((w >> 20) as u64, 12);
        let imm_s = sx((((w >> 25) << 5) | ((w >> 7) & 31)) as u64, 12);
        let imm_b = sx(((((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3f) << 5) | (((w >> 8) & 0xf) << 1)) as u64, 13);
        let imm_j = sx(((((w >> 31) & 1) << 20) | (((w >> 12) & 0xff) << 12) | (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3ff) << 1)) as u64, 21);
        let mut next = pc + 4;
        let mut wv: Option<i64> = None;
        match op {
            0x37 => wv = Some((w as i32 as i64) & !0xfff), // lui sign-extends bit 31 on RV64
            0x13 => wv = Some(match f3 {
                0 => reg[rs1].wrapping_add(imm_i),
                1 => reg[rs1].wrapping_shl((imm_i as u32) & 0x3f),
                3 => ((reg[rs1] as u64) < (imm_i as u64)) as i64,
                4 => reg[rs1] ^ imm_i,
                5 => {
                    let sh = (imm_i as u32) & 0x3f;
                    if (w >> 26) == 0x10 {
                        reg[rs1].wrapping_shr(sh)
                    } else {
                        ((reg[rs1] as u64).wrapping_shr(sh)) as i64
                    }
                }
                6 => reg[rs1] | imm_i,
                7 => reg[rs1] & imm_i,
                _ => return Err(format!("bad I f3 {f3}")),
            }),
            0x03 => {
                let addr = (reg[rs1].wrapping_add(imm_i)) as u64;
                wv = Some(match f3 {
                    0 => sx(rd_mem(&mem, addr, 1), 8),
                    2 => sx(rd_mem(&mem, addr, 4), 32),
                    3 => rd_mem(&mem, addr, 8) as i64,
                    4 => rd_mem(&mem, addr, 1) as i64,
                    _ => return Err(format!("bad load f3 {f3}")),
                });
            }
            0x23 => {
                let addr = (reg[rs1].wrapping_add(imm_s)) as u64;
                let n = match f3 {
                    0 => 1,
                    2 => 4,
                    3 => 8,
                    _ => return Err(format!("bad store f3 {f3}")),
                };
                wr_mem(&mut mem, addr, n, reg[rs2] as u64);
            }
            0x33 => {
                let (a, b) = (reg[rs1], reg[rs2]);
                wv = Some(match (f7, f3) {
                    (0, 0) => a.wrapping_add(b),
                    (0x20, 0) => a.wrapping_sub(b),
                    (0, 1) => a.wrapping_shl((b as u32) & 0x3f),
                    (0, 4) => a ^ b,
                    (0, 5) => ((a as u64).wrapping_shr((b as u32) & 0x3f)) as i64,
                    (0x20, 5) => a.wrapping_shr((b as u32) & 0x3f),
                    (0, 7) => a & b,
                    (0, 6) => a | b,
                    (0, 2) => (a < b) as i64,
                    (0, 3) => ((a as u64) < (b as u64)) as i64,
                    (1, 0) => a.wrapping_mul(b),
                    (1, 4) => if b == 0 { -1 } else { a.wrapping_div(b) },
                    (1, 5) => if b == 0 { -1 } else { ((a as u64) / (b as u64)) as i64 },
                    (1, 6) => if b == 0 { a } else { a.wrapping_rem(b) },
                    (1, 7) => if b == 0 { a } else { ((a as u64) % (b as u64)) as i64 },
                    _ => return Err(format!("bad R f7 {f7} f3 {f3}")),
                });
            }
            0x63 => {
                let (a, b) = (reg[rs1], reg[rs2]);
                let take = match f3 {
                    0 => a == b,
                    1 => a != b,
                    4 => a < b,
                    5 => a >= b,
                    6 => (a as u64) < (b as u64),
                    7 => (a as u64) >= (b as u64),
                    _ => return Err("bad B".into()),
                };
                if take { next = (pc as i64 + imm_b) as u64; }
            }
            0x6f => { if rd != 0 { reg[rd] = (pc + 4) as i64; } next = (pc as i64 + imm_j) as u64; }
            0x67 => {
                let t = (reg[rs1].wrapping_add(imm_i)) as u64 & !1;
                if rd != 0 { reg[rd] = (pc + 4) as i64; }
                if t == 0 { return Ok(reg[10]); }
                next = t;
            }
            _ => return Err(format!("bad opcode {op:#x}")),
        }
        if let Some(v) = wv { if rd != 0 { reg[rd] = v; } }
        reg[0] = 0;
        pc = next;
    }
    Err("fuel exhausted".into())
}

// ---------------------------------------------------------------------------
// Standalone static Linux ELF64 (`EM_RISCV = 243`) binary emitter & verifier
// ---------------------------------------------------------------------------

/// Emit a zero-LLVM, standalone static Linux `ELF64` (`EM_RISCV = 243`, soft-float RV64IM)
/// executable that loads `args` into `a0..a2`, invokes the RCE-compiled kernel `kernel_asm`,
/// formats the signed 64-bit return value as decimal ASCII + newline on the stack, writes it
/// to `STDOUT_FILENO` via `SYS_write` (`64`), and exits cleanly via `SYS_exit` (`93`).
pub fn emit_elf64_linux(kernel_asm: &str, args: [i64; 3]) -> Result<Vec<u8>, String> {
    let wrapped = format!(
        "__start:\n\
         li a0, {}\n\
         li a1, {}\n\
         li a2, {}\n\
         jal ra, __rce_entry\n\
         addi sp, sp, -32\n\
         addi t2, sp, 31\n\
         li t5, 10\n\
         sb t5, 0(t2)\n\
         mv t0, a0\n\
         li t4, 0\n\
         bge t0, zero, __fmt_pos\n\
         li t4, 1\n\
         sub t0, zero, t0\n\
         __fmt_pos:\n\
         bne t0, zero, __fmt_loop\n\
         addi t2, t2, -1\n\
         li t3, 48\n\
         sb t3, 0(t2)\n\
         j __fmt_sign\n\
         __fmt_loop:\n\
         remu t1, t0, t5\n\
         divu t0, t0, t5\n\
         addi t1, t1, 48\n\
         addi t2, t2, -1\n\
         sb t1, 0(t2)\n\
         bne t0, zero, __fmt_loop\n\
         __fmt_sign:\n\
         beq t4, zero, __fmt_write\n\
         addi t2, t2, -1\n\
         li t3, 45\n\
         sb t3, 0(t2)\n\
         __fmt_write:\n\
         addi t6, sp, 32\n\
         sub a2, t6, t2\n\
         mv a1, t2\n\
         li a0, 1\n\
         li a7, 64\n\
         ecall\n\
         li a0, 0\n\
         li a7, 93\n\
         ecall\n\
         __rce_entry:\n\
         {kernel_asm}\n",
        args[0], args[1], args[2]
    );
    let text = assemble_riscv(&wrapped)?;

    const BASE_VADDR: u64 = 0x10000;
    const HEADER_PAD: usize = 0x80; // 64B Elf64_Ehdr + 56B Elf64_Phdr + 8B alignment pad
    let entry_vaddr = BASE_VADDR + HEADER_PAD as u64;
    let total_size = (HEADER_PAD + text.len()) as u64;

    let mut elf = Vec::with_capacity(HEADER_PAD + text.len());
    // Elf64_Ehdr (64 bytes)
    elf.extend_from_slice(&[
        0x7f, b'E', b'L', b'F', // EI_MAG
        2,                      // EI_CLASS = ELFCLASS64
        1,                      // EI_DATA = ELFDATA2LSB
        1,                      // EI_VERSION = EV_CURRENT
        0,                      // EI_OSABI = ELFOSABI_NONE
        0, 0, 0, 0, 0, 0, 0, 0, // EI_PAD
    ]);
    elf.extend_from_slice(&2u16.to_le_bytes());     // e_type = ET_EXEC
    elf.extend_from_slice(&243u16.to_le_bytes());   // e_machine = EM_RISCV
    elf.extend_from_slice(&1u32.to_le_bytes());     // e_version
    elf.extend_from_slice(&entry_vaddr.to_le_bytes()); // e_entry
    elf.extend_from_slice(&64u64.to_le_bytes());    // e_phoff
    elf.extend_from_slice(&0u64.to_le_bytes());     // e_shoff
    elf.extend_from_slice(&0u32.to_le_bytes());     // e_flags = soft-float RV64IM
    elf.extend_from_slice(&64u16.to_le_bytes());    // e_ehsize
    elf.extend_from_slice(&56u16.to_le_bytes());    // e_phentsize
    elf.extend_from_slice(&1u16.to_le_bytes());     // e_phnum
    elf.extend_from_slice(&0u16.to_le_bytes());     // e_shentsize
    elf.extend_from_slice(&0u16.to_le_bytes());     // e_shnum
    elf.extend_from_slice(&0u16.to_le_bytes());     // e_shstrndx

    // Elf64_Phdr (56 bytes)
    elf.extend_from_slice(&1u32.to_le_bytes());          // p_type = PT_LOAD
    elf.extend_from_slice(&5u32.to_le_bytes());          // p_flags = PF_R | PF_X
    elf.extend_from_slice(&0u64.to_le_bytes());          // p_offset
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());    // p_vaddr
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());    // p_paddr
    elf.extend_from_slice(&total_size.to_le_bytes());    // p_filesz
    elf.extend_from_slice(&total_size.to_le_bytes());    // p_memsz
    elf.extend_from_slice(&0x1000u64.to_le_bytes());     // p_align

    while elf.len() < HEADER_PAD {
        elf.push(0);
    }
    elf.extend_from_slice(&text);
    Ok(elf)
}

/// Validate and execute a standalone static RISC-V `ELF64` image on the bounded RV64IM model
/// core (handling Linux `SYS_write = 64` and `SYS_exit = 93`), returning `(stdout, exit_code)`.
/// Labelled as model verification; real user-mode execution is cross-checked via `qemu-riscv64`.
pub fn run_elf64(elf: &[u8]) -> Result<(String, i64), String> {
    if elf.len() < 120 || &elf[0..4] != b"\x7fELF" {
        return Err("not an ELF64 image".into());
    }
    if elf[4] != 2 || elf[5] != 1 {
        return Err("expected little-endian ELFCLASS64".into());
    }
    let e_machine = u16::from_le_bytes([elf[18], elf[19]]);
    if e_machine != 243 {
        return Err(format!("expected EM_RISCV (243), got {e_machine}"));
    }
    let e_entry = u64::from_le_bytes(elf[24..32].try_into().unwrap());
    let e_phoff = u64::from_le_bytes(elf[32..40].try_into().unwrap()) as usize;
    let e_phnum = u16::from_le_bytes([elf[56], elf[57]]) as usize;

    let mut mem: BTreeMap<u64, u8> = BTreeMap::new();
    for ph in 0..e_phnum {
        let off = e_phoff + ph * 56;
        if off + 56 > elf.len() {
            return Err("truncated program header".into());
        }
        let p_type = u32::from_le_bytes(elf[off..off + 4].try_into().unwrap());
        if p_type != 1 {
            continue;
        }
        let p_offset = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap()) as usize;
        let p_vaddr = u64::from_le_bytes(elf[off + 16..off + 24].try_into().unwrap());
        let p_filesz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
        if p_offset + p_filesz > elf.len() {
            return Err("PT_LOAD exceeds ELF length".into());
        }
        for (k, &byte) in elf[p_offset..p_offset + p_filesz].iter().enumerate() {
            mem.insert(p_vaddr + k as u64, byte);
        }
    }

    let mut reg = [0i64; 32];
    reg[2] = 0x7fff_f000; // 16B-aligned user stack
    let mut pc = e_entry;
    let mut stdout_bytes: Vec<u8> = Vec::new();

    for _ in 0..1_000_000 {
        let w = rd_mem(&mem, pc, 4) as u32;
        if w == 0 {
            return Err(format!("executed zero word at pc={pc:#x}"));
        }
        if w == 0x0000_0073 {
            // Linux riscv64 syscall ABI: a7 = nr, a0..a5 = args
            match reg[17] {
                64 => {
                    // SYS_write(fd=a0, buf=a1, count=a2)
                    let buf = reg[11] as u64;
                    let count = reg[12].max(0) as usize;
                    for k in 0..count {
                        stdout_bytes.push(*mem.get(&(buf + k as u64)).unwrap_or(&0));
                    }
                    reg[10] = count as i64;
                    pc += 4;
                    continue;
                }
                93 | 94 => {
                    // SYS_exit / SYS_exit_group
                    let out = String::from_utf8_lossy(&stdout_bytes).into_owned();
                    return Ok((out, reg[10]));
                }
                other => return Err(format!("unsupported riscv64 syscall {other}")),
            }
        }
        let op = w & 0x7f;
        let rd = ((w >> 7) & 31) as usize;
        let f3 = (w >> 12) & 7;
        let rs1 = ((w >> 15) & 31) as usize;
        let rs2 = ((w >> 20) & 31) as usize;
        let f7 = w >> 25;
        let imm_i = sx((w >> 20) as u64, 12);
        let imm_s = sx((((w >> 25) << 5) | ((w >> 7) & 31)) as u64, 12);
        let imm_b = sx(
            ((((w >> 31) & 1) << 12)
                | (((w >> 7) & 1) << 11)
                | (((w >> 25) & 0x3f) << 5)
                | (((w >> 8) & 0xf) << 1)) as u64,
            13,
        );
        let imm_j = sx(
            ((((w >> 31) & 1) << 20)
                | (((w >> 12) & 0xff) << 12)
                | (((w >> 20) & 1) << 11)
                | (((w >> 21) & 0x3ff) << 1)) as u64,
            21,
        );
        let mut next = pc + 4;
        let mut wv: Option<i64> = None;
        match op {
            0x37 => wv = Some((w as i32 as i64) & !0xfff),
            0x13 => {
                wv = Some(match f3 {
                    0 => reg[rs1].wrapping_add(imm_i),
                    1 => reg[rs1].wrapping_shl((imm_i as u32) & 0x3f),
                    3 => ((reg[rs1] as u64) < (imm_i as u64)) as i64,
                    4 => reg[rs1] ^ imm_i,
                    5 => {
                        let sh = (imm_i as u32) & 0x3f;
                        if (w >> 26) == 0x10 {
                            reg[rs1].wrapping_shr(sh)
                        } else {
                            ((reg[rs1] as u64).wrapping_shr(sh)) as i64
                        }
                    }
                    6 => reg[rs1] | imm_i,
                    7 => reg[rs1] & imm_i,
                    _ => return Err(format!("bad I f3 {f3}")),
                })
            }
            0x03 => {
                let addr = (reg[rs1].wrapping_add(imm_i)) as u64;
                wv = Some(match f3 {
                    0 => sx(rd_mem(&mem, addr, 1), 8),
                    2 => sx(rd_mem(&mem, addr, 4), 32),
                    3 => rd_mem(&mem, addr, 8) as i64,
                    4 => rd_mem(&mem, addr, 1) as i64,
                    _ => return Err(format!("bad load f3 {f3}")),
                });
            }
            0x23 => {
                let addr = (reg[rs1].wrapping_add(imm_s)) as u64;
                let n = match f3 {
                    0 => 1,
                    2 => 4,
                    3 => 8,
                    _ => return Err(format!("bad store f3 {f3}")),
                };
                wr_mem(&mut mem, addr, n, reg[rs2] as u64);
            }
            0x33 => {
                let (a, b) = (reg[rs1], reg[rs2]);
                wv = Some(match (f7, f3) {
                    (0, 0) => a.wrapping_add(b),
                    (0x20, 0) => a.wrapping_sub(b),
                    (0, 1) => a.wrapping_shl((b as u32) & 0x3f),
                    (0, 4) => a ^ b,
                    (0, 5) => ((a as u64).wrapping_shr((b as u32) & 0x3f)) as i64,
                    (0x20, 5) => a.wrapping_shr((b as u32) & 0x3f),
                    (0, 7) => a & b,
                    (0, 6) => a | b,
                    (0, 2) => (a < b) as i64,
                    (0, 3) => ((a as u64) < (b as u64)) as i64,
                    (1, 0) => a.wrapping_mul(b),
                    (1, 4) => if b == 0 { -1 } else { a.wrapping_div(b) },
                    (1, 5) => if b == 0 { -1 } else { ((a as u64) / (b as u64)) as i64 },
                    (1, 6) => if b == 0 { a } else { a.wrapping_rem(b) },
                    (1, 7) => if b == 0 { a } else { ((a as u64) % (b as u64)) as i64 },
                    _ => return Err(format!("bad R f7 {f7} f3 {f3}")),
                });
            }
            0x63 => {
                let (a, b) = (reg[rs1], reg[rs2]);
                let take = match f3 {
                    0 => a == b,
                    1 => a != b,
                    4 => a < b,
                    5 => a >= b,
                    6 => (a as u64) < (b as u64),
                    7 => (a as u64) >= (b as u64),
                    _ => return Err("bad B".into()),
                };
                if take {
                    next = (pc as i64 + imm_b) as u64;
                }
            }
            0x6f => {
                if rd != 0 {
                    reg[rd] = (pc + 4) as i64;
                }
                next = (pc as i64 + imm_j) as u64;
            }
            0x67 => {
                let t = (reg[rs1].wrapping_add(imm_i)) as u64 & !1;
                if rd != 0 {
                    reg[rd] = (pc + 4) as i64;
                }
                next = t;
            }
            _ => return Err(format!("bad opcode {op:#x}")),
        }
        if let Some(v) = wv {
            if rd != 0 {
                reg[rd] = v;
            }
        }
        reg[0] = 0;
        pc = next;
    }
    Err("fuel exhausted".into())
}