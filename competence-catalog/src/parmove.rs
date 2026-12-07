//! Parallel-move resolution: turn a set of simultaneous register copies into a sequence of
//! single moves, breaking cycles with one scratch location.
//!
//! A parallel move `{d1 <- s1, d2 <- s2, ...}` gives every destination the value its source held
//! *before* any copy runs. Lowering it naively in program order clobbers sources that are also
//! destinations (`f(b, a)` passed in the argument registers of `a` and `b` is the swap
//! `{x0 <- x1, x1 <- x0}`). The standard algorithm (Leroy, Rideau & Serpette, "Tilting at
//! windmills with Coq: formal verification of a compilation algorithm for parallel moves",
//! JAR 2008) repeatedly emits a move whose destination no pending move still reads; when none
//! is left, the pending moves form disjoint cycles, and saving one cycle member in the scratch
//! location turns that cycle into a chain. A `k`-cycle costs `k + 1` moves; acyclic parts cost
//! one move each; self-moves cost nothing.

/// Sequentialize the parallel move `moves` (pairs of `(destination, source)`).
///
/// Destinations must be distinct (one location cannot receive two values) and `scratch` must
/// appear in no pair; sources may repeat (one value copied to several destinations). Returns the
/// single moves `(destination, source)` to execute in order, or an error naming the violated
/// precondition.
pub fn sequentialize<L: Copy + Eq>(moves: &[(L, L)], scratch: L) -> Result<Vec<(L, L)>, String> {
    for (i, &(d, s)) in moves.iter().enumerate() {
        if d == scratch || s == scratch {
            return Err("parallel move: the scratch location appears in the move set".into());
        }
        if moves[..i].iter().any(|&(d2, _)| d2 == d) {
            return Err("parallel move: two moves write the same destination".into());
        }
    }
    let mut pending: Vec<(L, L)> = moves.iter().copied().filter(|&(d, s)| d != s).collect();
    let mut out = Vec::with_capacity(pending.len() + pending.len() / 2);
    while !pending.is_empty() {
        // Emit every move whose destination is no longer needed as a source.
        let mut progressed = false;
        let mut i = 0;
        while i < pending.len() {
            let d = pending[i].0;
            if pending.iter().all(|&(_, s)| s != d) {
                out.push(pending.swap_remove(i));
                progressed = true;
            } else {
                i += 1;
            }
        }
        if progressed || pending.is_empty() {
            continue;
        }
        // Only cycles remain: every pending destination is some pending move's source. Save one
        // destination in the scratch location and redirect its readers there; that frees it.
        let d = pending[0].0;
        out.push((scratch, d));
        for m in pending.iter_mut() {
            if m.1 == d {
                m.1 = scratch;
            }
        }
    }
    Ok(out)
}

/// Execute a move sequence on a register file (for checking resolutions).
pub fn simulate(regs: &mut [i64], seq: &[(usize, usize)]) {
    for &(d, s) in seq {
        regs[d] = regs[s];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(moves: &[(usize, usize)], n: usize) -> usize {
        let scratch = n;
        let seq = sequentialize(moves, scratch).unwrap();
        let mut regs: Vec<i64> = (0..=n as i64).map(|v| 100 + v).collect();
        let before = regs.clone();
        simulate(&mut regs, &seq);
        for &(d, s) in moves {
            assert_eq!(regs[d], before[s], "dst {d} <- src {s} in {moves:?} via {seq:?}");
        }
        for r in 0..n {
            if !moves.iter().any(|&(d, _)| d == r) {
                assert_eq!(regs[r], before[r], "untouched {r} in {moves:?} via {seq:?}");
            }
        }
        seq.len()
    }

    #[test]
    fn swap_three_cycle_fanout_and_identity() {
        assert_eq!(check(&[(0, 1), (1, 0)], 2), 3);
        assert_eq!(check(&[(0, 1), (1, 2), (2, 0)], 3), 4);
        assert_eq!(check(&[(1, 0), (2, 0), (0, 1)], 3), 4);
        assert_eq!(check(&[(0, 0), (1, 1)], 2), 0);
        assert_eq!(check(&[(3, 0), (4, 1)], 5), 2);
        // Two disjoint cycles plus a chain hanging off one of them.
        assert_eq!(check(&[(0, 1), (1, 0), (2, 3), (3, 2), (4, 0)], 5), 7);
    }

    #[test]
    fn every_permutation_of_six_registers() {
        // All 720 permutations of the six argument registers resolve correctly with at most
        // n + cycles moves.
        fn perms(k: usize, cur: &mut Vec<usize>, used: &mut [bool], f: &mut dyn FnMut(&[usize])) {
            if cur.len() == k {
                f(cur);
                return;
            }
            for i in 0..k {
                if !used[i] {
                    used[i] = true;
                    cur.push(i);
                    perms(k, cur, used, f);
                    cur.pop();
                    used[i] = false;
                }
            }
        }
        let mut count = 0;
        perms(6, &mut Vec::new(), &mut [false; 6], &mut |p: &[usize]| {
            let moves: Vec<(usize, usize)> = p.iter().enumerate().map(|(d, &s)| (d, s)).collect();
            let len = check(&moves, 6);
            let fixed = p.iter().enumerate().filter(|(d, &s)| *d == s).count();
            assert!(len <= (6 - fixed) + (6 - fixed) / 2);
            count += 1;
        });
        assert_eq!(count, 720);
    }

    #[test]
    fn rejects_bad_move_sets() {
        assert!(sequentialize(&[(0usize, 1usize), (0, 2)], 9).is_err());
        assert!(sequentialize(&[(0usize, 9usize)], 9).is_err());
    }
}
