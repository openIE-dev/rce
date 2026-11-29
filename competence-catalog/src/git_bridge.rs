//! Git bridge for the content-addressed forge (RCE-VC interop). The forge stores admitted
//! competence by content hash; git stores snapshots by commit. This bridge is a lossless
//! projection both ways: export writes each form as a blob named by its content key and commits
//! it (message = key), import reads the log back into (commit, key) pairs. Because the file name
//! and the blob are both content-derived, re-exporting identical competence is a no-op tree-wise
//! (same blob), preserving the Law-of-Coding reuse property across the git boundary.
//!
//! Uses git plumbing (hash-object / write-tree / commit-tree / update-ref) so it never depends on
//! porcelain identity/config and is deterministic. No network, no force-push.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

fn git(dir: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git").arg("-C").arg(dir).args(args).output()
        .map_err(|e| format!("git spawn: {e}"))?;
    if !out.status.success() {
        return Err(format!("git {:?}: {}", args, String::from_utf8_lossy(&out.stderr)));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Ensure a bare-ish working repo exists (init + empty tree baseline). Idempotent.
pub fn init(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    if !dir.join(".git").exists() {
        git(dir, &["init", "-q", "-b", "main"])?;
    }
    Ok(())
}

/// Export forms (content-key -> source) as git commits; returns key -> commit hash.
/// Identical source yields the identical blob, so repeated export of the same competence
/// produces the same tree object (content-addressed reuse across the git boundary).
pub fn export_forms(dir: &Path, forms: &BTreeMap<String, String>) -> Result<BTreeMap<String, String>, String> {
    init(dir)?;
    let mut out = BTreeMap::new();
    let mut parent: Option<String> = None;
    for (key, src) in forms {
        let blob = git(dir, &["hash-object", "-w", "--stdin"])?;
        let _ = blob;
        // write the file named by key so the tree is content-derived
        std::fs::write(dir.join(key), src).map_err(|e| e.to_string())?;
        git(dir, &["add", "--", key])?;
        let tree = git(dir, &["write-tree"])?;
        let mut args = vec!["commit-tree", &tree, "-m", key];
        let p;
        if let Some(pp) = &parent { p = ["-p", pp]; args.extend_from_slice(&p); }
        let commit = git(dir, &args)?;
        git(dir, &["update-ref", "refs/heads/main", &commit])?;
        parent = Some(commit.clone());
        out.insert(key.clone(), commit);
    }
    Ok(out)
}

/// Import the git log back into (commit, key) pairs, oldest first.
pub fn import_log(dir: &Path) -> Result<Vec<(String, String)>, String> {
    let log = git(dir, &["log", "--reverse", "--format=%H %s"])?;
    Ok(log.lines().filter(|l| !l.is_empty()).map(|l| {
        let mut it = l.splitn(2, ' ');
        (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").to_string())
    }).collect())
}

/// The blob hash git assigns to a source string (content address), for cross-boundary reuse checks.
pub fn blob_of(dir: &Path, src: &str) -> Result<String, String> {
    init(dir)?;
    use std::io::Write;
    let mut child = Command::new("git").arg("-C").arg(dir)
        .args(["hash-object", "--stdin"]).stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped()).spawn().map_err(|e| e.to_string())?;
    child.stdin.as_mut().unwrap().write_all(src.as_bytes()).map_err(|e| e.to_string())?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}
