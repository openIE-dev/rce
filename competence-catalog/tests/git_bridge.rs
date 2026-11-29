use competence_catalog::git_bridge::{blob_of, export_forms, import_log};
use std::collections::BTreeMap;

fn tmpdir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("rce_gitbridge_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn export_import_roundtrip_and_content_address() {
    let d = tmpdir("rt");
    let mut forms = BTreeMap::new();
    forms.insert("k_add".to_string(), "return a+b;".to_string());
    forms.insert("k_mul".to_string(), "return a*b;".to_string());
    let commits = export_forms(&d, &forms).unwrap();
    assert_eq!(commits.len(), 2);
    let log = import_log(&d).unwrap();
    assert_eq!(log.len(), 2);
    // oldest first: k_add then k_mul (BTreeMap order)
    assert_eq!(log[0].1, "k_add");
    assert_eq!(log[1].1, "k_mul");
    assert_eq!(log[0].0, commits["k_add"]);
    // content address: identical source -> identical blob
    let b1 = blob_of(&d, "return a+b;").unwrap();
    let b2 = blob_of(&d, "return a+b;").unwrap();
    assert_eq!(b1, b2);
    let b3 = blob_of(&d, "return a*b;").unwrap();
    assert_ne!(b1, b3);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn reexport_identical_competence_is_same_blob() {
    let d = tmpdir("re");
    let mut f1 = BTreeMap::new();
    f1.insert("k".to_string(), "return a+b;".to_string());
    export_forms(&d, &f1).unwrap();
    let blob_first = blob_of(&d, "return a+b;").unwrap();
    // re-export same competence into a fresh repo: same blob hash (content-addressed reuse)
    let d2 = tmpdir("re2");
    export_forms(&d2, &f1).unwrap();
    let blob_second = blob_of(&d2, "return a+b;").unwrap();
    assert_eq!(blob_first, blob_second);
    let _ = std::fs::remove_dir_all(&d);
    let _ = std::fs::remove_dir_all(&d2);
}
