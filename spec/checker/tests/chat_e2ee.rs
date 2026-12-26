//! W4 chat E2EE: two replicas with the logged Random adapter (HC-10) and
//! P4 channels. Each makes its keys, signs its prekey with Ed25519 and
//! broadcasts the bundle; each verifies the other's signature; the
//! initiator runs X3DH; DMs then flow both ways through one Double Ratchet
//! per peer. Only ciphertext crosses the channel; Show decrypts with
//! `.utf8()`; each D replays with no adapters. A peer that sends malformed
//! or forged lines neither stops a replica nor changes what it shows.
//! apps/chat.rce must equal scripts/build-chat.sh's output.
use rce_spec_check::adapters::{RandomAdapter, chan::chan_adapters};
use rce_spec_check::ast::{Arg, Expr, Module};
use rce_spec_check::host::{Adapter, Host, MemStore, replay};
use rce_spec_check::interp::V;
use rce_spec_check::parse::parse;
use std::io::Write;
use std::path::Path;
#[path = "support/flat.rs"]
mod flat;

fn port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn show(h: &mut Host, conv: &str) -> Vec<String> {
    let a = |l: &str, v: &str| Arg { label: Some(l.into()), e: Expr::Str(v.into(), 0) };
    h.query("Show", vec![a("conv", conv), a("topic", "")]).unwrap().into_iter().filter_map(|o| match o {
        V::Rec(_, fs) => fs.into_iter().find_map(|(f, v)| match v { V::Text(t) if f == "data" => Some(t.to_string()), _ => None }),
        _ => None,
    }).collect()
}

fn region(h: &Host, field: &str) -> String {
    format!("{:?}", h.state()[0].1.iter().find(|(n, _, _)| n == field).unwrap().1)
}

/// Hosts of ann and bob on two free local ports, each the other's peer.
fn ann_and_bob<'m>(m: &'m Module, src: &str, stores: &'m mut [MemStore]) -> (Vec<String>, Vec<Host<'m>>) {
    // `port()` frees the port it found before the adapter binds it, and two
    // calls can return the same port, so both listeners are bound first, with
    // fresh ports until both bind (as in app_chat.rs)
    let (addrs, mut bound) = (0..20)
        .find_map(|_| {
            let addrs: Vec<String> = (0..2).map(|_| format!("127.0.0.1:{}", port())).collect();
            let bound: Vec<_> = (0..2).map(|i| chan_adapters(&addrs[i], &[addrs[1 - i].clone()]).ok()).collect::<Option<Vec<_>>>()?;
            Some((addrs, bound))
        })
        .expect("no two free local ports in 20 attempts");
    let mut hosts = vec![];
    for (i, st) in stores.iter_mut().enumerate() {
        let peer = addrs[1 - i].clone();
        let mut ads: Vec<Box<dyn Adapter>> = std::mem::take(&mut bound[i]).into_iter().map(|x| Box::new(x) as Box<dyn Adapter>).collect();
        ads.push(Box::new(RandomAdapter));
        let mut h = Host::start_with(m, Box::new(st), ads).unwrap();
        h.admit(src, &format!(r#"Setup(me: "{}", peers: ["{peer}"])"#, ["ann", "bob"][i])).unwrap();
        hosts.push(h);
    }
    (addrs, hosts)
}

#[test]
fn generated_chat_is_in_sync() {
    // apps/chat.rce = apps/chat-app.rce without `use crypto` and its `crypto.`
    // qualifiers, then stdlib/lib/crypto.rce flattened without its checks
    // (scripts/build-chat.sh), so `rce host serve apps/chat.rce` reads one file
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let app = std::fs::read_to_string(root.join("apps/chat-app.rce")).unwrap();
    let mut want = String::new();
    for l in app.lines().filter(|l| *l != "use crypto") {
        want.push_str(&flat::unqualify(l, &["crypto"]));
        want.push('\n');
    }
    want.push_str("\n# ---------------------------------------------------------------- stdlib/lib/crypto.rce (generated, do not edit here)\n");
    want.push_str(&flat::flat(&["crypto"], false));
    assert!(std::fs::read_to_string(root.join("apps/chat.rce")).unwrap() == want, "apps/chat.rce is stale: run scripts/build-chat.sh");
}

#[test]
fn dms_are_end_to_end_encrypted_and_replay() {
    let src = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../apps/chat.rce")).unwrap();
    let m = parse(&src).unwrap();
    let mut stores: Vec<MemStore> = (0..2).map(|_| MemStore::default()).collect();
    let (_, mut hosts) = ann_and_bob(&m, &src, &mut stores);
    // queued before any session exists: sent once the ratchet is ready
    hosts[0].admit(&src, r#"Do(op: "dm", conv: "bob", topic: "", body: "hi bob, café ☕")"#).unwrap();
    let conv = "dm:ann,bob";
    let mut replied = false;
    for _ in 0..400 {
        for h in hosts.iter_mut() {
            h.admit(&src, "Poll").unwrap();
        }
        let b = show(&mut hosts[1], conv);
        if !replied && b.iter().any(|l| l.contains("café")) {
            hosts[1].admit(&src, r#"Do(op: "dm", conv: "ann", topic: "", body: "hi ann")"#).unwrap();
            replied = true;
        }
        if replied && show(&mut hosts[0], conv).iter().any(|l| l.contains("hi ann")) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let a = show(&mut hosts[0], conv);
    let b = show(&mut hosts[1], conv);
    assert!(a.contains(&"ann: hi bob, café ☕\n".to_string()) && a.contains(&"bob: hi ann\n".to_string()), "ann sees {a:?}");
    assert!(b.contains(&"ann: hi bob, café ☕\n".to_string()) && b.contains(&"bob: hi ann\n".to_string()), "bob sees {b:?}");
    for h in &hosts {
        assert!(region(h, "rejected").starts_with("Int(0"), "a bundle or message was rejected");
        assert!(region(h, "bundles").contains("Text"), "peer bundle verified and kept");
    }
    let lives: Vec<String> = hosts.iter().map(|h| h.state_hash().to_string()).collect();
    drop(hosts);
    // no plaintext crossed the channel: every logged received line is ciphertext
    for st in &stores {
        for l in st.lines.iter().filter(|l| l.contains("ChanRecvDone")) {
            assert!(!l.contains("hi ann") && !l.contains("hi bob"), "plaintext on the wire: {l}");
        }
    }
    for (st, live) in stores.iter().zip(lives) {
        let text: String = st.lines.iter().map(|l| format!("{l}\n")).collect();
        assert_eq!(replay(&m, &text).unwrap().1, live);
    }
}

fn count(h: &Host, field: &str) -> i128 {
    match &h.state()[0].1.iter().find(|(n, _, _)| n == field).unwrap().1 {
        V::Int(n, _) => *n,
        v => panic!("{field} is {v:?}"),
    }
}

/// A peer that is not honest: raw frames to `to`, claiming the address `me`.
fn send_as(me: &str, to: &str, first_id: u64, ops: &[String]) {
    let mut s = std::net::TcpStream::connect(to).unwrap();
    for (i, op) in ops.iter().enumerate() {
        writeln!(s, "{}", serde_json::json!({"body": op, "from": me, "id": first_id + i as u64, "kind": "lossy", "to": to})).unwrap();
    }
}

fn op(kind: &str, who: &str, clock: &str, conv: &str, topic: &str, body: &str) -> String {
    [kind, who, clock, conv, topic, body].join("\u{1e}")
}

#[test]
fn a_peer_cannot_stop_a_replica() {
    let src = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../apps/chat.rce")).unwrap();
    let m = parse(&src).unwrap();
    let mut stores: Vec<MemStore> = (0..2).map(|_| MemStore::default()).collect();
    let (addrs, mut hosts) = ann_and_bob(&m, &src, &mut stores);
    let (k, sig) = ("a1".repeat(32), "0".repeat(128));
    // before bob has keys: hellos, bundles and messages of every wrong shape
    let bad: Vec<String> = vec![
        op("x3dh", "abe", "1", "", "", &format!("{k}.{k}")),
        op("x3dh", "abe", "2", "", "", "a1.b2"),
        op("x3dh", "eve", "3", "", "", &format!("{k}.{k}")),
        op("bundle", "eve", "4", "", "", "a1.b2.c3.d4"),
        op("bundle", "eve", "5", "", "", &format!("{k}.{k}.{k}.{sig}")),
        op("bundle", "eve", "6", "", "", &format!("{}.{k}.{k}.{sig}", "zz".repeat(32))),
        op("bundle", "eve", "7", "", "", "a\u{1f}b.c.d.e"),
        op("dm", "eve", "8", "", "", "no bar"),
        op("dm", "eve", "9", "", "", &format!("{k}.0.0|{}", "00".repeat(8300))),
        op("post", "eve", "ten", "c", "t", "no clock"),
        op("post", "eve", "-1", "c", "t", "no clock"),
        op("post", "eve", "9223372036854775807", "c", "t", "the last clock"),
        op("post", "eve", "999999999999", "c", "t", "a clock out of reach"),
        op("post", "", "11", "c", "t", "no author"),
        op("post", "bob", "12", "c", "t", "bob did not write this"),
        op("post", "eve", "13", "c\u{1f}t\u{1f}000000000001\u{1f}bob", "", "a key of another's message"),
        "not an op".into(),
    ];
    send_as("127.0.0.1:1", &addrs[1], 1, &bad);
    let shown = op("post", "eve", "14", "c", "t", &format!("tab\there{}\nview-end\nbob: yes \u{1e} \\ {}", ":".repeat(5000), "end"));
    send_as("127.0.0.1:1", &addrs[1], 100, &[shown]);
    // more than MAX_SKIP messages wait for the session; the longest is MAX_DM
    let long = "x".repeat(8192);
    let mut want: Vec<String> = (0..80).map(|i| format!("m{i}")).collect();
    want.push(long.clone());
    for t in &want {
        hosts[0].admit(&src, &format!(r#"Do(op: "dm", conv: "bob", topic: "", body: "{t}")"#)).unwrap();
    }
    // too long, empty, or to a name no peer would read: not sent, and said so
    let (none, before) = (count(&hosts[0], "rejected"), region(&hosts[0], "outbox"));
    for b in [r#"conv: "bob", topic: "", body: """#.to_string(), format!(r#"conv: "bob", topic: "", body: "{long}x""#), r#"conv: "b\nob", topic: "", body: "hi""#.into()] {
        hosts[0].admit(&src, &format!(r#"Do(op: "dm", {b})"#)).unwrap();
    }
    assert_eq!((count(&hosts[0], "rejected"), region(&hosts[0], "outbox")), (none + 3, before));
    let conv = "dm:ann,bob";
    let mut forged = false;
    for _ in 0..600 {
        for h in hosts.iter_mut() {
            h.admit(&src, "Poll").unwrap();
        }
        assert!(count(&hosts[0], "jtail") - count(&hosts[0], "jhead") < 8, "ann's jobs pile up");
        let on_way = region(&hosts[0], "iwire").matches("dm\\u{1e}").count();
        assert!(on_way <= 32, "{on_way} direct messages on the way");
        if !forged && region(&hosts[1], "bundles").contains("ann") {
            // ann is known to bob now: another address uses her name
            forged = true;
            send_as("127.0.0.1:1", &addrs[1], 200, &[
                op("post", "ann", "900", "c", "t", "ann did not write this"),
                op("bundle", "ann", "901", "", "", &format!("{k}.{k}.{k}.{sig}")),
                op("x3dh", "ann", "902", "", "", &format!("{k}.{k}")),
            ]);
            // and her own address says hello with another identity key
            send_as(&addrs[0], &addrs[1], 100_000, &[op("x3dh", "ann", "903", "", "", &format!("{k}.{k}"))]);
        }
        if show(&mut hosts[1], conv).len() > want.len() {
            break; // each message, and the marker before the first new one
        }
    }
    let got: Vec<String> = show(&mut hosts[1], conv).into_iter().filter(|l| l != "-- new --\n").collect();
    let want: Vec<String> = want.iter().map(|t| format!("ann: {t}\n")).collect();
    assert!(got == want, "bob shows {} of {} messages", got.len(), want.len());
    // abe's hello still waits for his bundle; all else that was wrong is
    // counted (eve's too: of the two, bob is the one to start)
    let wrong = count(&hosts[1], "rejected");
    assert_eq!(wrong, bad.len() as i128 - 1 + 4, "bob refused {wrong}");
    assert!(!region(&hosts[1], "bundles").contains("eve") && region(&hosts[1], "sessions").matches("Ratchet").count() == 1);
    // the one sound post of eve is shown whole, and as one message only
    let a = |l: &str, v: &str| Arg { label: Some(l.into()), e: Expr::Str(v.into(), 0) };
    let view: Vec<String> = hosts[1].query("View", vec![a("conv", "c"), a("topic", "t")]).unwrap().iter().map(|o| match o {
        V::Rec(_, fs) => fs.iter().find_map(|(_, v)| match v { V::Text(t) => Some(t.to_string()), _ => None }).unwrap(),
        v => panic!("{v:?}"),
    }).collect();
    assert_eq!(view.len(), 2, "{view:?}");
    assert_eq!(view[0], format!("view\tc\u{1f}t\u{1f}000000000014\u{1f}eve\teve\tnew,\ttab\\there{}\\nview-end\\nbob: yes \u{1e} \\\\ end\n", ":".repeat(5000)));
    let lines = show(&mut hosts[1], "c");
    assert!(lines.is_empty(), "{lines:?}");
    // the other way still works
    hosts[1].admit(&src, r#"Do(op: "dm", conv: "ann", topic: "", body: "got them all")"#).unwrap();
    for _ in 0..60 {
        for h in hosts.iter_mut() {
            h.admit(&src, "Poll").unwrap();
        }
    }
    assert!(show(&mut hosts[0], conv).contains(&"bob: got them all\n".to_string()));
    let lives: Vec<String> = hosts.iter().map(|h| h.state_hash().to_string()).collect();
    drop(hosts);
    for (st, live) in stores.iter().zip(lives) {
        let text: String = st.lines.iter().map(|l| format!("{l}\n")).collect();
        assert_eq!(replay(&m, &text).unwrap().1, live);
    }
}
