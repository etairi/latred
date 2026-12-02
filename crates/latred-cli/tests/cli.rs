//! The latred command end to end.

use std::path::PathBuf;
use std::process::Command;

use latred::{generate, io, reference};
use serde_json::Value;

fn tmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("latred-cli-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn latred(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_latred"))
        .args(args)
        .output()
        .unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8(out.stdout).unwrap(),
    )
}

fn json(text: &str) -> Value {
    serde_json::from_str(text.trim()).unwrap_or_else(|e| panic!("bad JSON {text:?}: {e}"))
}

#[test]
fn gen_stats_and_verify() {
    let (code, text) = latred(&["gen", "qary", "16", "8", "97", "--seed", "3"]);
    assert_eq!(code, 0);
    let input = io::parse_matrix(&text).unwrap();
    assert_eq!(input, generate::qary(16, 8, 97, 3).unwrap());
    let input_path = tmp("input.lat");
    std::fs::write(&input_path, &text).unwrap();
    let input_arg = input_path.to_str().unwrap();

    let (code, text) = latred(&["stats", input_arg, "--profile"]);
    assert_eq!(code, 0);
    let s = json(&text);
    assert_eq!(s["quality"]["n"], 16);
    assert_eq!(s["profile"].as_array().unwrap().len(), 16);
    assert_eq!(s["lll"]["lll_reduced"], false);

    // The exact reference LLL of the input verifies through the q-ary structure.
    let (out, u) = reference::lll(&input, 99, 100).unwrap();
    let (out_path, u_path) = (tmp("output.lat"), tmp("u.lat"));
    std::fs::write(&out_path, io::format_matrix(&out)).unwrap();
    std::fs::write(&u_path, io::format_matrix(&u)).unwrap();
    let out_arg = out_path.to_str().unwrap();
    let (code, text) = latred(&[
        "verify",
        "--input",
        input_arg,
        "--output",
        out_arg,
        "--require",
        "lll",
    ]);
    assert_eq!(code, 0, "{text}");
    let v = json(&text);
    assert_eq!(v["lattice"]["via"], "qary");
    assert_eq!(v["lll"]["lll_reduced"], true);
    let (code, text) = latred(&[
        "verify",
        "--input",
        input_arg,
        "--output",
        out_arg,
        "--transform",
        u_path.to_str().unwrap(),
    ]);
    assert_eq!(code, 0);
    assert_eq!(json(&text)["lattice"]["via"], "transform");

    // The unreduced input passes the lattice check but not --require lll.
    let (code, text) = latred(&[
        "verify",
        "--input",
        input_arg,
        "--output",
        input_arg,
        "--require",
        "lll",
    ]);
    assert_eq!(code, 1);
    assert_eq!(json(&text)["lattice"]["verified"], true);

    // A vector outside the lattice fails, with status 1.
    let mut bad = out.clone();
    bad.set(0, 0, bad.get(0, 0) + 1);
    let bad_path = tmp("bad.lat");
    std::fs::write(&bad_path, io::format_matrix(&bad)).unwrap();
    let (code, text) = latred(&[
        "verify",
        "--input",
        input_arg,
        "--output",
        bad_path.to_str().unwrap(),
    ]);
    assert_eq!(code, 1);
    assert_eq!(json(&text)["lattice"]["verified"], false);

    // A malformed file is a usage error, status 2.
    let junk = tmp("junk.lat");
    std::fs::write(&junk, "[[1 2]").unwrap();
    assert_eq!(latred(&["stats", junk.to_str().unwrap()]).0, 2);
}

#[test]
fn gen_qary_with_a_big_modulus() {
    let q = "18446744073709551557";
    let (code, text) = latred(&["gen", "qary", "6", "3", q, "--seed", "1"]);
    assert_eq!(code, 0);
    let b = io::parse_basis(&text).unwrap().into_big();
    assert_eq!(b, generate::qary_big(6, 3, &q.parse().unwrap(), 1).unwrap());
    let (code, text) = latred(&["gen", "qary", "6", "3", q, "--seed", "1", "--reverse"]);
    assert_eq!(code, 0);
    let r = io::parse_basis(&text).unwrap().into_big();
    for i in 0..6 {
        assert_eq!(r.row(i), b.row(5 - i));
    }
}
