#![cfg(all(target_os = "linux", feature = "python-backend", feature = "http"))]

use std::process::Command;

#[test]
fn python_process_router() {
    let python = std::env::var_os("PYO3_PYTHON").unwrap_or_else(|| "python3".into());
    let status = Command::new(python)
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/python_process.py"
        ))
        .arg(env!("CARGO_BIN_EXE_infinity_v3"))
        .status()
        .expect("start the Python HTTP integration fixture");
    assert!(status.success(), "Python HTTP fixture exited with {status}");
}
