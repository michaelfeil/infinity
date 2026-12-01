#![cfg(all(target_os = "linux", feature = "python-backend", feature = "http"))]

use std::path::Path;
use std::process::Command;

#[test]
fn python_process_router() {
    let python = std::env::var_os("PYO3_PYTHON").unwrap_or_else(|| "python3".into());
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/python_process.py");
    let result = Command::new(python)
        .arg(fixture)
        .arg(env!("CARGO_BIN_EXE_infinity_v3"))
        .output()
        .expect("start the Python HTTP integration fixture");

    assert!(
        result.status.success(),
        "Python HTTP fixture exited with {}\n{}\n{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr),
    );
}
