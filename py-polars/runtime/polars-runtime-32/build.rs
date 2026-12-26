use std::path::Path;

use rustflags::Flag;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(allocator, values(\"default\", \"mimalloc\"))");
    println!(
        "cargo:rustc-env=TARGET={}",
        std::env::var("TARGET").unwrap()
    );

    // Write out feature flags for runtime compatibility checks.
    // We don't use OUT_DIR for this because maturin only includes files in the
    // source directory. Since we generate a Python file and nothing the Rust
    // compiler expects this should be fine.
    let mut target_feats = String::new();
    for flag in rustflags::from_env() {
        if let Flag::Codegen {
            opt,
            value: Some(value),
        } = flag
        {
            if opt == "target-feature" {
                if !target_feats.is_empty() {
                    target_feats.push(',');
                }
                target_feats.push_str(&value);
            }
        }
    }

    // The version of the package. That of Polars is `PYPOLARS_VERSION` in `polars-python`.
    let py_polars = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pyproject = py_polars.join("pyproject.toml");
    println!("cargo::rerun-if-changed={}", pyproject.display());
    println!("cargo::rerun-if-changed=build.rs");
    let pyproject = std::fs::read_to_string(pyproject).unwrap();
    let version = pyproject
        .lines()
        .find_map(|line| line.strip_prefix("version = "))
        .expect("`pyproject.toml` has no version");

    std::fs::write(
        py_polars.join("src/pereg/_build_feature_flags.py"),
        format!("BUILD_FEATURE_FLAGS = \"{target_feats}\"\nVERSION = {version}\n"),
    )
    .unwrap();
}
