//! Link Apple's `libclang_rt.osx.a` on macOS so static `ort-sys` CoreML objects
//! referencing `___isPlatformVersionAtLeast` (`@available(...)`) link cleanly under
//! release / `-nodefaultlibs` builds.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn find_darwin_rt_dir(cmd: &str, prefix_args: &[&str]) -> Option<PathBuf> {
    let output = Command::new(cmd)
        .args(prefix_args)
        .arg("--print-resource-dir")
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let resource_dir = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if resource_dir.is_empty() {
        return None;
    }
    let darwin_lib_dir = PathBuf::from(&resource_dir).join("lib").join("darwin");
    darwin_lib_dir
        .join("libclang_rt.osx.a")
        .is_file()
        .then_some(darwin_lib_dir)
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    println!("cargo:rerun-if-env-changed=CC");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let target_cc_key = env::var("TARGET")
        .ok()
        .map(|t| format!("CC_{}", t.replace('-', "_")));
    if let Some(key) = &target_cc_key {
        println!("cargo:rerun-if-env-changed={key}");
    }

    let cc_raw = target_cc_key
        .and_then(|k| env::var(k).ok())
        .or_else(|| env::var("CC").ok())
        .unwrap_or_else(|| "clang".to_string());

    // Support wrapper/flag strings like `CC="sccache clang"` or `CC="clang -arch arm64"`.
    let tokens: Vec<&str> = cc_raw.split_whitespace().collect();
    let mut found = None;
    if let Some((first, rest)) = tokens.split_first() {
        found = find_darwin_rt_dir(first, rest);
        if found.is_none() {
            // If first token was a compiler wrapper (e.g. `sccache`), try the last non-flag token.
            if let Some(compiler) = rest.iter().rfind(|t| !t.starts_with('-')) {
                found = find_darwin_rt_dir(compiler, &[]);
            }
        }
    }
    // Fallback to Apple's Xcode/CLT clang via `xcrun` (e.g. when CC points at Homebrew LLVM).
    if found.is_none() {
        found = find_darwin_rt_dir("xcrun", &["clang"]);
    }
    if found.is_none() {
        found = find_darwin_rt_dir("clang", &[]);
    }

    if let Some(darwin_lib_dir) = found {
        println!(
            "cargo:rustc-link-search=native={}",
            darwin_lib_dir.display()
        );
        println!("cargo:rustc-link-lib=static=clang_rt.osx");
    } else {
        println!(
            "cargo:warning=shottrick-assist: could not locate libclang_rt.osx.a via CC/xcrun; \
             release builds with CoreML/ort-sys may fail to link ___isPlatformVersionAtLeast"
        );
    }
}
