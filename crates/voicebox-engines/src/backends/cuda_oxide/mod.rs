//! **NVIDIA `cuda-oxide`** (SIMT `#[kernel]` Rust-to-PTX) backend slot.
//!
//! `cuda-oxide` in `/home/luluco/.cargo/git/checkouts/cuda-rust-27a4e94e7e45d2f6/6450374/cuda-oxide`
//! requires:
//! - Rust toolchain `1.99.1` with `rustc-dev` and `llvm-tools` components installed
//! - `cargo-oxide` CLI (not installed in `~/.cargo/bin/` on this host)
//! - Note: a prebuilt `~/.cargo/cuda-oxide/librustc_codegen_cuda.so` IS present
//!   for `rustc 1.99.1` (commit `6450374d9b346a46c0de11f283ebd4d8db036622`),
//!   while `voicebox-rs` pins `channel = "1.100.1"` in `rust-toolchain.toml`.
//!
//! Therefore this feature compiles cleanly on `1.100.1` and fails explicitly
//! with a structured diagnostic instead of panicking or silently falling back.

use anyhow::{bail, Result};
use voicebox_core::{bf16, BackendKind, ComputeBackend, DeviceInfo};

/// Placeholder handle for the `cuda-oxide` SIMT backend when `cargo-oxide` /
/// `rustc 1.99.1` (`rustc-dev`, `llvm-tools`) are unavailable in the workspace build.
pub struct CudaOxideBackend;

impl CudaOxideBackend {
    pub fn new(_ordinal: usize) -> Result<Self> {
        bail!(
            "cuda-oxide SIMT backend requires building kernel crates with `cargo oxide` \
             on rustc 1.99.1 with `rustc-dev` and `llvm-tools` installed \
             (prebuilt librustc_codegen_cuda.so found at ~/.cargo/cuda-oxide/, \
             but `cargo-oxide`, `rustc-dev`, and `llvm-tools` are missing on this host)."
        )
    }
}

impl ComputeBackend for CudaOxideBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::CudaOxide
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            kind: BackendKind::CudaOxide,
            name: "NVIDIA cuda-oxide (SIMT, unavailable)".to_string(),
            vram_bytes: None,
            compute_capability: None,
            driver_note: Some("requires cargo-oxide + rustc 1.99.1 (rustc-dev, llvm-tools)".into()),
        }
    }

    fn matmul_f32(&self, _: &[f32], _: &[f32], _: usize, _: usize, _: usize) -> Result<Vec<f32>> {
        bail!("cuda-oxide backend unavailable")
    }

    fn matmul_bf16(&self, _: &[bf16], _: &[bf16], _: usize, _: usize, _: usize) -> Result<Vec<bf16>> {
        bail!("cuda-oxide backend unavailable")
    }

    fn rms_norm(&self, _: &[f32], _: &[f32], _: usize, _: usize, _: f32) -> Result<Vec<f32>> {
        bail!("cuda-oxide backend unavailable")
    }

    fn rope(&self, _: &[f32], _: usize, _: usize, _: usize, _: usize, _: f32) -> Result<Vec<f32>> {
        bail!("cuda-oxide backend unavailable")
    }

    fn sdpa(
        &self,
        _: &[f32],
        _: &[f32],
        _: &[f32],
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: bool,
    ) -> Result<Vec<f32>> {
        bail!("cuda-oxide backend unavailable")
    }

    fn conv1d(
        &self,
        _: &[f32],
        _: &[f32],
        _: Option<&[f32]>,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
    ) -> Result<Vec<f32>> {
        bail!("cuda-oxide backend unavailable")
    }

    fn softmax(&self, _: &[f32], _: usize, _: usize) -> Result<Vec<f32>> {
        bail!("cuda-oxide backend unavailable")
    }
}
