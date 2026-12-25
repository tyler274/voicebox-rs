//! Shared **Contract B** traits, types, audio utilities, profile store, and
//! CPU reference compute backend for `voicebox-rs`.

pub mod cpu;
pub mod entities;
pub mod models;
pub mod parity;
pub mod profiles;
pub mod wav;

use std::fmt;
use std::str::FromStr;

pub use anyhow::{Error, Result};
pub use async_trait::async_trait;
pub use cpu::CpuBackend;
pub use half::bf16;
pub use models::{
    hf_hub_cache_dir, is_hf_repo_cached, list_model_statuses, model_catalog, ModelCatalogEntry,
    ModelStatus,
};
pub use parity::{
    max_abs_diff, mean_abs_diff, run_parity_suite, ParityReport, DEFAULT_TOL_BF16, DEFAULT_TOL_F32,
};
pub use profiles::{ProfileSample, ProfileStore, VoiceProfile};
use serde::{Deserialize, Serialize};
pub use wav::{decode_wav, encode_wav_pcm16, resample_linear};

/// Available compute backends implementing [`ComputeBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendKind {
    Cuda,
    Wgpu,
    Cudarc,
    CuTile,
    CudaOxide,
    Cpu,
}

impl BackendKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            BackendKind::Cuda => "cuda",
            BackendKind::Wgpu => "wgpu",
            BackendKind::Cudarc => "cudarc",
            BackendKind::CuTile => "cutile",
            BackendKind::CudaOxide => "cuda-oxide",
            BackendKind::Cpu => "cpu",
        }
    }

    pub fn is_gpu(&self) -> bool {
        !matches!(self, BackendKind::Cpu)
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BackendKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cuda" => Ok(BackendKind::Cuda),
            "wgpu" | "vulkan" | "webgpu" => Ok(BackendKind::Wgpu),
            "cudarc" | "nvrtc" => Ok(BackendKind::Cudarc),
            "cutile" | "cu-tile" | "cu_tile" => Ok(BackendKind::CuTile),
            "cuda-oxide" | "cudaoxide" | "cuda_oxide" => Ok(BackendKind::CudaOxide),
            "cpu" => Ok(BackendKind::Cpu),
            other => anyhow::bail!(
                "unknown backend '{other}'; expected one of: cuda, wgpu, cudarc, cutile, cuda-oxide, cpu"
            ),
        }
    }
}

/// Metadata reported by a [`ComputeBackend`] device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub kind: BackendKind,
    pub name: String,
    pub vram_bytes: Option<u64>,
    pub compute_capability: Option<(u32, u32)>,
    pub driver_note: Option<String>,
}

/// Core numerical operator contract shared across `CpuBackend`, Candle-CUDA,
/// WGPU (WGSL), and `cudarc` (NVRTC/PTX) backends.
///
/// Tensor layouts:
/// - `matmul_f32` / `matmul_bf16`: row-major `a: [m, k]`, `b: [k, n]` -> `[m, n]`.
/// - `rms_norm`: row-major `x: [rows, cols]`, `weight: [cols]` -> `[rows, cols]`.
/// - `rope`: row-major `[seq_len, num_heads, head_dim]` using rotate-half
///   (NeoX / Qwen3 / OmniVoice convention): `out[i] = x[i]*cos - x[i+h]*sin`,
///   `out[i+h] = x[i]*sin + x[i+h]*cos` where `h = head_dim / 2`,
///   `inv_freq[i] = theta^(-2*i / head_dim)`, `angle = (pos_offset + t) * inv_freq[i]`.
/// - `sdpa`: row-major `q: [batch, num_heads, q_len, head_dim]`,
///   `k, v: [batch, num_heads, kv_len, head_dim]` -> `[batch, num_heads, q_len, head_dim]`,
///   scaled by `1 / sqrt(head_dim)`. When `causal` is true, position `qi` may attend
///   to `ki` iff `ki <= qi + (kv_len - q_len)`.
/// - `conv1d`: channel-first `x: [in_channels, seq_len]`,
///   `weight: [out_channels, in_channels / groups, kernel_size]`,
///   optional `bias: [out_channels]` -> `[out_channels, out_len]` where
///   `out_len = (seq_len + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1`.
/// - `softmax`: row-major `[rows, cols]`, normalized across each row (`cols`).
pub trait ComputeBackend: Send + Sync {
    fn kind(&self) -> BackendKind;

    fn device_info(&self) -> DeviceInfo;

    fn matmul_f32(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>>;

    fn matmul_bf16(&self, a: &[bf16], b: &[bf16], m: usize, k: usize, n: usize)
        -> Result<Vec<bf16>>;

    fn rms_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<Vec<f32>>;

    fn rope(
        &self,
        x: &[f32],
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> Result<Vec<f32>>;

    #[allow(clippy::too_many_arguments)]
    fn sdpa(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        batch: usize,
        num_heads: usize,
        q_len: usize,
        kv_len: usize,
        head_dim: usize,
        causal: bool,
    ) -> Result<Vec<f32>>;

    #[allow(clippy::too_many_arguments)]
    fn conv1d(
        &self,
        x: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        in_channels: usize,
        out_channels: usize,
        seq_len: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Vec<f32>>;

    fn softmax(&self, x: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>>;

    /// Synchronize any queued device work.
    fn sync(&self) -> Result<()> {
        Ok(())
    }

    /// Host -> device -> host transfer check for parity and smoke tests.
    fn transfer_roundtrip_f32(&self, data: &[f32]) -> Result<Vec<f32>> {
        Ok(data.to_vec())
    }

    /// Run differential parity checks against [`CpuBackend`].
    fn self_test(&self) -> Result<Vec<ParityReport>>
    where
        Self: Sized,
    {
        parity::run_parity_suite(self, parity::DEFAULT_TOL_F32, parity::DEFAULT_TOL_BF16)
    }
}

fn default_language() -> String {
    "en".to_string()
}

/// Synthesis request passed to [`TtsEngine::synthesize_batch`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechRequest {
    pub text: String,
    pub voice: String,
    pub model: String,
    #[serde(default = "default_language")]
    pub language: String,
    #[serde(default)]
    pub instruct: Option<String>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub speed: Option<f32>,
}

/// Linear PCM floating-point audio buffer (mono, normalized to `[-1.0, 1.0]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioBuffer {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl AudioBuffer {
    pub fn new(samples: Vec<f32>, sample_rate: u32) -> Self {
        Self {
            samples,
            sample_rate,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.samples.len() as f64 / self.sample_rate as f64
    }

    /// Resample this buffer to `target_rate` using linear interpolation.
    pub fn resampled(&self, target_rate: u32) -> Self {
        if self.sample_rate == target_rate || self.samples.is_empty() {
            return self.clone();
        }
        Self {
            samples: wav::resample_linear(&self.samples, self.sample_rate, target_rate),
            sample_rate: target_rate,
        }
    }
}

/// Contract B text-to-speech engine trait.
#[async_trait]
pub trait TtsEngine: Send + Sync {
    fn id(&self) -> &'static str;
    fn supported_backends(&self) -> &[BackendKind];
    async fn synthesize_batch(&self, reqs: &[SpeechRequest]) -> Result<Vec<AudioBuffer>>;
}

/// Contract B speech-to-text engine trait.
#[async_trait]
pub trait SttEngine: Send + Sync {
    async fn transcribe(&self, pcm_16k: &[f32], language: Option<&str>) -> Result<String>;
}
