//! Shared TTS engine utilities, structured errors, HF safetensors loading,
//! and backend-agnostic neural building blocks built on [`ComputeBackend`].

pub mod omnivoice;
pub mod omnivoice_real;
pub mod qwen_real;
pub mod qwen_tts;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use thiserror::Error;
use voicebox_core::models::{find_hf_snapshot, hf_hub_cache_dir};
use voicebox_core::ComputeBackend;

/// Structured errors returned by TTS engines when weights or configs are missing
/// or invalid, ensuring offline tests never panic.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error(
        "missing weights for engine '{engine}' (repo '{repo_id}'); looked in {cache_dir}. {hint}"
    )]
    MissingWeights {
        engine: &'static str,
        repo_id: String,
        cache_dir: String,
        hint: String,
    },

    #[error("invalid model config for '{engine}': {message}")]
    InvalidConfig {
        engine: &'static str,
        message: String,
    },

    #[error("missing tensor '{name}' in {path}")]
    MissingTensor { name: String, path: String },
}

impl EngineError {
    pub fn missing_weights(engine: &'static str, repo_id: &str, hint: impl Into<String>) -> Self {
        Self::MissingWeights {
            engine,
            repo_id: repo_id.to_string(),
            cache_dir: hf_hub_cache_dir().display().to_string(),
            hint: hint.into(),
        }
    }
}

/// Resolve an explicit directory path or a HuggingFace repo ID from the local cache.
pub fn resolve_local_snapshot(
    engine: &'static str,
    repo_id: &str,
    explicit_dir: Option<&Path>,
) -> std::result::Result<PathBuf, EngineError> {
    if let Some(dir) = explicit_dir {
        if dir.is_dir() {
            return Ok(dir.to_path_buf());
        }
        return Err(EngineError::MissingWeights {
            engine,
            repo_id: repo_id.to_string(),
            cache_dir: dir.display().to_string(),
            hint: "explicit model directory does not exist".to_string(),
        });
    }
    find_hf_snapshot(repo_id).ok_or_else(|| {
        EngineError::missing_weights(
            engine,
            repo_id,
            "Download weights into HF cache or pass a local snapshot path.",
        )
    })
}

/// Lightweight metadata summary extracted from a `.safetensors` header without
/// mapping or allocating the full multi-GB tensor payload.
#[derive(Debug, Clone)]
pub struct SafetensorsManifest {
    pub path: PathBuf,
    pub tensors: BTreeMap<String, (String, Vec<usize>)>,
}

impl SafetensorsManifest {
    pub fn read_header(path: &Path) -> Result<Self> {
        use std::io::Read;
        let mut f = std::fs::File::open(path)
            .with_context(|| format!("failed to open safetensors file {}", path.display()))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut header_bytes = vec![0u8; header_len];
        f.read_exact(&mut header_bytes)?;
        let raw: serde_json::Value = serde_json::from_slice(&header_bytes)?;
        let obj = raw
            .as_object()
            .context("safetensors header is not a JSON object")?;
        let mut tensors = BTreeMap::new();
        for (name, meta) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = meta
                .get("dtype")
                .and_then(|v| v.as_str())
                .unwrap_or("UNKNOWN")
                .to_string();
            let shape = meta
                .get("shape")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_u64().map(|n| n as usize))
                        .collect()
                })
                .unwrap_or_default();
            tensors.insert(name.clone(), (dtype, shape));
        }
        Ok(Self {
            path: path.to_path_buf(),
            tensors,
        })
    }

    pub fn has_prefix(&self, prefix: &str) -> bool {
        self.tensors.keys().any(|k| k.starts_with(prefix))
    }

    pub fn count_prefix(&self, prefix: &str) -> usize {
        self.tensors.keys().filter(|k| k.starts_with(prefix)).count()
    }
}

/// Read a single tensor from an already-loaded `SafeTensors` view as `Vec<f32>`.
pub fn load_tensor_f32(st: &SafeTensors<'_>, name: &str, path: &Path) -> Result<Vec<f32>> {
    let view = st.tensor(name).map_err(|_| EngineError::MissingTensor {
        name: name.to_string(),
        path: path.display().to_string(),
    })?;
    let raw = view.data();
    match view.dtype() {
        Dtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        Dtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect()),
        Dtype::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect()),
        other => bail!("unsupported safetensors dtype {other:?} for tensor '{name}'"),
    }
}

/// Deterministic xorshift64* PRNG for reproducible token sampling & tests.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn next_f32(&mut self) -> f32 {
        let val = self.next_u64();
        ((val >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn signed_f32(&mut self, scale: f32) -> f32 {
        (self.next_f32() * 2.0 - 1.0) * scale
    }

    pub fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.signed_f32(scale)).collect()
    }
}

/// Linear projection `y = x @ W^T (+ b)` using [`ComputeBackend::matmul_f32`].
/// `x`: `[rows, in_dim]`, `w`: `[out_dim, in_dim]`, `bias`: `[out_dim]`.
pub fn linear_f32(
    backend: &dyn ComputeBackend,
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<f32>> {
    // Transpose w: [out_dim, in_dim] -> [in_dim, out_dim]
    let mut wt = vec![0.0f32; in_dim * out_dim];
    for o in 0..out_dim {
        for i in 0..in_dim {
            wt[i * out_dim + o] = w[o * in_dim + i];
        }
    }
    let mut y = backend.matmul_f32(x, &wt, rows, in_dim, out_dim)?;
    if let Some(b) = bias {
        for r in 0..rows {
            for o in 0..out_dim {
                y[r * out_dim + o] += b[o];
            }
        }
    }
    Ok(y)
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

/// SnakeBeta activation used by Qwen3-TTS 12.5 Hz codec decoder:
/// `x + (1 / (exp(beta) + 1e-9)) * sin(exp(alpha) * x)^2`.
pub fn snake_beta(x: &[f32], alpha: &[f32], beta: &[f32], channels: usize, seq_len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; channels * seq_len];
    for c in 0..channels {
        let a = alpha[c].exp();
        let inv_b = 1.0 / (beta[c].exp() + 1e-9);
        let base = c * seq_len;
        for t in 0..seq_len {
            let v = x[base + t];
            let s = (a * v).sin();
            out[base + t] = v + inv_b * s * s;
        }
    }
    out
}

/// Repeat KV heads `[seq, num_kv_heads, head_dim]` -> `[num_q_heads, seq, head_dim]`
/// (contiguous `[1, num_q_heads, seq, head_dim]` layout for [`ComputeBackend::sdpa`]).
pub fn expand_kv_for_sdpa(
    kv: &[f32],
    seq_len: usize,
    num_kv_heads: usize,
    num_q_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let group_size = num_q_heads / num_kv_heads;
    let mut out = vec![0.0f32; num_q_heads * seq_len * head_dim];
    for qh in 0..num_q_heads {
        let kvh = qh / group_size;
        for t in 0..seq_len {
            let src = (t * num_kv_heads + kvh) * head_dim;
            let dst = (qh * seq_len + t) * head_dim;
            out[dst..dst + head_dim].copy_from_slice(&kv[src..src + head_dim]);
        }
    }
    out
}

/// Permute `[seq_len, num_heads, head_dim]` -> `[num_heads, seq_len, head_dim]`.
pub fn seq_heads_to_heads_seq(
    x: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * num_heads * head_dim];
    for t in 0..seq_len {
        for h in 0..num_heads {
            let src = (t * num_heads + h) * head_dim;
            let dst = (h * seq_len + t) * head_dim;
            out[dst..dst + head_dim].copy_from_slice(&x[src..src + head_dim]);
        }
    }
    out
}

/// Permute `[num_heads, seq_len, head_dim]` -> `[seq_len, num_heads * head_dim]`.
pub fn heads_seq_to_seq_flat(
    x: &[f32],
    num_heads: usize,
    seq_len: usize,
    head_dim: usize,
) -> Vec<f32> {
    let hidden = num_heads * head_dim;
    let mut out = vec![0.0f32; seq_len * hidden];
    for h in 0..num_heads {
        for t in 0..seq_len {
            let src = (h * seq_len + t) * head_dim;
            let dst = t * hidden + h * head_dim;
            out[dst..dst + head_dim].copy_from_slice(&x[src..src + head_dim]);
        }
    }
    out
}

/// Numerically stable log-softmax over a single slice.
pub fn log_softmax_1d(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits
        .iter()
        .map(|&v| if v.is_finite() { (v - max_v).exp() } else { 0.0 })
        .sum();
    let log_z = max_v + sum_exp.max(1e-30).ln();
    logits.iter().map(|&v| v - log_z).collect()
}

/// Transposed 1D convolution with causal right-trimming:
/// `x`: `[in_c, seq_len]`, `weight`: `[in_c, out_c, kernel_size]`, `bias`: `[out_c]`.
/// Produces `[out_c, seq_len * stride]`.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv_transpose_1d(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    in_c: usize,
    out_c: usize,
    seq_len: usize,
    kernel_size: usize,
    stride: usize,
) -> Vec<f32> {
    let full_len = (seq_len.saturating_sub(1)) * stride + kernel_size;
    let mut full = vec![0.0f32; out_c * full_len];
    if let Some(b) = bias {
        for oc in 0..out_c {
            full[oc * full_len..(oc + 1) * full_len].fill(b[oc]);
        }
    }
    for ic in 0..in_c {
        for t in 0..seq_len {
            let xv = x[ic * seq_len + t];
            let base_t = t * stride;
            for oc in 0..out_c {
                let w_base = (ic * out_c + oc) * kernel_size;
                let o_base = oc * full_len + base_t;
                for k in 0..kernel_size {
                    full[o_base + k] += xv * weight[w_base + k];
                }
            }
        }
    }
    let out_len = seq_len * stride;
    let trim_right = kernel_size.saturating_sub(stride);
    let mut out = vec![0.0f32; out_c * out_len];
    let keep = full_len.saturating_sub(trim_right).min(out_len);
    for oc in 0..out_c {
        out[oc * out_len..oc * out_len + keep]
            .copy_from_slice(&full[oc * full_len..oc * full_len + keep]);
    }
    out
}

/// Optional causal padding (left-pad by `pad_left`) before calling `ComputeBackend::conv1d`.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d(
    backend: &dyn ComputeBackend,
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    in_c: usize,
    out_c: usize,
    seq_len: usize,
    kernel_size: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
) -> Result<Vec<f32>> {
    let pad_left = dilation * (kernel_size - 1);
    let padded_len = seq_len + pad_left;
    let mut x_pad = vec![0.0f32; in_c * padded_len];
    for c in 0..in_c {
        x_pad[c * padded_len + pad_left..c * padded_len + padded_len]
            .copy_from_slice(&x[c * seq_len..(c + 1) * seq_len]);
    }
    backend.conv1d(
        &x_pad,
        weight,
        bias,
        in_c,
        out_c,
        padded_len,
        kernel_size,
        stride,
        0,
        dilation,
        groups,
    )
}

/// Add residual elementwise: `a[i] + b[i]`.
pub fn add_vecs(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
}
