//! Real-weight **OmniVoice** (`k2-fsa/OmniVoice`) inference via memory-mapped
//! `safetensors` + Candle (CUDA SM 8.9 BF16 when `--features cuda` is enabled,
//! CPU F32 fallback otherwise).
//!
//! Executes the complete reference graph matching
//! `/home/luluco/code/OmniVoice/omnivoice/models/omnivoice.py` and
//! `transformers`' `HiggsAudioV2TokenizerModel`:
//! - Qwen2/Qwen3 BPE tokenizer from `tokenizer.json` (with `<|denoise|>`,
//!   `<|lang_start|>`, `<|lang_end|>`, `<|instruct_start|>`, `<|instruct_end|>`,
//!   `<|text_start|>`, `<|text_end|>` special tokens)
//! - 28-layer bidirectional Qwen3-0.6B backbone (NO causal mask, QK-norm,
//!   RoPE `theta=1e6`, GQA 16/8)
//! - 8-codebook audio embeddings (`codebook_layer_offsets`) & `audio_heads`
//! - True batched `2*B` conditional + unconditional CFG iterative unmasking loop
//!   with `t_shift`, `layer_penalty_factor`, top-k ratio filtering, and Gumbel
//!   position/class sampling
//! - Full **Higgs Audio V2** DAC acoustic decoder (8 Euclidean RVQ codebooks ->
//!   `fc2` -> `conv1` -> 5 Snake1d + ConvTranspose1d `[8, 5, 4, 2, 3]` + dilated
//!   residual units `[1, 3, 9]` -> 960x upsampling = 24 kHz mono PCM)

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::softmax_last_dim;
use serde::Deserialize;
use tokenizers::Tokenizer;

use super::omnivoice::{
    estimate_target_tokens, unmask_schedule, OmniVoiceGenerationConfig, OMNIVOICE_HF_REPO,
    OMNIVOICE_SAMPLE_RATE,
};
use super::{log_softmax_1d, resolve_local_snapshot, EngineError, Rng};

/// Default offline bundle directory provisioned on this workstation.
pub const DEFAULT_OMNIVOICE_WEIGHTS_DIR: &str = "/home/luluco/models/omnivoice-design/weights";

// ---------------------------------------------------------------------------
// Snapshot discovery & HF config parsing
// ---------------------------------------------------------------------------

/// Summary of a validated local `k2-fsa/OmniVoice` snapshot directory.
#[derive(Debug, Clone)]
pub struct OmniVoiceSnapshotInfo {
    pub dir: PathBuf,
    pub main_safetensors: PathBuf,
    pub tokenizer_json: PathBuf,
    pub audio_tokenizer_safetensors: PathBuf,
    pub config: OmniVoiceHfConfig,
}

impl OmniVoiceSnapshotInfo {
    /// Validate that all required OmniVoice files exist in `dir` and parse `config.json`.
    pub fn inspect(dir: &Path) -> Result<Self> {
        let config_path = dir.join("config.json");
        let main_safetensors = dir.join("model.safetensors");
        let tokenizer_json = dir.join("tokenizer.json");
        let audio_tokenizer_safetensors = dir.join("audio_tokenizer").join("model.safetensors");

        for (label, path) in [
            ("config.json", &config_path),
            ("model.safetensors", &main_safetensors),
            ("tokenizer.json", &tokenizer_json),
            ("audio_tokenizer/model.safetensors", &audio_tokenizer_safetensors),
        ] {
            if !path.is_file() {
                return Err(EngineError::missing_weights(
                    "omnivoice",
                    OMNIVOICE_HF_REPO,
                    format!("missing required file '{label}' under {}", dir.display()),
                )
                .into());
            }
        }

        let config = OmniVoiceHfConfig::from_hf_config_json(&config_path)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            main_safetensors,
            tokenizer_json,
            audio_tokenizer_safetensors,
            config,
        })
    }
}

/// Resolve OmniVoice weights from (in order):
/// 1. Explicit directory argument
/// 2. `OMNIVOICE_WEIGHTS_DIR` environment variable
/// 3. `DEFAULT_OMNIVOICE_WEIGHTS_DIR` (`/home/luluco/models/omnivoice-design/weights`)
/// 4. Local HuggingFace Hub cache (`k2-fsa/OmniVoice`)
///
/// Fails cleanly with [`EngineError::MissingWeights`] when absent.
pub fn resolve_omnivoice_weights_dir(explicit: Option<&Path>) -> std::result::Result<PathBuf, EngineError> {
    if let Some(dir) = explicit {
        return resolve_local_snapshot("omnivoice", OMNIVOICE_HF_REPO, Some(dir));
    }
    if let Ok(env_dir) = std::env::var("OMNIVOICE_WEIGHTS_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            let p = Path::new(trimmed);
            if p.is_dir() && p.join("model.safetensors").is_file() {
                return Ok(p.to_path_buf());
            }
            return Err(EngineError::MissingWeights {
                engine: "omnivoice",
                repo_id: OMNIVOICE_HF_REPO.to_string(),
                cache_dir: trimmed.to_string(),
                hint: "OMNIVOICE_WEIGHTS_DIR is set but missing model.safetensors".to_string(),
            });
        }
    }
    let default_dir = Path::new(DEFAULT_OMNIVOICE_WEIGHTS_DIR);
    if default_dir.is_dir() && default_dir.join("model.safetensors").is_file() {
        return Ok(default_dir.to_path_buf());
    }
    resolve_local_snapshot("omnivoice", OMNIVOICE_HF_REPO, None)
}

#[derive(Debug, Clone)]
pub struct OmniVoiceHfConfig {
    pub audio_vocab_size: usize,
    pub audio_mask_id: usize,
    pub num_audio_codebook: usize,
    pub audio_codebook_weights: Vec<f32>,
    pub text_vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
}

#[derive(Deserialize)]
struct RawRopeParams {
    rope_theta: Option<f64>,
}

#[derive(Deserialize)]
struct RawLlmConfig {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f64,
    rope_theta: Option<f64>,
    rope_parameters: Option<RawRopeParams>,
}

#[derive(Deserialize)]
struct RawOmniVoiceConfig {
    audio_vocab_size: usize,
    audio_mask_id: usize,
    num_audio_codebook: usize,
    audio_codebook_weights: Option<Vec<f32>>,
    llm_config: RawLlmConfig,
}

impl OmniVoiceHfConfig {
    pub fn from_hf_config_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read OmniVoice config {}", path.display()))?;
        let raw: RawOmniVoiceConfig = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse OmniVoice config {}", path.display()))?;
        let rope_theta = raw
            .llm_config
            .rope_parameters
            .as_ref()
            .and_then(|p| p.rope_theta)
            .or(raw.llm_config.rope_theta)
            .unwrap_or(1_000_000.0);
        let audio_codebook_weights = raw
            .audio_codebook_weights
            .unwrap_or_else(|| vec![8.0, 8.0, 6.0, 6.0, 4.0, 4.0, 2.0, 2.0]);
        Ok(Self {
            audio_vocab_size: raw.audio_vocab_size,
            audio_mask_id: raw.audio_mask_id,
            num_audio_codebook: raw.num_audio_codebook,
            audio_codebook_weights,
            text_vocab_size: raw.llm_config.vocab_size,
            hidden_size: raw.llm_config.hidden_size,
            intermediate_size: raw.llm_config.intermediate_size,
            num_hidden_layers: raw.llm_config.num_hidden_layers,
            num_attention_heads: raw.llm_config.num_attention_heads,
            num_key_value_heads: raw.llm_config.num_key_value_heads,
            head_dim: raw.llm_config.head_dim,
            rms_norm_eps: raw.llm_config.rms_norm_eps,
            rope_theta,
        })
    }
}

// ---------------------------------------------------------------------------
// Candle tensor helpers
// ---------------------------------------------------------------------------

fn load_t(st: &MmapedSafetensors, name: &str, dev: &Device, dtype: DType) -> Result<Tensor> {
    Ok(st
        .load(name, dev)
        .with_context(|| format!("failed to load tensor '{name}'"))?
        .to_dtype(dtype)?)
}

fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let dtype = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let wf = w.to_dtype(DType::F32)?;
    let var = xf.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let norm = (var + eps)?.sqrt()?;
    Ok(xf.broadcast_div(&norm)?.broadcast_mul(&wf)?.to_dtype(dtype)?)
}

fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let dims = x.dims();
    let in_dim = *dims.last().context("linear rank 0")?;
    let out_dim = w.dim(0)?;
    let rows: usize = dims[..dims.len() - 1].iter().product();
    let x2 = x.reshape((rows, in_dim))?;
    let mut y = x2.matmul(&w.t()?)?;
    if let Some(bias) = b {
        y = y.broadcast_add(bias)?;
    }
    let mut out_shape = dims[..dims.len() - 1].to_vec();
    out_shape.push(out_dim);
    Ok(y.reshape(out_shape)?)
}

fn rope_cos_sin(
    seq_len: usize,
    head_dim: usize,
    theta: f64,
    dtype: DType,
    dev: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let mut cos_v = Vec::with_capacity(seq_len * half);
    let mut sin_v = Vec::with_capacity(seq_len * half);
    for t in 0..seq_len {
        let pos = t as f64;
        for i in 0..half {
            let inv = 1.0f64 / theta.powf((2 * i) as f64 / head_dim as f64);
            let ang = pos * inv;
            cos_v.push(ang.cos() as f32);
            sin_v.push(ang.sin() as f32);
        }
    }
    let c = Tensor::from_vec(cos_v, (1, seq_len, 1, half), dev)?.to_dtype(dtype)?;
    let s = Tensor::from_vec(sin_v, (1, seq_len, 1, half), dev)?.to_dtype(dtype)?;
    Ok((c, s))
}

fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    // x: [B, S, H, D]
    let d = x.dim(3)?;
    let half = d / 2;
    let x1 = x.narrow(3, 0, half)?;
    let x2 = x.narrow(3, half, half)?;
    let y1 = (x1.broadcast_mul(cos)? - x2.broadcast_mul(sin)?)?;
    let y2 = (x1.broadcast_mul(sin)? + x2.broadcast_mul(cos)?)?;
    Ok(Tensor::cat(&[&y1, &y2], 3)?)
}

fn repeat_kv(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, h_kv, s, d) = x.dims4()?;
    Ok(x.unsqueeze(2)?
        .broadcast_as((b, h_kv, n_rep, s, d))?
        .contiguous()?
        .reshape((b, h_kv * n_rep, s, d))?)
}

/// DAC `Snake1d` activation: `x + (1 / (alpha + 1e-9)) * sin(alpha * x)^2`.
/// Note: unlike BigVGAN `SnakeBeta`, Higgs Audio V2 DAC uses `alpha` directly (no `exp`).
fn snake1d(x: &Tensor, alpha: &Tensor) -> Result<Tensor> {
    let inv_a = (alpha + 1e-9)?.recip()?;
    let s = x.broadcast_mul(alpha)?.sin()?;
    Ok((x + s.sqr()?.broadcast_mul(&inv_a)?)?)
}

fn conv1d_biased(
    x: &Tensor,
    w: &Tensor,
    b: &Tensor,
    padding: usize,
    dilation: usize,
) -> Result<Tensor> {
    let c = b.dim(0)?;
    let y = x.conv1d(w, padding, 1, dilation, 1)?;
    Ok(y.broadcast_add(&b.reshape((1, c, 1))?)?)
}

// ---------------------------------------------------------------------------
// Bidirectional Qwen3 Transformer Layer
// ---------------------------------------------------------------------------

struct BiQwen3Layer {
    input_ln: Tensor,
    q_proj: Tensor,
    k_proj: Tensor,
    v_proj: Tensor,
    o_proj: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    post_ln: Tensor,
    gate_proj: Tensor,
    up_proj: Tensor,
    down_proj: Tensor,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    eps: f64,
}

impl BiQwen3Layer {
    fn load(
        st: &MmapedSafetensors,
        idx: usize,
        cfg: &OmniVoiceHfConfig,
        dev: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let p = |s: &str| format!("llm.layers.{idx}.{s}");
        Ok(Self {
            input_ln: load_t(st, &p("input_layernorm.weight"), dev, dtype)?,
            q_proj: load_t(st, &p("self_attn.q_proj.weight"), dev, dtype)?,
            k_proj: load_t(st, &p("self_attn.k_proj.weight"), dev, dtype)?,
            v_proj: load_t(st, &p("self_attn.v_proj.weight"), dev, dtype)?,
            o_proj: load_t(st, &p("self_attn.o_proj.weight"), dev, dtype)?,
            q_norm: load_t(st, &p("self_attn.q_norm.weight"), dev, dtype)?,
            k_norm: load_t(st, &p("self_attn.k_norm.weight"), dev, dtype)?,
            post_ln: load_t(st, &p("post_attention_layernorm.weight"), dev, dtype)?,
            gate_proj: load_t(st, &p("mlp.gate_proj.weight"), dev, dtype)?,
            up_proj: load_t(st, &p("mlp.up_proj.weight"), dev, dtype)?,
            down_proj: load_t(st, &p("mlp.down_proj.weight"), dev, dtype)?,
            n_q: cfg.num_attention_heads,
            n_kv: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            eps: cfg.rms_norm_eps,
        })
    }

    fn forward(
        &self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attn_bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, s, _) = hidden.dims3()?;
        let dtype = hidden.dtype();

        let h_ln = rms_norm(hidden, &self.input_ln, self.eps)?;
        let q = linear(&h_ln, &self.q_proj, None)?.reshape((b, s, self.n_q, self.head_dim))?;
        let k = linear(&h_ln, &self.k_proj, None)?.reshape((b, s, self.n_kv, self.head_dim))?;
        let v = linear(&h_ln, &self.v_proj, None)?
            .reshape((b, s, self.n_kv, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = rms_norm(&q, &self.q_norm, self.eps)?;
        let k = rms_norm(&k, &self.k_norm, self.eps)?;
        let q = apply_rope(&q, cos, sin)?.transpose(1, 2)?.contiguous()?;
        let k = apply_rope(&k, cos, sin)?.transpose(1, 2)?.contiguous()?;

        let n_rep = self.n_q / self.n_kv;
        let k_exp = repeat_kv(&k, n_rep)?;
        let v_exp = repeat_kv(&v, n_rep)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut att =
            (q.to_dtype(DType::F32)?.matmul(&k_exp.to_dtype(DType::F32)?.transpose(2, 3)?)? * scale)?;
        if let Some(bias) = attn_bias {
            att = att.broadcast_add(bias)?;
        }
        let probs = softmax_last_dim(&att)?;
        let ctx = probs
            .matmul(&v_exp.to_dtype(DType::F32)?)?
            .to_dtype(dtype)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.n_q * self.head_dim))?;
        let attn_out = linear(&ctx, &self.o_proj, None)?;
        let h1 = (hidden + attn_out)?;

        let m_ln = rms_norm(&h1, &self.post_ln, self.eps)?;
        let gate = candle_nn::ops::silu(&linear(&m_ln, &self.gate_proj, None)?)?;
        let up = linear(&m_ln, &self.up_proj, None)?;
        let mlp_out = linear(&(gate * up)?, &self.down_proj, None)?;
        Ok((h1 + mlp_out)?)
    }
}

// ---------------------------------------------------------------------------
// Real Higgs Audio V2 DAC Acoustic Decoder (25 Hz -> 960x -> 24 kHz mono PCM)
// ---------------------------------------------------------------------------

struct DacResUnit {
    snake1_a: Tensor,
    conv1_w: Tensor,
    conv1_b: Tensor,
    snake2_a: Tensor,
    conv2_w: Tensor,
    conv2_b: Tensor,
    dilation: usize,
    pad1: usize,
}

impl DacResUnit {
    fn load(st: &MmapedSafetensors, prefix: &str, dilation: usize, dev: &Device) -> Result<Self> {
        let p = |s: &str| format!("{prefix}.{s}");
        Ok(Self {
            snake1_a: load_t(st, &p("snake1.alpha"), dev, DType::F32)?,
            conv1_w: load_t(st, &p("conv1.weight"), dev, DType::F32)?,
            conv1_b: load_t(st, &p("conv1.bias"), dev, DType::F32)?,
            snake2_a: load_t(st, &p("snake2.alpha"), dev, DType::F32)?,
            conv2_w: load_t(st, &p("conv2.weight"), dev, DType::F32)?,
            conv2_b: load_t(st, &p("conv2.bias"), dev, DType::F32)?,
            dilation,
            pad1: ((7 - 1) * dilation) / 2,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = snake1d(x, &self.snake1_a)?;
        let h = conv1d_biased(&h, &self.conv1_w, &self.conv1_b, self.pad1, self.dilation)?;
        let h = snake1d(&h, &self.snake2_a)?;
        let h = conv1d_biased(&h, &self.conv2_w, &self.conv2_b, 0, 1)?;
        Ok((x + h)?)
    }
}

struct DacDecoderBlock {
    snake1_a: Tensor,
    conv_t1_w: Tensor,
    conv_t1_b: Tensor,
    stride: usize,
    padding: usize,
    output_padding: usize,
    res_units: Vec<DacResUnit>,
}

impl DacDecoderBlock {
    fn load(st: &MmapedSafetensors, idx: usize, stride: usize, dev: &Device) -> Result<Self> {
        let base = format!("acoustic_decoder.block.{idx}");
        let res_units = vec![
            DacResUnit::load(st, &format!("{base}.res_unit1"), 1, dev)?,
            DacResUnit::load(st, &format!("{base}.res_unit2"), 3, dev)?,
            DacResUnit::load(st, &format!("{base}.res_unit3"), 9, dev)?,
        ];
        Ok(Self {
            snake1_a: load_t(st, &format!("{base}.snake1.alpha"), dev, DType::F32)?,
            conv_t1_w: load_t(st, &format!("{base}.conv_t1.weight"), dev, DType::F32)?,
            conv_t1_b: load_t(st, &format!("{base}.conv_t1.bias"), dev, DType::F32)?,
            stride,
            padding: stride.div_ceil(2),
            output_padding: stride % 2,
            res_units,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = snake1d(x, &self.snake1_a)?;
        h = h.conv_transpose1d(
            &self.conv_t1_w,
            self.padding,
            self.output_padding,
            self.stride,
            1,
            1,
        )?;
        let c = self.conv_t1_b.dim(0)?;
        h = h.broadcast_add(&self.conv_t1_b.reshape((1, c, 1))?)?;
        for ru in &self.res_units {
            h = ru.forward(&h)?;
        }
        Ok(h)
    }
}

struct RvQuantizerLayer {
    embed: Tensor, // [1024, 64]
    proj_out_w: Tensor, // [1024, 64]
    proj_out_b: Tensor, // [1024]
}

struct RealHiggsAudioV2Decoder {
    quantizers: Vec<RvQuantizerLayer>,
    fc2_w: Tensor,
    fc2_b: Tensor,
    conv1_w: Tensor,
    conv1_b: Tensor,
    blocks: Vec<DacDecoderBlock>,
    final_snake_a: Tensor,
    conv2_w: Tensor,
    conv2_b: Tensor,
    dev: Device,
}

impl RealHiggsAudioV2Decoder {
    fn load(path: &Path, num_codebooks: usize, dev: &Device) -> Result<Self> {
        let st = unsafe { MmapedSafetensors::new(path)? };
        let mut quantizers = Vec::with_capacity(num_codebooks);
        for i in 0..num_codebooks {
            let q = format!("quantizer.quantizers.{i}");
            quantizers.push(RvQuantizerLayer {
                embed: load_t(&st, &format!("{q}.codebook.embed"), dev, DType::F32)?,
                proj_out_w: load_t(&st, &format!("{q}.project_out.weight"), dev, DType::F32)?,
                proj_out_b: load_t(&st, &format!("{q}.project_out.bias"), dev, DType::F32)?,
            });
        }
        let fc2_w = load_t(&st, "fc2.weight", dev, DType::F32)?;
        let fc2_b = load_t(&st, "fc2.bias", dev, DType::F32)?;
        let conv1_w = load_t(&st, "acoustic_decoder.conv1.weight", dev, DType::F32)?;
        let conv1_b = load_t(&st, "acoustic_decoder.conv1.bias", dev, DType::F32)?;

        // Higgs Audio V2 DAC upsampling_ratios = [8, 5, 4, 2, 3] (product = 960 -> 24 kHz from 25 Hz)
        let ratios = [8usize, 5, 4, 2, 3];
        let mut blocks = Vec::with_capacity(ratios.len());
        for (i, &stride) in ratios.iter().enumerate() {
            blocks.push(DacDecoderBlock::load(&st, i, stride, dev)?);
        }

        let final_snake_a = load_t(&st, "acoustic_decoder.snake1.alpha", dev, DType::F32)?;
        let conv2_w = load_t(&st, "acoustic_decoder.conv2.weight", dev, DType::F32)?;
        let conv2_b = load_t(&st, "acoustic_decoder.conv2.bias", dev, DType::F32)?;

        Ok(Self {
            quantizers,
            fc2_w,
            fc2_b,
            conv1_w,
            conv1_b,
            blocks,
            final_snake_a,
            conv2_w,
            conv2_b,
            dev: dev.clone(),
        })
    }

    /// Decode discrete tokens `[C][T]` into 24 kHz mono PCM samples in `[-1.0, 1.0]`.
    fn decode(&self, codes: &[Vec<usize>]) -> Result<Vec<f32>> {
        let t_len = codes.first().map(|r| r.len()).unwrap_or(0);
        if t_len == 0 {
            return Ok(Vec::new());
        }
        // RVQ decode: sum over quantizers of project_out(embed[code]) -> [1, T, 1024]
        let mut quantized: Option<Tensor> = None;
        for (i, q) in self.quantizers.iter().enumerate() {
            let ids: Vec<u32> = codes
                .get(i)
                .map(|row| row.iter().map(|&id| id.min(1023) as u32).collect())
                .unwrap_or_else(|| vec![0u32; t_len]);
            let ids_t = Tensor::from_vec(ids, (t_len,), &self.dev)?;
            let emb = q.embed.index_select(&ids_t, 0)?; // [T, 64]
            let proj = linear(&emb, &q.proj_out_w, Some(&q.proj_out_b))?.unsqueeze(0)?; // [1, T, 1024]
            quantized = Some(match quantized {
                Some(acc) => (acc + proj)?,
                None => proj,
            });
        }
        let q_sum = quantized.context("empty quantizer list")?;
        // fc2: [1, T, 1024] -> [1, T, 256] -> [1, 256, T]
        let mut x = linear(&q_sum, &self.fc2_w, Some(&self.fc2_b))?
            .transpose(1, 2)?
            .contiguous()?;
        x = conv1d_biased(&x, &self.conv1_w, &self.conv1_b, 3, 1)?;
        for blk in &self.blocks {
            x = blk.forward(&x)?;
        }
        x = snake1d(&x, &self.final_snake_a)?;
        // HiggsAudioV2Tokenizer removes final Tanh; clamp cleanly for PCM16 safety.
        let wav = conv1d_biased(&x, &self.conv2_w, &self.conv2_b, 3, 1)?
            .clamp(-1.0, 1.0)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(wav)
    }
}

// ---------------------------------------------------------------------------
// Complete Real OmniVoice Engine Graph
// ---------------------------------------------------------------------------

/// Timing breakdown from a real-weight OmniVoice synthesis call.
#[derive(Debug, Clone)]
pub struct OmniVoiceSynthStats {
    pub num_step: usize,
    pub target_tokens: usize,
    pub ttfa_ms: f64,
    pub diffusion_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub audio_duration_s: f64,
    pub rtf: f64,
}

/// Real-weight `k2-fsa/OmniVoice` engine backed by memory-mapped safetensors + Candle.
pub struct OmniVoiceReal {
    cfg: OmniVoiceHfConfig,
    tokenizer: Tokenizer,
    text_emb: Tensor,
    audio_emb: Tensor,
    audio_heads: Tensor,
    codebook_offsets: Vec<u32>,
    norm: Tensor,
    layers: Vec<BiQwen3Layer>,
    decoder: RealHiggsAudioV2Decoder,
    dev: Device,
    dtype: DType,
}

impl OmniVoiceReal {
    /// Resolve from default local bundle / `OMNIVOICE_WEIGHTS_DIR` / HF cache and load.
    pub fn load_default(use_cuda: bool) -> Result<Self> {
        let dir = resolve_omnivoice_weights_dir(None)?;
        Self::load(&dir, use_cuda)
    }

    /// Memory-map and load real `k2-fsa/OmniVoice` weights from `snapshot_dir`.
    pub fn load(snapshot_dir: &Path, use_cuda: bool) -> Result<Self> {
        let info = OmniVoiceSnapshotInfo::inspect(snapshot_dir)?;
        let cfg = info.config;
        let dev = if use_cuda {
            Device::new_cuda(0).context("failed to initialize CUDA device 0 for OmniVoice")?
        } else {
            Device::Cpu
        };
        let dtype = if use_cuda { DType::BF16 } else { DType::F32 };

        let tokenizer = Tokenizer::from_file(&info.tokenizer_json).map_err(|e| {
            anyhow::anyhow!(
                "failed to load OmniVoice tokenizer {}: {e}",
                info.tokenizer_json.display()
            )
        })?;

        let st = unsafe { MmapedSafetensors::new(&info.main_safetensors)? };
        let text_emb = load_t(&st, "llm.embed_tokens.weight", &dev, dtype)?;
        let audio_emb = load_t(&st, "audio_embeddings.weight", &dev, dtype)?;
        let audio_heads = load_t(&st, "audio_heads.weight", &dev, dtype)?;
        let norm = load_t(&st, "llm.norm.weight", &dev, dtype)?;

        let codebook_offsets: Vec<u32> = (0..cfg.num_audio_codebook)
            .map(|c| (c * cfg.audio_vocab_size) as u32)
            .collect();

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(BiQwen3Layer::load(&st, i, &cfg, &dev, dtype)?);
        }

        let decoder = RealHiggsAudioV2Decoder::load(
            &info.audio_tokenizer_safetensors,
            cfg.num_audio_codebook,
            &dev,
        )?;

        Ok(Self {
            cfg,
            tokenizer,
            text_emb,
            audio_emb,
            audio_heads,
            codebook_offsets,
            norm,
            layers,
            decoder,
            dev,
            dtype,
        })
    }

    pub fn config(&self) -> &OmniVoiceHfConfig {
        &self.cfg
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    fn combine_text(text: &str, ref_text: Option<&str>) -> String {
        let raw = match ref_text.filter(|s| !s.trim().is_empty()) {
            Some(rt) => format!("{} {}", rt.trim(), text.trim()),
            None => text.trim().to_string(),
        };
        let cleaned = raw
            .replace(['\r', '\n'], "")
            .replace('\u{ff08}', "(")
            .replace('\u{ff09}', ")");
        cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    fn encode_text_ids(&self, s: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(s, false)
            .map_err(|e| anyhow::anyhow!("OmniVoice tokenizer encode failed: {e}"))?;
        Ok(enc
            .get_ids()
            .iter()
            .map(|&id| id.min((self.cfg.text_vocab_size - 1) as u32))
            .collect())
    }

    fn build_prefix_tokens(
        &self,
        text: &str,
        lang: Option<&str>,
        instruct: Option<&str>,
        denoise: bool,
        has_ref_audio: bool,
    ) -> Result<Vec<u32>> {
        let mut style_text = String::new();
        if denoise && has_ref_audio {
            style_text.push_str("<|denoise|>");
        }
        let lang_str = lang.filter(|s| !s.trim().is_empty()).unwrap_or("None");
        let instruct_str = instruct.filter(|s| !s.trim().is_empty()).unwrap_or("None");
        style_text.push_str(&format!(
            "<|lang_start|>{lang_str}<|lang_end|><|instruct_start|>{instruct_str}<|instruct_end|>"
        ));
        let full_text = Self::combine_text(text, None);
        let wrapped = format!("{style_text}<|text_start|>{full_text}<|text_end|>");
        self.encode_text_ids(&wrapped)
    }

    /// Prepare `[B, S, H]` input embeddings matching `OmniVoice._prepare_embed_inputs`.
    fn prepare_embed_inputs(
        &self,
        batch_input_ids: &[Vec<Vec<u32>>], // [B][C][S]
        batch_audio_mask: &[Vec<bool>],    // [B][S]
    ) -> Result<Tensor> {
        let b = batch_input_ids.len();
        let c = self.cfg.num_audio_codebook;
        let s = batch_audio_mask[0].len();

        let mut text_ids = Vec::with_capacity(b * s);
        let mut audio_ids_by_cb: Vec<Vec<u32>> = vec![Vec::with_capacity(b * s); c];
        let mut mask_f = Vec::with_capacity(b * s);

        for bi in 0..b {
            for ti in 0..s {
                let is_audio = batch_audio_mask[bi][ti];
                mask_f.push(if is_audio { 1.0f32 } else { 0.0f32 });
                if is_audio {
                    text_ids.push(0u32);
                    for (cb, buf) in audio_ids_by_cb.iter_mut().enumerate() {
                        let tok = batch_input_ids[bi][cb][ti].min((self.cfg.audio_vocab_size - 1) as u32);
                        buf.push(tok + self.codebook_offsets[cb]);
                    }
                } else {
                    text_ids.push(batch_input_ids[bi][0][ti].min((self.cfg.text_vocab_size - 1) as u32));
                    for (cb, buf) in audio_ids_by_cb.iter_mut().enumerate() {
                        buf.push(self.codebook_offsets[cb]);
                    }
                }
            }
        }

        let text_t = Tensor::from_vec(text_ids, (b * s,), &self.dev)?;
        let text_e = self.text_emb.index_select(&text_t, 0)?; // [B*S, H]

        let mut audio_sum: Option<Tensor> = None;
        for ids in audio_ids_by_cb {
            let ids_t = Tensor::from_vec(ids, (b * s,), &self.dev)?;
            let emb = self.audio_emb.index_select(&ids_t, 0)?;
            audio_sum = Some(match audio_sum {
                Some(acc) => (acc + emb)?,
                None => emb,
            });
        }
        let audio_e = audio_sum.context("zero audio codebooks")?;
        let mask_t = Tensor::from_vec(mask_f, (b * s, 1), &self.dev)?.to_dtype(self.dtype)?;
        let inv_mask = (1.0 - &mask_t)?;
        let mixed = (audio_e.broadcast_mul(&mask_t)? + text_e.broadcast_mul(&inv_mask)?)?;
        Ok(mixed.reshape((b, s, self.cfg.hidden_size))?)
    }

    /// Forward pass returning audio logits `[B, C, S, V]` (F32).
    fn forward_logits(
        &self,
        batch_input_ids: &[Vec<Vec<u32>>],
        batch_audio_mask: &[Vec<bool>],
        attn_bias: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let b = batch_input_ids.len();
        let s = batch_audio_mask[0].len();
        let mut h = self.prepare_embed_inputs(batch_input_ids, batch_audio_mask)?;
        for layer in &self.layers {
            h = layer.forward(&h, cos, sin, attn_bias)?;
        }
        h = rms_norm(&h, &self.norm, self.cfg.rms_norm_eps)?;
        let flat = linear(&h, &self.audio_heads, None)?
            .to_dtype(DType::F32)?
            .reshape((b, s, self.cfg.num_audio_codebook, self.cfg.audio_vocab_size))?
            .permute((0, 2, 1, 3))?
            .contiguous()?;
        Ok(flat)
    }

    fn sample_token(lp: &[f32], temp: f32, rng: &mut Rng) -> (usize, f32) {
        let (mut best_i, mut best_v) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in lp.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        if temp <= 0.0 {
            return (best_i, best_v);
        }
        let k = ((lp.len() as f32 * 0.1).ceil() as usize).max(1);
        let mut idx: Vec<(usize, f32)> = lp.iter().copied().enumerate().collect();
        idx.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        let mut pick = best_i;
        let mut pick_s = f32::NEG_INFINITY;
        for &(i, v) in idx.iter().take(k) {
            if !v.is_finite() {
                continue;
            }
            let u = rng.next_f32().max(1e-10);
            let g = -(-u.ln() + 1e-10).ln();
            let s = v / temp + g;
            if s > pick_s {
                pick_s = s;
                pick = i;
            }
        }
        (pick, best_v)
    }

    /// Synthesize a batch of utterances using true batched `2*B` cond+uncond CFG diffusion
    /// and decode all items to 24 kHz mono PCM via the real Higgs Audio V2 decoder.
    pub fn synthesize_batch_with_stats(
        &self,
        texts: &[&str],
        lang: Option<&str>,
        instruct: Option<&str>,
        gen_cfg: &OmniVoiceGenerationConfig,
        target_lens_override: Option<&[usize]>,
        seed: u64,
    ) -> Result<(Vec<Vec<f32>>, u32, OmniVoiceSynthStats)> {
        let t_total = std::time::Instant::now();
        let batch = texts.len();
        if batch == 0 {
            return Ok((
                Vec::new(),
                OMNIVOICE_SAMPLE_RATE,
                OmniVoiceSynthStats {
                    num_step: gen_cfg.num_step,
                    target_tokens: 0,
                    ttfa_ms: 0.0,
                    diffusion_ms: 0.0,
                    decode_ms: 0.0,
                    total_ms: 0.0,
                    audio_duration_s: 0.0,
                    rtf: 0.0,
                },
            ));
        }

        let num_cb = self.cfg.num_audio_codebook;
        let vocab = self.cfg.audio_vocab_size;
        let mask_id = self.cfg.audio_mask_id as u32;
        let mut rng = Rng::new(seed);

        let mut prefixes = Vec::with_capacity(batch);
        let mut target_lens = Vec::with_capacity(batch);
        let mut schedules = Vec::with_capacity(batch);
        let mut tokens: Vec<Vec<Vec<usize>>> = Vec::with_capacity(batch);

        for (i, &txt) in texts.iter().enumerate() {
            let p = self.build_prefix_tokens(txt, lang, instruct, gen_cfg.denoise, false)?;
            let t_len = target_lens_override
                .and_then(|o| o.get(i).copied())
                .unwrap_or_else(|| estimate_target_tokens(txt, None, None, 1.0))
                .max(1);
            prefixes.push(p);
            target_lens.push(t_len);
            schedules.push(unmask_schedule(t_len, num_cb, gen_cfg));
            tokens.push(vec![vec![self.cfg.audio_mask_id; t_len]; num_cb]);
        }

        let c_lens: Vec<usize> = prefixes
            .iter()
            .zip(target_lens.iter())
            .map(|(p, &t)| p.len() + t)
            .collect();
        let max_c_len = *c_lens.iter().max().unwrap_or(&1);

        // Build [2*B][C][max_c_len] ids, [2*B][max_c_len] audio_mask, [2*B, 1, max_c_len, max_c_len] attn bias
        let mut batch_ids = vec![vec![vec![mask_id; max_c_len]; num_cb]; 2 * batch];
        let mut batch_mask = vec![vec![false; max_c_len]; 2 * batch];
        let mut attn_bias_v = vec![f32::NEG_INFINITY; 2 * batch * max_c_len * max_c_len];
        let mut need_mask = false;

        for i in 0..batch {
            let p = &prefixes[i];
            let p_len = p.len();
            let t_len = target_lens[i];
            let c_len = c_lens[i];
            if c_len != max_c_len || t_len != max_c_len {
                need_mask = true;
            }
            // Cond row i
            for row in batch_ids[i].iter_mut().take(num_cb) {
                row[..p_len].copy_from_slice(p);
            }
            batch_mask[i][p_len..c_len].fill(true);
            for q in 0..c_len {
                let row = (i * max_c_len + q) * max_c_len;
                for k in 0..c_len {
                    attn_bias_v[row + k] = 0.0;
                }
            }
            for q in c_len..max_c_len {
                attn_bias_v[(i * max_c_len + q) * max_c_len + q] = 0.0;
            }
            // Uncond row batch + i
            batch_mask[batch + i][..t_len].fill(true);
            for q in 0..t_len {
                let row = ((batch + i) * max_c_len + q) * max_c_len;
                for k in 0..t_len {
                    attn_bias_v[row + k] = 0.0;
                }
            }
            for q in t_len..max_c_len {
                attn_bias_v[((batch + i) * max_c_len + q) * max_c_len + q] = 0.0;
            }
        }

        let attn_bias = if need_mask {
            Some(Tensor::from_vec(
                attn_bias_v,
                (2 * batch, 1, max_c_len, max_c_len),
                &self.dev,
            )?)
        } else {
            None
        };
        let (cos, sin) = rope_cos_sin(max_c_len, self.cfg.head_dim, self.cfg.rope_theta, self.dtype, &self.dev)?;

        let t_diff = std::time::Instant::now();
        let mut ttfa_ms = 0.0;

        #[allow(clippy::needless_range_loop)]
        for step in 0..gen_cfg.num_step {
            let logits = self.forward_logits(&batch_ids, &batch_mask, attn_bias.as_ref(), &cos, &sin)?;
            let logits_vec = logits.flatten_all()?.to_vec1::<f32>()?;
            if step == 0 {
                ttfa_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            }

            let stride_b = num_cb * max_c_len * vocab;
            let stride_c = max_c_len * vocab;

            for i in 0..batch {
                let k = schedules[i][step];
                if k == 0 {
                    continue;
                }
                let p_len = prefixes[i].len();
                let t_len = target_lens[i];
                let mut scored: Vec<(f32, usize, usize, usize)> = Vec::with_capacity(num_cb * t_len);

                for (cb, tok_cb) in tokens[i].iter().enumerate().take(num_cb) {
                    let layer_pen = cb as f32 * gen_cfg.layer_penalty_factor;
                    for (t, &tok) in tok_cb.iter().enumerate().take(t_len) {
                        let c_off = i * stride_b + cb * stride_c + (p_len + t) * vocab;
                        let u_off = (batch + i) * stride_b + cb * stride_c + t * vocab;
                        let c_lp = log_softmax_1d(&logits_vec[c_off..c_off + vocab]);
                        let mut lp = if gen_cfg.guidance_scale.abs() > 1e-6 {
                            let u_lp = log_softmax_1d(&logits_vec[u_off..u_off + vocab]);
                            let guided: Vec<f32> = c_lp
                                .iter()
                                .zip(u_lp.iter())
                                .map(|(&c, &u)| c + gen_cfg.guidance_scale * (c - u))
                                .collect();
                            log_softmax_1d(&guided)
                        } else {
                            c_lp
                        };
                        lp[self.cfg.audio_mask_id] = f32::NEG_INFINITY;

                        let (pred, conf) = Self::sample_token(&lp, gen_cfg.class_temperature, &mut rng);
                        let mut score = if tok != self.cfg.audio_mask_id {
                            f32::NEG_INFINITY
                        } else {
                            conf - layer_pen
                        };
                        if score.is_finite() && gen_cfg.position_temperature > 0.0 {
                            let u = rng.next_f32().max(1e-10);
                            let gumbel = -(-u.ln() + 1e-10).ln();
                            score = score / gen_cfg.position_temperature + gumbel;
                        }
                        scored.push((score, cb, t, pred));
                    }
                }
                scored.sort_by(|a, b| b.0.total_cmp(&a.0));
                for &(_, cb, t, pred) in scored.iter().take(k) {
                    if tokens[i][cb][t] == self.cfg.audio_mask_id {
                        tokens[i][cb][t] = pred;
                        batch_ids[i][cb][p_len + t] = pred as u32;
                        batch_ids[batch + i][cb][t] = pred as u32;
                    }
                }
            }
        }
        let diffusion_ms = t_diff.elapsed().as_secs_f64() * 1000.0;

        let t_dec = std::time::Instant::now();
        let mut wavs = Vec::with_capacity(batch);
        let mut total_samples = 0usize;
        for tok in &tokens {
            let mut wav = self.decoder.decode(tok)?;
            // Light peak normalization to 0.5 matching OmniVoice._post_process_audio (ref_rms=None)
            let peak = wav.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            if peak > 1e-6 {
                let gain = 0.5 / peak;
                for v in &mut wav {
                    *v = (*v * gain).clamp(-1.0, 1.0);
                }
            }
            total_samples += wav.len();
            wavs.push(wav);
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let audio_duration_s = total_samples as f64 / OMNIVOICE_SAMPLE_RATE as f64;
        let rtf = (total_ms / 1000.0) / audio_duration_s.max(1e-6);

        Ok((
            wavs,
            OMNIVOICE_SAMPLE_RATE,
            OmniVoiceSynthStats {
                num_step: gen_cfg.num_step,
                target_tokens: target_lens.iter().sum(),
                ttfa_ms,
                diffusion_ms,
                decode_ms,
                total_ms,
                audio_duration_s,
                rtf,
            },
        ))
    }

    /// Convenience single-utterance synthesis returning `(pcm_24khz, sample_rate)`.
    pub fn synthesize(
        &self,
        text: &str,
        lang: Option<&str>,
        instruct: Option<&str>,
        gen_cfg: &OmniVoiceGenerationConfig,
        seed: u64,
    ) -> Result<(Vec<f32>, u32)> {
        let (mut wavs, sr, _) =
            self.synthesize_batch_with_stats(&[text], lang, instruct, gen_cfg, None, seed)?;
        Ok((wavs.pop().unwrap_or_default(), sr))
    }
}
