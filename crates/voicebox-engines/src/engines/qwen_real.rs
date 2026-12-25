//! Real-weight **Qwen3-TTS** (`Qwen/Qwen3-TTS-12Hz-1.7B-Base` / `0.6B-Base`)
//! inference via memory-mapped `safetensors` + Candle (CUDA SM 8.9 when
//! `--features cuda` is enabled, CPU fallback otherwise).
//!
//! Executes the real checkpoint graph end-to-end:
//! - BPE tokenizer from cached `vocab.json` + `merges.txt`
//! - 28-layer dual-track AR Talker with KV-cache + QK-norm + RoPE (`theta=1e6`)
//! - 5-layer `code_predictor` predicting residual codebooks `1..15`
//! - 12.5 Hz 16-codebook ConvNet decoder (`rvq_first` + `rvq_rest` EMA codebooks,
//!   causal `pre_conv`, 8-layer sliding-window `pre_transformer` with layer scale,
//!   2x ConvNeXt `upsample`, BigVGAN SnakeBeta + causal ConvTranspose1d `[8,5,4,3]`
//!   + dilated residual units `[1,3,9]` -> 1920x upsampling = 24 kHz mono PCM)

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result};
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::ops::softmax_last_dim;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::Split;
use tokenizers::{SplitDelimiterBehavior, Tokenizer};

use super::qwen_tts::{QwenTtsConfig, QWEN_TTS_SAMPLE_RATE};
use super::Rng;

// ---------------------------------------------------------------------------
// Candle tensor helpers
// ---------------------------------------------------------------------------

fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let dtype = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let wf = w.to_dtype(DType::F32)?;
    let var = xf.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let norm = (var + eps)?.sqrt()?;
    Ok(xf.broadcast_div(&norm)?.broadcast_mul(&wf)?.to_dtype(dtype)?)
}

fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    // x: [..., in], w: [out, in]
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
    pos_offset: usize,
    theta: f64,
    dtype: DType,
    dev: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let mut cos_v = Vec::with_capacity(seq_len * half);
    let mut sin_v = Vec::with_capacity(seq_len * half);
    for t in 0..seq_len {
        let pos = (pos_offset + t) as f64;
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
    // x: [B, H_kv, S, D] -> [B, H_kv * n_rep, S, D]
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, h_kv, s, d) = x.dims4()?;
    Ok(x.unsqueeze(2)?
        .broadcast_as((b, h_kv, n_rep, s, d))?
        .contiguous()?
        .reshape((b, h_kv * n_rep, s, d))?)
}

fn causal_conv1d_t(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    dilation: usize,
    groups: usize,
) -> Result<Tensor> {
    let k = w.dim(2)?;
    let pad_left = dilation * (k - 1);
    let xp = if pad_left > 0 {
        x.pad_with_zeros(2, pad_left, 0)?
    } else {
        x.clone()
    };
    let mut y = xp.conv1d(w, 0, 1, dilation, groups)?;
    if let Some(bias) = b {
        let c = bias.dim(0)?;
        y = y.broadcast_add(&bias.reshape((1, c, 1))?)?;
    }
    Ok(y)
}

fn causal_conv_transpose1d_t(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    stride: usize,
) -> Result<Tensor> {
    let k = w.dim(2)?;
    let trim_right = k.saturating_sub(stride);
    let mut y = x.conv_transpose1d(w, 0, 0, stride, 1, 1)?;
    let full_len = y.dim(2)?;
    if trim_right > 0 && full_len > trim_right {
        y = y.narrow(2, 0, full_len - trim_right)?;
    }
    if let Some(bias) = b {
        let c = bias.dim(0)?;
        y = y.broadcast_add(&bias.reshape((1, c, 1))?)?;
    }
    Ok(y)
}

fn snake_beta_t(x: &Tensor, alpha: &Tensor, beta: &Tensor) -> Result<Tensor> {
    let c = alpha.dim(0)?;
    let a = alpha.exp()?.reshape((1, c, 1))?;
    let inv_b = (beta.exp()? + 1e-9)?.recip()?.reshape((1, c, 1))?;
    let s = x.broadcast_mul(&a)?.sin()?;
    Ok((x + s.sqr()?.broadcast_mul(&inv_b)?)?)
}

fn load_opt(st: &MmapedSafetensors, name: &str, dev: &Device, dtype: DType) -> Result<Tensor> {
    Ok(st
        .load(name, dev)
        .with_context(|| format!("failed to load tensor '{name}'"))?
        .to_dtype(dtype)?)
}

// ---------------------------------------------------------------------------
// Qwen3 Transformer Layer (Talker & CodePredictor)
// ---------------------------------------------------------------------------

struct Qwen3Layer {
    input_ln: Tensor,
    q_proj: Tensor,
    k_proj: Tensor,
    v_proj: Tensor,
    o_proj: Tensor,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    attn_scale: Option<Tensor>,
    post_ln: Tensor,
    gate_proj: Tensor,
    up_proj: Tensor,
    down_proj: Tensor,
    mlp_scale: Option<Tensor>,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    eps: f64,
    sliding_window: Option<usize>,
}

struct KvCache {
    k: Option<Tensor>,
    v: Option<Tensor>,
    len: usize,
}

impl KvCache {
    fn new() -> Self {
        Self {
            k: None,
            v: None,
            len: 0,
        }
    }
}

impl Qwen3Layer {
    #[allow(clippy::too_many_arguments)]
    fn load(
        st: &MmapedSafetensors,
        prefix: &str,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
        eps: f64,
        has_qk_norm: bool,
        has_layer_scale: bool,
        sliding_window: Option<usize>,
        dev: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let p = |s: &str| format!("{prefix}.{s}");
        Ok(Self {
            input_ln: load_opt(st, &p("input_layernorm.weight"), dev, dtype)?,
            q_proj: load_opt(st, &p("self_attn.q_proj.weight"), dev, dtype)?,
            k_proj: load_opt(st, &p("self_attn.k_proj.weight"), dev, dtype)?,
            v_proj: load_opt(st, &p("self_attn.v_proj.weight"), dev, dtype)?,
            o_proj: load_opt(st, &p("self_attn.o_proj.weight"), dev, dtype)?,
            q_norm: if has_qk_norm {
                Some(load_opt(st, &p("self_attn.q_norm.weight"), dev, dtype)?)
            } else {
                None
            },
            k_norm: if has_qk_norm {
                Some(load_opt(st, &p("self_attn.k_norm.weight"), dev, dtype)?)
            } else {
                None
            },
            attn_scale: if has_layer_scale {
                Some(load_opt(st, &p("self_attn_layer_scale.scale"), dev, dtype)?)
            } else {
                None
            },
            post_ln: load_opt(st, &p("post_attention_layernorm.weight"), dev, dtype)?,
            gate_proj: load_opt(st, &p("mlp.gate_proj.weight"), dev, dtype)?,
            up_proj: load_opt(st, &p("mlp.up_proj.weight"), dev, dtype)?,
            down_proj: load_opt(st, &p("mlp.down_proj.weight"), dev, dtype)?,
            mlp_scale: if has_layer_scale {
                Some(load_opt(st, &p("mlp_layer_scale.scale"), dev, dtype)?)
            } else {
                None
            },
            n_q,
            n_kv,
            head_dim,
            eps,
            sliding_window,
        })
    }

    fn forward(
        &self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: Option<&mut KvCache>,
    ) -> Result<Tensor> {
        let (b, s, _) = hidden.dims3()?;
        let dtype = hidden.dtype();
        let dev = hidden.device();

        let h_ln = rms_norm(hidden, &self.input_ln, self.eps)?;
        let mut q = linear(&h_ln, &self.q_proj, None)?.reshape((b, s, self.n_q, self.head_dim))?;
        let mut k = linear(&h_ln, &self.k_proj, None)?.reshape((b, s, self.n_kv, self.head_dim))?;
        let v = linear(&h_ln, &self.v_proj, None)?
            .reshape((b, s, self.n_kv, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        if let Some(qn) = &self.q_norm {
            q = rms_norm(&q, qn, self.eps)?;
        }
        if let Some(kn) = &self.k_norm {
            k = rms_norm(&k, kn, self.eps)?;
        }
        let q = apply_rope(&q, cos, sin)?.transpose(1, 2)?.contiguous()?;
        let k = apply_rope(&k, cos, sin)?.transpose(1, 2)?.contiguous()?;

        let (k_full, v_full) = if let Some(c) = cache {
            let kf = match &c.k {
                Some(prev) => Tensor::cat(&[prev, &k], 2)?,
                None => k,
            };
            let vf = match &c.v {
                Some(prev) => Tensor::cat(&[prev, &v], 2)?,
                None => v,
            };
            c.k = Some(kf.clone());
            c.v = Some(vf.clone());
            c.len += s;
            (kf, vf)
        } else {
            (k, v)
        };

        let kv_len = k_full.dim(2)?;
        let n_rep = self.n_q / self.n_kv;
        let k_exp = repeat_kv(&k_full, n_rep)?;
        let v_exp = repeat_kv(&v_full, n_rep)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut att = (q.to_dtype(DType::F32)?.matmul(&k_exp.to_dtype(DType::F32)?.transpose(2, 3)?)? * scale)?;

        if s > 1 || self.sliding_window.is_some() {
            let shift = kv_len.saturating_sub(s);
            let mut mask = vec![0.0f32; s * kv_len];
            for qi in 0..s {
                let abs_q = qi + shift;
                for ki in 0..kv_len {
                    let too_future = ki > abs_q;
                    let too_old = self
                        .sliding_window
                        .is_some_and(|win| abs_q.saturating_sub(ki) >= win);
                    if too_future || too_old {
                        mask[qi * kv_len + ki] = f32::NEG_INFINITY;
                    }
                }
            }
            let mask_t = Tensor::from_vec(mask, (1, 1, s, kv_len), dev)?;
            att = att.broadcast_add(&mask_t)?;
        }

        let probs = softmax_last_dim(&att)?;
        let ctx = probs
            .matmul(&v_exp.to_dtype(DType::F32)?)?
            .to_dtype(dtype)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.n_q * self.head_dim))?;
        let mut attn_out = linear(&ctx, &self.o_proj, None)?;
        if let Some(sc) = &self.attn_scale {
            attn_out = attn_out.broadcast_mul(sc)?;
        }
        let h1 = (hidden + attn_out)?;

        let m_ln = rms_norm(&h1, &self.post_ln, self.eps)?;
        let gate = candle_nn::ops::silu(&linear(&m_ln, &self.gate_proj, None)?)?;
        let up = linear(&m_ln, &self.up_proj, None)?;
        let mut mlp_out = linear(&(gate * up)?, &self.down_proj, None)?;
        if let Some(sc) = &self.mlp_scale {
            mlp_out = mlp_out.broadcast_mul(sc)?;
        }
        Ok((h1 + mlp_out)?)
    }
}

// ---------------------------------------------------------------------------
// Real 12.5 Hz Speech Tokenizer Decoder (RVQ -> PreConv -> PreTransformer ->
// 2x ConvNeXt Upsample -> BigVGAN Upsample [8,5,4,3] -> 24 kHz PCM)
// ---------------------------------------------------------------------------

struct ResUnit {
    act1_a: Tensor,
    act1_b: Tensor,
    conv1_w: Tensor,
    conv1_b: Tensor,
    act2_a: Tensor,
    act2_b: Tensor,
    conv2_w: Tensor,
    conv2_b: Tensor,
    dilation: usize,
}

impl ResUnit {
    fn load(st: &MmapedSafetensors, prefix: &str, dilation: usize, dev: &Device) -> Result<Self> {
        let p = |s: &str| format!("{prefix}.{s}");
        Ok(Self {
            act1_a: load_opt(st, &p("act1.alpha"), dev, DType::F32)?,
            act1_b: load_opt(st, &p("act1.beta"), dev, DType::F32)?,
            conv1_w: load_opt(st, &p("conv1.conv.weight"), dev, DType::F32)?,
            conv1_b: load_opt(st, &p("conv1.conv.bias"), dev, DType::F32)?,
            act2_a: load_opt(st, &p("act2.alpha"), dev, DType::F32)?,
            act2_b: load_opt(st, &p("act2.beta"), dev, DType::F32)?,
            conv2_w: load_opt(st, &p("conv2.conv.weight"), dev, DType::F32)?,
            conv2_b: load_opt(st, &p("conv2.conv.bias"), dev, DType::F32)?,
            dilation,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = snake_beta_t(x, &self.act1_a, &self.act1_b)?;
        let h = causal_conv1d_t(&h, &self.conv1_w, Some(&self.conv1_b), self.dilation, 1)?;
        let h = snake_beta_t(&h, &self.act2_a, &self.act2_b)?;
        let h = causal_conv1d_t(&h, &self.conv2_w, Some(&self.conv2_b), 1, 1)?;
        Ok((x + h)?)
    }
}

struct BigVganStage {
    alpha: Tensor,
    beta: Tensor,
    up_w: Tensor,
    up_b: Tensor,
    stride: usize,
    res_units: Vec<ResUnit>,
}

struct ConvNeXtUpsample {
    ct_w: Tensor,
    ct_b: Tensor,
    dw_w: Tensor,
    dw_b: Tensor,
    norm_w: Tensor,
    norm_b: Tensor,
    pw1_w: Tensor,
    pw1_b: Tensor,
    pw2_w: Tensor,
    pw2_b: Tensor,
    gamma: Tensor,
}

impl ConvNeXtUpsample {
    fn load(st: &MmapedSafetensors, idx: usize, dev: &Device) -> Result<Self> {
        let p = |s: &str| format!("decoder.upsample.{idx}.{s}");
        Ok(Self {
            ct_w: load_opt(st, &p("0.conv.weight"), dev, DType::F32)?,
            ct_b: load_opt(st, &p("0.conv.bias"), dev, DType::F32)?,
            dw_w: load_opt(st, &p("1.dwconv.conv.weight"), dev, DType::F32)?,
            dw_b: load_opt(st, &p("1.dwconv.conv.bias"), dev, DType::F32)?,
            norm_w: load_opt(st, &p("1.norm.weight"), dev, DType::F32)?,
            norm_b: load_opt(st, &p("1.norm.bias"), dev, DType::F32)?,
            pw1_w: load_opt(st, &p("1.pwconv1.weight"), dev, DType::F32)?,
            pw1_b: load_opt(st, &p("1.pwconv1.bias"), dev, DType::F32)?,
            pw2_w: load_opt(st, &p("1.pwconv2.weight"), dev, DType::F32)?,
            pw2_b: load_opt(st, &p("1.pwconv2.bias"), dev, DType::F32)?,
            gamma: load_opt(st, &p("1.gamma"), dev, DType::F32)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let up = causal_conv_transpose1d_t(x, &self.ct_w, Some(&self.ct_b), 2)?;
        let channels = up.dim(1)?;
        let h = causal_conv1d_t(&up, &self.dw_w, Some(&self.dw_b), 1, channels)?;
        // Channel-last LayerNorm + MLP + gamma residual
        let h_cl = h.transpose(1, 2)?;
        let mean = h_cl.mean_keepdim(2)?;
        let diff = h_cl.broadcast_sub(&mean)?;
        let var = diff.sqr()?.mean_keepdim(2)?;
        let h_ln = diff
            .broadcast_div(&(var + 1e-6)?.sqrt()?)?
            .broadcast_mul(&self.norm_w)?
            .broadcast_add(&self.norm_b)?;
        let h_mlp = linear(&h_ln, &self.pw1_w, Some(&self.pw1_b))?.gelu()?;
        let h_mlp = linear(&h_mlp, &self.pw2_w, Some(&self.pw2_b))?;
        let h_scaled = h_mlp.broadcast_mul(&self.gamma)?.transpose(1, 2)?;
        Ok((up + h_scaled)?)
    }
}

struct RealDecoder12Hz {
    rvq_first_cb: Tensor,
    rvq_first_out: Tensor,
    rvq_rest_cbs: Vec<Tensor>,
    rvq_rest_out: Tensor,
    pre_conv_w: Tensor,
    pre_conv_b: Tensor,
    pre_in_w: Tensor,
    pre_in_b: Tensor,
    pre_layers: Vec<Qwen3Layer>,
    pre_norm: Tensor,
    pre_out_w: Tensor,
    pre_out_b: Tensor,
    upsamples: Vec<ConvNeXtUpsample>,
    init_conv_w: Tensor,
    init_conv_b: Tensor,
    stages: Vec<BigVganStage>,
    final_a: Tensor,
    final_b: Tensor,
    final_w: Tensor,
    final_bias: Tensor,
    dev: Device,
}

fn load_ema_codebook(st: &MmapedSafetensors, prefix: &str, dev: &Device) -> Result<Tensor> {
    let emb_sum = load_opt(st, &format!("{prefix}.embedding_sum"), dev, DType::F32)?;
    let usage = load_opt(st, &format!("{prefix}.cluster_usage"), dev, DType::F32)?;
    let denom = usage.clamp(1e-5, f32::MAX)?.unsqueeze(1)?;
    Ok(emb_sum.broadcast_div(&denom)?)
}

impl RealDecoder12Hz {
    fn load(path: &Path, dev: &Device) -> Result<Self> {
        let st = unsafe { MmapedSafetensors::new(path)? };
        let rvq_first_cb = load_ema_codebook(
            &st,
            "decoder.quantizer.rvq_first.vq.layers.0._codebook",
            dev,
        )?;
        let rvq_first_out = load_opt(&st, "decoder.quantizer.rvq_first.output_proj.weight", dev, DType::F32)?;
        let mut rvq_rest_cbs = Vec::with_capacity(15);
        for i in 0..15 {
            rvq_rest_cbs.push(load_ema_codebook(
                &st,
                &format!("decoder.quantizer.rvq_rest.vq.layers.{i}._codebook"),
                dev,
            )?);
        }
        let rvq_rest_out = load_opt(&st, "decoder.quantizer.rvq_rest.output_proj.weight", dev, DType::F32)?;

        let pre_conv_w = load_opt(&st, "decoder.pre_conv.conv.weight", dev, DType::F32)?;
        let pre_conv_b = load_opt(&st, "decoder.pre_conv.conv.bias", dev, DType::F32)?;
        let pre_in_w = load_opt(&st, "decoder.pre_transformer.input_proj.weight", dev, DType::F32)?;
        let pre_in_b = load_opt(&st, "decoder.pre_transformer.input_proj.bias", dev, DType::F32)?;
        let mut pre_layers = Vec::with_capacity(8);
        for i in 0..8 {
            pre_layers.push(Qwen3Layer::load(
                &st,
                &format!("decoder.pre_transformer.layers.{i}"),
                16,
                16,
                64,
                1e-5,
                false,
                true,
                Some(72),
                dev,
                DType::F32,
            )?);
        }
        let pre_norm = load_opt(&st, "decoder.pre_transformer.norm.weight", dev, DType::F32)?;
        let pre_out_w = load_opt(&st, "decoder.pre_transformer.output_proj.weight", dev, DType::F32)?;
        let pre_out_b = load_opt(&st, "decoder.pre_transformer.output_proj.bias", dev, DType::F32)?;

        let upsamples = vec![
            ConvNeXtUpsample::load(&st, 0, dev)?,
            ConvNeXtUpsample::load(&st, 1, dev)?,
        ];
        let init_conv_w = load_opt(&st, "decoder.decoder.0.conv.weight", dev, DType::F32)?;
        let init_conv_b = load_opt(&st, "decoder.decoder.0.conv.bias", dev, DType::F32)?;

        let rates = [8usize, 5, 4, 3];
        let mut stages = Vec::with_capacity(4);
        for (s_idx, &stride) in rates.iter().enumerate() {
            let b_idx = s_idx + 1;
            let res_units = vec![
                ResUnit::load(&st, &format!("decoder.decoder.{b_idx}.block.2"), 1, dev)?,
                ResUnit::load(&st, &format!("decoder.decoder.{b_idx}.block.3"), 3, dev)?,
                ResUnit::load(&st, &format!("decoder.decoder.{b_idx}.block.4"), 9, dev)?,
            ];
            stages.push(BigVganStage {
                alpha: load_opt(&st, &format!("decoder.decoder.{b_idx}.block.0.alpha"), dev, DType::F32)?,
                beta: load_opt(&st, &format!("decoder.decoder.{b_idx}.block.0.beta"), dev, DType::F32)?,
                up_w: load_opt(&st, &format!("decoder.decoder.{b_idx}.block.1.conv.weight"), dev, DType::F32)?,
                up_b: load_opt(&st, &format!("decoder.decoder.{b_idx}.block.1.conv.bias"), dev, DType::F32)?,
                stride,
                res_units,
            });
        }
        Ok(Self {
            rvq_first_cb,
            rvq_first_out,
            rvq_rest_cbs,
            rvq_rest_out,
            pre_conv_w,
            pre_conv_b,
            pre_in_w,
            pre_in_b,
            pre_layers,
            pre_norm,
            pre_out_w,
            pre_out_b,
            upsamples,
            init_conv_w,
            init_conv_b,
            stages,
            final_a: load_opt(&st, "decoder.decoder.5.alpha", dev, DType::F32)?,
            final_b: load_opt(&st, "decoder.decoder.5.beta", dev, DType::F32)?,
            final_w: load_opt(&st, "decoder.decoder.6.conv.weight", dev, DType::F32)?,
            final_bias: load_opt(&st, "decoder.decoder.6.conv.bias", dev, DType::F32)?,
            dev: dev.clone(),
        })
    }

    fn decode(&self, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        let t_len = frames.len();
        if t_len == 0 {
            return Ok(Vec::new());
        }
        // RVQ codebook summation in 256-dim, projected via 1x1 convs to 512-dim.
        let c0_ids: Vec<u32> = frames.iter().map(|f| f[0].min(2047)).collect();
        let c0_t = Tensor::from_vec(c0_ids, (t_len,), &self.dev)?;
        let z0 = self.rvq_first_cb.index_select(&c0_t, 0)?.t()?.unsqueeze(0)?; // [1, 256, T]
        let q_first = z0.conv1d(&self.rvq_first_out, 0, 1, 1, 1)?;

        let mut rest_sum: Option<Tensor> = None;
        for (i, cb) in self.rvq_rest_cbs.iter().enumerate() {
            let ids: Vec<u32> = frames
                .iter()
                .map(|f| f.get(i + 1).copied().unwrap_or(0).min(2047))
                .collect();
            let ids_t = Tensor::from_vec(ids, (t_len,), &self.dev)?;
            let zi = cb.index_select(&ids_t, 0)?.t()?.unsqueeze(0)?;
            rest_sum = Some(match rest_sum {
                Some(acc) => (acc + zi)?,
                None => zi,
            });
        }
        let q_rest = rest_sum
            .context("missing rvq_rest")?
            .conv1d(&self.rvq_rest_out, 0, 1, 1, 1)?;
        let z = (q_first + q_rest)?; // [1, 512, T]

        // Causal pre_conv -> [1, 1024, T]
        let h = causal_conv1d_t(&z, &self.pre_conv_w, Some(&self.pre_conv_b), 1, 1)?;

        // 8-layer sliding-window pre_transformer
        let mut t_h = linear(&h.transpose(1, 2)?, &self.pre_in_w, Some(&self.pre_in_b))?; // [1, T, 512]
        let (cos, sin) = rope_cos_sin(t_len, 64, 0, 10_000.0, DType::F32, &self.dev)?;
        for layer in &self.pre_layers {
            t_h = layer.forward(&t_h, &cos, &sin, None)?;
        }
        t_h = rms_norm(&t_h, &self.pre_norm, 1e-5)?;
        let mut x = linear(&t_h, &self.pre_out_w, Some(&self.pre_out_b))?.transpose(1, 2)?; // [1, 1024, T]

        // 2x ConvNeXt upsample -> 4x length
        for up in &self.upsamples {
            x = up.forward(&x)?;
        }
        // BigVGAN decoder -> 480x length (total 1920x @ 24 kHz)
        x = causal_conv1d_t(&x, &self.init_conv_w, Some(&self.init_conv_b), 1, 1)?;
        for stage in &self.stages {
            x = snake_beta_t(&x, &stage.alpha, &stage.beta)?;
            x = causal_conv_transpose1d_t(&x, &stage.up_w, Some(&stage.up_b), stage.stride)?;
            for ru in &stage.res_units {
                x = ru.forward(&x)?;
            }
        }
        x = snake_beta_t(&x, &self.final_a, &self.final_b)?;
        let wav = causal_conv1d_t(&x, &self.final_w, Some(&self.final_bias), 1, 1)?
            .clamp(-1.0, 1.0)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(wav)
    }
}

// ---------------------------------------------------------------------------
// Complete Real Qwen3-TTS Engine Graph
// ---------------------------------------------------------------------------

/// Special token IDs parsed from HF `config.json`, matching upstream
/// `Qwen3TTSForConditionalGeneration.generate` (`modeling_qwen3_tts.py`).
#[derive(Debug, Clone)]
struct QwenSpecialTokens {
    im_start_id: u32,
    assistant_id: u32,
    newline_id: u32,
    tts_pad_id: u32,
    tts_bos_id: u32,
    tts_eos_id: u32,
    codec_pad_id: u32,
    codec_bos_id: u32,
    codec_eos_id: u32,
    codec_think_id: u32,
    codec_nothink_id: u32,
    codec_think_bos_id: u32,
    codec_think_eos_id: u32,
    language_ids: BTreeMap<String, u32>,
}

impl QwenSpecialTokens {
    fn from_hf_config_json(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let v: serde_json::Value = serde_json::from_str(&raw)?;
        let talker = v
            .get("talker_config")
            .context("missing talker_config in config.json")?;
        let u = |obj: &serde_json::Value, key: &str, def: u32| -> u32 {
            obj.get(key)
                .and_then(|x| x.as_u64())
                .map(|x| x as u32)
                .unwrap_or(def)
        };
        let mut language_ids = BTreeMap::new();
        if let Some(map) = talker.get("codec_language_id").and_then(|x| x.as_object()) {
            for (k, val) in map {
                if let Some(id) = val.as_u64() {
                    language_ids.insert(k.to_ascii_lowercase(), id as u32);
                }
            }
        }
        Ok(Self {
            im_start_id: u(&v, "im_start_token_id", 151_644),
            assistant_id: u(&v, "assistant_token_id", 77_091),
            newline_id: 198,
            tts_pad_id: u(&v, "tts_pad_token_id", 151_671),
            tts_bos_id: u(&v, "tts_bos_token_id", 151_672),
            tts_eos_id: u(&v, "tts_eos_token_id", 151_673),
            codec_pad_id: u(talker, "codec_pad_id", 2148),
            codec_bos_id: u(talker, "codec_bos_id", 2149),
            codec_eos_id: u(talker, "codec_eos_token_id", 2150),
            codec_think_id: u(talker, "codec_think_id", 2154),
            codec_nothink_id: u(talker, "codec_nothink_id", 2155),
            codec_think_bos_id: u(talker, "codec_think_bos_id", 2156),
            codec_think_eos_id: u(talker, "codec_think_eos_id", 2157),
            language_ids,
        })
    }
}

/// Pure-data plan for Qwen3-TTS dual-track prefill + trailing text stream,
/// matching `Qwen3TTSForConditionalGeneration.generate` line-for-line:
///
/// 1. Role prefix (text-only, NO codec embedding added):
///    `[<|im_start|>, assistant, \n]`
/// 2. Codec header (dual-track sum):
///    - Explicit language (e.g. `"english"`):
///      text  = `[tts_pad, tts_pad, tts_pad, tts_pad, tts_bos]`
///      codec = `[codec_think, codec_think_bos, lang_id, codec_think_eos, codec_pad]`
///    - `"auto"` / `None`:
///      text  = `[tts_pad, tts_pad, tts_pad, tts_bos]`
///      codec = `[codec_nothink, codec_think_bos, codec_think_eos, codec_pad]`
/// 3. Target text + `codec_bos`:
///    - Streaming (`non_streaming_mode = false`, upstream Base default):
///      prefill tail: `text[0] + codec_bos`
///      trailing:     `text[1..] + [tts_eos]` (fed 1-per-AR-step, then `tts_pad`)
///    - Non-streaming (`non_streaming_mode = true`):
///      prefill tail: `(text + [tts_eos]) + [codec_pad]*len`, then `tts_pad + codec_bos`
///      trailing:     `[]` (every AR step adds `tts_pad`)
#[derive(Debug, Clone, PartialEq, Eq)]
struct DualTrackPlan {
    role_text_ids: Vec<u32>,
    header_text_ids: Vec<u32>,
    header_codec_ids: Vec<u32>,
    trailing_text_ids: Vec<u32>,
}

fn build_dual_track_plan(
    special: &QwenSpecialTokens,
    text_ids: &[u32],
    language: Option<&str>,
    non_streaming_mode: bool,
) -> DualTrackPlan {
    let role_text_ids = vec![special.im_start_id, special.assistant_id, special.newline_id];

    let lang_id = language
        .map(|l| l.trim().to_ascii_lowercase())
        .filter(|l| !l.is_empty() && l != "auto")
        .and_then(|l| special.language_ids.get(&l).copied());

    let mut codec_prefill = match lang_id {
        Some(lid) => vec![
            special.codec_think_id,
            special.codec_think_bos_id,
            lid,
            special.codec_think_eos_id,
        ],
        None => vec![
            special.codec_nothink_id,
            special.codec_think_bos_id,
            special.codec_think_eos_id,
        ],
    };
    codec_prefill.push(special.codec_pad_id);
    // `codec_prefill` has length 5 (with language) or 4 (auto):
    // align with `[tts_pad] * (len - 1) + [tts_bos]`.
    let mut header_text_ids = vec![special.tts_pad_id; codec_prefill.len() - 1];
    header_text_ids.push(special.tts_bos_id);
    let mut header_codec_ids = codec_prefill;

    let mut trailing_text_ids = Vec::new();
    if non_streaming_mode {
        for &tid in text_ids {
            header_text_ids.push(tid);
            header_codec_ids.push(special.codec_pad_id);
        }
        header_text_ids.push(special.tts_eos_id);
        header_codec_ids.push(special.codec_pad_id);
        header_text_ids.push(special.tts_pad_id);
        header_codec_ids.push(special.codec_bos_id);
    } else if let Some((&first, rest)) = text_ids.split_first() {
        header_text_ids.push(first);
        header_codec_ids.push(special.codec_bos_id);
        trailing_text_ids.extend_from_slice(rest);
        trailing_text_ids.push(special.tts_eos_id);
    } else {
        header_text_ids.push(special.tts_eos_id);
        header_codec_ids.push(special.codec_bos_id);
    }

    DualTrackPlan {
        role_text_ids,
        header_text_ids,
        header_codec_ids,
        trailing_text_ids,
    }
}

/// Qwen2/Qwen3 ByteLevel pre-tokenizer regex (`tokenizer_config.json` = `Qwen2Tokenizer`).
const QWEN2_PRETOKENIZE_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn build_qwen_tokenizer(snapshot_dir: &Path) -> Result<Tokenizer> {
    let bpe = BPE::from_file(
        &snapshot_dir.join("vocab.json").to_string_lossy(),
        &snapshot_dir.join("merges.txt").to_string_lossy(),
    )
    .build()
    .map_err(|e| anyhow::anyhow!("failed to load Qwen3-TTS BPE tokenizer: {e}"))?;
    let mut tokenizer = Tokenizer::new(bpe);
    let split = Split::new(
        QWEN2_PRETOKENIZE_REGEX,
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| anyhow::anyhow!("failed to build Qwen2 split regex: {e}"))?;
    let byte_level = ByteLevel::new(false, false, false);
    tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
        split.into(),
        byte_level.into(),
    ])));
    tokenizer.with_decoder(Some(ByteLevelDecoder::new(false, false, false)));
    Ok(tokenizer)
}

pub struct Qwen3TtsReal {
    cfg: QwenTtsConfig,
    special: QwenSpecialTokens,
    tokenizer: Tokenizer,
    text_emb: Tensor,
    text_fc1_w: Tensor,
    text_fc1_b: Tensor,
    text_fc2_w: Tensor,
    text_fc2_b: Tensor,
    codec_emb: Tensor,
    codec_head: Tensor,
    talker_norm: Tensor,
    talker_layers: Vec<Qwen3Layer>,
    cp_proj_w: Tensor,
    cp_proj_b: Tensor,
    cp_layers: Vec<Qwen3Layer>,
    cp_norm: Tensor,
    cp_embs: Vec<Tensor>,
    cp_heads: Vec<Tensor>,
    decoder: RealDecoder12Hz,
    dev: Device,
    dtype: DType,
}

impl Qwen3TtsReal {
    /// Memory-map and load real `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (or `0.6B-Base`) weights.
    pub fn load(snapshot_dir: &Path, use_cuda: bool) -> Result<Self> {
        let cfg = QwenTtsConfig::from_hf_config_json(&snapshot_dir.join("config.json"))?;
        let special = QwenSpecialTokens::from_hf_config_json(&snapshot_dir.join("config.json"))?;
        let dev = if use_cuda {
            Device::new_cuda(0).context("failed to initialize CUDA device 0 for Qwen3-TTS")?
        } else {
            Device::Cpu
        };
        let dtype = if use_cuda { DType::BF16 } else { DType::F32 };

        let tokenizer = build_qwen_tokenizer(snapshot_dir)?;

        let st = unsafe { MmapedSafetensors::new(snapshot_dir.join("model.safetensors"))? };
        let text_emb = load_opt(&st, "talker.model.text_embedding.weight", &dev, dtype)?;
        let text_fc1_w = load_opt(&st, "talker.text_projection.linear_fc1.weight", &dev, dtype)?;
        let text_fc1_b = load_opt(&st, "talker.text_projection.linear_fc1.bias", &dev, dtype)?;
        let text_fc2_w = load_opt(&st, "talker.text_projection.linear_fc2.weight", &dev, dtype)?;
        let text_fc2_b = load_opt(&st, "talker.text_projection.linear_fc2.bias", &dev, dtype)?;
        let codec_emb = load_opt(&st, "talker.model.codec_embedding.weight", &dev, dtype)?;
        let codec_head = load_opt(&st, "talker.codec_head.weight", &dev, dtype)?;
        let talker_norm = load_opt(&st, "talker.model.norm.weight", &dev, dtype)?;

        let mut talker_layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            talker_layers.push(Qwen3Layer::load(
                &st,
                &format!("talker.model.layers.{i}"),
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rms_norm_eps as f64,
                true,
                false,
                None,
                &dev,
                dtype,
            )?);
        }

        let cp_proj_w = load_opt(&st, "talker.code_predictor.small_to_mtp_projection.weight", &dev, dtype)?;
        let cp_proj_b = load_opt(&st, "talker.code_predictor.small_to_mtp_projection.bias", &dev, dtype)?;
        let mut cp_layers = Vec::with_capacity(cfg.cp_num_layers);
        for i in 0..cfg.cp_num_layers {
            cp_layers.push(Qwen3Layer::load(
                &st,
                &format!("talker.code_predictor.model.layers.{i}"),
                cfg.cp_num_heads,
                cfg.cp_num_kv_heads,
                cfg.head_dim,
                cfg.rms_norm_eps as f64,
                true,
                false,
                None,
                &dev,
                dtype,
            )?);
        }
        let cp_norm = load_opt(&st, "talker.code_predictor.model.norm.weight", &dev, dtype)?;
        let mut cp_embs = Vec::with_capacity(cfg.num_code_groups - 1);
        let mut cp_heads = Vec::with_capacity(cfg.num_code_groups - 1);
        for i in 0..(cfg.num_code_groups - 1) {
            cp_embs.push(load_opt(
                &st,
                &format!("talker.code_predictor.model.codec_embedding.{i}.weight"),
                &dev,
                dtype,
            )?);
            cp_heads.push(load_opt(
                &st,
                &format!("talker.code_predictor.lm_head.{i}.weight"),
                &dev,
                dtype,
            )?);
        }

        let decoder = RealDecoder12Hz::load(
            &snapshot_dir.join("speech_tokenizer/model.safetensors"),
            &dev,
        )?;

        Ok(Self {
            cfg,
            special,
            tokenizer,
            text_emb,
            text_fc1_w,
            text_fc1_b,
            text_fc2_w,
            text_fc2_b,
            codec_emb,
            codec_head,
            talker_norm,
            talker_layers,
            cp_proj_w,
            cp_proj_b,
            cp_layers,
            cp_norm,
            cp_embs,
            cp_heads,
            decoder,
            dev,
            dtype,
        })
    }

    fn text_embed_proj(&self, token_ids: &[u32]) -> Result<Tensor> {
        let ids_t = Tensor::from_vec(token_ids.to_vec(), (token_ids.len(),), &self.dev)?;
        let emb = self.text_emb.index_select(&ids_t, 0)?;
        let h = candle_nn::ops::silu(&linear(&emb, &self.text_fc1_w, Some(&self.text_fc1_b))?)?;
        linear(&h, &self.text_fc2_w, Some(&self.text_fc2_b))
    }

    fn sample_top_k(logits: &[f32], top_k: usize, temp: f32, rng: &mut Rng) -> u32 {
        let mut idx: Vec<(u32, f32)> = logits
            .iter()
            .copied()
            .enumerate()
            .map(|(i, v)| (i as u32, v))
            .collect();
        let k = top_k.min(idx.len()).max(1);
        idx.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        let top = &idx[..k];
        if temp <= 1e-4 {
            return top
                .iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|x| x.0)
                .unwrap_or(0);
        }
        let max_v = top.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = top.iter().map(|x| ((x.1 - max_v) / temp).exp()).collect();
        let sum: f32 = weights.iter().sum();
        let mut draw = rng.next_f32() * sum;
        for (i, &w) in weights.iter().enumerate() {
            draw -= w;
            if draw <= 0.0 {
                return top[i].0;
            }
        }
        top[0].0
    }

    fn predict_subcodes(&self, talker_h: &Tensor, code0: u32, rng: &mut Rng) -> Result<Vec<u32>> {
        let mut codes = Vec::with_capacity(self.cfg.num_code_groups);
        codes.push(code0);
        let c0_t = Tensor::from_vec(vec![code0], (1,), &self.dev)?;
        let c0_emb = self.codec_emb.index_select(&c0_t, 0)?.unsqueeze(0)?; // [1, 1, 2048]
        let mut seq_in = Tensor::cat(&[talker_h, &c0_emb], 1)?; // [1, 2, 2048]
        let mut seq_proj = linear(&seq_in, &self.cp_proj_w, Some(&self.cp_proj_b))?;
        let mut caches: Vec<KvCache> = (0..self.cp_layers.len()).map(|_| KvCache::new()).collect();

        // Prefill [talker_h, c0_emb]
        let (cos, sin) = rope_cos_sin(2, self.cfg.head_dim, 0, self.cfg.rope_theta as f64, self.dtype, &self.dev)?;
        for (li, layer) in self.cp_layers.iter().enumerate() {
            seq_proj = layer.forward(&seq_proj, &cos, &sin, Some(&mut caches[li]))?;
        }
        let mut last_h = rms_norm(&seq_proj.i((.., 1..2, ..))?, &self.cp_norm, self.cfg.rms_norm_eps as f64)?;

        for q_idx in 0..self.cp_heads.len() {
            let logits = linear(&last_h, &self.cp_heads[q_idx], None)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let tok = Self::sample_top_k(&logits, 50, 0.9, rng);
            codes.push(tok);

            if q_idx + 1 < self.cp_heads.len() {
                let t_id = Tensor::from_vec(vec![tok], (1,), &self.dev)?;
                let emb = self.cp_embs[q_idx].index_select(&t_id, 0)?.unsqueeze(0)?;
                let mut h_step = linear(&emb, &self.cp_proj_w, Some(&self.cp_proj_b))?;
                let pos = caches[0].len;
                let (c, s) = rope_cos_sin(1, self.cfg.head_dim, pos, self.cfg.rope_theta as f64, self.dtype, &self.dev)?;
                for (li, layer) in self.cp_layers.iter().enumerate() {
                    h_step = layer.forward(&h_step, &c, &s, Some(&mut caches[li]))?;
                }
                last_h = rms_norm(&h_step, &self.cp_norm, self.cfg.rms_norm_eps as f64)?;
                seq_in = emb;
            }
        }
        let _ = seq_in;
        Ok(codes)
    }

    /// Synthesize real 24 kHz mono PCM from English text using the cached 1.7B weights.
    pub fn synthesize(&self, text: &str, max_frames: usize, seed: u64) -> Result<(Vec<f32>, u32)> {
        self.synthesize_with_options(text, max_frames, seed, Some("english"), false)
    }

    /// Synthesize real 24 kHz mono PCM with explicit language and dual-track streaming mode.
    pub fn synthesize_with_options(
        &self,
        text: &str,
        max_frames: usize,
        seed: u64,
        language: Option<&str>,
        non_streaming_mode: bool,
    ) -> Result<(Vec<f32>, u32)> {
        let mut rng = Rng::new(seed);
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
        let text_ids = enc.get_ids();
        let plan = build_dual_track_plan(&self.special, text_ids, language, non_streaming_mode);

        // Role prefix is text-only (no codec embedding summed in).
        let role_emb = self.text_embed_proj(&plan.role_text_ids)?; // [3, H]
        // Dual-track header + text/BOS segment: elementwise sum of text_proj and codec_emb.
        let hdr_text_emb = self.text_embed_proj(&plan.header_text_ids)?;
        let hdr_codec_t = Tensor::from_vec(
            plan.header_codec_ids.clone(),
            (plan.header_codec_ids.len(),),
            &self.dev,
        )?;
        let hdr_codec_emb = self.codec_emb.index_select(&hdr_codec_t, 0)?;
        let hdr_emb = (hdr_text_emb + hdr_codec_emb)?;
        let mut hidden = Tensor::cat(&[&role_emb, &hdr_emb], 0)?.unsqueeze(0)?; // [1, prompt_len, H]
        let prompt_len = hidden.dim(1)?;

        let trailing_emb = if plan.trailing_text_ids.is_empty() {
            None
        } else {
            Some(self.text_embed_proj(&plan.trailing_text_ids)?) // [T_trail, H]
        };
        let trailing_len = plan.trailing_text_ids.len();

        let mut caches: Vec<KvCache> = (0..self.talker_layers.len()).map(|_| KvCache::new()).collect();
        let (cos, sin) = rope_cos_sin(
            prompt_len,
            self.cfg.head_dim,
            0,
            self.cfg.rope_theta as f64,
            self.dtype,
            &self.dev,
        )?;
        for (li, layer) in self.talker_layers.iter().enumerate() {
            hidden = layer.forward(&hidden, &cos, &sin, Some(&mut caches[li]))?;
        }
        let mut last_h = rms_norm(
            &hidden.i((.., (prompt_len - 1)..prompt_len, ..))?,
            &self.talker_norm,
            self.cfg.rms_norm_eps as f64,
        )?;

        let mut frames: Vec<Vec<u32>> = Vec::with_capacity(max_frames);
        let mut seen_c0: HashSet<u32> = HashSet::new();
        let eos_id = self.special.codec_eos_id;
        let suppress_start = self.cfg.codec_vocab_size.saturating_sub(1024);
        let pad_text_emb = self.text_embed_proj(&[self.special.tts_pad_id])?.unsqueeze(0)?;

        for step in 0..max_frames {
            let mut logits = linear(&last_h, &self.codec_head, None)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            // Apply repetition penalty (generation_config.json = 1.05) once per unique token.
            for &prev in &seen_c0 {
                let p = prev as usize;
                if p < logits.len() {
                    if logits[p] > 0.0 {
                        logits[p] /= 1.05;
                    } else {
                        logits[p] *= 1.05;
                    }
                }
            }
            // Suppress control tokens [vocab_size - 1024 .. vocab_size] except codec EOS.
            for (i, v) in logits.iter_mut().enumerate() {
                if i >= suppress_start && i as u32 != eos_id {
                    *v = f32::NEG_INFINITY;
                }
            }
            let next_c0 = Self::sample_top_k(&logits, 50, 0.9, &mut rng);
            if next_c0 == eos_id && frames.len() >= 2 {
                break;
            }
            let code0 = next_c0.min((self.cfg.code_vocab_size - 1) as u32);
            seen_c0.insert(code0);

            let frame_codes = self.predict_subcodes(&last_h, code0, &mut rng)?;
            frames.push(frame_codes.clone());

            // Next Talker step input = sum of all 16 codebook embeddings + trailing text[step] (or tts_pad).
            let c0_t = Tensor::from_vec(vec![code0], (1,), &self.dev)?;
            let mut sum_emb = self.codec_emb.index_select(&c0_t, 0)?.unsqueeze(0)?;
            for (qi, emb_w) in self.cp_embs.iter().enumerate() {
                let cid = Tensor::from_vec(vec![frame_codes[qi + 1]], (1,), &self.dev)?;
                let e = emb_w.index_select(&cid, 0)?.unsqueeze(0)?;
                sum_emb = (sum_emb + e)?;
            }
            let text_step_emb = match &trailing_emb {
                Some(te) if step < trailing_len => te.i(step..(step + 1))?.unsqueeze(0)?,
                _ => pad_text_emb.clone(),
            };
            let mut step_h = (sum_emb + text_step_emb)?;
            let pos = caches[0].len;
            let (c, s) = rope_cos_sin(1, self.cfg.head_dim, pos, self.cfg.rope_theta as f64, self.dtype, &self.dev)?;
            for (li, layer) in self.talker_layers.iter().enumerate() {
                step_h = layer.forward(&step_h, &c, &s, Some(&mut caches[li]))?;
            }
            last_h = rms_norm(&step_h, &self.talker_norm, self.cfg.rms_norm_eps as f64)?;
        }

        let wav = self.decoder.decode(&frames)?;
        Ok((wav, QWEN_TTS_SAMPLE_RATE))
    }

    /// Encode text with the configured Qwen2/Qwen3 ByteLevel tokenizer (for diagnostics/tests).
    pub fn encode_text_ids(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_special() -> QwenSpecialTokens {
        let mut language_ids = BTreeMap::new();
        language_ids.insert("english".to_string(), 2050);
        QwenSpecialTokens {
            im_start_id: 151_644,
            assistant_id: 77_091,
            newline_id: 198,
            tts_pad_id: 151_671,
            tts_bos_id: 151_672,
            tts_eos_id: 151_673,
            codec_pad_id: 2148,
            codec_bos_id: 2149,
            codec_eos_id: 2150,
            codec_think_id: 2154,
            codec_nothink_id: 2155,
            codec_think_bos_id: 2156,
            codec_think_eos_id: 2157,
            language_ids,
        }
    }

    #[test]
    fn dual_track_plan_matches_upstream_streaming_and_non_streaming() {
        let sp = default_special();
        let text = [9707u32, 504, 27930];

        // Streaming mode (upstream Base default) with explicit English language:
        let s = build_dual_track_plan(&sp, &text, Some("english"), false);
        assert_eq!(s.role_text_ids, vec![151_644, 77_091, 198]);
        assert_eq!(
            s.header_text_ids,
            vec![151_671, 151_671, 151_671, 151_671, 151_672, 9707]
        );
        assert_eq!(s.header_codec_ids, vec![2154, 2156, 2050, 2157, 2148, 2149]);
        assert_eq!(s.trailing_text_ids, vec![504, 27930, 151_673]);

        // Non-streaming mode with explicit English language:
        let ns = build_dual_track_plan(&sp, &text, Some("english"), true);
        assert_eq!(ns.role_text_ids, vec![151_644, 77_091, 198]);
        assert_eq!(
            ns.header_text_ids,
            vec![
                151_671, 151_671, 151_671, 151_671, 151_672, 9707, 504, 27930, 151_673, 151_671
            ]
        );
        assert_eq!(
            ns.header_codec_ids,
            vec![2154, 2156, 2050, 2157, 2148, 2148, 2148, 2148, 2148, 2149]
        );
        assert!(ns.trailing_text_ids.is_empty());

        // Auto language uses codec_nothink_id (2155) with no language ID token:
        let auto = build_dual_track_plan(&sp, &text, Some("auto"), false);
        assert_eq!(
            auto.header_text_ids,
            vec![151_671, 151_671, 151_671, 151_672, 9707]
        );
        assert_eq!(auto.header_codec_ids, vec![2155, 2156, 2157, 2148, 2149]);
        assert_eq!(auto.trailing_text_ids, vec![504, 27930, 151_673]);
    }

    #[test]
    fn load_missing_weights_returns_error() {
        let missing = Path::new("/nonexistent/qwen3-tts-snapshot");
        let err = Qwen3TtsReal::load(missing, false).err();
        assert!(err.is_some());
    }
}
