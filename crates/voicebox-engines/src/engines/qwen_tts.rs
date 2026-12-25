//! **Qwen3-TTS** (`0.6B` & `1.7B`) dual-track AR Talker + KV-cache + 12.5 Hz
//! 16-codebook ConvNet decoder.
//!
//! Tensor naming and config schemas match HuggingFace
//! `Qwen/Qwen3-TTS-12Hz-1.7B-Base` verified directly against
//! `~/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-1.7B-Base`:
//! - `talker.model.text_embedding.weight`, `talker.model.codec_embedding.weight`
//! - `talker.model.layers.{0..27}.{input_layernorm,post_attention_layernorm,self_attn,mlp}`
//! - `talker.code_predictor.small_to_mtp_projection`, `.model.layers.{0..4}`, `.lm_head.{0..14}`
//! - `decoder.quantizer.{rvq_first,rvq_rest}.vq.layers.*._codebook.{embedding_sum,cluster_usage}`
//! - `decoder.pre_conv`, `decoder.pre_transformer.layers.{0..7}` (with layer scale)
//! - `decoder.upsample.{0,1}` (ConvNeXt blocks)
//! - `decoder.decoder.{0..6}` (SnakeBeta + causal ConvTranspose1d `[8, 5, 4, 3]` -> 1920x @ 24 kHz)

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use voicebox_core::{AudioBuffer, BackendKind, ComputeBackend, SpeechRequest, TtsEngine};

use super::{
    add_vecs, causal_conv1d, causal_conv_transpose_1d, expand_kv_for_sdpa, heads_seq_to_seq_flat,
    linear_f32, resolve_local_snapshot, seq_heads_to_heads_seq, silu, snake_beta, EngineError, Rng,
    SafetensorsManifest,
};

pub const QWEN_TTS_1_7B_REPO: &str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base";
pub const QWEN_TTS_0_6B_REPO: &str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base";
pub const QWEN_TTS_SAMPLE_RATE: u32 = 24_000;
pub const QWEN_TTS_FRAME_RATE: f32 = 12.5; // 1920 samples per frame @ 24 kHz

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QwenTtsVariant {
    Base0_6B,
    Base1_7B,
}

impl QwenTtsVariant {
    pub fn repo_id(&self) -> &'static str {
        match self {
            QwenTtsVariant::Base0_6B => QWEN_TTS_0_6B_REPO,
            QwenTtsVariant::Base1_7B => QWEN_TTS_1_7B_REPO,
        }
    }

    pub fn model_name(&self) -> &'static str {
        match self {
            QwenTtsVariant::Base0_6B => "qwen-tts-0.6B",
            QwenTtsVariant::Base1_7B => "qwen-tts-1.7B",
        }
    }
}

/// Talker + CodePredictor configuration parsed from HF `config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QwenTtsConfig {
    pub text_vocab_size: usize,
    pub codec_vocab_size: usize,
    pub code_vocab_size: usize,
    pub num_code_groups: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub cp_hidden_size: usize,
    pub cp_intermediate_size: usize,
    pub cp_num_layers: usize,
    pub cp_num_heads: usize,
    pub cp_num_kv_heads: usize,
    pub codec_bos_id: usize,
    pub codec_eos_id: usize,
    pub codec_pad_id: usize,
    pub decoder_codebook_dim: usize,
    pub decoder_upsample_rates: Vec<usize>,
}

impl QwenTtsConfig {
    /// Production 1.7B config matching `Qwen/Qwen3-TTS-12Hz-1.7B-Base/config.json`.
    pub fn base_1_7b() -> Self {
        Self {
            text_vocab_size: 151_936,
            codec_vocab_size: 3072,
            code_vocab_size: 2048,
            num_code_groups: 16,
            hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            cp_hidden_size: 1024,
            cp_intermediate_size: 3072,
            cp_num_layers: 5,
            cp_num_heads: 16,
            cp_num_kv_heads: 8,
            codec_bos_id: 2149,
            codec_eos_id: 2150,
            codec_pad_id: 2148,
            decoder_codebook_dim: 512,
            decoder_upsample_rates: vec![8, 5, 4, 3], // 480x * 2*2 upsample = 1920x
        }
    }

    /// Production 0.6B config matching `Qwen/Qwen3-TTS-12Hz-0.6B-Base`.
    pub fn base_0_6b() -> Self {
        let mut c = Self::base_1_7b();
        c.hidden_size = 1024;
        c.intermediate_size = 3072;
        c
    }

    /// Tiny synthetic config for fast offline unit tests and KV-cache equivalence checks.
    pub fn tiny_test() -> Self {
        Self {
            text_vocab_size: 128,
            codec_vocab_size: 48,
            code_vocab_size: 32,
            num_code_groups: 4,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            cp_hidden_size: 16,
            cp_intermediate_size: 32,
            cp_num_layers: 1,
            cp_num_heads: 2,
            cp_num_kv_heads: 2,
            codec_bos_id: 40,
            codec_eos_id: 41,
            codec_pad_id: 39,
            decoder_codebook_dim: 16,
            decoder_upsample_rates: vec![4, 2, 2],
        }
    }

    /// Parse real HF `config.json` from a local snapshot directory.
    pub fn from_hf_config_json(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let v: serde_json::Value = serde_json::from_str(&raw)?;
        let talker = v
            .get("talker_config")
            .ok_or_else(|| EngineError::InvalidConfig {
                engine: "qwen",
                message: "missing talker_config in config.json".to_string(),
            })?;
        let cp = talker
            .get("code_predictor_config")
            .ok_or_else(|| EngineError::InvalidConfig {
                engine: "qwen",
                message: "missing code_predictor_config in config.json".to_string(),
            })?;
        let u = |obj: &serde_json::Value, key: &str, def: usize| -> usize {
            obj.get(key)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .unwrap_or(def)
        };
        let f = |obj: &serde_json::Value, key: &str, def: f32| -> f32 {
            obj.get(key)
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .unwrap_or(def)
        };
        Ok(Self {
            text_vocab_size: u(talker, "text_vocab_size", 151_936),
            codec_vocab_size: u(talker, "vocab_size", 3072),
            code_vocab_size: u(cp, "vocab_size", 2048),
            num_code_groups: u(talker, "num_code_groups", 16),
            hidden_size: u(talker, "hidden_size", 2048),
            intermediate_size: u(talker, "intermediate_size", 6144),
            num_hidden_layers: u(talker, "num_hidden_layers", 28),
            num_attention_heads: u(talker, "num_attention_heads", 16),
            num_key_value_heads: u(talker, "num_key_value_heads", 8),
            head_dim: u(talker, "head_dim", 128),
            rms_norm_eps: f(talker, "rms_norm_eps", 1e-6),
            rope_theta: f(talker, "rope_theta", 1_000_000.0),
            cp_hidden_size: u(cp, "hidden_size", 1024),
            cp_intermediate_size: u(cp, "intermediate_size", 3072),
            cp_num_layers: u(cp, "num_hidden_layers", 5),
            cp_num_heads: u(cp, "num_attention_heads", 16),
            cp_num_kv_heads: u(cp, "num_key_value_heads", 8),
            codec_bos_id: u(talker, "codec_bos_id", 2149),
            codec_eos_id: u(talker, "codec_eos_token_id", 2150),
            codec_pad_id: u(talker, "codec_pad_id", 2148),
            decoder_codebook_dim: 512,
            decoder_upsample_rates: vec![8, 5, 4, 3],
        })
    }
}

/// Summary of a verified local Qwen3-TTS HF snapshot (read from headers only).
#[derive(Debug, Clone)]
pub struct QwenTtsSnapshotInfo {
    pub snapshot_dir: PathBuf,
    pub config: QwenTtsConfig,
    pub talker_tensor_count: usize,
    pub code_predictor_tensor_count: usize,
    pub decoder_tensor_count: usize,
}

impl QwenTtsSnapshotInfo {
    /// Inspect an HF snapshot directory without mapping the multi-GB weights.
    pub fn inspect(snapshot_dir: &Path) -> Result<Self> {
        let cfg = QwenTtsConfig::from_hf_config_json(&snapshot_dir.join("config.json"))?;
        let model_st = SafetensorsManifest::read_header(&snapshot_dir.join("model.safetensors"))?;
        let tok_st = SafetensorsManifest::read_header(
            &snapshot_dir.join("speech_tokenizer/model.safetensors"),
        )?;
        Ok(Self {
            snapshot_dir: snapshot_dir.to_path_buf(),
            config: cfg,
            talker_tensor_count: model_st.count_prefix("talker.model."),
            code_predictor_tensor_count: model_st.count_prefix("talker.code_predictor."),
            decoder_tensor_count: tok_st.count_prefix("decoder."),
        })
    }
}

/// Single causal Qwen3 transformer layer (used by both Talker and CodePredictor).
#[derive(Debug, Clone)]
pub struct CausalLayer {
    pub hidden: usize,
    pub inter: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub input_ln: Vec<f32>,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub post_ln: Vec<f32>,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

impl CausalLayer {
    fn synthetic(
        hidden: usize,
        inter: usize,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
        rng: &mut Rng,
    ) -> Self {
        let q_dim = n_q * head_dim;
        let kv_dim = n_kv * head_dim;
        Self {
            hidden,
            inter,
            n_q,
            n_kv,
            head_dim,
            input_ln: vec![1.0; hidden],
            q_proj: rng.vec_f32(q_dim * hidden, 0.08),
            k_proj: rng.vec_f32(kv_dim * hidden, 0.08),
            v_proj: rng.vec_f32(kv_dim * hidden, 0.08),
            o_proj: rng.vec_f32(hidden * q_dim, 0.08),
            q_norm: vec![1.0; head_dim],
            k_norm: vec![1.0; head_dim],
            post_ln: vec![1.0; hidden],
            gate_proj: rng.vec_f32(inter * hidden, 0.08),
            up_proj: rng.vec_f32(inter * hidden, 0.08),
            down_proj: rng.vec_f32(hidden * inter, 0.08),
        }
    }

    /// Forward with optional KV-cache (`[seq_so_far * n_kv * head_dim]` appended in place).
    pub fn forward(
        &self,
        backend: &dyn ComputeBackend,
        hidden: &[f32],
        seq_len: usize,
        kv_cache: Option<&mut LayerKvCache>,
        eps: f32,
        theta: f32,
    ) -> Result<Vec<f32>> {
        let q_dim = self.n_q * self.head_dim;
        let kv_dim = self.n_kv * self.head_dim;
        let pos_offset = kv_cache.as_ref().map(|c| c.len).unwrap_or(0);

        let normed = backend.rms_norm(hidden, &self.input_ln, seq_len, self.hidden, eps)?;
        let q_raw = linear_f32(backend, &normed, &self.q_proj, None, seq_len, self.hidden, q_dim)?;
        let k_raw = linear_f32(backend, &normed, &self.k_proj, None, seq_len, self.hidden, kv_dim)?;
        let v_raw = linear_f32(backend, &normed, &self.v_proj, None, seq_len, self.hidden, kv_dim)?;

        let q_n = backend.rms_norm(&q_raw, &self.q_norm, seq_len * self.n_q, self.head_dim, eps)?;
        let k_n = backend.rms_norm(&k_raw, &self.k_norm, seq_len * self.n_kv, self.head_dim, eps)?;
        let q_rope = backend.rope(&q_n, seq_len, self.n_q, self.head_dim, pos_offset, theta)?;
        let k_rope = backend.rope(&k_n, seq_len, self.n_kv, self.head_dim, pos_offset, theta)?;

        let (k_full, v_full, kv_len) = if let Some(cache) = kv_cache {
            cache.append(&k_rope, &v_raw, seq_len);
            (&cache.k[..], &cache.v[..], cache.len)
        } else {
            (&k_rope[..], &v_raw[..], seq_len)
        };

        let q_sdpa = seq_heads_to_heads_seq(&q_rope, seq_len, self.n_q, self.head_dim);
        let k_sdpa = expand_kv_for_sdpa(k_full, kv_len, self.n_kv, self.n_q, self.head_dim);
        let v_sdpa = expand_kv_for_sdpa(v_full, kv_len, self.n_kv, self.n_q, self.head_dim);

        let attn = backend.sdpa(
            &q_sdpa,
            &k_sdpa,
            &v_sdpa,
            1,
            self.n_q,
            seq_len,
            kv_len,
            self.head_dim,
            true,
        )?;
        let attn_flat = heads_seq_to_seq_flat(&attn, self.n_q, seq_len, self.head_dim);
        let attn_out = linear_f32(
            backend,
            &attn_flat,
            &self.o_proj,
            None,
            seq_len,
            q_dim,
            self.hidden,
        )?;
        let after_attn = add_vecs(hidden, &attn_out);

        let mlp_in = backend.rms_norm(&after_attn, &self.post_ln, seq_len, self.hidden, eps)?;
        let gate = linear_f32(
            backend,
            &mlp_in,
            &self.gate_proj,
            None,
            seq_len,
            self.hidden,
            self.inter,
        )?;
        let up = linear_f32(
            backend,
            &mlp_in,
            &self.up_proj,
            None,
            seq_len,
            self.hidden,
            self.inter,
        )?;
        let act: Vec<f32> = gate.iter().zip(up.iter()).map(|(&g, &u)| silu(g) * u).collect();
        let mlp_out = linear_f32(
            backend,
            &act,
            &self.down_proj,
            None,
            seq_len,
            self.inter,
            self.hidden,
        )?;
        Ok(add_vecs(&after_attn, &mlp_out))
    }
}

/// Per-layer KV cache storing `[len, num_kv_heads, head_dim]` contiguous slices.
#[derive(Debug, Clone, Default)]
pub struct LayerKvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub len: usize,
}

impl LayerKvCache {
    pub fn append(&mut self, k_new: &[f32], v_new: &[f32], seq_len: usize) {
        self.k.extend_from_slice(k_new);
        self.v.extend_from_slice(v_new);
        self.len += seq_len;
    }

    pub fn clear(&mut self) {
        self.k.clear();
        self.v.clear();
        self.len = 0;
    }
}

/// Multi-layer Talker KV-cache.
#[derive(Debug, Clone)]
pub struct TalkerKvCache {
    pub layers: Vec<LayerKvCache>,
}

impl TalkerKvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![LayerKvCache::default(); num_layers],
        }
    }

    pub fn seq_len(&self) -> usize {
        self.layers.first().map(|l| l.len).unwrap_or(0)
    }
}

/// 12.5 Hz 16-codebook ConvNet decoder mirroring `decoder.*` in
/// `speech_tokenizer/model.safetensors`.
#[derive(Debug, Clone)]
pub struct Qwen12HzDecoder {
    pub num_codebooks: usize,
    pub codebook_size: usize,
    pub codebook_dim: usize,
    /// Normalized EMA codebooks (`embedding_sum / cluster_usage.max(1e-5)`).
    pub codebooks: Vec<Vec<f32>>,
    pub pre_conv_w: Vec<f32>, // [dim, dim, 3]
    pub pre_conv_b: Vec<f32>,
    pub upsample_rates: Vec<usize>,
    pub stage_channels: Vec<(usize, usize)>,
    pub snake_alpha: Vec<Vec<f32>>,
    pub snake_beta: Vec<Vec<f32>>,
    pub stage_w: Vec<Vec<f32>>,
    pub stage_b: Vec<Vec<f32>>,
    pub final_alpha: Vec<f32>,
    pub final_beta: Vec<f32>,
    pub final_w: Vec<f32>,
    pub final_b: Vec<f32>,
}

impl Qwen12HzDecoder {
    pub fn synthetic(cfg: &QwenTtsConfig, rng: &mut Rng) -> Self {
        let dim = cfg.decoder_codebook_dim;
        let codebooks: Vec<Vec<f32>> = (0..cfg.num_code_groups)
            .map(|_| rng.vec_f32(cfg.code_vocab_size * dim, 0.08))
            .collect();
        let pre_conv_w = rng.vec_f32(dim * dim * 3, 0.05);
        let pre_conv_b = vec![0.0; dim];

        let mut snake_alpha = Vec::new();
        let mut snake_beta = Vec::new();
        let mut stage_w = Vec::new();
        let mut stage_b = Vec::new();
        let mut stage_channels = Vec::new();
        let mut cur_c = dim;
        for &rate in &cfg.decoder_upsample_rates {
            let next_c = (cur_c / 2).max(4);
            let k = rate * 2;
            snake_alpha.push(vec![0.0; cur_c]); // exp(0)=1
            snake_beta.push(vec![0.0; cur_c]);
            stage_w.push(rng.vec_f32(cur_c * next_c * k, 0.05));
            stage_b.push(vec![0.0; next_c]);
            stage_channels.push((cur_c, next_c));
            cur_c = next_c;
        }
        Self {
            num_codebooks: cfg.num_code_groups,
            codebook_size: cfg.code_vocab_size,
            codebook_dim: dim,
            codebooks,
            pre_conv_w,
            pre_conv_b,
            upsample_rates: cfg.decoder_upsample_rates.clone(),
            stage_channels,
            snake_alpha,
            snake_beta,
            stage_w,
            stage_b,
            final_alpha: vec![0.0; cur_c],
            final_beta: vec![0.0; cur_c],
            final_w: rng.vec_f32(cur_c * 7, 0.05),
            final_b: vec![0.0; 1],
        }
    }

    /// Decode RVQ frames `[num_frames][num_codebooks]` into 24 kHz mono PCM using `backend.conv1d`.
    pub fn decode(&self, backend: &dyn ComputeBackend, frames: &[Vec<usize>]) -> Result<Vec<f32>> {
        let t_len = frames.len();
        if t_len == 0 {
            return Ok(Vec::new());
        }
        let dim = self.codebook_dim;
        let mut x = vec![0.0f32; dim * t_len];
        for (t, codes) in frames.iter().enumerate() {
            for (q, &code) in codes.iter().enumerate().take(self.num_codebooks) {
                let id = code.min(self.codebook_size - 1);
                let src = id * dim;
                let cb = &self.codebooks[q];
                for d in 0..dim {
                    x[d * t_len + t] += cb[src + d];
                }
            }
        }
        // Causal pre-conv (kernel=3)
        x = causal_conv1d(
            backend,
            &x,
            &self.pre_conv_w,
            Some(&self.pre_conv_b),
            dim,
            dim,
            t_len,
            3,
            1,
            1,
            1,
        )?;
        let mut cur_len = t_len;
        let mut cur_c = dim;
        for stage in 0..self.upsample_rates.len() {
            let (in_c, out_c) = self.stage_channels[stage];
            let rate = self.upsample_rates[stage];
            let k = rate * 2;
            x = snake_beta(&x, &self.snake_alpha[stage], &self.snake_beta[stage], in_c, cur_len);
            x = causal_conv_transpose_1d(
                &x,
                &self.stage_w[stage],
                Some(&self.stage_b[stage]),
                in_c,
                out_c,
                cur_len,
                k,
                rate,
            );
            cur_len *= rate;
            cur_c = out_c;
        }
        x = snake_beta(&x, &self.final_alpha, &self.final_beta, cur_c, cur_len);
        let wav = causal_conv1d(
            backend,
            &x,
            &self.final_w,
            Some(&self.final_b),
            cur_c,
            1,
            cur_len,
            7,
            1,
            1,
            1,
        )?;
        Ok(wav.into_iter().map(|v| v.tanh()).collect())
    }
}

/// Executable Qwen3-TTS dual-track AR Talker + CodePredictor + 12.5 Hz Decoder.
#[derive(Debug, Clone)]
pub struct QwenTtsModel {
    pub cfg: QwenTtsConfig,
    pub text_embedding: Vec<f32>,  // [text_vocab, hidden]
    pub codec_embedding: Vec<f32>, // [codec_vocab, hidden]
    pub codec_head: Vec<f32>,      // [codec_vocab, hidden]
    pub norm: Vec<f32>,
    pub talker_layers: Vec<CausalLayer>,
    pub cp_proj_w: Vec<f32>, // [cp_hidden, hidden]
    pub cp_proj_b: Vec<f32>,
    pub cp_layers: Vec<CausalLayer>,
    pub cp_norm: Vec<f32>,
    pub cp_heads: Vec<Vec<f32>>, // (num_code_groups - 1) x [code_vocab, cp_hidden]
    pub decoder: Qwen12HzDecoder,
}

impl QwenTtsModel {
    pub fn synthetic(cfg: QwenTtsConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let h = cfg.hidden_size;
        let cp_h = cfg.cp_hidden_size;
        let talker_layers = (0..cfg.num_hidden_layers)
            .map(|_| {
                CausalLayer::synthetic(
                    h,
                    cfg.intermediate_size,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    &mut rng,
                )
            })
            .collect();
        let cp_layers = (0..cfg.cp_num_layers)
            .map(|_| {
                CausalLayer::synthetic(
                    cp_h,
                    cfg.cp_intermediate_size,
                    cfg.cp_num_heads,
                    cfg.cp_num_kv_heads,
                    cfg.head_dim,
                    &mut rng,
                )
            })
            .collect();
        let cp_heads = (0..cfg.num_code_groups.saturating_sub(1))
            .map(|_| rng.vec_f32(cfg.code_vocab_size * cp_h, 0.08))
            .collect();
        Self {
            decoder: Qwen12HzDecoder::synthetic(&cfg, &mut rng),
            text_embedding: rng.vec_f32(cfg.text_vocab_size * h, 0.1),
            codec_embedding: rng.vec_f32(cfg.codec_vocab_size * h, 0.1),
            codec_head: rng.vec_f32(cfg.codec_vocab_size * h, 0.08),
            norm: vec![1.0; h],
            talker_layers,
            cp_proj_w: rng.vec_f32(cp_h * h, 0.08),
            cp_proj_b: vec![0.0; cp_h],
            cp_layers,
            cp_norm: vec![1.0; cp_h],
            cp_heads,
            cfg,
        }
    }

    /// Run Talker layers with optional KV-cache, returning final hidden states `[seq_len, hidden]`.
    pub fn forward_talker(
        &self,
        backend: &dyn ComputeBackend,
        embeds: &[f32],
        seq_len: usize,
        mut cache: Option<&mut TalkerKvCache>,
    ) -> Result<Vec<f32>> {
        let mut hidden = embeds.to_vec();
        for (i, layer) in self.talker_layers.iter().enumerate() {
            let layer_cache = cache.as_deref_mut().map(|c| &mut c.layers[i]);
            hidden = layer.forward(
                backend,
                &hidden,
                seq_len,
                layer_cache,
                self.cfg.rms_norm_eps,
                self.cfg.rope_theta,
            )?;
        }
        backend.rms_norm(&hidden, &self.norm, seq_len, self.cfg.hidden_size, self.cfg.rms_norm_eps)
    }

    /// Predict residual codebooks `1..num_code_groups` given the Talker hidden vector `[1, hidden]`.
    fn predict_residual_codes(
        &self,
        backend: &dyn ComputeBackend,
        talker_hidden: &[f32],
        code_0: usize,
    ) -> Result<Vec<usize>> {
        let mut codes = Vec::with_capacity(self.cfg.num_code_groups);
        codes.push(code_0 % self.cfg.code_vocab_size);
        if self.cp_heads.is_empty() {
            return Ok(codes);
        }
        let mut cp_h = linear_f32(
            backend,
            talker_hidden,
            &self.cp_proj_w,
            Some(&self.cp_proj_b),
            1,
            self.cfg.hidden_size,
            self.cfg.cp_hidden_size,
        )?;
        for layer in &self.cp_layers {
            cp_h = layer.forward(
                backend,
                &cp_h,
                1,
                None,
                self.cfg.rms_norm_eps,
                self.cfg.rope_theta,
            )?;
        }
        let cp_n = backend.rms_norm(
            &cp_h,
            &self.cp_norm,
            1,
            self.cfg.cp_hidden_size,
            self.cfg.rms_norm_eps,
        )?;
        for head in &self.cp_heads {
            let logits = linear_f32(
                backend,
                &cp_n,
                head,
                None,
                1,
                self.cfg.cp_hidden_size,
                self.cfg.code_vocab_size,
            )?;
            let best = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            codes.push(best);
        }
        Ok(codes)
    }

    /// Autoregressive dual-track generation using KV-cache, returning `[num_frames][num_code_groups]`.
    pub fn generate_frames(
        &self,
        backend: &dyn ComputeBackend,
        text: &str,
        max_frames: usize,
    ) -> Result<Vec<Vec<usize>>> {
        let h = self.cfg.hidden_size;
        let text_ids: Vec<usize> = if text.is_empty() {
            vec![0]
        } else {
            text.bytes()
                .take(32)
                .map(|b| b as usize % self.cfg.text_vocab_size)
                .collect()
        };
        let prompt_len = text_ids.len() + 1;
        let mut prompt_emb = Vec::with_capacity(prompt_len * h);
        for id in text_ids {
            prompt_emb.extend_from_slice(&self.text_embedding[id * h..(id + 1) * h]);
        }
        let bos = self.cfg.codec_bos_id.min(self.cfg.codec_vocab_size - 1);
        prompt_emb.extend_from_slice(&self.codec_embedding[bos * h..(bos + 1) * h]);

        let mut cache = TalkerKvCache::new(self.cfg.num_hidden_layers);
        let mut last_hidden = self.forward_talker(backend, &prompt_emb, prompt_len, Some(&mut cache))?;
        let mut h_step = last_hidden[(prompt_len - 1) * h..prompt_len * h].to_vec();

        let mut frames = Vec::with_capacity(max_frames);
        for _ in 0..max_frames {
            let logits = linear_f32(
                backend,
                &h_step,
                &self.codec_head,
                None,
                1,
                h,
                self.cfg.codec_vocab_size,
            )?;
            let next_tok = logits
                .iter()
                .enumerate()
                .take(self.cfg.code_vocab_size)
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let frame_codes = self.predict_residual_codes(backend, &h_step, next_tok)?;
            frames.push(frame_codes);

            let emb_id = next_tok.min(self.cfg.codec_vocab_size - 1);
            let step_emb = &self.codec_embedding[emb_id * h..(emb_id + 1) * h];
            last_hidden = self.forward_talker(backend, step_emb, 1, Some(&mut cache))?;
            h_step = last_hidden;
        }
        Ok(frames)
    }
}

/// Qwen3-TTS [`TtsEngine`] supporting `0.6B` and `1.7B` variants.
pub struct QwenTtsEngine {
    variant: QwenTtsVariant,
    backend: Arc<dyn ComputeBackend>,
    snapshot: Option<QwenTtsSnapshotInfo>,
    model: Option<QwenTtsModel>,
    real: Option<std::sync::Arc<std::sync::Mutex<super::qwen_real::Qwen3TtsReal>>>,
    fixture_mode: bool,
}

impl QwenTtsEngine {
    /// Inspect and attach to a cached HF snapshot for `variant`.
    /// Returns [`EngineError::MissingWeights`] when weights are absent.
    pub fn from_cache(variant: QwenTtsVariant, backend: Arc<dyn ComputeBackend>) -> Result<Self> {
        let dir = resolve_local_snapshot(variant.model_name(), variant.repo_id(), None)?;
        let snapshot = QwenTtsSnapshotInfo::inspect(&dir)?;
        Ok(Self {
            variant,
            backend,
            snapshot: Some(snapshot),
            model: None,
            real: None,
            fixture_mode: false,
        })
    }

    /// Memory-map and load the real HF checkpoint (`model.safetensors` +
    /// `speech_tokenizer/model.safetensors`) for end-to-end synthesis.
    pub fn load_real(
        variant: QwenTtsVariant,
        backend: Arc<dyn ComputeBackend>,
        use_cuda: bool,
    ) -> Result<Self> {
        let dir = resolve_local_snapshot(variant.model_name(), variant.repo_id(), None)?;
        let snapshot = QwenTtsSnapshotInfo::inspect(&dir)?;
        let real = super::qwen_real::Qwen3TtsReal::load(&dir, use_cuda)?;
        Ok(Self {
            variant,
            backend,
            snapshot: Some(snapshot),
            model: None,
            real: Some(std::sync::Arc::new(std::sync::Mutex::new(real))),
            fixture_mode: false,
        })
    }

    /// Construct with an in-memory model (for offline unit tests & benchmarks).
    pub fn from_model(
        variant: QwenTtsVariant,
        backend: Arc<dyn ComputeBackend>,
        model: QwenTtsModel,
    ) -> Self {
        Self {
            variant,
            backend,
            snapshot: None,
            model: Some(model),
            real: None,
            fixture_mode: false,
        }
    }

    /// Deterministic offline fixture mode emitting smooth 24 kHz mono PCM WAVs
    /// for HTTP daemon integration testing without model weights loaded.
    pub fn fixture(variant: QwenTtsVariant, backend: Arc<dyn ComputeBackend>) -> Self {
        Self {
            variant,
            backend,
            snapshot: None,
            model: None,
            real: None,
            fixture_mode: true,
        }
    }

    pub fn variant(&self) -> QwenTtsVariant {
        self.variant
    }

    pub fn snapshot(&self) -> Option<&QwenTtsSnapshotInfo> {
        self.snapshot.as_ref()
    }
}

#[async_trait]
impl TtsEngine for QwenTtsEngine {
    fn id(&self) -> &'static str {
        match self.variant {
            QwenTtsVariant::Base0_6B => "qwen-tts-0.6B",
            QwenTtsVariant::Base1_7B => "qwen-tts-1.7B",
        }
    }

    fn supported_backends(&self) -> &[BackendKind] {
        &[
            BackendKind::Cuda,
            BackendKind::Cudarc,
            BackendKind::Wgpu,
            BackendKind::Cpu,
        ]
    }

    async fn synthesize_batch(&self, reqs: &[SpeechRequest]) -> Result<Vec<AudioBuffer>> {
        if self.fixture_mode {
            return Ok(reqs
                .iter()
                .map(|r| {
                    super::omnivoice::synthesize_fixture_pcm(
                        &r.text,
                        r.seed.unwrap_or(7),
                        260.0,
                        QWEN_TTS_SAMPLE_RATE,
                    )
                })
                .collect());
        }
        if let Some(real) = &self.real {
            let guard = real.lock().expect("qwen3-tts real mutex poisoned");
            let mut out = Vec::with_capacity(reqs.len());
            for req in reqs {
                let speed = req.speed.unwrap_or(1.0).max(0.25);
                let max_frames = ((req.text.len() as f32 / 10.0) * QWEN_TTS_FRAME_RATE / speed)
                    .round()
                    .clamp(8.0, 128.0) as usize;
                let (pcm, sr) = guard.synthesize(&req.text, max_frames, req.seed.unwrap_or(42))?;
                out.push(AudioBuffer::new(pcm, sr));
            }
            return Ok(out);
        }
        let Some(model) = &self.model else {
            let hint = if let Some(s) = &self.snapshot {
                format!(
                    "Snapshot found at {} ({} talker, {} code_predictor, {} decoder tensors), \
                     full bf16 safetensors graph hydration is gated on explicit load.",
                    s.snapshot_dir.display(),
                    s.talker_tensor_count,
                    s.code_predictor_tensor_count,
                    s.decoder_tensor_count
                )
            } else {
                "No model weights loaded in memory.".to_string()
            };
            return Err(EngineError::missing_weights(
                self.id(),
                self.variant.repo_id(),
                hint,
            )
            .into());
        };
        let mut out = Vec::with_capacity(reqs.len());
        for req in reqs {
            let est_frames = ((req.text.len() as f32 / 14.0) * QWEN_TTS_FRAME_RATE / req.speed.unwrap_or(1.0).max(0.25))
                .round()
                .clamp(2.0, 24.0) as usize;
            let frames = model.generate_frames(self.backend.as_ref(), &req.text, est_frames)?;
            let pcm = model.decoder.decode(self.backend.as_ref(), &frames)?;
            out.push(AudioBuffer::new(pcm, QWEN_TTS_SAMPLE_RATE));
        }
        Ok(out)
    }
}
