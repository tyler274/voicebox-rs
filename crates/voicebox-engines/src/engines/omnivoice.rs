//! **OmniVoice** NAR bidirectional diffusion TTS engine.
//!
//! Reference implementation: `/home/luluco/code/OmniVoice/omnivoice/models/omnivoice.py`.
//!
//! Architecture:
//! - Bidirectional Qwen3-0.6B-Base transformer backbone (no causal mask).
//! - 8-codebook audio embedding (`audio_embeddings` with `codebook_layer_offsets`).
//! - `audio_heads` projecting hidden states to `[B, C=8, T, V=1025]`.
//! - Batched `2*B` conditional + unconditional CFG iterative unmasking loop
//!   with `t_shift` time schedule, `layer_penalty_factor`, top-k ratio filtering,
//!   and Gumbel position/class sampling.
//! - Higgs Audio V2 codec decoder (RVQ codebook sum + residual Conv1d / transposed
//!   upsampling blocks -> 24 kHz PCM mono).

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use voicebox_core::{AudioBuffer, BackendKind, ComputeBackend, SpeechRequest, TtsEngine};

use super::omnivoice_real::{resolve_omnivoice_weights_dir, OmniVoiceReal};
use super::{
    add_vecs, causal_conv_transpose_1d, expand_kv_for_sdpa, heads_seq_to_seq_flat, linear_f32,
    log_softmax_1d, seq_heads_to_heads_seq, silu, EngineError, Rng,
};

pub const OMNIVOICE_HF_REPO: &str = "k2-fsa/OmniVoice";
pub const OMNIVOICE_SAMPLE_RATE: u32 = 24_000;
pub const OMNIVOICE_FRAME_RATE: f32 = 25.0; // Higgs Audio V2 frame rate (hop 960 @ 24kHz)

/// Model configuration mirroring `OmniVoiceConfig` in `omnivoice.py`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniVoiceConfig {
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
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub codec_dim: usize,
    pub codec_upsample_factors: Vec<usize>,
}

impl OmniVoiceConfig {
    /// Production Qwen3-0.6B-Base backbone configuration used by `k2-fsa/OmniVoice`.
    pub fn qwen3_0_6b() -> Self {
        Self {
            audio_vocab_size: 1025,
            audio_mask_id: 1024,
            num_audio_codebook: 8,
            audio_codebook_weights: vec![8.0, 8.0, 6.0, 6.0, 4.0, 4.0, 2.0, 2.0],
            text_vocab_size: 151_936,
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            codec_dim: 256,
            codec_upsample_factors: vec![8, 6, 5, 4], // 960x -> 24kHz from 25 Hz
        }
    }

    /// Tiny synthetic configuration for fast offline unit tests and benchmarks.
    pub fn tiny_test() -> Self {
        Self {
            audio_vocab_size: 33, // 32 real tokens + mask id 32
            audio_mask_id: 32,
            num_audio_codebook: 4,
            audio_codebook_weights: vec![8.0, 6.0, 4.0, 2.0],
            text_vocab_size: 256,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            codec_dim: 16,
            codec_upsample_factors: vec![4, 4, 2], // 32x upsample for fast tests
        }
    }
}

/// Generation config mirroring `OmniVoiceGenerationConfig` in `omnivoice.py`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniVoiceGenerationConfig {
    pub num_step: usize,
    pub guidance_scale: f32,
    pub t_shift: f32,
    pub layer_penalty_factor: f32,
    pub position_temperature: f32,
    pub class_temperature: f32,
    pub denoise: bool,
    pub frame_rate: f32,
}

impl Default for OmniVoiceGenerationConfig {
    fn default() -> Self {
        Self {
            num_step: 32,
            guidance_scale: 2.0,
            t_shift: 0.1,
            layer_penalty_factor: 5.0,
            position_temperature: 5.0,
            class_temperature: 0.0,
            denoise: true,
            frame_rate: OMNIVOICE_FRAME_RATE,
        }
    }
}

/// Rust port of `omnivoice.utils.duration.RuleDurationEstimator`.
pub fn estimate_duration_weight(text: &str) -> f32 {
    let mut total = 0.0f32;
    for ch in text.chars() {
        let cp = ch as u32;
        let w = if cp <= 0x02AF && ch.is_alphabetic() {
            1.0 // Latin
        } else if ch.is_whitespace() {
            0.2
        } else if ch.is_ascii_digit() {
            3.5
        } else if ch.is_ascii_punctuation() || matches!(ch, '。' | '，' | '！' | '？' | '；' | '：') {
            0.5
        } else if (0x4E00..=0x9FFF).contains(&cp) || (0x3400..=0x4DBF).contains(&cp) {
            3.0 // CJK
        } else if (0xAC00..=0xD7AF).contains(&cp) || (0x1100..=0x11FF).contains(&cp) {
            2.5 // Hangul
        } else if (0x3040..=0x30FF).contains(&cp) {
            2.2 // Kana
        } else if (0x0400..=0x052F).contains(&cp) || (0x0370..=0x03FF).contains(&cp) {
            1.0 // Cyrillic / Greek
        } else if (0x0590..=0x08FF).contains(&cp) {
            1.5 // Hebrew / Arabic
        } else if (0x0900..=0x0DFF).contains(&cp) {
            1.8 // Indic
        } else {
            1.0
        };
        total += w;
    }
    total
}

/// Estimate target audio token count for OmniVoice matching `_estimate_target_tokens`.
pub fn estimate_target_tokens(
    text: &str,
    ref_text: Option<&str>,
    num_ref_tokens: Option<usize>,
    speed: f32,
) -> usize {
    let (rt, nr) = match (ref_text, num_ref_tokens) {
        (Some(t), Some(n)) if !t.is_empty() && n > 0 => (t, n),
        _ => ("Nice to meet you.", 25),
    };
    let rw = estimate_duration_weight(rt).max(1.0);
    let tw = estimate_duration_weight(text).max(1.0);
    let mut est = (tw / rw) * nr as f32;
    if speed > 0.0 && (speed - 1.0).abs() > 1e-6 {
        est /= speed;
    }
    est.round().max(1.0) as usize
}

/// Time schedule matching `_get_time_steps(t_start=0, t_end=1, num_step, t_shift)`.
pub fn get_time_steps(num_step: usize, t_shift: f32) -> Vec<f32> {
    if num_step == 0 {
        return vec![0.0];
    }
    (0..=num_step)
        .map(|i| {
            let t = i as f32 / num_step as f32;
            t_shift * t / (1.0 + (t_shift - 1.0) * t)
        })
        .collect()
}

/// Exact unmasking count per diffusion step matching `_generate_iterative`.
pub fn unmask_schedule(target_len: usize, num_codebooks: usize, gen_cfg: &OmniVoiceGenerationConfig) -> Vec<usize> {
    let timesteps = get_time_steps(gen_cfg.num_step, gen_cfg.t_shift);
    let total_mask = target_len * num_codebooks;
    let mut rem = total_mask;
    let mut sched = Vec::with_capacity(gen_cfg.num_step);
    for step in 0..gen_cfg.num_step {
        let num = if step + 1 == gen_cfg.num_step {
            rem
        } else {
            let delta = (timesteps[step + 1] - timesteps[step]).max(0.0);
            ((total_mask as f32 * delta).ceil() as usize).min(rem)
        };
        sched.push(num);
        rem -= num;
    }
    sched
}

/// Transformer block weights for the bidirectional Qwen3 backbone.
#[derive(Debug, Clone)]
pub struct Qwen3BiLayer {
    pub input_ln: Vec<f32>,
    pub q_proj: Vec<f32>, // [q_dim, hidden]
    pub k_proj: Vec<f32>, // [kv_dim, hidden]
    pub v_proj: Vec<f32>, // [kv_dim, hidden]
    pub o_proj: Vec<f32>, // [hidden, q_dim]
    pub q_norm: Vec<f32>, // [head_dim]
    pub k_norm: Vec<f32>, // [head_dim]
    pub post_ln: Vec<f32>,
    pub gate_proj: Vec<f32>, // [inter, hidden]
    pub up_proj: Vec<f32>,   // [inter, hidden]
    pub down_proj: Vec<f32>, // [hidden, inter]
}

/// Higgs Audio V2 codec decoder weights (codebook embeddings + upsample stages + final conv).
#[derive(Debug, Clone)]
pub struct HiggsCodecDecoder {
    pub dim: usize,
    pub num_codebooks: usize,
    pub vocab_size: usize,
    pub codebooks: Vec<Vec<f32>>, // num_codebooks x [vocab_size * dim]
    pub upsample_factors: Vec<usize>,
    pub upsample_weights: Vec<Vec<f32>>, // [in_c, out_c, kernel]
    pub upsample_biases: Vec<Vec<f32>>,
    pub upsample_channels: Vec<(usize, usize)>,
    pub final_w: Vec<f32>, // [1, last_c, 7]
    pub final_b: Vec<f32>,
}

impl HiggsCodecDecoder {
    pub fn random_init(cfg: &OmniVoiceConfig, rng: &mut Rng) -> Self {
        let mut codebooks = Vec::with_capacity(cfg.num_audio_codebook);
        for _ in 0..cfg.num_audio_codebook {
            codebooks.push(rng.vec_f32(cfg.audio_vocab_size * cfg.codec_dim, 0.08));
        }
        let mut upsample_weights = Vec::new();
        let mut upsample_biases = Vec::new();
        let mut upsample_channels = Vec::new();
        let mut c_in = cfg.codec_dim;
        for &factor in &cfg.codec_upsample_factors {
            let c_out = (c_in / 2).max(4);
            let k = factor * 2;
            upsample_weights.push(rng.vec_f32(c_in * c_out * k, 0.05));
            upsample_biases.push(vec![0.0; c_out]);
            upsample_channels.push((c_in, c_out));
            c_in = c_out;
        }
        let final_w = rng.vec_f32(c_in * 7, 0.05);
        let final_b = vec![0.0; 1];
        Self {
            dim: cfg.codec_dim,
            num_codebooks: cfg.num_audio_codebook,
            vocab_size: cfg.audio_vocab_size,
            codebooks,
            upsample_factors: cfg.codec_upsample_factors.clone(),
            upsample_weights,
            upsample_biases,
            upsample_channels,
            final_w,
            final_b,
        }
    }

    /// Decode discrete audio tokens `[C, T]` into 24 kHz mono PCM samples using `backend.conv1d`.
    pub fn decode(&self, backend: &dyn ComputeBackend, tokens: &[Vec<usize>]) -> Result<Vec<f32>> {
        let t_len = tokens.first().map(|r| r.len()).unwrap_or(0);
        if t_len == 0 {
            return Ok(Vec::new());
        }
        // Sum codebook embeddings -> [dim, t_len] channel-first
        let mut x = vec![0.0f32; self.dim * t_len];
        for (cb_idx, cb_tokens) in tokens.iter().enumerate().take(self.num_codebooks) {
            let emb = &self.codebooks[cb_idx];
            for (t, &tok) in cb_tokens.iter().enumerate().take(t_len) {
                let id = tok.min(self.vocab_size - 1);
                let src = id * self.dim;
                for d in 0..self.dim {
                    x[d * t_len + t] += emb[src + d];
                }
            }
        }
        let mut cur_len = t_len;
        let mut cur_c = self.dim;
        for stage in 0..self.upsample_factors.len() {
            let factor = self.upsample_factors[stage];
            let (in_c, out_c) = self.upsample_channels[stage];
            let k = factor * 2;
            // ELU/SiLU activation prior to upsampling
            for v in &mut x {
                *v = silu(*v);
            }
            x = causal_conv_transpose_1d(
                &x,
                &self.upsample_weights[stage],
                Some(&self.upsample_biases[stage]),
                in_c,
                out_c,
                cur_len,
                k,
                factor,
            );
            cur_len *= factor;
            cur_c = out_c;
        }
        // Final projection conv1d -> [1, cur_len]
        let wav = backend.conv1d(
            &x,
            &self.final_w,
            Some(&self.final_b),
            cur_c,
            1,
            cur_len,
            7,
            1,
            3,
            1,
            1,
        )?;
        Ok(wav.into_iter().map(|v| v.tanh()).collect())
    }
}

/// Complete executable OmniVoice model graph operating over any [`ComputeBackend`].
#[derive(Debug, Clone)]
pub struct OmniVoiceModel {
    pub cfg: OmniVoiceConfig,
    pub text_embeddings: Vec<f32>,  // [text_vocab, hidden]
    pub audio_embeddings: Vec<f32>, // [num_cb * audio_vocab, hidden]
    pub audio_heads: Vec<f32>,      // [num_cb * audio_vocab, hidden]
    pub norm: Vec<f32>,             // [hidden]
    pub layers: Vec<Qwen3BiLayer>,
    pub codec: HiggsCodecDecoder,
}

impl OmniVoiceModel {
    /// Construct a tiny deterministic synthetic model for offline tests / benchmarking.
    pub fn synthetic(cfg: OmniVoiceConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let total_audio = cfg.num_audio_codebook * cfg.audio_vocab_size;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            layers.push(Qwen3BiLayer {
                input_ln: vec![1.0; h],
                q_proj: rng.vec_f32(q_dim * h, 0.08),
                k_proj: rng.vec_f32(kv_dim * h, 0.08),
                v_proj: rng.vec_f32(kv_dim * h, 0.08),
                o_proj: rng.vec_f32(h * q_dim, 0.08),
                q_norm: vec![1.0; cfg.head_dim],
                k_norm: vec![1.0; cfg.head_dim],
                post_ln: vec![1.0; h],
                gate_proj: rng.vec_f32(inter * h, 0.08),
                up_proj: rng.vec_f32(inter * h, 0.08),
                down_proj: rng.vec_f32(h * inter, 0.08),
            });
        }
        Self {
            codec: HiggsCodecDecoder::random_init(&cfg, &mut rng),
            text_embeddings: rng.vec_f32(cfg.text_vocab_size * h, 0.1),
            audio_embeddings: rng.vec_f32(total_audio * h, 0.1),
            audio_heads: rng.vec_f32(total_audio * h, 0.08),
            norm: vec![1.0; h],
            layers,
            cfg,
        }
    }

    /// Forward pass returning audio logits `[C, T, V]` for a single sequence.
    /// `input_ids`: `[C][seq_len]`, `audio_mask`: `[seq_len]`.
    pub fn forward_sequence(
        &self,
        backend: &dyn ComputeBackend,
        input_ids: &[Vec<usize>],
        audio_mask: &[bool],
    ) -> Result<Vec<f32>> {
        let seq_len = audio_mask.len();
        let h = self.cfg.hidden_size;
        let num_cb = self.cfg.num_audio_codebook;
        let a_vocab = self.cfg.audio_vocab_size;

        // 1. Prepare embeddings matching OmniVoice._prepare_embed_inputs
        let mut hidden = vec![0.0f32; seq_len * h];
        for t in 0..seq_len {
            let dst = &mut hidden[t * h..(t + 1) * h];
            if audio_mask[t] {
                for (cb, cb_ids) in input_ids.iter().enumerate().take(num_cb) {
                    let tok = cb_ids[t].min(a_vocab - 1);
                    let row = (cb * a_vocab + tok) * h;
                    for d in 0..h {
                        dst[d] += self.audio_embeddings[row + d];
                    }
                }
            } else {
                let tok = input_ids[0][t] % self.cfg.text_vocab_size;
                let row = tok * h;
                dst.copy_from_slice(&self.text_embeddings[row..row + h]);
            }
        }

        // 2. Bidirectional Qwen3 transformer layers (causal = false)
        let nq = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let inter = self.cfg.intermediate_size;

        for layer in &self.layers {
            let normed = backend.rms_norm(&hidden, &layer.input_ln, seq_len, h, self.cfg.rms_norm_eps)?;
            let q_raw = linear_f32(backend, &normed, &layer.q_proj, None, seq_len, h, q_dim)?;
            let k_raw = linear_f32(backend, &normed, &layer.k_proj, None, seq_len, h, kv_dim)?;
            let v_raw = linear_f32(backend, &normed, &layer.v_proj, None, seq_len, h, kv_dim)?;

            // QK-norm + RoPE
            let q_normed = backend.rms_norm(&q_raw, &layer.q_norm, seq_len * nq, hd, self.cfg.rms_norm_eps)?;
            let k_normed = backend.rms_norm(&k_raw, &layer.k_norm, seq_len * nkv, hd, self.cfg.rms_norm_eps)?;
            let q_rope = backend.rope(&q_normed, seq_len, nq, hd, 0, self.cfg.rope_theta)?;
            let k_rope = backend.rope(&k_normed, seq_len, nkv, hd, 0, self.cfg.rope_theta)?;

            let q_sdpa = seq_heads_to_heads_seq(&q_rope, seq_len, nq, hd);
            let k_sdpa = expand_kv_for_sdpa(&k_rope, seq_len, nkv, nq, hd);
            let v_sdpa = expand_kv_for_sdpa(&v_raw, seq_len, nkv, nq, hd);

            // Bidirectional attention (causal = false)
            let attn = backend.sdpa(&q_sdpa, &k_sdpa, &v_sdpa, 1, nq, seq_len, seq_len, hd, false)?;
            let attn_flat = heads_seq_to_seq_flat(&attn, nq, seq_len, hd);
            let attn_out = linear_f32(backend, &attn_flat, &layer.o_proj, None, seq_len, q_dim, h)?;
            hidden = add_vecs(&hidden, &attn_out);

            // SwiGLU MLP
            let mlp_in = backend.rms_norm(&hidden, &layer.post_ln, seq_len, h, self.cfg.rms_norm_eps)?;
            let gate = linear_f32(backend, &mlp_in, &layer.gate_proj, None, seq_len, h, inter)?;
            let up = linear_f32(backend, &mlp_in, &layer.up_proj, None, seq_len, h, inter)?;
            let act: Vec<f32> = gate.iter().zip(up.iter()).map(|(&g, &u)| silu(g) * u).collect();
            let mlp_out = linear_f32(backend, &act, &layer.down_proj, None, seq_len, inter, h)?;
            hidden = add_vecs(&hidden, &mlp_out);
        }

        // 3. Final norm + audio_heads -> [seq_len, C * V] -> permute to [C, seq_len, V]
        let normed_final = backend.rms_norm(&hidden, &self.norm, seq_len, h, self.cfg.rms_norm_eps)?;
        let flat_logits = linear_f32(
            backend,
            &normed_final,
            &self.audio_heads,
            None,
            seq_len,
            h,
            num_cb * a_vocab,
        )?;
        let mut out = vec![0.0f32; num_cb * seq_len * a_vocab];
        for t in 0..seq_len {
            for cb in 0..num_cb {
                let src = (t * num_cb + cb) * a_vocab;
                let dst = (cb * seq_len + t) * a_vocab;
                out[dst..dst + a_vocab].copy_from_slice(&flat_logits[src..src + a_vocab]);
            }
        }
        Ok(out)
    }

    /// Batched `2*B` cond+uncond CFG iterative unmasking loop matching `_generate_iterative`.
    pub fn generate_tokens_batch(
        &self,
        backend: &dyn ComputeBackend,
        texts: &[&str],
        target_lens: &[usize],
        gen_cfg: &OmniVoiceGenerationConfig,
        seed: u64,
    ) -> Result<Vec<Vec<Vec<usize>>>> {
        let batch = texts.len();
        let num_cb = self.cfg.num_audio_codebook;
        let vocab = self.cfg.audio_vocab_size;
        let mask_id = self.cfg.audio_mask_id;
        let mut rng = Rng::new(seed);

        let mut cond_prefixes: Vec<Vec<usize>> = Vec::with_capacity(batch);
        let mut schedules: Vec<Vec<usize>> = Vec::with_capacity(batch);
        let mut tokens: Vec<Vec<Vec<usize>>> = Vec::with_capacity(batch);

        for i in 0..batch {
            let prefix: Vec<usize> = texts[i]
                .bytes()
                .map(|b| b as usize % self.cfg.text_vocab_size)
                .collect();
            let t_len = target_lens[i].max(1);
            cond_prefixes.push(if prefix.is_empty() { vec![0] } else { prefix });
            schedules.push(unmask_schedule(t_len, num_cb, gen_cfg));
            tokens.push(vec![vec![mask_id; t_len]; num_cb]);
        }

        #[allow(clippy::needless_range_loop)]
        for step in 0..gen_cfg.num_step {
            for i in 0..batch {
                let k = schedules[i][step];
                if k == 0 {
                    continue;
                }
                let t_len = target_lens[i].max(1);
                let p_len = cond_prefixes[i].len();

                // Build conditional input: [text prefix..., audio tokens...]
                let mut c_ids = vec![Vec::with_capacity(p_len + t_len); num_cb];
                for cb in 0..num_cb {
                    c_ids[cb].extend_from_slice(&cond_prefixes[i]);
                    c_ids[cb].extend_from_slice(&tokens[i][cb]);
                }
                let mut c_mask = vec![false; p_len];
                c_mask.resize(p_len + t_len, true);

                // Build unconditional input: [audio tokens...]
                let u_mask = vec![true; t_len];

                let c_all = self.forward_sequence(backend, &c_ids, &c_mask)?;
                let u_all = self.forward_sequence(backend, &tokens[i], &u_mask)?;

                // Score every (cb, t) position with CFG + layer penalty + Gumbel noise
                let mut scored: Vec<(f32, usize, usize, usize)> = Vec::with_capacity(num_cb * t_len);
                let c_seq = p_len + t_len;
                for (cb, tok_cb) in tokens[i].iter().enumerate().take(num_cb) {
                    let layer_pen = cb as f32 * gen_cfg.layer_penalty_factor;
                    for (t, &tok) in tok_cb.iter().enumerate().take(t_len) {
                        let c_off = (cb * c_seq + (p_len + t)) * vocab;
                        let u_off = (cb * t_len + t) * vocab;
                        let c_lp = log_softmax_1d(&c_all[c_off..c_off + vocab]);
                        let mut lp = if gen_cfg.guidance_scale.abs() > 1e-6 {
                            let u_lp = log_softmax_1d(&u_all[u_off..u_off + vocab]);
                            let guided: Vec<f32> = c_lp
                                .iter()
                                .zip(u_lp.iter())
                                .map(|(&c, &u)| c + gen_cfg.guidance_scale * (c - u))
                                .collect();
                            log_softmax_1d(&guided)
                        } else {
                            c_lp
                        };
                        lp[mask_id] = f32::NEG_INFINITY;

                        let (pred, conf) = sample_token(&lp, gen_cfg.class_temperature, &mut rng);
                        let mut score = if tok != mask_id {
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
                    if tokens[i][cb][t] == mask_id {
                        tokens[i][cb][t] = pred;
                    }
                }
            }
        }
        Ok(tokens)
    }
}

fn sample_token(log_probs: &[f32], temp: f32, rng: &mut Rng) -> (usize, f32) {
    let (mut best_i, mut best_v) = (0usize, f32::NEG_INFINITY);
    for (i, &v) in log_probs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    if temp <= 0.0 {
        return (best_i, best_v);
    }
    // Top-k ratio 0.1 matching _filter_top_k
    let k = ((log_probs.len() as f32 * 0.1).ceil() as usize).max(1);
    let mut indexed: Vec<(usize, f32)> = log_probs.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut pick = best_i;
    let mut pick_s = f32::NEG_INFINITY;
    for &(idx, lp) in indexed.iter().take(k) {
        if !lp.is_finite() {
            continue;
        }
        let u = rng.next_f32().max(1e-10);
        let g = -(-u.ln() + 1e-10).ln();
        let s = lp / temp + g;
        if s > pick_s {
            pick_s = s;
            pick = idx;
        }
    }
    (pick, best_v)
}

/// OmniVoice [`TtsEngine`] adapter.
pub struct OmniVoiceEngine {
    backend: Arc<dyn ComputeBackend>,
    model: Option<OmniVoiceModel>,
    real: Option<Arc<OmniVoiceReal>>,
    snapshot_dir: Option<PathBuf>,
    gen_cfg: OmniVoiceGenerationConfig,
    fixture_mode: bool,
}

impl OmniVoiceEngine {
    /// Locate weights from `OMNIVOICE_WEIGHTS_DIR`, the local offline bundle
    /// (`/home/luluco/models/omnivoice-design/weights`), or HuggingFace cache
    /// (`k2-fsa/OmniVoice`). Returns structured [`EngineError::MissingWeights`]
    /// when weights are absent. Does not eagerly mmap multi-GB tensors.
    pub fn from_cache(backend: Arc<dyn ComputeBackend>) -> Result<Self> {
        let dir = resolve_omnivoice_weights_dir(None)?;
        Ok(Self {
            backend,
            model: None,
            real: None,
            snapshot_dir: Some(dir),
            gen_cfg: OmniVoiceGenerationConfig::default(),
            fixture_mode: false,
        })
    }

    /// Construct with a loaded real-weight [`OmniVoiceReal`] instance.
    pub fn from_real(
        backend: Arc<dyn ComputeBackend>,
        real: Arc<OmniVoiceReal>,
        gen_cfg: OmniVoiceGenerationConfig,
    ) -> Self {
        Self {
            backend,
            model: None,
            real: Some(real),
            snapshot_dir: None,
            gen_cfg,
            fixture_mode: false,
        }
    }

    /// Construct with an in-memory model (used by unit tests and benchmarks).
    pub fn from_model(
        backend: Arc<dyn ComputeBackend>,
        model: OmniVoiceModel,
        gen_cfg: OmniVoiceGenerationConfig,
    ) -> Self {
        Self {
            backend,
            model: Some(model),
            real: None,
            snapshot_dir: None,
            gen_cfg,
            fixture_mode: false,
        }
    }

    /// Deterministic offline fixture mode emitting smooth 24 kHz mono PCM WAVs
    /// for HTTP daemon integration testing without model weights loaded.
    pub fn fixture(backend: Arc<dyn ComputeBackend>) -> Self {
        Self {
            backend,
            model: None,
            real: None,
            snapshot_dir: None,
            gen_cfg: OmniVoiceGenerationConfig::default(),
            fixture_mode: true,
        }
    }

    pub fn snapshot_dir(&self) -> Option<&PathBuf> {
        self.snapshot_dir.as_ref()
    }
}

pub(crate) fn synthesize_fixture_pcm(text: &str, seed: u64, base_hz: f32, sample_rate: u32) -> AudioBuffer {
    let dur_s = (0.35 + (text.len() as f32) * 0.025).clamp(0.35, 3.0);
    let n = (dur_s * sample_rate as f32) as usize;
    let freq = base_hz + ((seed % 7) as f32) * 18.0;
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / sample_rate as f32;
        let env = (t * 25.0).min(1.0) * (((dur_s - t) * 25.0).clamp(0.0, 1.0));
        let mod_hz = freq * (1.0 + 0.03 * (2.0 * std::f32::consts::PI * 3.5 * t).sin());
        let s = (2.0 * std::f32::consts::PI * mod_hz * t).sin() * 0.22
            + (4.0 * std::f32::consts::PI * mod_hz * t).sin() * 0.08;
        samples.push((s * env).clamp(-1.0, 1.0));
    }
    AudioBuffer::new(samples, sample_rate)
}

#[async_trait]
impl TtsEngine for OmniVoiceEngine {
    fn id(&self) -> &'static str {
        "omnivoice"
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
                .map(|r| synthesize_fixture_pcm(&r.text, r.seed.unwrap_or(11), 220.0, OMNIVOICE_SAMPLE_RATE))
                .collect());
        }
        if let Some(real) = &self.real {
            if reqs.is_empty() {
                return Ok(Vec::new());
            }
            let texts: Vec<&str> = reqs.iter().map(|r| r.text.as_str()).collect();
            let lang = reqs.first().map(|r| r.language.as_str()).filter(|s| !s.is_empty());
            let instruct = reqs.first().and_then(|r| r.instruct.as_deref());
            let seed = reqs.first().and_then(|r| r.seed).unwrap_or(42);
            let target_lens: Vec<usize> = reqs
                .iter()
                .map(|r| estimate_target_tokens(&r.text, None, None, r.speed.unwrap_or(1.0)))
                .collect();
            let (wavs, sr, _) = real.synthesize_batch_with_stats(
                &texts,
                lang,
                instruct,
                &self.gen_cfg,
                Some(&target_lens),
                seed,
            )?;
            return Ok(wavs.into_iter().map(|pcm| AudioBuffer::new(pcm, sr)).collect());
        }
        let Some(model) = &self.model else {
            return Err(EngineError::missing_weights(
                "omnivoice",
                OMNIVOICE_HF_REPO,
                "OmniVoice safetensors weights are not loaded in memory on this host.",
            )
            .into());
        };
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let texts: Vec<&str> = reqs.iter().map(|r| r.text.as_str()).collect();
        let target_lens: Vec<usize> = reqs
            .iter()
            .map(|r| {
                let speed = r.speed.unwrap_or(1.0);
                estimate_target_tokens(&r.text, None, None, speed).min(128)
            })
            .collect();
        let seed = reqs.first().and_then(|r| r.seed).unwrap_or(42);
        let token_batch = model.generate_tokens_batch(
            self.backend.as_ref(),
            &texts,
            &target_lens,
            &self.gen_cfg,
            seed,
        )?;
        let mut out = Vec::with_capacity(reqs.len());
        for toks in token_batch {
            let pcm = model.codec.decode(self.backend.as_ref(), &toks)?;
            out.push(AudioBuffer::new(pcm, OMNIVOICE_SAMPLE_RATE));
        }
        Ok(out)
    }
}
