//! Rust Whisper STT engine (`whisper-base`, `whisper-large-v3-turbo`) built on
//! `candle-core` + `candle-transformers` with CPU and optional CUDA support.

pub mod mel;

use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex};

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::whisper::{self as candle_whisper, model::Whisper, audio::pcm_to_mel};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;
use tracing::{info, warn};
use voicebox_core::models::find_hf_snapshot;
use voicebox_core::SttEngine;

use crate::mel::build_whisper_mel_filters;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WhisperModelKind {
    Base,
    LargeV3Turbo,
}

impl WhisperModelKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            WhisperModelKind::Base => "whisper-base",
            WhisperModelKind::LargeV3Turbo => "whisper-large-v3-turbo",
        }
    }

    pub fn hf_repo_id(&self) -> &'static str {
        match self {
            WhisperModelKind::Base => "openai/whisper-base",
            WhisperModelKind::LargeV3Turbo => "openai/whisper-large-v3-turbo",
        }
    }

    pub fn default_num_mel_bins(&self) -> usize {
        match self {
            WhisperModelKind::Base => 80,
            WhisperModelKind::LargeV3Turbo => 128,
        }
    }
}

impl FromStr for WhisperModelKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "base" | "whisper-base" | "openai/whisper-base" => Ok(WhisperModelKind::Base),
            "turbo"
            | "large-v3-turbo"
            | "whisper-large-v3-turbo"
            | "openai/whisper-large-v3-turbo" => Ok(WhisperModelKind::LargeV3Turbo),
            other => bail!(
                "unsupported Whisper model '{other}'; expected 'whisper-base' or 'whisper-large-v3-turbo'"
            ),
        }
    }
}

#[derive(Debug, Clone)]
pub struct WhisperConfig {
    pub model: WhisperModelKind,
    pub model_dir: Option<PathBuf>,
    pub use_cuda: bool,
    pub max_decode_tokens: usize,
}

impl Default for WhisperConfig {
    fn default() -> Self {
        Self {
            model: WhisperModelKind::Base,
            model_dir: None,
            use_cuda: false,
            max_decode_tokens: 224,
        }
    }
}

struct LoadedWhisper {
    model: Whisper,
    config: candle_whisper::Config,
    tokenizer: Tokenizer,
    mel_filters: Vec<f32>,
    device: Device,
    sot_token: u32,
    transcribe_token: u32,
    no_timestamps_token: u32,
    eot_token: u32,
    suppress_tokens: Vec<u32>,
}

/// Lazy-loading Whisper STT engine implementing [`voicebox_core::SttEngine`].
#[derive(Clone)]
pub struct WhisperSttEngine {
    cfg: WhisperConfig,
    inner: Arc<Mutex<Option<LoadedWhisper>>>,
}

impl WhisperSttEngine {
    pub fn new(cfg: WhisperConfig) -> Self {
        Self {
            cfg,
            inner: Arc::new(Mutex::new(None)),
        }
    }

    pub fn model_kind(&self) -> WhisperModelKind {
        self.cfg.model
    }

    pub fn is_loaded(&self) -> bool {
        self.inner.lock().map(|g| g.is_some()).unwrap_or(false)
    }

    /// Resolve the local snapshot directory without hitting the network.
    pub fn resolve_model_dir(&self) -> Result<PathBuf> {
        if let Some(dir) = &self.cfg.model_dir {
            if dir.is_dir() {
                return Ok(dir.clone());
            }
            bail!("configured Whisper model_dir does not exist: {}", dir.display());
        }
        let repo = self.cfg.model.hf_repo_id();
        find_hf_snapshot(repo).with_context(|| {
            format!(
                "Whisper weights for '{repo}' not found in local HuggingFace cache; download the model or pass --model-dir"
            )
        })
    }

    /// Extract a `[1, n_mel_bins, n_frames]` log-mel spectrogram tensor from 16 kHz PCM.
    pub fn compute_mel(
        pcm_16k: &[f32],
        num_mel_bins: usize,
        mel_filters: &[f32],
    ) -> Result<(Vec<f32>, usize)> {
        if pcm_16k.is_empty() {
            bail!("cannot compute mel spectrogram of empty audio");
        }
        let cfg = candle_whisper::Config {
            num_mel_bins,
            max_source_positions: 1500,
            d_model: 512,
            encoder_attention_heads: 8,
            encoder_layers: 6,
            vocab_size: 51865,
            max_target_positions: 448,
            decoder_attention_heads: 8,
            decoder_layers: 6,
            suppress_tokens: Vec::new(),
        };
        let mel = pcm_to_mel(&cfg, pcm_16k, mel_filters);
        let n_frames = mel.len() / num_mel_bins;
        Ok((mel, n_frames))
    }

    fn select_device(use_cuda: bool) -> Device {
        if use_cuda {
            #[cfg(feature = "cuda")]
            {
                match Device::new_cuda(0) {
                    Ok(dev) => return dev,
                    Err(err) => {
                        warn!("CUDA init failed for Whisper ({err}); falling back to CPU");
                    }
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                warn!("voicebox-whisper built without 'cuda' feature; using CPU");
            }
        }
        Device::Cpu
    }

    fn load_from_dir(dir: &Path, use_cuda: bool) -> Result<LoadedWhisper> {
        let config_path = dir.join("config.json");
        let tokenizer_path = dir.join("tokenizer.json");
        let weights_path = dir.join("model.safetensors");
        if !weights_path.is_file() {
            bail!("missing model.safetensors in {}", dir.display());
        }
        let config_str = std::fs::read_to_string(&config_path)
            .with_context(|| format!("failed to read {}", config_path.display()))?;
        let config: candle_whisper::Config = serde_json::from_str(&config_str)
            .with_context(|| format!("invalid Whisper config in {}", config_path.display()))?;
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer {}: {e}", tokenizer_path.display()))?;

        let token_id = |tok: &str| -> Result<u32> {
            tokenizer
                .token_to_id(tok)
                .with_context(|| format!("missing Whisper special token '{tok}'"))
        };
        let sot_token = token_id(candle_whisper::SOT_TOKEN)?;
        let transcribe_token = token_id(candle_whisper::TRANSCRIBE_TOKEN)?;
        let no_timestamps_token = token_id(candle_whisper::NO_TIMESTAMPS_TOKEN)?;
        let eot_token = token_id(candle_whisper::EOT_TOKEN)?;

        let device = Self::select_device(use_cuda);
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(std::slice::from_ref(&weights_path), candle_whisper::DTYPE, &device)
                .with_context(|| format!("failed to mmap {}", weights_path.display()))?
        };
        let model = Whisper::load(&vb, config.clone()).context("failed to load Whisper weights")?;
        let mel_filters = build_whisper_mel_filters(config.num_mel_bins);
        let suppress_tokens = config.suppress_tokens.clone();

        info!(
            model_dir = %dir.display(),
            n_mels = config.num_mel_bins,
            ?device,
            "loaded Whisper model"
        );

        Ok(LoadedWhisper {
            model,
            config,
            tokenizer,
            mel_filters,
            device,
            sot_token,
            transcribe_token,
            no_timestamps_token,
            eot_token,
            suppress_tokens,
        })
    }

    fn ensure_loaded(&self) -> Result<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("whisper mutex poisoned"))?;
        if guard.is_none() {
            let dir = self.resolve_model_dir()?;
            let loaded = Self::load_from_dir(&dir, self.cfg.use_cuda)?;
            *guard = Some(loaded);
        }
        Ok(())
    }

    fn greedy_decode_sync(
        &self,
        pcm_16k: &[f32],
        language: Option<&str>,
    ) -> Result<String> {
        if pcm_16k.is_empty() {
            bail!("audio buffer is empty");
        }
        self.ensure_loaded()?;
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("whisper mutex poisoned"))?;
        let loaded = guard.as_mut().expect("whisper loaded");

        let n_mels = loaded.config.num_mel_bins;
        let (mel_full, total_frames) = Self::compute_mel(pcm_16k, n_mels, &loaded.mel_filters)?;
        let chunk_frames = candle_whisper::N_FRAMES;

        let mut prompt = vec![loaded.sot_token];
        if let Some(lang) = language.map(str::trim).filter(|s| !s.is_empty()) {
            let lang_tok = format!("<|{lang}|>");
            if let Some(id) = loaded.tokenizer.token_to_id(&lang_tok) {
                prompt.push(id);
            }
        } else if let Some(en_id) = loaded.tokenizer.token_to_id("<|en|>") {
            prompt.push(en_id);
        }
        prompt.push(loaded.transcribe_token);
        prompt.push(loaded.no_timestamps_token);

        let max_tokens = self
            .cfg
            .max_decode_tokens
            .min(loaded.config.max_target_positions.saturating_sub(prompt.len()));

        let mut transcript_parts = Vec::new();
        let mut frame_offset = 0usize;
        let max_audio_frames = (pcm_16k.len() / candle_whisper::HOP_LENGTH).max(1);

        while frame_offset < max_audio_frames && frame_offset < total_frames {
            // Slice [n_mels, chunk_frames] out of [n_mels, total_frames].
            let mut chunk = vec![0.0f32; n_mels * chunk_frames];
            let avail = (total_frames - frame_offset).min(chunk_frames);
            for m in 0..n_mels {
                let src_start = m * total_frames + frame_offset;
                let dst_start = m * chunk_frames;
                chunk[dst_start..dst_start + avail]
                    .copy_from_slice(&mel_full[src_start..src_start + avail]);
            }

            let mel_tensor =
                Tensor::from_vec(chunk, (1, n_mels, chunk_frames), &loaded.device)?
                    .to_dtype(DType::F32)?;

            loaded.model.reset_kv_cache();
            let audio_features = loaded.model.encoder.forward(&mel_tensor, true)?;

            let mut tokens = prompt.clone();
            for step in 0..max_tokens {
                // Candle's Whisper TextDecoder always slices positional embeddings from index 0,
                // so pass the full token prefix while flushing KV cache only on step 0.
                let input = Tensor::new(tokens.as_slice(), &loaded.device)?.unsqueeze(0)?;
                let ys = loaded
                    .model
                    .decoder
                    .forward(&input, &audio_features, step == 0)?;
                let (_b, seq_len, _d) = ys.dims3()?;
                let last_hidden = ys.i((0, seq_len - 1))?.unsqueeze(0)?.unsqueeze(0)?;
                let logits = loaded.model.decoder.final_linear(&last_hidden)?;
                let mut scores = logits.squeeze(0)?.squeeze(0)?.to_vec1::<f32>()?;

                for &sup in &loaded.suppress_tokens {
                    if let Some(s) = scores.get_mut(sup as usize) {
                        *s = f32::NEG_INFINITY;
                    }
                }
                let next_token = scores
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(idx, _)| idx as u32)
                    .unwrap_or(loaded.eot_token);

                if next_token == loaded.eot_token {
                    break;
                }
                tokens.push(next_token);
            }

            let text = loaded
                .tokenizer
                .decode(&tokens[prompt.len()..], true)
                .map_err(|e| anyhow::anyhow!("whisper decode failed: {e}"))?;
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                transcript_parts.push(trimmed.to_string());
            }
            frame_offset += chunk_frames;
        }

        Ok(transcript_parts.join(" ").trim().to_string())
    }
}

#[async_trait]
impl SttEngine for WhisperSttEngine {
    async fn transcribe(&self, pcm_16k: &[f32], language: Option<&str>) -> Result<String> {
        let engine = self.clone();
        let samples = pcm_16k.to_vec();
        let lang = language.map(str::to_string);
        tokio::task::spawn_blocking(move || engine.greedy_decode_sync(&samples, lang.as_deref()))
            .await
            .context("whisper worker task panicked")?
    }
}
