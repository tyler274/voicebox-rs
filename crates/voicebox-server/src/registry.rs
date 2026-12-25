//! Engine registry builder wiring `voicebox-engines` into `voicebox-server`.

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use anyhow::{bail, Result};
use tracing::{info, warn};
use voicebox_core::{BackendKind, ComputeBackend, TtsEngine};
use voicebox_engines::{create_backend, OmniVoiceEngine, QwenTtsEngine, QwenTtsVariant};

/// CLI/env selector controlling which TTS engines are registered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineSelection {
    Qwen,
    OmniVoice,
    All,
}

impl EngineSelection {
    pub fn as_str(&self) -> &'static str {
        match self {
            EngineSelection::Qwen => "qwen",
            EngineSelection::OmniVoice => "omnivoice",
            EngineSelection::All => "all",
        }
    }

    pub fn includes_qwen(&self) -> bool {
        matches!(self, EngineSelection::Qwen | EngineSelection::All)
    }

    pub fn includes_omnivoice(&self) -> bool {
        matches!(self, EngineSelection::OmniVoice | EngineSelection::All)
    }
}

impl fmt::Display for EngineSelection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EngineSelection {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "qwen" | "qwen3" | "qwen-tts" => Ok(EngineSelection::Qwen),
            "omnivoice" | "omni" => Ok(EngineSelection::OmniVoice),
            "all" | "both" => Ok(EngineSelection::All),
            other => bail!(
                "unknown engine selection '{other}'; expected one of: qwen, omnivoice, all"
            ),
        }
    }
}

/// Summary of the initialized backend and registered TTS engines.
pub struct WiredRegistry {
    pub active_backend: BackendKind,
    pub backend: Arc<dyn ComputeBackend>,
    pub engines: HashMap<String, Arc<dyn TtsEngine>>,
    pub default_engine: Option<Arc<dyn TtsEngine>>,
}

/// Instantiate the requested compute backend (falling back cleanly to CPU when a
/// GPU feature is not compiled in or initialization fails) and register the
/// selected TTS engines (`qwen` and/or `omnivoice`).
///
/// When `fixture_mode` is `true`, deterministic offline fixture engines are loaded
/// so the server immediately returns valid non-zero 24 kHz WAVs without requiring
/// cached weights. When `fixture_mode` is `false`, cached HuggingFace snapshots are
/// loaded via `from_cache`, logging clear warnings if weights are absent.
pub fn build_engine_registry(
    requested_backend: BackendKind,
    selection: EngineSelection,
    fixture_mode: bool,
) -> WiredRegistry {
    let backend: Arc<dyn ComputeBackend> = match create_backend(requested_backend) {
        Ok(b) => {
            let info = b.device_info();
            info!(
                backend = %b.kind(),
                device = %info.name,
                "initialized compute backend"
            );
            b
        }
        Err(err) => {
            warn!(
                requested = %requested_backend,
                error = %err,
                "requested backend unavailable; falling back to cpu"
            );
            create_backend(BackendKind::Cpu).expect("CPU backend must always initialize")
        }
    };
    let active_backend = backend.kind();

    let mut engines: HashMap<String, Arc<dyn TtsEngine>> = HashMap::new();

    if selection.includes_qwen() {
        if fixture_mode {
            let engine: Arc<dyn TtsEngine> = Arc::new(QwenTtsEngine::fixture(
                QwenTtsVariant::Base1_7B,
                Arc::clone(&backend),
            ));
            info!(
                engine = "qwen",
                variant = "qwen-tts-1.7B",
                mode = "fixture",
                backend = %active_backend,
                "registered TTS engine"
            );
            engines.insert("qwen".to_string(), engine);
        } else {
            let loaded = QwenTtsEngine::from_cache(QwenTtsVariant::Base1_7B, Arc::clone(&backend))
                .or_else(|err_1_7| {
                    warn!(
                        engine = "qwen-tts-1.7B",
                        error = %err_1_7,
                        "1.7B weights unavailable; trying qwen-tts-0.6B"
                    );
                    QwenTtsEngine::from_cache(QwenTtsVariant::Base0_6B, Arc::clone(&backend))
                });
            match loaded {
                Ok(e) => {
                    info!(
                        engine = "qwen",
                        variant = e.variant().model_name(),
                        mode = "cache",
                        backend = %active_backend,
                        "registered TTS engine"
                    );
                    engines.insert("qwen".to_string(), Arc::new(e));
                }
                Err(err) => {
                    warn!(
                        engine = "qwen",
                        error = %err,
                        "Qwen3-TTS weights missing from cache (pass --fixture for synthetic 24kHz test audio)"
                    );
                }
            }
        }
    }

    if selection.includes_omnivoice() {
        if fixture_mode {
            let engine: Arc<dyn TtsEngine> = Arc::new(OmniVoiceEngine::fixture(Arc::clone(&backend)));
            info!(
                engine = "omnivoice",
                mode = "fixture",
                backend = %active_backend,
                "registered TTS engine"
            );
            engines.insert("omnivoice".to_string(), engine);
        } else {
            match OmniVoiceEngine::from_cache(Arc::clone(&backend)) {
                Ok(e) => {
                    info!(
                        engine = "omnivoice",
                        mode = "cache",
                        backend = %active_backend,
                        "registered TTS engine"
                    );
                    engines.insert("omnivoice".to_string(), Arc::new(e));
                }
                Err(err) => {
                    warn!(
                        engine = "omnivoice",
                        error = %err,
                        "OmniVoice weights missing from cache (pass --fixture for synthetic 24kHz test audio)"
                    );
                }
            }
        }
    }

    let default_engine = engines
        .get("qwen")
        .or_else(|| engines.get("omnivoice"))
        .cloned();

    WiredRegistry {
        active_backend,
        backend,
        engines,
        default_engine,
    }
}
