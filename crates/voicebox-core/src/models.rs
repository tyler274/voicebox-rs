//! Model catalog and HuggingFace Hub cache inspection for `/models/status`.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct ModelCatalogEntry {
    pub model_name: &'static str,
    pub display_name: &'static str,
    pub hf_repo_id: &'static str,
    pub engine: &'static str,
    pub licence: Option<&'static str>,
    pub commercial_use: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelStatus {
    pub model_name: String,
    pub display_name: String,
    pub hf_repo_id: String,
    pub licence: Option<String>,
    pub commercial_use: bool,
    pub downloaded: bool,
    pub downloading: bool,
    pub size_mb: Option<f64>,
    pub loaded: bool,
    pub engine: String,
    pub available: bool,
    pub unavailable_reason: Option<String>,
}

const CATALOG: &[ModelCatalogEntry] = &[
    ModelCatalogEntry {
        model_name: "qwen-tts-1.7B",
        display_name: "Qwen3-TTS 1.7B",
        hf_repo_id: "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        engine: "qwen",
        licence: Some("Apache-2.0"),
        commercial_use: true,
    },
    ModelCatalogEntry {
        model_name: "qwen-tts-0.6B",
        display_name: "Qwen3-TTS 0.6B",
        hf_repo_id: "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        engine: "qwen",
        licence: Some("Apache-2.0"),
        commercial_use: true,
    },
    ModelCatalogEntry {
        model_name: "omnivoice",
        display_name: "OmniVoice",
        hf_repo_id: "k2-fsa/OmniVoice",
        engine: "omnivoice",
        licence: Some("Apache-2.0"),
        commercial_use: true,
    },
    ModelCatalogEntry {
        model_name: "whisper-base",
        display_name: "Whisper Base",
        hf_repo_id: "openai/whisper-base",
        engine: "whisper",
        licence: Some("MIT"),
        commercial_use: true,
    },
    ModelCatalogEntry {
        model_name: "whisper-large-v3-turbo",
        display_name: "Whisper Large V3 Turbo",
        hf_repo_id: "openai/whisper-large-v3-turbo",
        engine: "whisper",
        licence: Some("MIT"),
        commercial_use: true,
    },
];

pub fn model_catalog() -> &'static [ModelCatalogEntry] {
    CATALOG
}

/// Resolve the HuggingFace hub cache directory from standard environment variables.
pub fn hf_hub_cache_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("HF_HUB_CACHE")
        && !dir.is_empty()
    {
        return PathBuf::from(dir);
    }
    if let Ok(home) = std::env::var("HF_HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home).join("hub");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".cache/huggingface/hub");
    }
    PathBuf::from(".cache/huggingface/hub")
}

/// Return the HF cache directory for a repo id (`owner/name` -> `models--owner--name`).
pub fn repo_cache_dir(cache_dir: &Path, hf_repo_id: &str) -> PathBuf {
    cache_dir.join(format!("models--{}", hf_repo_id.replace('/', "--")))
}

/// Resolve the newest snapshot directory containing weight files for `hf_repo_id`.
pub fn find_hf_snapshot(hf_repo_id: &str) -> Option<PathBuf> {
    let cache = hf_hub_cache_dir();
    let snapshots = repo_cache_dir(&cache, hf_repo_id).join("snapshots");
    let entries = std::fs::read_dir(snapshots).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && dir_has_weights(&path) {
            return Some(path);
        }
    }
    None
}

pub fn is_hf_repo_cached(hf_repo_id: &str) -> bool {
    find_hf_snapshot(hf_repo_id).is_some()
}

fn dir_has_weights(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && let Some(ext) = path.extension().and_then(|e| e.to_str())
            && matches!(ext, "safetensors" | "bin" | "pt" | "pth" | "npz")
        {
            return true;
        }
    }
    false
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            total = total.saturating_add(dir_size_bytes(&path));
        } else if meta.is_file() && !path.to_string_lossy().ends_with(".incomplete") {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

/// Build `/models/status` entries by inspecting the local HuggingFace cache and
/// the list of currently registered/loaded engines.
pub fn list_model_statuses(loaded_models: &[String], available_engines: &[&str]) -> Vec<ModelStatus> {
    let cache = hf_hub_cache_dir();
    CATALOG
        .iter()
        .map(|entry| {
            let repo_dir = repo_cache_dir(&cache, entry.hf_repo_id);
            let downloaded = find_hf_snapshot(entry.hf_repo_id).is_some();
            let size_mb = if downloaded {
                let bytes = dir_size_bytes(&repo_dir);
                Some((bytes as f64) / (1024.0 * 1024.0))
            } else {
                None
            };
            let loaded = loaded_models
                .iter()
                .any(|m| m == entry.model_name || m == entry.engine);
            let available = available_engines.is_empty()
                || available_engines.contains(&entry.engine)
                || available_engines.contains(&entry.model_name);
            let unavailable_reason = if available {
                None
            } else {
                Some(format!("engine '{}' is not registered in this daemon", entry.engine))
            };
            ModelStatus {
                model_name: entry.model_name.to_string(),
                display_name: entry.display_name.to_string(),
                hf_repo_id: entry.hf_repo_id.to_string(),
                licence: entry.licence.map(str::to_string),
                commercial_use: entry.commercial_use,
                downloaded,
                downloading: false,
                size_mb,
                loaded,
                engine: entry.engine.to_string(),
                available,
                unavailable_reason,
            }
        })
        .collect()
}
