//! HTTP routes implementing the Voicebox- and OpenAI-compatible API surface.

use std::sync::Arc;

use axum::body::to_bytes;
use axum::extract::{FromRequest, Multipart, Path, Request, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use voicebox_core::profiles::{CreateProfileInput, ProfileError, ProfileErrorKind};
use voicebox_core::wav::try_resample_linear;
use voicebox_core::{
    decode_wav, encode_wav_pcm16, list_model_statuses, AudioBuffer, SpeechRequest,
};

use crate::scheduler::SchedulerStats;
use crate::AppState;

const OPENAI_MODEL_ALIASES: &[&str] = &["tts-1", "tts-1-hd", "gpt-4o-mini-tts"];
const PCM_SAMPLE_RATE: u32 = 24_000;
const MAX_SAMPLE_BODY_BYTES: usize = 50 * 1024 * 1024;
const MAX_BATCH_ITEMS: usize = 64;

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub gpu_available: bool,
    pub backend_type: String,
    pub active_backend: String,
    pub engines: Vec<String>,
    pub model_loaded: bool,
    pub scheduler: SchedulerStats,
}

pub async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let mut engines: Vec<String> = state.tts_engines.keys().cloned().collect();
    engines.sort();
    let active = state.active_backend.as_str().to_string();
    Json(HealthResponse {
        status: "healthy",
        gpu_available: state.active_backend.is_gpu(),
        backend_type: active.clone(),
        active_backend: active,
        model_loaded: !engines.is_empty(),
        engines,
        scheduler: state.scheduler.stats(),
    })
}

#[derive(Debug, Serialize)]
pub struct ModelsStatusResponse {
    pub models: Vec<voicebox_core::ModelStatus>,
}

pub async fn models_status(State(state): State<Arc<AppState>>) -> Json<ModelsStatusResponse> {
    let mut engine_ids: Vec<&str> = state.tts_engines.keys().map(String::as_str).collect();
    engine_ids.push("whisper");
    let loaded: Vec<String> = state.tts_engines.keys().cloned().collect();
    Json(ModelsStatusResponse {
        models: list_model_statuses(&loaded, &engine_ids),
    })
}

pub async fn profiles(State(state): State<Arc<AppState>>) -> Response {
    match state.profile_store.list_profiles_async().await {
        Ok(list) => Json(list).into_response(),
        Err(err) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to read profiles: {err}"),
            "server_error",
            None,
        ),
    }
}

pub async fn create_profile(
    State(state): State<Arc<AppState>>,
    Json(input): Json<CreateProfileInput>,
) -> Response {
    if input.name.trim().is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "profile name must not be empty".to_string(),
            "invalid_request_error",
            Some("name"),
        );
    }

    match state.profile_store.create_profile_async(input).await {
        Ok(profile) => (StatusCode::CREATED, Json(profile)).into_response(),
        Err(err) => map_profile_error(err, "failed to create profile"),
    }
}

pub async fn get_profile(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    match state.profile_store.get_profile_async(&id).await {
        Ok(Some(profile)) => Json(profile).into_response(),
        Ok(None) => openai_error(
            StatusCode::NOT_FOUND,
            format!("profile '{id}' not found"),
            "invalid_request_error",
            Some("id"),
        ),
        Err(err) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to load profile: {err}"),
            "server_error",
            None,
        ),
    }
}

#[derive(Debug, Deserialize)]
pub struct AddSampleJsonRequest {
    pub audio_base64: String,
    #[serde(default)]
    pub reference_text: String,
}

pub async fn add_profile_sample(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    req: Request,
) -> Response {
    let is_multipart = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|ct| ct.to_ascii_lowercase().starts_with("multipart/form-data"))
        .unwrap_or(false);

    let (audio_bytes, reference_text) = if is_multipart {
        let mut multipart = match Multipart::from_request(req, &state).await {
            Ok(mp) => mp,
            Err(err) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    format!("invalid multipart request: {err}"),
                    "invalid_request_error",
                    None,
                );
            }
        };

        let mut bytes: Option<Vec<u8>> = None;
        let mut ref_text = String::new();

        while let Ok(Some(field)) = multipart.next_field().await {
            let name = field.name().unwrap_or_default().to_string();
            match name.as_str() {
                "file" | "audio" => match field.bytes().await {
                    Ok(b) => bytes = Some(b.to_vec()),
                    Err(err) => {
                        return openai_error(
                            StatusCode::BAD_REQUEST,
                            format!("failed to read uploaded audio: {err}"),
                            "invalid_request_error",
                            Some("file"),
                        );
                    }
                },
                "reference_text" => match field.text().await {
                    Ok(t) => ref_text = t,
                    Err(err) => {
                        return openai_error(
                            StatusCode::BAD_REQUEST,
                            format!("failed to read reference_text: {err}"),
                            "invalid_request_error",
                            Some("reference_text"),
                        );
                    }
                },
                _ => {
                    let _ = field.bytes().await;
                }
            }
        }

        let Some(audio_bytes) = bytes else {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "missing multipart 'file' or 'audio' field".to_string(),
                "invalid_request_error",
                Some("file"),
            );
        };
        (audio_bytes, ref_text)
    } else {
        let body = match to_bytes(req.into_body(), MAX_SAMPLE_BODY_BYTES).await {
            Ok(b) => b,
            Err(err) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    format!("failed to read request body: {err}"),
                    "invalid_request_error",
                    None,
                );
            }
        };
        let payload: AddSampleJsonRequest = match serde_json::from_slice(&body) {
            Ok(p) => p,
            Err(err) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    format!("invalid JSON body: {err}"),
                    "invalid_request_error",
                    None,
                );
            }
        };
        let audio_bytes = match BASE64_STD.decode(payload.audio_base64.trim()) {
            Ok(b) => b,
            Err(err) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    format!("invalid base64 audio_base64: {err}"),
                    "invalid_request_error",
                    Some("audio_base64"),
                );
            }
        };
        (audio_bytes, payload.reference_text)
    };

    match state
        .profile_store
        .add_sample_async(&id, &audio_bytes, &reference_text)
        .await
    {
        Ok(sample) => (StatusCode::CREATED, Json(sample)).into_response(),
        Err(err) => map_profile_error(err, "failed to add profile sample"),
    }
}

pub async fn delete_profile(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    match state.profile_store.delete_profile_async(&id).await {
        Ok(true) => Json(serde_json::json!({ "deleted": true, "id": id })).into_response(),
        Ok(false) => openai_error(
            StatusCode::NOT_FOUND,
            format!("profile '{id}' not found"),
            "invalid_request_error",
            Some("id"),
        ),
        Err(err) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to delete profile: {err}"),
            "server_error",
            None,
        ),
    }
}

fn map_profile_error(err: anyhow::Error, context: &str) -> Response {
    if let Some(pe) = err.downcast_ref::<ProfileError>() {
        match pe.kind {
            ProfileErrorKind::InvalidInput => {
                openai_error(StatusCode::BAD_REQUEST, pe.message.clone(), "invalid_request_error", None)
            }
            ProfileErrorKind::NotFound => {
                openai_error(StatusCode::NOT_FOUND, pe.message.clone(), "invalid_request_error", Some("id"))
            }
        }
    } else {
        openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("{context}: {err}"),
            "server_error",
            None,
        )
    }
}

#[derive(Debug, Serialize)]
pub struct VoiceEntry {
    pub id: String,
    pub voice_id: String,
    pub name: String,
    pub language: String,
    pub voice_type: String,
    pub default_engine: Option<String>,
    pub default_model_size: Option<String>,
    pub updated_at: String,
}

#[derive(Debug, Serialize)]
pub struct VoicesResponse {
    pub voices: Vec<VoiceEntry>,
}

pub async fn list_voices(State(state): State<Arc<AppState>>) -> Response {
    match state.profile_store.list_profiles_async().await {
        Ok(list) => {
            let voices = list
                .into_iter()
                .map(|p| VoiceEntry {
                    voice_id: p.id.clone(),
                    id: p.id,
                    name: p.name,
                    language: p.language,
                    voice_type: p.voice_type,
                    default_engine: p.default_engine,
                    default_model_size: p.default_model_size,
                    updated_at: p.updated_at,
                })
                .collect();
            Json(VoicesResponse { voices }).into_response()
        }
        Err(err) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to list voices: {err}"),
            "server_error",
            None,
        ),
    }
}

/// Request payload for `POST /v1/audio/speech` supporting both OpenAI fields
/// (`input`, `instructions`, `response_format`) and Voicebox-RS fields
/// (`text`, `instruct`, `language`, `seed`).
#[derive(Debug, Deserialize)]
pub struct HttpSpeechRequest {
    #[serde(default = "default_model")]
    pub model: String,
    #[serde(default)]
    pub voice: String,
    #[serde(alias = "text")]
    pub input: String,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default, alias = "instructions")]
    pub instruct: Option<String>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub speed: Option<f32>,
    #[serde(default = "default_format")]
    pub response_format: String,
}

fn default_model() -> String {
    "tts-1".to_string()
}

fn default_format() -> String {
    "wav".to_string()
}

async fn normalize_speech_request(state: &AppState, raw: HttpSpeechRequest) -> (String, SpeechRequest, String) {
    let profile = state
        .profile_store
        .find_profile_async(&raw.voice)
        .await
        .ok()
        .flatten();

    let resolved_engine = if OPENAI_MODEL_ALIASES.contains(&raw.model.as_str()) {
        profile
            .as_ref()
            .and_then(|p| p.default_engine.clone())
            .unwrap_or_else(|| "qwen".to_string())
    } else if raw.model.starts_with("qwen") {
        "qwen".to_string()
    } else if raw.model.starts_with("omnivoice") {
        "omnivoice".to_string()
    } else {
        raw.model.clone()
    };

    let language = raw
        .language
        .or_else(|| profile.as_ref().map(|p| p.language.clone()))
        .unwrap_or_else(|| "en".to_string());

    let req = SpeechRequest {
        text: raw.input,
        voice: raw.voice,
        model: raw.model,
        language,
        instruct: raw.instruct,
        seed: raw.seed,
        speed: raw.speed,
    };
    (resolved_engine, req, raw.response_format)
}

fn encode_response_audio(buf: &AudioBuffer, format: &str) -> anyhow::Result<(Vec<u8>, &'static str)> {
    match format.to_ascii_lowercase().as_str() {
        "pcm" => {
            let resampled = if buf.sample_rate != PCM_SAMPLE_RATE {
                try_resample_linear(&buf.samples, buf.sample_rate, PCM_SAMPLE_RATE)?
            } else {
                buf.samples.clone()
            };
            let mut out = Vec::with_capacity(resampled.len() * 2);
            for s in resampled {
                let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok((out, "audio/pcm"))
        }
        "wav" | "" => Ok((encode_wav_pcm16(buf)?, "audio/wav")),
        other => anyhow::bail!("unsupported response_format '{other}'; expected 'wav' or 'pcm'"),
    }
}

pub async fn audio_speech(
    State(state): State<Arc<AppState>>,
    Json(raw): Json<HttpSpeechRequest>,
) -> Response {
    if raw.input.trim().is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "input text must not be empty".to_string(),
            "invalid_request_error",
            Some("input"),
        );
    }

    let (engine_key, req, format) = normalize_speech_request(&state, raw).await;
    let buf = match state.scheduler.submit(engine_key, req).await {
        Ok(b) => b,
        Err(err) => {
            let status = if err.to_string().contains("no TTS engine registered") {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            return openai_error(status, err.to_string(), "server_error", None);
        }
    };

    match encode_response_audio(&buf, &format) {
        Ok((bytes, content_type)) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, content_type)],
            bytes,
        )
            .into_response(),
        Err(err) => openai_error(
            StatusCode::BAD_REQUEST,
            err.to_string(),
            "invalid_request_error",
            Some("response_format"),
        ),
    }
}

#[derive(Debug, Deserialize)]
pub struct BatchSpeechRequest {
    pub items: Vec<HttpSpeechRequest>,
}

#[derive(Debug, Serialize)]
pub struct BatchSpeechItem {
    pub wav_b64: String,
    pub sample_rate: u32,
    pub duration_secs: f64,
}

#[derive(Debug, Serialize)]
pub struct BatchSpeechResponse {
    pub items: Vec<BatchSpeechItem>,
}

pub async fn audio_speech_batch(
    State(state): State<Arc<AppState>>,
    Json(body): Json<BatchSpeechRequest>,
) -> Response {
    if body.items.is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "items must not be empty".to_string(),
            "invalid_request_error",
            Some("items"),
        );
    }
    if body.items.len() > MAX_BATCH_ITEMS {
        return openai_error(
            StatusCode::BAD_REQUEST,
            format!("items exceeds maximum batch size of {MAX_BATCH_ITEMS}"),
            "invalid_request_error",
            Some("items"),
        );
    }

    // Validate all items before spawning any scheduler tasks.
    let mut validated = Vec::with_capacity(body.items.len());
    for (idx, raw) in body.items.into_iter().enumerate() {
        if raw.input.trim().is_empty() {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("items[{idx}].input must not be empty"),
                "invalid_request_error",
                Some("items"),
            );
        }
        validated.push(normalize_speech_request(&state, raw).await);
    }

    let mut handles = Vec::with_capacity(validated.len());
    for (engine_key, req, _format) in validated {
        let scheduler = state.scheduler.clone();
        handles.push(tokio::spawn(async move {
            scheduler.submit(engine_key, req).await
        }));
    }

    let mut out = Vec::with_capacity(handles.len());
    let mut iter = handles.into_iter();
    while let Some(handle) = iter.next() {
        let buf = match handle.await {
            Ok(Ok(b)) => b,
            Ok(Err(err)) => {
                for remaining in iter {
                    remaining.abort();
                }
                let status = if err.to_string().contains("no TTS engine registered") {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                };
                return openai_error(status, err.to_string(), "server_error", None);
            }
            Err(err) => {
                for remaining in iter {
                    remaining.abort();
                }
                return openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("batch task failed: {err}"),
                    "server_error",
                    None,
                );
            }
        };
        let wav = match encode_wav_pcm16(&buf) {
            Ok(bytes) => bytes,
            Err(err) => {
                for remaining in iter {
                    remaining.abort();
                }
                return openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    err.to_string(),
                    "server_error",
                    None,
                );
            }
        };
        out.push(BatchSpeechItem {
            wav_b64: BASE64_STD.encode(&wav),
            sample_rate: buf.sample_rate,
            duration_secs: buf.duration_secs(),
        });
    }

    Json(BatchSpeechResponse { items: out }).into_response()
}

#[derive(Debug, Serialize)]
pub struct TranscriptionResponse {
    pub text: String,
}

pub async fn audio_transcriptions(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Response {
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut language: Option<String> = None;

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "file" => match field.bytes().await {
                Ok(b) => audio_bytes = Some(b.to_vec()),
                Err(err) => {
                    return openai_error(
                        StatusCode::BAD_REQUEST,
                        format!("failed to read uploaded file: {err}"),
                        "invalid_request_error",
                        Some("file"),
                    );
                }
            },
            "language" => {
                if let Ok(text) = field.text().await {
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        language = Some(trimmed.to_string());
                    }
                }
            }
            _ => {
                let _ = field.bytes().await;
            }
        }
    }

    let Some(bytes) = audio_bytes else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "missing multipart 'file' field".to_string(),
            "invalid_request_error",
            Some("file"),
        );
    };

    let Some(stt) = state.stt_engine.as_ref() else {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "no STT engine configured".to_string(),
            "server_error",
            None,
        );
    };

    let audio = match decode_wav(&bytes) {
        Ok(a) => a,
        Err(err) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("invalid WAV upload: {err}"),
                "invalid_request_error",
                Some("file"),
            );
        }
    };

    let pcm_16k = if audio.sample_rate == 16_000 {
        audio.samples
    } else {
        match try_resample_linear(&audio.samples, audio.sample_rate, 16_000) {
            Ok(s) => s,
            Err(err) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    format!("invalid WAV audio length/rate: {err}"),
                    "invalid_request_error",
                    Some("file"),
                );
            }
        }
    };

    match stt.transcribe(&pcm_16k, language.as_deref()).await {
        Ok(text) => Json(TranscriptionResponse { text }).into_response(),
        Err(err) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("transcription failed: {err}"),
            "server_error",
            None,
        ),
    }
}

fn openai_error(
    status: StatusCode,
    message: String,
    error_type: &'static str,
    param: Option<&'static str>,
) -> Response {
    (
        status,
        Json(serde_json::json!({
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": serde_json::Value::Null,
            }
        })),
    )
        .into_response()
}
