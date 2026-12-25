//! Drop-in Voicebox-compatible Axum HTTP server with dynamic micro-batching.

pub mod registry;
pub mod routes;
pub mod scheduler;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use axum::extract::DefaultBodyLimit;
use axum::http::{header, HeaderValue, Method};
use axum::routing::{get, post};
use axum::Router;
pub use registry::{build_engine_registry, EngineSelection, WiredRegistry};
pub use scheduler::{BatchConfig, SchedulerStats, SpeechScheduler};
use tower_http::cors::{AllowOrigin, CorsLayer};
use tower_http::trace::TraceLayer;
use voicebox_core::{BackendKind, ProfileStore, SttEngine, TtsEngine};

const MAX_AUDIO_UPLOAD_BYTES: usize = 50 * 1024 * 1024;

fn is_allowed_origin(origin: &HeaderValue) -> bool {
    let Ok(raw) = origin.to_str() else {
        return false;
    };
    let lower = raw.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "tauri://localhost" | "http://tauri.localhost" | "https://tauri.localhost"
    ) {
        return true;
    }

    let rest = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"));
    let Some(authority) = rest else {
        return false;
    };
    if authority.contains('/')
        || authority.contains('?')
        || authority.contains('#')
        || authority.contains('@')
    {
        return false;
    }
    match authority.split_once(':') {
        None => matches!(authority, "127.0.0.1" | "localhost"),
        Some((host, port)) => {
            matches!(host, "127.0.0.1" | "localhost")
                && !port.is_empty()
                && port.bytes().all(|b| b.is_ascii_digit())
                && matches!(port.parse::<u16>(), Ok(1..=65535))
        }
    }
}

/// Shared daemon state injected into all Axum route handlers.
pub struct AppState {
    pub profile_store: ProfileStore,
    pub active_backend: BackendKind,
    pub tts_engines: Arc<HashMap<String, Arc<dyn TtsEngine>>>,
    pub stt_engine: Option<Arc<dyn SttEngine>>,
    pub scheduler: SpeechScheduler,
}

impl AppState {
    pub fn new(
        data_dir: impl Into<PathBuf>,
        active_backend: BackendKind,
        tts_engines: HashMap<String, Arc<dyn TtsEngine>>,
        default_engine: Option<Arc<dyn TtsEngine>>,
        stt_engine: Option<Arc<dyn SttEngine>>,
        batch_config: BatchConfig,
    ) -> Arc<Self> {
        let engines = Arc::new(tts_engines);
        let scheduler = SpeechScheduler::spawn(Arc::clone(&engines), default_engine, batch_config);
        Arc::new(Self {
            profile_store: ProfileStore::new(data_dir),
            active_backend,
            tts_engines: engines,
            stt_engine,
            scheduler,
        })
    }
}

/// Construct the complete Axum [`Router`] for `voicebox-server`.
pub fn build_router(state: Arc<AppState>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(|origin: &HeaderValue, _| {
            is_allowed_origin(origin)
        }))
        .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
        .allow_headers([header::CONTENT_TYPE, header::AUTHORIZATION, header::ACCEPT]);

    Router::new()
        .route("/health", get(routes::health))
        .route("/models/status", get(routes::models_status))
        .route(
            "/profiles",
            get(routes::profiles).post(routes::create_profile),
        )
        .route(
            "/profiles/{id}",
            get(routes::get_profile).delete(routes::delete_profile),
        )
        .route(
            "/profiles/{id}/samples",
            post(routes::add_profile_sample).layer(DefaultBodyLimit::max(MAX_AUDIO_UPLOAD_BYTES)),
        )
        .route("/v1/audio/voices", get(routes::list_voices))
        .route("/v1/audio/speech", post(routes::audio_speech))
        .route("/v1/audio/speech/batch", post(routes::audio_speech_batch))
        .route(
            "/v1/audio/transcriptions",
            post(routes::audio_transcriptions).layer(DefaultBodyLimit::max(MAX_AUDIO_UPLOAD_BYTES)),
        )
        .layer(cors)
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}
