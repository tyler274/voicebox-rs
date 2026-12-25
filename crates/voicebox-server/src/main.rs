use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Parser;
use tokio::net::TcpListener;
use tracing::{info, warn};
use voicebox_core::{BackendKind, SttEngine};
use voicebox_server::{build_engine_registry, build_router, AppState, BatchConfig, EngineSelection};
use voicebox_whisper::{WhisperConfig, WhisperModelKind, WhisperSttEngine};

#[derive(Debug, Parser)]
#[command(name = "voicebox-server", about = "Drop-in Voicebox-compatible Rust daemon")]
struct Cli {
    #[arg(long, env = "VOICEBOX_HOST", default_value = "127.0.0.1")]
    host: String,

    #[arg(long, env = "VOICEBOX_PORT", default_value_t = 17493)]
    port: u16,

    #[arg(long, env = "VOICEBOX_DATA_DIR")]
    data_dir: Option<PathBuf>,

    #[arg(long, env = "VOICEBOX_BACKEND", default_value = "cpu")]
    backend: BackendKind,

    #[arg(long, env = "VOICEBOX_ENGINE", default_value = "all")]
    engine: EngineSelection,

    #[arg(long, env = "VOICEBOX_FIXTURE", default_value_t = false)]
    fixture: bool,

    #[arg(long, env = "VOICEBOX_BATCH_WINDOW_MS", default_value_t = 15)]
    batch_window_ms: u64,

    #[arg(long, env = "VOICEBOX_MAX_BATCH_SIZE", default_value_t = 8)]
    max_batch_size: usize,

    #[arg(long, env = "VOICEBOX_WHISPER_MODEL", default_value = "whisper-base")]
    whisper_model: String,
}

fn default_data_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".local/share/calibre-voicebox/narrator/data")
    } else {
        PathBuf::from(".")
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "voicebox_server=info,voicebox_engines=info,tower_http=info".into()),
        )
        .init();

    let cli = Cli::parse();
    let data_dir = cli.data_dir.unwrap_or_else(default_data_dir);

    let whisper_kind = match cli.whisper_model.parse::<WhisperModelKind>() {
        Ok(k) => k,
        Err(err) => {
            warn!("{err}; falling back to whisper-base");
            WhisperModelKind::Base
        }
    };
    let use_cuda = cli.backend == BackendKind::Cuda && cfg!(feature = "cuda");
    let stt_engine: Arc<dyn SttEngine> = Arc::new(WhisperSttEngine::new(WhisperConfig {
        model: whisper_kind,
        use_cuda,
        ..WhisperConfig::default()
    }));

    let wired = build_engine_registry(cli.backend, cli.engine, cli.fixture);
    let active_backend = wired.active_backend;
    let engine_names: Vec<String> = {
        let mut names: Vec<String> = wired.engines.keys().cloned().collect();
        names.sort();
        names
    };

    let batch_config = BatchConfig {
        window: Duration::from_millis(cli.batch_window_ms),
        max_batch_size: cli.max_batch_size,
        ..BatchConfig::default()
    };

    let state = AppState::new(
        &data_dir,
        active_backend,
        wired.engines,
        wired.default_engine,
        Some(stt_engine),
        batch_config,
    );
    let app = build_router(state);

    let addr: SocketAddr = format!("{}:{}", cli.host, cli.port)
        .parse()
        .context("invalid bind address")?;
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;

    info!(
        %addr,
        data_dir = %data_dir.display(),
        requested_backend = %cli.backend,
        active_backend = %active_backend,
        engine_selection = %cli.engine,
        engines = ?engine_names,
        fixture = cli.fixture,
        whisper = %whisper_kind.as_str(),
        batch_window_ms = cli.batch_window_ms,
        max_batch_size = cli.max_batch_size,
        "voicebox-server listening"
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server error")?;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    info!("shutdown signal received");
}
