use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine as _;
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;
use voicebox_core::{
    decode_wav, encode_wav_pcm16, AudioBuffer, BackendKind, SpeechRequest, SttEngine, TtsEngine,
};
use voicebox_server::{build_engine_registry, build_router, AppState, BatchConfig, EngineSelection};

struct MockTtsEngine {
    id: &'static str,
    max_batch: AtomicUsize,
    calls: AtomicUsize,
}

impl MockTtsEngine {
    fn new(id: &'static str) -> Arc<Self> {
        Arc::new(Self {
            id,
            max_batch: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
        })
    }
}

#[async_trait]
impl TtsEngine for MockTtsEngine {
    fn id(&self) -> &'static str {
        self.id
    }

    fn supported_backends(&self) -> &[BackendKind] {
        &[BackendKind::Cpu]
    }

    async fn synthesize_batch(&self, reqs: &[SpeechRequest]) -> anyhow::Result<Vec<AudioBuffer>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.max_batch.fetch_max(reqs.len(), Ordering::SeqCst);
        Ok(reqs
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let len = (r.text.len().max(1) * 240).min(4800);
                let freq = 220.0 + (i as f32) * 40.0;
                let samples = (0..len)
                    .map(|n| (2.0 * std::f32::consts::PI * freq * n as f32 / 24_000.0).sin() * 0.4)
                    .collect();
                AudioBuffer::new(samples, 24_000)
            })
            .collect())
    }
}

struct MockSttEngine;

#[async_trait]
impl SttEngine for MockSttEngine {
    async fn transcribe(&self, pcm_16k: &[f32], language: Option<&str>) -> anyhow::Result<String> {
        Ok(format!(
            "mock transcript ({} samples, lang={})",
            pcm_16k.len(),
            language.unwrap_or("auto")
        ))
    }
}

fn setup_test_app() -> (axum::Router, Arc<MockTtsEngine>, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let profiles_json = r#"[
        {
            "id": "voice-1",
            "name": "Test Narrator",
            "language": "en",
            "voice_type": "cloned",
            "default_engine": "qwen",
            "default_model_size": "1.7B",
            "created_at": "2026-12-20T09:00:00",
            "updated_at": "2026-12-20T09:22:50.667676"
        }
    ]"#;
    std::fs::write(dir.path().join("profiles.json"), profiles_json).unwrap();

    let mock_tts = MockTtsEngine::new("qwen");
    let mut engines: HashMap<String, Arc<dyn TtsEngine>> = HashMap::new();
    engines.insert("qwen".to_string(), mock_tts.clone());
    let state = AppState::new(
        dir.path(),
        BackendKind::Cpu,
        engines,
        Some(mock_tts.clone()),
        Some(Arc::new(MockSttEngine)),
        BatchConfig {
            window: Duration::from_millis(25),
            max_batch_size: 8,
            queue_capacity: 64,
        },
    );
    (build_router(state), mock_tts, dir)
}

async fn body_bytes(resp: axum::response::Response) -> Vec<u8> {
    resp.into_body().collect().await.unwrap().to_bytes().to_vec()
}

#[tokio::test]
async fn health_models_profiles_and_voices_endpoints() {
    let (app, _tts, _dir) = setup_test_app();

    // /health
    let resp = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let health: Value = serde_json::from_slice(&body_bytes(resp).await).unwrap();
    assert_eq!(health["status"], "healthy");
    assert_eq!(health["active_backend"], "cpu");
    assert_eq!(health["gpu_available"], false);
    assert_eq!(health["engines"], serde_json::json!(["qwen"]));

    // /models/status
    let resp = app
        .clone()
        .oneshot(Request::get("/models/status").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let models_json: Value = serde_json::from_slice(&body_bytes(resp).await).unwrap();
    let names: Vec<&str> = models_json["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["model_name"].as_str().unwrap())
        .collect();
    for required in ["qwen-tts-1.7B", "qwen-tts-0.6B", "omnivoice", "whisper-base"] {
        assert!(names.contains(&required), "missing {required} in {names:?}");
    }

    // /profiles
    let resp = app
        .clone()
        .oneshot(Request::get("/profiles").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let profiles: Value = serde_json::from_slice(&body_bytes(resp).await).unwrap();
    assert_eq!(profiles[0]["id"], "voice-1");
    assert_eq!(profiles[0]["updated_at"], "2026-12-20T09:22:50.667676");

    // /v1/audio/voices
    let resp = app
        .oneshot(Request::get("/v1/audio/voices").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let voices: Value = serde_json::from_slice(&body_bytes(resp).await).unwrap();
    assert_eq!(voices["voices"][0]["id"], "voice-1");
}

#[tokio::test]
async fn speech_coalesces_concurrent_requests_into_micro_batch() {
    let (app, tts, _dir) = setup_test_app();

    let mut handles = Vec::new();
    for i in 0..4 {
        let app = app.clone();
        handles.push(tokio::spawn(async move {
            let payload = serde_json::json!({
                "model": "qwen-tts-1.7B",
                "voice": "voice-1",
                "input": format!("Hello concurrent line {i}"),
                "response_format": "wav"
            });
            app.oneshot(
                Request::post("/v1/audio/speech")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
        }));
    }

    for h in handles {
        let resp = h.await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers().get("content-type").unwrap(),
            "audio/wav"
        );
        let bytes = body_bytes(resp).await;
        let wav = decode_wav(&bytes).unwrap();
        assert_eq!(wav.sample_rate, 24_000);
        assert!(!wav.samples.is_empty());
    }

    let max_b = tts.max_batch.load(Ordering::SeqCst);
    assert!(
        max_b >= 2,
        "expected concurrent requests to coalesce into batch >= 2, got {max_b}"
    );
}

#[tokio::test]
async fn speech_batch_endpoint_returns_base64_wavs() {
    let (app, _tts, _dir) = setup_test_app();
    let payload = serde_json::json!({
        "items": [
            { "text": "First", "voice": "voice-1", "model": "qwen-tts-1.7B", "language": "en" },
            { "model": "tts-1", "voice": "voice-1", "input": "Second line from audio.py", "response_format": "wav" }
        ]
    });
    let resp = app
        .oneshot(
            Request::post("/v1/audio/speech/batch")
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let json: Value = serde_json::from_slice(&body_bytes(resp).await).unwrap();
    let items = json["items"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    for item in items {
        let b64 = item["wav_b64"].as_str().unwrap();
        let bytes = BASE64_STD.decode(b64).unwrap();
        let wav = decode_wav(&bytes).unwrap();
        assert_eq!(wav.sample_rate, 24_000);
    }
}

#[tokio::test]
async fn speech_batch_rejects_empty_input() {
    let (app, _tts, _dir) = setup_test_app();
    let payload = serde_json::json!({
        "items": [
            { "model": "qwen-tts-1.7B", "voice": "voice-1", "input": "   " }
        ]
    });
    let resp = app
        .oneshot(
            Request::post("/v1/audio/speech/batch")
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn transcriptions_multipart_wav_upload() {
    let (app, _tts, _dir) = setup_test_app();
    let buf = AudioBuffer::new(vec![0.1f32; 2400], 24_000);
    let wav_bytes = encode_wav_pcm16(&buf).unwrap();

    let boundary = "VOICEBOXTESTBOUNDARY";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-base\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"take.wav\"\r\n\
             Content-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(&wav_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let resp = app
        .oneshot(
            Request::post("/v1/audio/transcriptions")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let json: Value = serde_json::from_slice(&body_bytes(resp).await).unwrap();
    let text = json["text"].as_str().unwrap();
    // 2400 samples @ 24kHz -> 1600 samples @ 16kHz
    assert!(text.contains("1600 samples"), "unexpected transcript: {text}");
    assert!(text.contains("lang=en"), "unexpected transcript: {text}");
}

#[tokio::test]
async fn wired_engine_registry_serves_24khz_wavs_for_qwen_and_omnivoice() {
    let dir = tempfile::tempdir().unwrap();
    let profiles_json = r#"[
        {
            "id": "voice-1",
            "name": "Fixture Narrator",
            "language": "en",
            "voice_type": "cloned",
            "default_engine": "qwen",
            "default_model_size": "1.7B",
            "created_at": "2026-12-20T09:00:00",
            "updated_at": "2026-12-20T09:22:50.667676"
        }
    ]"#;
    std::fs::write(dir.path().join("profiles.json"), profiles_json).unwrap();

    // Fixture mode wires real QwenTtsEngine + OmniVoiceEngine adapters on CPU.
    let wired = build_engine_registry(BackendKind::Cpu, EngineSelection::All, true);
    assert_eq!(wired.active_backend, BackendKind::Cpu);
    assert!(wired.engines.contains_key("qwen"));
    assert!(wired.engines.contains_key("omnivoice"));

    let state = AppState::new(
        dir.path(),
        wired.active_backend,
        wired.engines,
        wired.default_engine,
        Some(Arc::new(MockSttEngine)),
        BatchConfig {
            window: Duration::from_millis(5),
            max_batch_size: 4,
            queue_capacity: 16,
        },
    );
    let app = build_router(state);

    // /health lists both wired engines.
    let resp = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let health: Value = serde_json::from_slice(&body_bytes(resp).await).unwrap();
    assert_eq!(health["engines"], serde_json::json!(["omnivoice", "qwen"]));
    assert_eq!(health["model_loaded"], true);

    // POST /v1/audio/speech for qwen-tts-1.7B, tts-1 alias, and omnivoice.
    for model in ["qwen-tts-1.7B", "tts-1", "omnivoice"] {
        let payload = serde_json::json!({
            "model": model,
            "voice": "voice-1",
            "input": "Hello wired Rust daemon.",
            "response_format": "wav"
        });
        let resp = app
            .clone()
            .oneshot(
                Request::post("/v1/audio/speech")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "model={model}");
        let wav = decode_wav(&body_bytes(resp).await).unwrap();
        assert_eq!(wav.sample_rate, 24_000, "model={model}");
        assert!(!wav.samples.is_empty(), "model={model}");
    }

    // POST /v1/audio/speech/batch with calibre-voicebox audio.py shape.
    let batch_payload = serde_json::json!({
        "items": [
            { "model": "qwen-tts-1.7B", "voice": "voice-1", "input": "Line one.", "response_format": "wav" },
            { "model": "omnivoice", "voice": "voice-1", "input": "Line two.", "response_format": "wav" }
        ]
    });
    let resp = app
        .oneshot(
            Request::post("/v1/audio/speech/batch")
                .header("content-type", "application/json")
                .body(Body::from(batch_payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let json: Value = serde_json::from_slice(&body_bytes(resp).await).unwrap();
    let items = json["items"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    for item in items {
        let wav_bytes = BASE64_STD.decode(item["wav_b64"].as_str().unwrap()).unwrap();
        let wav = decode_wav(&wav_bytes).unwrap();
        assert_eq!(wav.sample_rate, 24_000);
        assert!(!wav.samples.is_empty());
    }
}

#[test]
fn engine_selection_parsing() {
    assert_eq!("qwen".parse::<EngineSelection>().unwrap(), EngineSelection::Qwen);
    assert_eq!("omnivoice".parse::<EngineSelection>().unwrap(), EngineSelection::OmniVoice);
    assert_eq!("all".parse::<EngineSelection>().unwrap(), EngineSelection::All);
    assert!("invalid".parse::<EngineSelection>().is_err());
}
