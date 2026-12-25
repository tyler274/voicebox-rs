#![deny(warnings)]

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
use voicebox_core::{
    AudioBuffer, BackendKind, SttEngine, decode_wav, encode_wav_pcm16,
};
use voicebox_server::{
    AppState, BatchConfig, EngineSelection, build_engine_registry, build_router,
};

struct MockSttEngine;

#[async_trait]
impl SttEngine for MockSttEngine {
    async fn transcribe(&self, pcm_16k: &[f32], language: Option<&str>) -> anyhow::Result<String> {
        Ok(format!(
            "transcript:{} samples,lang={}",
            pcm_16k.len(),
            language.unwrap_or("auto")
        ))
    }
}

struct LoopbackServer {
    addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<()>,
    _dir: TempDir,
}

impl LoopbackServer {
    async fn spawn(
        requested_backend: BackendKind,
        selection: EngineSelection,
        with_engines: bool,
    ) -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        let profiles_json = r#"[
            {
                "id": "design-aha",
                "name": "Design · Aha",
                "language": "en",
                "voice_type": "cloned",
                "default_engine": "omnivoice",
                "default_model_size": "base",
                "created_at": "2026-12-20T09:00:00",
                "updated_at": "2026-12-20T09:22:50.667676"
            },
            {
                "id": "qwen-narrator",
                "name": "Qwen Narrator",
                "language": "en",
                "voice_type": "cloned",
                "default_engine": "qwen",
                "default_model_size": "1.7B",
                "created_at": "2026-12-21T10:00:00",
                "updated_at": "2026-12-21T10:00:00.000000"
            }
        ]"#;
        std::fs::write(dir.path().join("profiles.json"), profiles_json).expect("write profiles");

        let (active_backend, engines, default_engine) = if with_engines {
            let wired = build_engine_registry(requested_backend, selection, true);
            (wired.active_backend, wired.engines, wired.default_engine)
        } else {
            (BackendKind::Cpu, HashMap::new(), None)
        };

        let state = AppState::new(
            dir.path(),
            active_backend,
            engines,
            default_engine,
            Some(Arc::new(MockSttEngine)),
            BatchConfig {
                window: Duration::from_millis(5),
                max_batch_size: 4,
                queue_capacity: 16,
            },
        );
        let router = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local_addr");
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    let _ = shutdown_rx.await;
                })
                .await;
        });

        Self {
            addr,
            shutdown_tx: Some(shutdown_tx),
            task,
            _dir: dir,
        }
    }

    async fn send_raw(
        &self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> (u16, HashMap<String, String>, Vec<u8>) {
        let mut stream = TcpStream::connect(self.addr)
            .await
            .expect("connect loopback");
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
            self.addr
        );
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        if !body.is_empty() {
            req.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        req.push_str("\r\n");

        stream
            .write_all(req.as_bytes())
            .await
            .expect("write headers");
        if !body.is_empty() {
            stream.write_all(body).await.expect("write body");
        }
        stream.flush().await.expect("flush");

        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.expect("read response");
        let header_end = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("CRLFCRLF separator");
        let header_text = String::from_utf8_lossy(&resp[..header_end]);
        let mut lines = header_text.split("\r\n");
        let status_line = lines.next().expect("status line");
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .expect("status code")
            .parse()
            .expect("parse status");
        let mut resp_headers = HashMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                resp_headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        (status, resp_headers, resp[header_end + 4..].to_vec())
    }

    async fn get(&self, path: &str) -> (u16, HashMap<String, String>, Vec<u8>) {
        self.send_raw("GET", path, &[], &[]).await
    }

    async fn post_json(&self, path: &str, payload: &Value) -> (u16, HashMap<String, String>, Vec<u8>) {
        let bytes = serde_json::to_vec(payload).expect("serialize json");
        self.send_raw(
            "POST",
            path,
            &[("Content-Type", "application/json")],
            &bytes,
        )
        .await
    }

    async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let _ = self.task.await;
    }
}

fn assert_valid_nonzero_wav(bytes: &[u8], expected_sr: u32, label: &str) {
    assert!(bytes.len() > 44, "{label}: WAV too short ({})", bytes.len());
    assert_eq!(&bytes[0..4], b"RIFF", "{label}: missing RIFF header");
    assert_eq!(&bytes[8..12], b"WAVE", "{label}: missing WAVE header");
    let wav = decode_wav(bytes).expect("decode wav");
    assert_eq!(wav.sample_rate, expected_sr, "{label}: unexpected sample rate");
    assert!(!wav.samples.is_empty(), "{label}: empty PCM samples");
    let max_abs = wav.samples.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(
        max_abs > 0.0,
        "{label}: expected non-zero PCM energy, got max_abs={max_abs}"
    );
}

#[tokio::test]
async fn loopback_health_models_profiles_and_voices_contract() {
    let srv = LoopbackServer::spawn(BackendKind::Cpu, EngineSelection::All, true).await;

    // GET /health
    let (status, headers, body) = srv.get("/health").await;
    assert_eq!(status, 200);
    assert!(headers["content-type"].contains("application/json"));
    let health: Value = serde_json::from_slice(&body).expect("health json");
    assert_eq!(health["status"], "healthy");
    assert_eq!(health["active_backend"], "cpu");
    assert_eq!(health["backend_type"], "cpu");
    assert_eq!(health["gpu_available"], false);
    assert_eq!(health["model_loaded"], true);
    assert_eq!(health["engines"], json!(["omnivoice", "qwen"]));
    assert!(health["scheduler"]["max_batch_size"].as_u64().unwrap() >= 1);

    // GET /models/status
    let (status, _, body) = srv.get("/models/status").await;
    assert_eq!(status, 200);
    let models_json: Value = serde_json::from_slice(&body).expect("models json");
    let names: Vec<&str> = models_json["models"]
        .as_array()
        .expect("models array")
        .iter()
        .map(|m| m["model_name"].as_str().expect("model_name"))
        .collect();
    for expected in ["qwen-tts-1.7B", "qwen-tts-0.6B", "omnivoice", "whisper-base"] {
        assert!(names.contains(&expected), "missing {expected} in {names:?}");
    }

    // GET /profiles
    let (status, _, body) = srv.get("/profiles").await;
    assert_eq!(status, 200);
    let profiles: Value = serde_json::from_slice(&body).expect("profiles json");
    let list = profiles.as_array().expect("profiles array");
    assert_eq!(list.len(), 2);
    assert_eq!(list[0]["id"], "design-aha");
    assert_eq!(list[0]["default_engine"], "omnivoice");
    assert_eq!(list[0]["updated_at"], "2026-12-20T09:22:50.667676");
    assert_eq!(list[1]["id"], "qwen-narrator");
    assert_eq!(list[1]["default_engine"], "qwen");

    // GET /v1/audio/voices
    let (status, _, body) = srv.get("/v1/audio/voices").await;
    assert_eq!(status, 200);
    let voices: Value = serde_json::from_slice(&body).expect("voices json");
    let vlist = voices["voices"].as_array().expect("voices array");
    assert_eq!(vlist.len(), 2);
    assert_eq!(vlist[0]["id"], "design-aha");
    assert_eq!(vlist[0]["voice_id"], "design-aha");
    assert_eq!(vlist[1]["id"], "qwen-narrator");

    srv.shutdown().await;
}

#[tokio::test]
async fn loopback_speech_and_batch_emit_valid_nonzero_24khz_audio() {
    let srv = LoopbackServer::spawn(BackendKind::Cpu, EngineSelection::All, true).await;

    // POST /v1/audio/speech across all supported engines/aliases.
    for (model, voice) in [
        ("qwen-tts-1.7B", "qwen-narrator"),
        ("qwen-tts-0.6B", "qwen-narrator"),
        ("omnivoice", "design-aha"),
        ("tts-1", "design-aha"),
    ] {
        let (status, headers, bytes) = srv
            .post_json(
                "/v1/audio/speech",
                &json!({
                    "model": model,
                    "voice": voice,
                    "input": "A calm sentence rendered over loopback HTTP.",
                    "language": "en",
                    "response_format": "wav"
                }),
            )
            .await;
        assert_eq!(status, 200, "model={model} voice={voice}");
        assert_eq!(headers["content-type"], "audio/wav");
        assert_valid_nonzero_wav(&bytes, 24_000, model);
    }

    // Raw 16-bit PCM response_format.
    let (status, headers, pcm_bytes) = srv
        .post_json(
            "/v1/audio/speech",
            &json!({
                "model": "qwen-tts-1.7B",
                "voice": "qwen-narrator",
                "input": "Raw PCM stream check.",
                "response_format": "pcm"
            }),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(headers["content-type"], "audio/pcm");
    assert!(!pcm_bytes.is_empty());
    assert_eq!(pcm_bytes.len() % 2, 0);
    assert!(
        pcm_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .any(|c| i16::from_le_bytes(*c) != 0),
        "expected non-zero PCM samples"
    );

    // POST /v1/audio/speech/batch.
    let (status, _, body) = srv
        .post_json(
            "/v1/audio/speech/batch",
            &json!({
                "items": [
                    { "model": "qwen-tts-1.7B", "voice": "qwen-narrator", "input": "Line one." },
                    { "model": "omnivoice", "voice": "design-aha", "text": "Line two." }
                ]
            }),
        )
        .await;
    assert_eq!(status, 200);
    let batch_json: Value = serde_json::from_slice(&body).expect("batch json");
    let items = batch_json["items"].as_array().expect("items array");
    assert_eq!(items.len(), 2);
    for (idx, item) in items.iter().enumerate() {
        assert_eq!(item["sample_rate"], 24_000);
        assert!(item["duration_secs"].as_f64().unwrap() > 0.0);
        let wav_bytes = BASE64_STD
            .decode(item["wav_b64"].as_str().expect("wav_b64"))
            .expect("decode b64");
        assert_valid_nonzero_wav(&wav_bytes, 24_000, &format!("batch[{idx}]"));
    }

    srv.shutdown().await;
}

#[tokio::test]
async fn loopback_transcriptions_and_engine_selection_modes() {
    // Verify engine selection filters registered engines cleanly.
    let qwen_srv = LoopbackServer::spawn(BackendKind::Cpu, EngineSelection::Qwen, true).await;
    let (status, _, body) = qwen_srv.get("/health").await;
    assert_eq!(status, 200);
    let health: Value = serde_json::from_slice(&body).expect("health");
    assert_eq!(health["engines"], json!(["qwen"]));
    qwen_srv.shutdown().await;

    let omni_srv = LoopbackServer::spawn(BackendKind::Cuda, EngineSelection::OmniVoice, true).await;
    let (status, _, body) = omni_srv.get("/health").await;
    assert_eq!(status, 200);
    let health: Value = serde_json::from_slice(&body).expect("health");
    assert_eq!(health["engines"], json!(["omnivoice"]));
    // In CPU-only test builds, requesting CUDA falls back cleanly to cpu.
    assert!(
        health["active_backend"] == "cpu" || health["active_backend"] == "cuda",
        "unexpected active_backend: {}",
        health["active_backend"]
    );

    // Multipart WAV transcription upload (24 kHz -> 16 kHz resampling).
    let buf = AudioBuffer::new(vec![0.25f32; 2400], 24_000);
    let wav_bytes = encode_wav_pcm16(&buf).expect("encode wav");
    let boundary = "VOICEBOXCALIBRETEST";
    let mut mp = Vec::new();
    mp.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n\
             Content-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    mp.extend_from_slice(&wav_bytes);
    mp.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let ct = format!("multipart/form-data; boundary={boundary}");
    let (status, _, body) = omni_srv
        .send_raw(
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &ct)],
            &mp,
        )
        .await;
    assert_eq!(status, 200);
    let json: Value = serde_json::from_slice(&body).expect("transcription json");
    let text = json["text"].as_str().expect("text");
    assert!(text.contains("1600 samples"), "unexpected transcript: {text}");
    assert!(text.contains("lang=en"), "unexpected transcript: {text}");

    omni_srv.shutdown().await;
}

#[tokio::test]
async fn loopback_error_responses_and_unknown_profile_contract() {
    let srv = LoopbackServer::spawn(BackendKind::Cpu, EngineSelection::All, true).await;

    // Empty input -> 400 OpenAI error payload.
    let (status, _, body) = srv
        .post_json(
            "/v1/audio/speech",
            &json!({ "model": "qwen-tts-1.7B", "voice": "qwen-narrator", "input": "   " }),
        )
        .await;
    assert_eq!(status, 400);
    let err: Value = serde_json::from_slice(&body).expect("error json");
    assert_eq!(err["error"]["type"], "invalid_request_error");
    assert_eq!(err["error"]["param"], "input");

    // Unsupported response_format -> 400.
    let (status, _, body) = srv
        .post_json(
            "/v1/audio/speech",
            &json!({ "model": "qwen-tts-1.7B", "voice": "qwen-narrator", "input": "Hi", "response_format": "ogg" }),
        )
        .await;
    assert_eq!(status, 400);
    let err: Value = serde_json::from_slice(&body).expect("error json");
    assert_eq!(err["error"]["param"], "response_format");

    // Empty batch -> 400.
    let (status, _, body) = srv
        .post_json("/v1/audio/speech/batch", &json!({ "items": [] }))
        .await;
    assert_eq!(status, 400);
    let err: Value = serde_json::from_slice(&body).expect("error json");
    assert_eq!(err["error"]["param"], "items");

    // Batch with blank input -> 400.
    let (status, _, _) = srv
        .post_json(
            "/v1/audio/speech/batch",
            &json!({ "items": [{ "model": "qwen-tts-1.7B", "voice": "qwen-narrator", "input": "" }] }),
        )
        .await;
    assert_eq!(status, 400);

    // Transcription missing file -> 400.
    let boundary = "EMPTYMP";
    let empty_mp = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n--{boundary}--\r\n"
    );
    let ct = format!("multipart/form-data; boundary={boundary}");
    let (status, _, body) = srv
        .send_raw(
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &ct)],
            empty_mp.as_bytes(),
        )
        .await;
    assert_eq!(status, 400);
    let err: Value = serde_json::from_slice(&body).expect("error json");
    assert_eq!(err["error"]["param"], "file");

    // Transcription with invalid WAV bytes -> 400.
    let bad_mp = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"bad.wav\"\r\nContent-Type: audio/wav\r\n\r\nnot-a-wav\r\n--{boundary}--\r\n"
    );
    let (status, _, body) = srv
        .send_raw(
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &ct)],
            bad_mp.as_bytes(),
        )
        .await;
    assert_eq!(status, 400);
    let err: Value = serde_json::from_slice(&body).expect("error json");
    assert_eq!(err["error"]["param"], "file");

    // Unknown profile currently falls back to default engine cleanly (returns valid 24 kHz WAV).
    let (status, headers, bytes) = srv
        .post_json(
            "/v1/audio/speech",
            &json!({
                "model": "tts-1",
                "voice": "profile-does-not-exist",
                "input": "Fallback check.",
                "response_format": "wav"
            }),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(headers["content-type"], "audio/wav");
    assert_valid_nonzero_wav(&bytes, 24_000, "unknown-profile-fallback");

    // Confirm unimplemented legacy generate route returns 404 and profile validation/404s hold.
    let (status, _, _) = srv
        .post_json("/generate", &json!({ "text": "hi" }))
        .await;
    assert_eq!(status, 404);
    let (status, _, _) = srv
        .post_json("/profiles", &json!({ "name": "   " }))
        .await;
    assert_eq!(status, 400);
    let (status, _, _) = srv.get("/profiles/does-not-exist").await;
    assert_eq!(status, 404);
    let (status, _, _) = srv
        .send_raw("DELETE", "/profiles/does-not-exist", &[], &[])
        .await;
    assert_eq!(status, 404);

    srv.shutdown().await;

    // Server with zero registered TTS engines returns 503 Service Unavailable.
    let empty_srv = LoopbackServer::spawn(BackendKind::Cpu, EngineSelection::All, false).await;
    let (status, _, body) = empty_srv
        .post_json(
            "/v1/audio/speech",
            &json!({ "model": "qwen-tts-1.7B", "voice": "qwen-narrator", "input": "No engine." }),
        )
        .await;
    assert_eq!(status, 503);
    let err: Value = serde_json::from_slice(&body).expect("error json");
    assert_eq!(err["error"]["type"], "server_error");
    empty_srv.shutdown().await;
}

#[tokio::test]
async fn loopback_profile_crud_lifecycle() {
    let srv = LoopbackServer::spawn(BackendKind::Cpu, EngineSelection::All, true).await;

    // Blank name -> 400 Bad Request.
    let (status, _, body) = srv
        .post_json("/profiles", &json!({ "name": "   " }))
        .await;
    assert_eq!(status, 400);
    let err: Value = serde_json::from_slice(&body).expect("error json");
    assert_eq!(err["error"]["type"], "invalid_request_error");
    assert_eq!(err["error"]["param"], "name");

    // Create profile -> 201 Created.
    let (status, _, body) = srv
        .post_json(
            "/profiles",
            &json!({
                "name": "Calibre Test Voice",
                "description": "Integration test profile",
                "language": "en",
                "voice_type": "cloned",
                "default_engine": "omnivoice"
            }),
        )
        .await;
    assert_eq!(status, 201);
    let created: Value = serde_json::from_slice(&body).expect("created profile json");
    let id = created["id"].as_str().expect("profile id").to_string();
    assert_eq!(created["name"], "Calibre Test Voice");
    assert_eq!(created["description"], "Integration test profile");
    assert_eq!(created["language"], "en");
    assert_eq!(created["voice_type"], "cloned");
    assert_eq!(created["default_engine"], "omnivoice");
    assert_eq!(created["sample_count"], 0);

    // GET /profiles/{id} -> 200 OK.
    let (status, _, body) = srv.get(&format!("/profiles/{id}")).await;
    assert_eq!(status, 200);
    let fetched: Value = serde_json::from_slice(&body).expect("fetched profile json");
    assert_eq!(fetched["id"], id);
    assert_eq!(fetched["name"], "Calibre Test Voice");

    // GET /profiles includes the created profile alongside seeded entries.
    let (status, _, body) = srv.get("/profiles").await;
    assert_eq!(status, 200);
    let list: Value = serde_json::from_slice(&body).expect("profiles list json");
    let arr = list.as_array().expect("profiles array");
    assert_eq!(arr.len(), 3);
    assert!(arr.iter().any(|p| p["id"] == id));

    // Invalid WAV sample via JSON -> 400 Bad Request.
    let (status, _, _) = srv
        .post_json(
            &format!("/profiles/{id}/samples"),
            &json!({
                "audio_base64": BASE64_STD.encode(b"not-a-wav"),
                "reference_text": "bad"
            }),
        )
        .await;
    assert_eq!(status, 400);

    // Valid WAV sample via JSON base64 -> 201 Created.
    let wav_bytes = encode_wav_pcm16(&AudioBuffer::new(vec![0.15f32; 480], 24_000))
        .expect("encode sample wav");
    let (status, _, body) = srv
        .post_json(
            &format!("/profiles/{id}/samples"),
            &json!({
                "audio_base64": BASE64_STD.encode(&wav_bytes),
                "reference_text": "First reference sentence."
            }),
        )
        .await;
    assert_eq!(status, 201);
    let sample1: Value = serde_json::from_slice(&body).expect("sample1 json");
    assert_eq!(sample1["profile_id"], id);
    assert_eq!(sample1["reference_text"], "First reference sentence.");
    let rel1 = sample1["audio_path"].as_str().expect("sample1 audio_path");
    assert!(srv._dir.path().join(rel1).is_file());

    // Valid WAV sample via multipart ('audio' field) -> 201 Created.
    let boundary = "VOICEBOXSAMPLEMP";
    let mut mp = Vec::new();
    mp.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"reference_text\"\r\n\r\nSecond reference sentence.\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"ref.wav\"\r\n\
             Content-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    mp.extend_from_slice(&wav_bytes);
    mp.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let ct = format!("multipart/form-data; boundary={boundary}");
    let (status, _, body) = srv
        .send_raw(
            "POST",
            &format!("/profiles/{id}/samples"),
            &[("Content-Type", &ct)],
            &mp,
        )
        .await;
    assert_eq!(status, 201);
    let sample2: Value = serde_json::from_slice(&body).expect("sample2 json");
    assert_eq!(sample2["reference_text"], "Second reference sentence.");
    let rel2 = sample2["audio_path"].as_str().expect("sample2 audio_path");
    assert!(srv._dir.path().join(rel2).is_file());

    // Invalid WAV sample via multipart -> 400 Bad Request.
    let bad_mp = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"bad.wav\"\r\nContent-Type: audio/wav\r\n\r\nnot-a-wav\r\n--{boundary}--\r\n"
    );
    let (status, _, _) = srv
        .send_raw(
            "POST",
            &format!("/profiles/{id}/samples"),
            &[("Content-Type", &ct)],
            bad_mp.as_bytes(),
        )
        .await;
    assert_eq!(status, 400);

    // Valid WAV sample for unknown profile -> 404 Not Found.
    let (status, _, _) = srv
        .post_json(
            "/profiles/unknown-profile/samples",
            &json!({
                "audio_base64": BASE64_STD.encode(&wav_bytes),
                "reference_text": "orphan"
            }),
        )
        .await;
    assert_eq!(status, 404);

    // GET /profiles/{id} reflects both samples.
    let (status, _, body) = srv.get(&format!("/profiles/{id}")).await;
    assert_eq!(status, 200);
    let updated: Value = serde_json::from_slice(&body).expect("updated profile json");
    assert_eq!(updated["sample_count"], 2);
    assert_eq!(updated["samples"].as_array().expect("samples").len(), 2);

    // POST /v1/audio/speech using the newly created profile -> valid 24 kHz WAV.
    let (status, headers, bytes) = srv
        .post_json(
            "/v1/audio/speech",
            &json!({
                "model": "tts-1",
                "voice": id,
                "input": "Synthesizing with a newly created profile.",
                "response_format": "wav"
            }),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(headers["content-type"], "audio/wav");
    assert_valid_nonzero_wav(&bytes, 24_000, "created-profile-speech");

    // DELETE /profiles/{id} -> 200 OK { deleted: true, id }.
    let (status, _, body) = srv
        .send_raw("DELETE", &format!("/profiles/{id}"), &[], &[])
        .await;
    assert_eq!(status, 200);
    let deleted: Value = serde_json::from_slice(&body).expect("delete json");
    assert_eq!(deleted, json!({ "deleted": true, "id": id }));
    assert!(!srv._dir.path().join("profiles").join(&id).exists());

    // Repeat GET and DELETE -> 404 Not Found.
    let (status, _, _) = srv.get(&format!("/profiles/{id}")).await;
    assert_eq!(status, 404);
    let (status, _, _) = srv
        .send_raw("DELETE", &format!("/profiles/{id}"), &[], &[])
        .await;
    assert_eq!(status, 404);

    // GET /profiles is back to the original 2 entries.
    let (status, _, body) = srv.get("/profiles").await;
    assert_eq!(status, 200);
    let list: Value = serde_json::from_slice(&body).expect("profiles list after delete");
    assert_eq!(list.as_array().expect("profiles array").len(), 2);

    srv.shutdown().await;
}
