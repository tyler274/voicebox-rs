use std::path::Path;

use voicebox_core::{
    decode_wav, encode_wav_pcm16, list_model_statuses, resample_linear, run_parity_suite,
    AudioBuffer, BackendKind, ComputeBackend, CpuBackend, ProfileStore, DEFAULT_TOL_BF16,
    DEFAULT_TOL_F32,
};

#[test]
fn backend_kind_roundtrip() {
    for (s, expected) in [
        ("cpu", BackendKind::Cpu),
        ("cuda", BackendKind::Cuda),
        ("wgpu", BackendKind::Wgpu),
        ("cudarc", BackendKind::Cudarc),
        ("cutile", BackendKind::CuTile),
        ("cu_tile", BackendKind::CuTile),
        ("cuda-oxide", BackendKind::CudaOxide),
        ("cudaoxide", BackendKind::CudaOxide),
        ("cuda_oxide", BackendKind::CudaOxide),
        ("vulkan", BackendKind::Wgpu),
        ("nvrtc", BackendKind::Cudarc),
    ] {
        let parsed: BackendKind = s.parse().unwrap();
        assert_eq!(parsed, expected);
    }
    assert_eq!(BackendKind::CuTile.as_str(), "cutile");
    assert_eq!(BackendKind::CudaOxide.as_str(), "cuda-oxide");
    assert!(BackendKind::CuTile.is_gpu());
    assert!(BackendKind::CudaOxide.is_gpu());
    assert!("bogus".parse::<BackendKind>().is_err());
}

#[test]
fn cpu_backend_self_test_passes() {
    let cpu = CpuBackend::new();
    let reports = run_parity_suite(&cpu, DEFAULT_TOL_F32, DEFAULT_TOL_BF16).unwrap();
    assert_eq!(reports.len(), 8);
    for r in &reports {
        assert!(r.passed, "op {} failed: {:?}", r.op, r);
        assert_eq!(r.max_abs_diff, 0.0);
    }
}

#[test]
fn cpu_ops_match_analytic_values() {
    let cpu = CpuBackend::new();

    // matmul 2x2
    let mm = cpu
        .matmul_f32(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0], 2, 2, 2)
        .unwrap();
    assert_eq!(mm, vec![19.0, 22.0, 43.0, 50.0]);

    // rms_norm on [3.0, 4.0] => rms = sqrt(12.5)
    let rn = cpu.rms_norm(&[3.0, 4.0], &[1.0, 1.0], 1, 2, 0.0).unwrap();
    let rms = (12.5f32).sqrt();
    assert!((rn[0] - 3.0 / rms).abs() < 1e-5);
    assert!((rn[1] - 4.0 / rms).abs() < 1e-5);

    // softmax sums to 1
    let sm = cpu.softmax(&[1.0, 2.0, 3.0], 1, 3).unwrap();
    let sum: f32 = sm.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6);
    assert!(sm[2] > sm[1] && sm[1] > sm[0]);

    // rope at pos=0 is identity
    let x = vec![0.3, -0.7, 1.2, 0.5];
    let r0 = cpu.rope(&x, 1, 1, 4, 0, 10000.0).unwrap();
    for (a, b) in x.iter().zip(r0.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    // conv1d identity kernel
    let cx = vec![1.0, 2.0, 3.0, 4.0];
    let cw = vec![0.0, 1.0, 0.0];
    let out = cpu
        .conv1d(&cx, &cw, Some(&[0.5]), 1, 1, 4, 3, 1, 1, 1, 1)
        .unwrap();
    assert_eq!(out, vec![1.5, 2.5, 3.5, 4.5]);
}

#[test]
fn wav_encode_decode_and_resample() {
    let samples: Vec<f32> = (0..2400)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24000.0).sin() * 0.5)
        .collect();
    let buf = AudioBuffer::new(samples.clone(), 24000);
    let wav = encode_wav_pcm16(&buf).unwrap();
    let decoded = decode_wav(&wav).unwrap();
    assert_eq!(decoded.sample_rate, 24000);
    assert_eq!(decoded.samples.len(), samples.len());
    let max_err = samples
        .iter()
        .zip(decoded.samples.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-3, "max wav roundtrip err: {max_err}");

    let r16 = resample_linear(&decoded.samples, 24000, 16000);
    assert_eq!(r16.len(), 1600);
}

#[test]
fn profile_store_json_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let json = r#"[
        {
            "id": "p-1",
            "name": "Test Narrator",
            "language": "en",
            "voice_type": "cloned",
            "default_engine": "qwen",
            "default_model_size": "1.7B",
            "created_at": "2026-12-20T09:00:00",
            "updated_at": "2026-12-20T09:05:00"
        }
    ]"#;
    std::fs::write(dir.path().join("profiles.json"), json).unwrap();
    let store = ProfileStore::new(dir.path());
    let profiles = store.list_profiles().unwrap();
    assert_eq!(profiles.len(), 1);
    assert_eq!(profiles[0].id, "p-1");
    assert!(store.find_profile("test narrator").unwrap().is_some());
}

#[tokio::test]
async fn profile_store_reads_sqlite_wal_schema() {
    use sea_orm::sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions};
    use sea_orm::{ActiveModelTrait, ActiveValue::Set, ConnectionTrait, SqlxSqliteConnector};
    use voicebox_core::entities;

    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("voicebox.db");
    let opts = SqliteConnectOptions::new()
        .filename(&db_path)
        .create_if_missing(true);
    let pool = SqlitePoolOptions::new()
        .max_connections(1)
        .connect_with(opts)
        .await
        .unwrap();
    let db = SqlxSqliteConnector::from_sqlx_sqlite_pool(pool);
    db.execute_unprepared(
        "PRAGMA journal_mode=WAL;
         CREATE TABLE profiles (
             id VARCHAR NOT NULL PRIMARY KEY,
             name VARCHAR NOT NULL UNIQUE,
             description TEXT,
             language VARCHAR,
             avatar_path VARCHAR,
             effects_chain TEXT,
             voice_type VARCHAR,
             preset_engine VARCHAR,
             preset_voice_id VARCHAR,
             design_prompt TEXT,
             default_engine VARCHAR,
             default_model_size VARCHAR,
             personality TEXT,
             dub_project_id VARCHAR,
             created_at DATETIME,
             updated_at DATETIME
         );
         CREATE TABLE profile_samples (
             id VARCHAR NOT NULL PRIMARY KEY,
             profile_id VARCHAR NOT NULL,
             audio_path VARCHAR NOT NULL,
             reference_text TEXT NOT NULL
         );
         CREATE TABLE generations (
             id VARCHAR NOT NULL PRIMARY KEY,
             profile_id VARCHAR NOT NULL
         );",
    )
    .await
    .unwrap();

    entities::profile::ActiveModel {
        id: Set("abc".to_string()),
        name: Set("Sample".to_string()),
        description: Set(None),
        language: Set(Some("en".to_string())),
        avatar_path: Set(None),
        voice_type: Set(Some("cloned".to_string())),
        preset_engine: Set(None),
        preset_voice_id: Set(None),
        design_prompt: Set(None),
        default_engine: Set(Some("qwen".to_string())),
        default_model_size: Set(Some("1.7B".to_string())),
        personality: Set(None),
        dub_project_id: Set(None),
        created_at: Set(Some("2026-12-20 09:22:43.424082".to_string())),
        updated_at: Set(Some("2026-12-20 09:22:50.667676".to_string())),
    }
    .insert(&db)
    .await
    .unwrap();

    entities::profile_sample::ActiveModel {
        id: Set("s1".to_string()),
        profile_id: Set("abc".to_string()),
        audio_path: Set("profiles/abc/s1.wav".to_string()),
        reference_text: Set("hello world".to_string()),
    }
    .insert(&db)
    .await
    .unwrap();

    entities::generation::ActiveModel {
        id: Set("g1".to_string()),
        profile_id: Set("abc".to_string()),
    }
    .insert(&db)
    .await
    .unwrap();

    db.close().await.unwrap();

    let store = ProfileStore::new(dir.path());
    let profiles = store.list_profiles_async().await.unwrap();
    assert_eq!(profiles.len(), 1);
    assert_eq!(profiles[0].updated_at, "2026-12-20T09:22:50.667676");
    assert_eq!(profiles[0].sample_count, 1);
    assert_eq!(profiles[0].generation_count, 1);
    assert_eq!(profiles[0].samples[0].reference_text, "hello world");
}

#[test]
fn profile_store_reads_real_voicebox_db_if_present() {
    let real_dir = Path::new("/home/luluco/.local/share/calibre-voicebox/narrator/data");
    if !real_dir.join("voicebox.db").is_file() {
        return;
    }
    let store = ProfileStore::new(real_dir);
    let profiles = store.list_profiles().unwrap();
    assert!(!profiles.is_empty(), "expected at least one real profile");
    assert!(profiles.iter().any(|p| p.name.contains("Aha")));
    let statuses = list_model_statuses(&[], &["qwen", "omnivoice", "whisper"]);
    assert!(statuses.iter().any(|m| m.model_name == "qwen-tts-1.7B"));
    assert!(statuses.iter().any(|m| m.model_name == "whisper-base"));
}
