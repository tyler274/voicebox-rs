//! Differential numerical parity tests comparing CPU vs WGPU vs `cudarc`
//! (and Candle-CUDA when compiled with `--features cuda`), plus offline engine
//! contract tests for `OmniVoice` and `Qwen3-TTS`.

use std::sync::Arc;

use voicebox_core::parity::{deterministic_f32, max_abs_diff, run_parity_suite};
use voicebox_core::{
    bf16, ComputeBackend, CpuBackend, SpeechRequest, TtsEngine, DEFAULT_TOL_BF16, DEFAULT_TOL_F32,
};
use voicebox_engines::{
    probe_available_backends, OmniVoiceConfig, OmniVoiceEngine, OmniVoiceGenerationConfig,
    OmniVoiceModel, QwenTtsConfig, QwenTtsEngine, QwenTtsModel, QwenTtsSnapshotInfo,
    QwenTtsVariant,
};

#[test]
fn parity_suite_all_available_backends() {
    let backends = probe_available_backends();
    assert!(!backends.is_empty(), "CPU backend must always be available");

    for backend in &backends {
        let info = backend.device_info();
        println!(
            "=== Parity: {} ({}) ===",
            info.kind,
            info.name
        );
        let reports = run_parity_suite(backend.as_ref(), DEFAULT_TOL_F32, DEFAULT_TOL_BF16)
            .unwrap_or_else(|e| panic!("parity suite failed on {}: {e:#}", info.kind));
        for r in &reports {
            println!(
                "  {:<24} max_abs={:.3e} mean_abs={:.3e} tol={:.1e} [{}]",
                r.op,
                r.max_abs_diff,
                r.mean_abs_diff,
                r.tolerance,
                if r.passed { "PASS" } else { "FAIL" }
            );
            assert!(
                r.passed,
                "backend {} op {} exceeded tolerance: max_abs_diff={:.3e} > {:.3e}",
                r.backend, r.op, r.max_abs_diff, r.tolerance
            );
        }
    }
}

#[test]
fn parity_stress_odd_shapes_and_variants() {
    let cpu = CpuBackend::new();
    let backends = probe_available_backends();

    // Non-multiple-of-16 matmul
    let (m, k, n) = (17, 35, 29);
    let a = deterministic_f32(m * k, 101, 0.4);
    let b = deterministic_f32(k * n, 102, 0.4);
    let ref_mm = cpu.matmul_f32(&a, &b, m, k, n).unwrap();

    // Odd bf16 matmul
    let a_bf: Vec<bf16> = a.iter().map(|&v| bf16::from_f32(v)).collect();
    let b_bf: Vec<bf16> = b.iter().map(|&v| bf16::from_f32(v)).collect();
    let ref_bf: Vec<f32> = cpu
        .matmul_bf16(&a_bf, &b_bf, m, k, n)
        .unwrap()
        .into_iter()
        .map(bf16::to_f32)
        .collect();

    // Non-causal SDPA (used by OmniVoice bidirectional backbone)
    let (batch, heads, ql, kvl, hd) = (2, 3, 7, 11, 24);
    let q = deterministic_f32(batch * heads * ql * hd, 103, 0.6);
    let kt = deterministic_f32(batch * heads * kvl * hd, 104, 0.6);
    let v = deterministic_f32(batch * heads * kvl * hd, 105, 0.6);
    let ref_sdpa_nc = cpu
        .sdpa(&q, &kt, &v, batch, heads, ql, kvl, hd, false)
        .unwrap();

    // Dilated grouped conv1d without bias
    let (ic, oc, sl, ks, st, pad, dil, g) = (8, 16, 40, 3, 1, 2, 2, 4);
    let cx = deterministic_f32(ic * sl, 106, 0.8);
    let cw = deterministic_f32(oc * (ic / g) * ks, 107, 0.5);
    let ref_conv = cpu
        .conv1d(&cx, &cw, None, ic, oc, sl, ks, st, pad, dil, g)
        .unwrap();

    for backend in &backends {
        let kind = backend.kind();

        let got_mm = backend.matmul_f32(&a, &b, m, k, n).unwrap();
        let d_mm = max_abs_diff(&ref_mm, &got_mm);
        assert!(d_mm <= DEFAULT_TOL_F32, "{kind} odd matmul_f32 diff {d_mm:.3e}");

        let got_bf: Vec<f32> = backend
            .matmul_bf16(&a_bf, &b_bf, m, k, n)
            .unwrap()
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let d_bf = max_abs_diff(&ref_bf, &got_bf);
        assert!(d_bf <= DEFAULT_TOL_BF16, "{kind} odd matmul_bf16 diff {d_bf:.3e}");

        let got_nc = backend
            .sdpa(&q, &kt, &v, batch, heads, ql, kvl, hd, false)
            .unwrap();
        let d_nc = max_abs_diff(&ref_sdpa_nc, &got_nc);
        assert!(d_nc <= DEFAULT_TOL_F32, "{kind} non-causal sdpa diff {d_nc:.3e}");

        let got_conv = backend
            .conv1d(&cx, &cw, None, ic, oc, sl, ks, st, pad, dil, g)
            .unwrap();
        let d_conv = max_abs_diff(&ref_conv, &got_conv);
        assert!(d_conv <= DEFAULT_TOL_F32, "{kind} dilated grouped conv1d diff {d_conv:.3e}");
    }
}

#[cfg(feature = "cudarc")]
#[test]
fn cudarc_fused_rmsnorm_rope_parity() {
    let cpu = CpuBackend::new();
    let cuda = voicebox_engines::CudarcBackend::new(0).expect("cudarc init failed");
    let (seq_len, heads, head_dim) = (10, 8, 64);
    let x = deterministic_f32(seq_len * heads * head_dim, 201, 1.2);
    let w = deterministic_f32(head_dim, 202, 0.9);
    let eps = 1e-6;
    let theta = 10_000.0;
    let pos_offset = 7;

    let norm_ref = cpu
        .rms_norm(&x, &w, seq_len * heads, head_dim, eps)
        .unwrap();
    let ref_out = cpu
        .rope(&norm_ref, seq_len, heads, head_dim, pos_offset, theta)
        .unwrap();
    let got_out = cuda
        .rms_norm_rope_fused(&x, &w, seq_len, heads, head_dim, pos_offset, theta, eps)
        .unwrap();
    let diff = max_abs_diff(&ref_out, &got_out);
    println!("cudarc rms_norm_rope_fused max_abs_diff = {diff:.3e}");
    assert!(diff <= DEFAULT_TOL_F32, "fused RMSNorm+RoPE diff {diff:.3e}");
}

#[tokio::test]
async fn omnivoice_synthetic_and_missing_weights() {
    let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
    let cfg = OmniVoiceConfig::tiny_test();
    let model = OmniVoiceModel::synthetic(cfg.clone(), 7);
    let gen_cfg = OmniVoiceGenerationConfig {
        num_step: 4,
        guidance_scale: 1.5,
        position_temperature: 0.0,
        class_temperature: 0.0,
        ..Default::default()
    };
    let engine = OmniVoiceEngine::from_model(cpu.clone(), model, gen_cfg);
    let reqs = vec![
        SpeechRequest {
            text: "Hello.".into(),
            voice: "test".into(),
            model: "omnivoice".into(),
            language: "en".into(),
            instruct: None,
            seed: Some(123),
            speed: Some(1.0),
        },
        SpeechRequest {
            text: "Hi!".into(),
            voice: "test".into(),
            model: "omnivoice".into(),
            language: "en".into(),
            instruct: None,
            seed: Some(123),
            speed: Some(1.0),
        },
    ];
    let audio = engine.synthesize_batch(&reqs).await.unwrap();
    assert_eq!(audio.len(), 2);
    for buf in &audio {
        assert_eq!(buf.sample_rate, 24_000);
        assert!(!buf.is_empty());
        assert!(buf.samples.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    }

    // Missing weights returns structured error cleanly (no panic)
    let err = OmniVoiceEngine::from_cache(cpu);
    if let Err(e) = err {
        let msg = format!("{e:#}");
        assert!(msg.contains("omnivoice"), "unexpected error: {msg}");
    }
}

#[tokio::test]
async fn qwen_tts_kv_cache_equivalence_and_missing_weights() {
    let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
    let cfg = QwenTtsConfig::tiny_test();
    let model = QwenTtsModel::synthetic(cfg.clone(), 99);

    // KV-cache equivalence: full forward over 5 tokens vs prefill(3) + step(1) + step(1)
    let seq_len = 5;
    let emb = deterministic_f32(seq_len * cfg.hidden_size, 301, 0.5);
    let full = model.forward_talker(cpu.as_ref(), &emb, seq_len, None).unwrap();

    let mut cache = voicebox_engines::engines::qwen_tts::TalkerKvCache::new(cfg.num_hidden_layers);
    let h_pre = model
        .forward_talker(cpu.as_ref(), &emb[..3 * cfg.hidden_size], 3, Some(&mut cache))
        .unwrap();
    let h_3 = model
        .forward_talker(
            cpu.as_ref(),
            &emb[3 * cfg.hidden_size..4 * cfg.hidden_size],
            1,
            Some(&mut cache),
        )
        .unwrap();
    let h_4 = model
        .forward_talker(
            cpu.as_ref(),
            &emb[4 * cfg.hidden_size..5 * cfg.hidden_size],
            1,
            Some(&mut cache),
        )
        .unwrap();
    let mut cached = Vec::with_capacity(full.len());
    cached.extend_from_slice(&h_pre);
    cached.extend_from_slice(&h_3);
    cached.extend_from_slice(&h_4);
    let diff = max_abs_diff(&full, &cached);
    println!("qwen_tts KV-cache equivalence max_abs_diff = {diff:.3e}");
    assert!(diff <= 1e-4, "KV-cache mismatch: {diff:.3e}");

    // End-to-end synthetic synthesis
    let engine = QwenTtsEngine::from_model(QwenTtsVariant::Base1_7B, cpu.clone(), model);
    let out = engine
        .synthesize_batch(&[SpeechRequest {
            text: "Testing Qwen3-TTS.".into(),
            voice: "test".into(),
            model: "qwen-tts-1.7B".into(),
            language: "en".into(),
            instruct: None,
            seed: Some(7),
            speed: Some(1.0),
        }])
        .await
        .unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].sample_rate, 24_000);
    assert!(!out[0].is_empty());
    assert!(out[0].samples.iter().all(|v| v.is_finite() && v.abs() <= 1.0));

    // Uncached 0.6B variant returns clear structured error
    let err_06b = QwenTtsEngine::from_cache(QwenTtsVariant::Base0_6B, cpu.clone());
    if let Err(e) = err_06b {
        let msg = format!("{e:#}");
        assert!(msg.contains("qwen-tts-0.6B"), "unexpected error: {msg}");
    }

    // If Qwen3-TTS-12Hz-1.7B-Base is cached locally, verify real safetensors headers parse
    if let Some(dir) = voicebox_core::models::find_hf_snapshot(voicebox_engines::QWEN_TTS_1_7B_REPO)
    {
        let info = QwenTtsSnapshotInfo::inspect(&dir).expect("cached 1.7B snapshot inspect failed");
        println!(
            "Verified cached Qwen3-TTS 1.7B snapshot: {} talker, {} code_predictor, {} decoder tensors",
            info.talker_tensor_count, info.code_predictor_tensor_count, info.decoder_tensor_count
        );
        assert_eq!(info.config.num_hidden_layers, 28);
        assert_eq!(info.config.num_code_groups, 16);
        assert!(info.talker_tensor_count > 300);
        assert!(info.code_predictor_tensor_count > 70);
        assert!(info.decoder_tensor_count > 100);
    }
}

#[tokio::test]
async fn fixture_modes_emit_valid_24khz_pcm() {
    let cpu: Arc<dyn ComputeBackend> = Arc::new(CpuBackend::new());
    let req = vec![SpeechRequest {
        text: "Fixture check.".into(),
        voice: "default".into(),
        model: "qwen-tts-1.7B".into(),
        language: "en".into(),
        instruct: None,
        seed: Some(42),
        speed: Some(1.0),
    }];
    let q_out = QwenTtsEngine::fixture(QwenTtsVariant::Base1_7B, cpu.clone())
        .synthesize_batch(&req)
        .await
        .unwrap();
    let o_out = OmniVoiceEngine::fixture(cpu)
        .synthesize_batch(&req)
        .await
        .unwrap();
    for out in [&q_out[0], &o_out[0]] {
        assert_eq!(out.sample_rate, 24_000);
        assert!(out.samples.len() >= 8_000);
        let rms = (out.samples.iter().map(|v| v * v).sum::<f32>() / out.samples.len() as f32).sqrt();
        assert!(rms > 0.05 && rms < 0.5, "unexpected fixture RMS: {rms}");
        assert!(out.samples.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    }
}

#[test]
#[ignore = "loads real cached Qwen3-TTS 1.7B weights (~3.4 GB) and runs end-to-end synthesis"]
fn qwen_tts_real_1_7b_smoke() {
    let dir = voicebox_core::models::find_hf_snapshot(voicebox_engines::QWEN_TTS_1_7B_REPO)
        .expect("Qwen3-TTS-12Hz-1.7B-Base snapshot not cached in HF hub");
    let use_cuda = cfg!(feature = "cuda");
    let t0 = std::time::Instant::now();
    let model = voicebox_engines::Qwen3TtsReal::load(&dir, use_cuda)
        .expect("failed to load real Qwen3-TTS 1.7B weights");
    let load_s = t0.elapsed().as_secs_f64();

    let t1 = std::time::Instant::now();
    let (pcm, sr) = model
        .synthesize("Hello from Voicebox Rust on RTX 4090.", 24, 42)
        .expect("real Qwen3-TTS 1.7B synthesis failed");
    let synth_s = t1.elapsed().as_secs_f64();
    let dur_s = pcm.len() as f64 / sr as f64;
    let rms = (pcm.iter().map(|v| v * v).sum::<f32>() / pcm.len().max(1) as f32).sqrt();
    let peak = pcm.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    println!(
        "Real Qwen3-TTS 1.7B ({}): load={load_s:.2}s synth={synth_s:.2}s audio={dur_s:.2}s RTF={:.3} rms={rms:.4} peak={peak:.4} sr={sr} samples={}",
        if use_cuda { "CUDA" } else { "CPU" },
        synth_s / dur_s.max(1e-6),
        pcm.len(),
    );
    assert_eq!(sr, 24_000);
    assert!(pcm.len() >= 4 * 1920, "expected >= 4 frames of 24kHz audio");
    assert!(pcm.iter().all(|v| v.is_finite()), "PCM contained NaN/Inf");
    assert!(rms > 1e-4, "real Qwen3-TTS 1.7B output appears silent (rms={rms})");
}

#[test]
fn omnivoice_real_missing_weights_and_snapshot_inspect() {
    // Missing directory returns structured EngineError::MissingWeights (no panic)
    let tmp = tempfile::tempdir().unwrap();
    let missing = tmp.path().join("no-omnivoice-here");
    let err = voicebox_engines::resolve_omnivoice_weights_dir(Some(&missing)).unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("omnivoice"), "unexpected error: {msg}");

    let inspect_err = voicebox_engines::OmniVoiceSnapshotInfo::inspect(&missing).unwrap_err();
    assert!(
        format!("{inspect_err:#}").contains("omnivoice"),
        "unexpected inspect error: {inspect_err:#}"
    );

    // If local offline weights are provisioned, verify full manifest + config.json parse
    if let Ok(dir) = voicebox_engines::resolve_omnivoice_weights_dir(None) {
        let info = voicebox_engines::OmniVoiceSnapshotInfo::inspect(&dir)
            .expect("local OmniVoice snapshot inspect failed");
        println!(
            "Verified local OmniVoice snapshot at {}: {} layers, hidden={}, {} codebooks, vocab={}",
            info.dir.display(),
            info.config.num_hidden_layers,
            info.config.hidden_size,
            info.config.num_audio_codebook,
            info.config.text_vocab_size,
        );
        assert_eq!(info.config.num_hidden_layers, 28);
        assert_eq!(info.config.num_audio_codebook, 8);
        assert_eq!(info.config.audio_vocab_size, 1025);
        assert_eq!(info.config.audio_mask_id, 1024);
        assert_eq!(info.config.hidden_size, 1024);
    }
}

#[test]
#[ignore = "loads real OmniVoice weights (~2.45 GB + 805 MB codec) and runs end-to-end synthesis"]
fn omnivoice_real_smoke() {
    let dir = voicebox_engines::resolve_omnivoice_weights_dir(None)
        .expect("OmniVoice weights not found locally");
    let use_cuda = cfg!(feature = "cuda");
    let t0 = std::time::Instant::now();
    let model = voicebox_engines::OmniVoiceReal::load(&dir, use_cuda)
        .expect("failed to load real OmniVoice weights");
    let load_s = t0.elapsed().as_secs_f64();

    let gen_cfg = OmniVoiceGenerationConfig {
        num_step: 32,
        guidance_scale: 2.0,
        t_shift: 0.1,
        layer_penalty_factor: 5.0,
        position_temperature: 5.0,
        class_temperature: 0.0,
        denoise: false,
        frame_rate: 25.0,
    };
    let (wavs, sr, stats) = model
        .synthesize_batch_with_stats(
            &["Hello from Voicebox Rust on RTX 4090."],
            Some("en"),
            Some("female, young adult, moderate pitch"),
            &gen_cfg,
            None,
            42,
        )
        .expect("real OmniVoice synthesis failed");
    let pcm = &wavs[0];
    let rms = (pcm.iter().map(|v| v * v).sum::<f32>() / pcm.len().max(1) as f32).sqrt();
    let peak = pcm.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    println!(
        "Real OmniVoice ({}): load={load_s:.2}s ttfa={:.1}ms diff={:.1}ms dec={:.1}ms total={:.1}ms audio={:.2}s RTF={:.3} rms={rms:.4} peak={peak:.4} sr={sr} samples={}",
        if use_cuda { "CUDA" } else { "CPU" },
        stats.ttfa_ms,
        stats.diffusion_ms,
        stats.decode_ms,
        stats.total_ms,
        stats.audio_duration_s,
        stats.rtf,
        pcm.len(),
    );
    assert_eq!(sr, 24_000);
    assert!(pcm.len() >= 960, "expected >= 1 frame of 24kHz audio");
    assert!(pcm.iter().all(|v| v.is_finite()), "PCM contained NaN/Inf");
    assert!(rms > 1e-4, "real OmniVoice output appears silent (rms={rms})");
}
