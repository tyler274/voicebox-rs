use voicebox_core::SttEngine;
use voicebox_whisper::mel::build_whisper_mel_filters;
use voicebox_whisper::{WhisperConfig, WhisperModelKind, WhisperSttEngine};

#[test]
fn whisper_model_kind_parsing() {
    assert_eq!(
        "whisper-base".parse::<WhisperModelKind>().unwrap(),
        WhisperModelKind::Base
    );
    assert_eq!(
        "base".parse::<WhisperModelKind>().unwrap(),
        WhisperModelKind::Base
    );
    assert_eq!(
        "whisper-large-v3-turbo".parse::<WhisperModelKind>().unwrap(),
        WhisperModelKind::LargeV3Turbo
    );
    assert_eq!(
        "turbo".parse::<WhisperModelKind>().unwrap(),
        WhisperModelKind::LargeV3Turbo
    );
    assert!("not-a-whisper".parse::<WhisperModelKind>().is_err());
    assert_eq!(WhisperModelKind::Base.default_num_mel_bins(), 80);
    assert_eq!(WhisperModelKind::LargeV3Turbo.default_num_mel_bins(), 128);
}

#[test]
fn mel_filterbank_shape_and_nonnegativity() {
    for n_mels in [80usize, 128usize] {
        let filters = build_whisper_mel_filters(n_mels);
        assert_eq!(filters.len(), n_mels * 201);
        assert!(filters.iter().all(|v| v.is_finite() && *v >= 0.0));
        // Every filter band should have positive energy.
        for m in 0..n_mels {
            let sum: f32 = filters[m * 201..(m + 1) * 201].iter().sum();
            assert!(sum > 0.0, "empty mel bin {m} for n_mels={n_mels}");
        }
    }
}

#[test]
fn mel_spectrogram_extraction_offline() {
    let filters = build_whisper_mel_filters(80);
    let pcm: Vec<f32> = (0..16_000)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.25)
        .collect();
    let (mel, n_frames) = WhisperSttEngine::compute_mel(&pcm, 80, &filters).unwrap();
    assert!(n_frames >= 3000, "expected padded frames >= 3000, got {n_frames}");
    assert_eq!(mel.len(), 80 * n_frames);
    assert!(mel.iter().all(|v| v.is_finite()));
}

#[tokio::test]
async fn missing_weights_returns_clean_error() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("does-not-exist");
    let engine = WhisperSttEngine::new(WhisperConfig {
        model: WhisperModelKind::Base,
        model_dir: Some(missing),
        use_cuda: false,
        max_decode_tokens: 16,
    });
    assert!(!engine.is_loaded());
    let pcm = vec![0.0f32; 1600];
    let err = engine.transcribe(&pcm, Some("en")).await.unwrap_err();
    assert!(
        err.to_string().contains("does not exist"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
#[ignore = "runs real whisper-base inference on local HF cache + voicebox sample WAV"]
async fn transcribe_local_sample_with_cached_whisper_base() {
    use std::path::Path;
    use voicebox_core::{decode_wav, resample_linear};

    let sample_wav = Path::new("/home/luluco/.local/share/calibre-voicebox/narrator/data/profiles/00613a3b-6460-4b4c-81df-13b06418310e/cbcdf838-7884-4370-bc25-a00ad38673bc.wav");
    if !sample_wav.is_file() {
        eprintln!("sample wav missing, skipping");
        return;
    }
    let wav_bytes = std::fs::read(sample_wav).unwrap();
    let audio = decode_wav(&wav_bytes).unwrap();
    let pcm_16k = resample_linear(&audio.samples, audio.sample_rate, 16_000);

    let engine = WhisperSttEngine::new(WhisperConfig::default());
    let text = engine.transcribe(&pcm_16k, Some("en")).await.unwrap();
    println!("Whisper transcript: {text:?}");
    assert!(!text.is_empty(), "expected non-empty transcript");
}
