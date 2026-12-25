//! Real-weight RTX 4090 / CPU smoke test + `voicebox-whisper` English WER verifier
//! for **OmniVoice** (`k2-fsa/OmniVoice`) and **Qwen3-TTS 1.7B**
//! (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`).
//!
//! Run with:
//! `rustup run 1.100.1 cargo run --release --offline -p voicebox-server --features cuda --bin real_smoke_wer`

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use voicebox_core::models::find_hf_snapshot;
use voicebox_core::{encode_wav_pcm16, resample_linear, AudioBuffer, SttEngine};
use voicebox_engines::{
    resolve_omnivoice_weights_dir, OmniVoiceGenerationConfig, OmniVoiceReal, Qwen3TtsReal,
    QWEN_TTS_1_7B_REPO,
};
use voicebox_whisper::{WhisperConfig, WhisperModelKind, WhisperSttEngine};

#[derive(Parser, Debug)]
struct Args {
    /// Text prompt to synthesize and verify with Whisper WER.
    #[arg(long, default_value = "Hello from Voicebox Rust running on the RTX 4090.")]
    text: String,

    /// Optional OmniVoice voice-design instruct string.
    #[arg(long, default_value = "female, young adult, moderate pitch")]
    instruct: String,

    /// OmniVoice diffusion steps.
    #[arg(long, default_value_t = 32)]
    num_step: usize,

    /// OmniVoice guidance scale.
    #[arg(long, default_value_t = 2.0)]
    guidance_scale: f32,

    /// Max AR frames for Qwen3-TTS 1.7B (12.5 Hz -> 64 frames ~ 5.1s max).
    #[arg(long, default_value_t = 64)]
    qwen_max_frames: usize,

    /// Qwen3-TTS language tag (e.g. "english" or "auto").
    #[arg(long, default_value = "english")]
    qwen_language: String,

    /// Use non-streaming dual-track prefill (all text before codec_bos) for Qwen3-TTS.
    #[arg(long, default_value_t = false)]
    qwen_non_streaming: bool,

    /// Seed for deterministic synthesis.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Which engine(s) to run: "all", "omnivoice", or "qwen".
    #[arg(long, default_value = "all")]
    engine: String,

    /// Also benchmark OmniVoice real-weight batch=1/4/8 throughput.
    #[arg(long, default_value_t = false)]
    bench_batches: bool,

    /// Directory to write synthesized 24 kHz WAVs.
    #[arg(long, default_value = "target/real_smoke_wavs")]
    out_dir: PathBuf,
}

fn normalize_words(s: &str) -> Vec<String> {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c.is_whitespace() || c == '\'' {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .map(|w| w.trim_matches('\'').to_string())
        .filter(|w| !w.is_empty())
        .collect()
}

fn word_error_rate(reference: &str, hypothesis: &str) -> (f64, usize, usize) {
    let r = normalize_words(reference);
    let h = normalize_words(hypothesis);
    if r.is_empty() {
        return (if h.is_empty() { 0.0 } else { 1.0 }, h.len(), 0);
    }
    let m = r.len();
    let n = h.len();
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for (i, row) in dp.iter_mut().enumerate().take(m + 1) {
        row[0] = i;
    }
    for (j, val) in dp[0].iter_mut().enumerate().take(n + 1) {
        *val = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = usize::from(r[i - 1] != h[j - 1]);
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    let dist = dp[m][n];
    (dist as f64 / m as f64, dist, m)
}

fn stats_pcm(pcm: &[f32]) -> (f32, f32) {
    let rms = (pcm.iter().map(|v| v * v).sum::<f32>() / pcm.len().max(1) as f32).sqrt();
    let peak = pcm.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    (rms, peak)
}

fn query_gpu_vram_used_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    s.lines().next()?.trim().parse::<u64>().ok()
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let use_cuda = cfg!(feature = "cuda");
    std::fs::create_dir_all(&args.out_dir)?;

    println!(
        "real_smoke_wer | cuda_feature={} | engine={} | num_step={} | vram_before={:?} MiB",
        use_cuda,
        args.engine,
        args.num_step,
        query_gpu_vram_used_mib()
    );

    let whisper = WhisperSttEngine::new(WhisperConfig {
        model: WhisperModelKind::Base,
        model_dir: None,
        use_cuda: false, // keep Whisper on CPU (~150 MB) so GPU VRAM reflects TTS cleanly
        max_decode_tokens: 128,
    });

    if matches!(args.engine.as_str(), "all" | "omnivoice") {
        let dir = resolve_omnivoice_weights_dir(None)?;
        let vram0 = query_gpu_vram_used_mib();
        let t_load = Instant::now();
        let model = OmniVoiceReal::load(&dir, use_cuda)?;
        let load_s = t_load.elapsed().as_secs_f64();
        let vram1 = query_gpu_vram_used_mib();

        let gen_cfg = OmniVoiceGenerationConfig {
            num_step: args.num_step,
            guidance_scale: args.guidance_scale,
            t_shift: 0.1,
            layer_penalty_factor: 5.0,
            position_temperature: 5.0,
            class_temperature: 0.0,
            denoise: false,
            frame_rate: 25.0,
        };
        let instruct = if args.instruct.trim().is_empty() {
            None
        } else {
            Some(args.instruct.as_str())
        };
        let (wavs, sr, st) = model.synthesize_batch_with_stats(
            &[args.text.as_str()],
            Some("en"),
            instruct,
            &gen_cfg,
            None,
            args.seed,
        )?;
        let vram2 = query_gpu_vram_used_mib();
        let pcm = &wavs[0];
        let (rms, peak) = stats_pcm(pcm);
        let wav_path = args.out_dir.join("omnivoice_real.wav");
        let wav_bytes = encode_wav_pcm16(&AudioBuffer::new(pcm.clone(), sr))?;
        std::fs::write(&wav_path, wav_bytes)?;

        let pcm_16k = resample_linear(pcm, sr, 16_000);
        let hyp = whisper.transcribe(&pcm_16k, Some("en")).await?;
        let (wer, dist, ref_words) = word_error_rate(&args.text, &hyp);

        println!(
            "[OmniVoice] device={} dtype={:?} load={load_s:.2}s vram_delta_load={:?}MiB vram_peak_delta={:?}MiB",
            if use_cuda { "cuda" } else { "cpu" },
            model.dtype(),
            vram1.zip(vram0).map(|(a, b)| a as i64 - b as i64),
            vram2.zip(vram0).map(|(a, b)| a as i64 - b as i64),
        );
        println!(
            "[OmniVoice] ttfa={:.1}ms diff={:.1}ms dec={:.1}ms total={:.1}ms audio={:.2}s RTF={:.3} rms={rms:.4} peak={peak:.4} sr={sr} wav={}",
            st.ttfa_ms, st.diffusion_ms, st.decode_ms, st.total_ms, st.audio_duration_s, st.rtf, wav_path.display()
        );
        println!(
            "[OmniVoice] ref={:?} hyp={:?} WER={:.2}% ({dist}/{ref_words})",
            args.text, hyp, wer * 100.0
        );

        if args.bench_batches {
            println!("[OmniVoice] === Real-weight batch=1/4/8 benchmark (steps={}) ===", args.num_step);
            for &bs in &[1usize, 4, 8] {
                let texts: Vec<&str> = vec![args.text.as_str(); bs];
                let (_, _, bst) = model.synthesize_batch_with_stats(
                    &texts,
                    Some("en"),
                    instruct,
                    &gen_cfg,
                    None,
                    args.seed,
                )?;
                let vb = query_gpu_vram_used_mib();
                println!(
                    "  B={bs}: ttfa={:.1}ms diff={:.1}ms dec={:.1}ms total={:.1}ms audio={:.2}s RTF={:.3} vram_delta={:?}MiB",
                    bst.ttfa_ms,
                    bst.diffusion_ms,
                    bst.decode_ms,
                    bst.total_ms,
                    bst.audio_duration_s,
                    bst.rtf,
                    vb.zip(vram0).map(|(a, b)| a as i64 - b as i64),
                );
            }
        }
        drop(model);
    }

    if matches!(args.engine.as_str(), "all" | "qwen") {
        let dir = find_hf_snapshot(QWEN_TTS_1_7B_REPO)
            .ok_or_else(|| anyhow::anyhow!("Qwen3-TTS 1.7B snapshot not cached"))?;
        let vram0 = query_gpu_vram_used_mib();
        let t_load = Instant::now();
        let model = Qwen3TtsReal::load(&dir, use_cuda)?;
        let load_s = t_load.elapsed().as_secs_f64();
        let vram1 = query_gpu_vram_used_mib();

        let text_ids = model.encode_text_ids(&args.text)?;
        println!(
            "[Qwen3-TTS 1.7B] text_ids ({} tokens) = {:?} | lang={} | non_streaming={}",
            text_ids.len(),
            text_ids,
            args.qwen_language,
            args.qwen_non_streaming
        );
        let t_syn = Instant::now();
        let (pcm, sr) = model.synthesize_with_options(
            &args.text,
            args.qwen_max_frames,
            args.seed,
            Some(args.qwen_language.as_str()),
            args.qwen_non_streaming,
        )?;
        let synth_s = t_syn.elapsed().as_secs_f64();
        let vram2 = query_gpu_vram_used_mib();

        let dur_s = pcm.len() as f64 / sr as f64;
        let rtf = synth_s / dur_s.max(1e-6);
        let (rms, peak) = stats_pcm(&pcm);
        let wav_path = args.out_dir.join("qwen3_tts_1_7b_real.wav");
        let wav_bytes = encode_wav_pcm16(&AudioBuffer::new(pcm.clone(), sr))?;
        std::fs::write(&wav_path, wav_bytes)?;

        let pcm_16k = resample_linear(&pcm, sr, 16_000);
        let hyp = whisper.transcribe(&pcm_16k, Some("en")).await?;
        let (wer, dist, ref_words) = word_error_rate(&args.text, &hyp);

        println!(
            "[Qwen3-TTS 1.7B] device={} load={load_s:.2}s vram_delta_load={:?}MiB vram_peak_delta={:?}MiB",
            if use_cuda { "cuda" } else { "cpu" },
            vram1.zip(vram0).map(|(a, b)| a as i64 - b as i64),
            vram2.zip(vram0).map(|(a, b)| a as i64 - b as i64),
        );
        println!(
            "[Qwen3-TTS 1.7B] total={:.1}ms audio={dur_s:.2}s RTF={rtf:.3} rms={rms:.4} peak={peak:.4} sr={sr} wav={}",
            synth_s * 1000.0, wav_path.display()
        );
        println!(
            "[Qwen3-TTS 1.7B] ref={:?} hyp={:?} WER={:.2}% ({dist}/{ref_words})",
            args.text, hyp, wer * 100.0
        );
    }

    Ok(())
}
