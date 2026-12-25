//! Throughput and steady-state batch=1/4/8 RTF benchmark across all available
//! compute backends (`cpu`, `wgpu`, `cudarc`, `cutile`, `cuda`).
//!
//! Run with:
//! `cargo run --release -p voicebox-engines --features "wgpu,cudarc,cutile" --bin bench_backends`

use std::time::Instant;

use voicebox_core::bf16;
use voicebox_core::parity::deterministic_f32;
use voicebox_engines::{
    probe_available_backends, OmniVoiceConfig, OmniVoiceGenerationConfig, OmniVoiceModel,
    QwenTtsConfig, QwenTtsModel,
};

fn bench_op<F: FnMut() -> anyhow::Result<()>>(iters: usize, mut f: F) -> anyhow::Result<f64> {
    f()?; // warmup
    let t0 = Instant::now();
    for _ in 0..iters {
        f()?;
    }
    Ok(t0.elapsed().as_secs_f64() / iters as f64)
}

fn main() -> anyhow::Result<()> {
    let backends = probe_available_backends();
    println!("Discovered {} runnable backend(s):", backends.len());
    for b in &backends {
        let info = b.device_info();
        println!(
            "  - {:<7} | {} | vram={:?} | cc={:?} | {}",
            info.kind,
            info.name,
            info.vram_bytes.map(|v| format!("{} MiB", v / (1024 * 1024))),
            info.compute_capability,
            info.driver_note.as_deref().unwrap_or("")
        );
    }
    println!();

    // Operator microbenchmarks
    let (m, k, n) = (256, 256, 256);
    let a = deterministic_f32(m * k, 1, 0.5);
    let b_mat = deterministic_f32(k * n, 2, 0.5);
    let a_bf: Vec<bf16> = a.iter().map(|&v| bf16::from_f32(v)).collect();
    let b_bf: Vec<bf16> = b_mat.iter().map(|&v| bf16::from_f32(v)).collect();

    let (rows, cols) = (128, 1024);
    let rn_x = deterministic_f32(rows * cols, 3, 1.0);
    let rn_w = deterministic_f32(cols, 4, 1.0);

    let (batch, heads, q_len, kv_len, hd) = (2, 8, 64, 64, 64);
    let q = deterministic_f32(batch * heads * q_len * hd, 5, 0.5);
    let kt = deterministic_f32(batch * heads * kv_len * hd, 6, 0.5);
    let v = deterministic_f32(batch * heads * kv_len * hd, 7, 0.5);

    let (ic, oc, sl, ks) = (64, 64, 256, 5);
    let cx = deterministic_f32(ic * sl, 8, 0.5);
    let cw = deterministic_f32(oc * ic * ks, 9, 0.2);

    let mm_flops = 2.0 * (m * k * n) as f64;
    let iters = 5;

    println!(
        "{:<8} {:>14} {:>14} {:>12} {:>12} {:>12} {:>12}",
        "Backend", "matmul_f32", "matmul_bf16", "rms_norm", "softmax", "sdpa_causal", "conv1d"
    );
    for backend in &backends {
        let t_mm = bench_op(iters, || {
            let _ = backend.matmul_f32(&a, &b_mat, m, k, n)?;
            Ok(())
        })?;
        let t_bf = bench_op(iters, || {
            let _ = backend.matmul_bf16(&a_bf, &b_bf, m, k, n)?;
            Ok(())
        })?;
        let t_rn = bench_op(iters, || {
            let _ = backend.rms_norm(&rn_x, &rn_w, rows, cols, 1e-6)?;
            Ok(())
        })?;
        let t_sm = bench_op(iters, || {
            let _ = backend.softmax(&rn_x, rows, cols)?;
            Ok(())
        })?;
        let t_sd = bench_op(iters, || {
            let _ = backend.sdpa(&q, &kt, &v, batch, heads, q_len, kv_len, hd, true)?;
            Ok(())
        })?;
        let t_cv = bench_op(iters, || {
            let _ = backend.conv1d(&cx, &cw, None, ic, oc, sl, ks, 1, 2, 1, 1)?;
            Ok(())
        })?;

        println!(
            "{:<8} {:>6.2}ms/{:>4.0}G {:>6.2}ms/{:>4.0}G {:>10.2}ms {:>10.2}ms {:>10.2}ms {:>10.2}ms",
            backend.kind(),
            t_mm * 1000.0,
            mm_flops / t_mm / 1e9,
            t_bf * 1000.0,
            mm_flops / t_bf / 1e9,
            t_rn * 1000.0,
            t_sm * 1000.0,
            t_sd * 1000.0,
            t_cv * 1000.0,
        );
    }

    // Warmed-up steady-state batch=1 / batch=4 / batch=8 RTF comparison
    println!("\n=== Warmed Steady-State TTS RTF (batch = 1 / 4 / 8) ===");
    println!(
        "{:<8} {:<10} {:>12} {:>12} {:>12}",
        "Backend", "Engine", "B=1 (RTF)", "B=4 (RTF)", "B=8 (RTF)"
    );
    let ov_model = OmniVoiceModel::synthetic(OmniVoiceConfig::tiny_test(), 7);
    let ov_cfg = OmniVoiceGenerationConfig {
        num_step: 4,
        position_temperature: 0.0,
        class_temperature: 0.0,
        ..Default::default()
    };
    let qwen_model = QwenTtsModel::synthetic(QwenTtsConfig::tiny_test(), 99);

    for backend in &backends {
        let mut ov_rtfs = Vec::new();
        let mut q_rtfs = Vec::new();

        // Warmup JIT (especially cuTile tileiras per-shape cache)
        {
            let _ = ov_model.generate_tokens_batch(backend.as_ref(), &["Hello!"], &[8], &ov_cfg, 1)?;
            let toks = ov_model.generate_tokens_batch(backend.as_ref(), &["Hello!"], &[8], &ov_cfg, 1)?;
            let _ = ov_model.codec.decode(backend.as_ref(), &toks[0])?;
            let frames = qwen_model.generate_frames(backend.as_ref(), "Hello!", 8)?;
            let _ = qwen_model.decoder.decode(backend.as_ref(), &frames)?;
        }

        for &bs in &[1usize, 4, 8] {
            let texts: Vec<&str> = vec!["Hello!"; bs];
            let lens: Vec<usize> = vec![8; bs];

            let t0 = Instant::now();
            let toks = ov_model.generate_tokens_batch(backend.as_ref(), &texts, &lens, &ov_cfg, 1)?;
            let mut total_ov_s = 0.0f64;
            for t in &toks {
                let pcm = ov_model.codec.decode(backend.as_ref(), t)?;
                total_ov_s += (8.0f64 / 25.0).max(pcm.len() as f64 / 24_000.0);
            }
            let dt_ov = t0.elapsed().as_secs_f64();
            ov_rtfs.push((dt_ov * 1000.0, dt_ov / total_ov_s));

            let t1 = Instant::now();
            let mut total_q_s = 0.0f64;
            for txt in &texts {
                let frames = qwen_model.generate_frames(backend.as_ref(), txt, 8)?;
                let pcm_q = qwen_model.decoder.decode(backend.as_ref(), &frames)?;
                total_q_s += (8.0f64 / 12.5).max(pcm_q.len() as f64 / 24_000.0);
            }
            let dt_q = t1.elapsed().as_secs_f64();
            q_rtfs.push((dt_q * 1000.0, dt_q / total_q_s));
        }

        println!(
            "{:<8} {:<10} {:>5.1}ms({:.3}) {:>5.1}ms({:.3}) {:>5.1}ms({:.3})",
            backend.kind(),
            "OmniVoice",
            ov_rtfs[0].0,
            ov_rtfs[0].1,
            ov_rtfs[1].0,
            ov_rtfs[1].1,
            ov_rtfs[2].0,
            ov_rtfs[2].1,
        );
        println!(
            "{:<8} {:<10} {:>5.1}ms({:.3}) {:>5.1}ms({:.3}) {:>5.1}ms({:.3})",
            backend.kind(),
            "Qwen3-TTS",
            q_rtfs[0].0,
            q_rtfs[0].1,
            q_rtfs[1].0,
            q_rtfs[1].1,
            q_rtfs[2].0,
            q_rtfs[2].1,
        );
    }
    Ok(())
}
