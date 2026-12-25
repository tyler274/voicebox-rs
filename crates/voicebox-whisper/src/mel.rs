//! Slaney-scale mel filterbank matching OpenAI Whisper / `librosa.filters.mel`
//! (`htk=False`, `norm="slaney"`) for both 80-bin and 128-bin Whisper models.

use candle_transformers::models::whisper::{N_FFT, SAMPLE_RATE};

const F_MIN: f64 = 0.0;
const F_SP: f64 = 200.0 / 3.0;
const MIN_LOG_HZ: f64 = 1000.0;
const MIN_LOG_MEL: f64 = (MIN_LOG_HZ - F_MIN) / F_SP;
const LOG_STEP: f64 = 0.06875177742094912; // ln(6.4) / 27.0

fn hz_to_mel_slaney(freq: f64) -> f64 {
    if freq >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HZ).ln() / LOG_STEP
    } else {
        (freq - F_MIN) / F_SP
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (LOG_STEP * (mel - MIN_LOG_MEL)).exp()
    } else {
        F_MIN + F_SP * mel
    }
}

/// Build flattened row-major mel filterbank `[n_mels, N_FFT / 2 + 1]` at 16 kHz.
pub fn build_whisper_mel_filters(n_mels: usize) -> Vec<f32> {
    let n_freqs = N_FFT / 2 + 1;
    let f_max = SAMPLE_RATE as f64 / 2.0;

    let fft_freqs: Vec<f64> = (0..n_freqs)
        .map(|i| (i as f64) * (SAMPLE_RATE as f64) / (N_FFT as f64))
        .collect();

    let min_mel = hz_to_mel_slaney(F_MIN);
    let max_mel = hz_to_mel_slaney(f_max);
    let mel_edges: Vec<f64> = (0..(n_mels + 2))
        .map(|i| {
            let m = min_mel + (max_mel - min_mel) * (i as f64) / ((n_mels + 1) as f64);
            mel_to_hz_slaney(m)
        })
        .collect();

    let mut weights = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_left = mel_edges[m];
        let f_center = mel_edges[m + 1];
        let f_right = mel_edges[m + 2];
        let lower_span = f_center - f_left;
        let upper_span = f_right - f_center;
        // Slaney area normalization: 2 / (f_right - f_left)
        let enorm = 2.0 / (f_right - f_left);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - f_left) / lower_span;
            let upper = (f_right - f) / upper_span;
            let w = lower.min(upper).max(0.0) * enorm;
            weights[m * n_freqs + k] = w as f32;
        }
    }
    weights
}
