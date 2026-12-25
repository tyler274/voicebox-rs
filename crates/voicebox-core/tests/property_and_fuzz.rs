#![deny(warnings)]

use std::collections::BTreeMap;
use std::io::Cursor;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use hound::{SampleFormat, WavSpec, WavWriter};
use voicebox_core::profiles::{CreateProfileInput, ProfileError, ProfileErrorKind, ProfileStore};
use voicebox_core::{decode_wav, encode_wav_pcm16, resample_linear, AudioBuffer};

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG (zero external dependencies)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        assert!(upper > 0);
        (self.next_u64() as usize) % upper
    }

    fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn next_f32_unit(&mut self) -> f32 {
        // Uniform in [-1.0, 1.0].
        let bits = (self.next_u64() >> 40) as f32 / ((1u32 << 24) - 1) as f32;
        bits * 2.0 - 1.0
    }

    fn next_f32_with_extremes(&mut self) -> f32 {
        match self.next_usize(16) {
            0 => 0.0,
            1 => -0.0,
            2 => 1.0,
            3 => -1.0,
            4 => 10.0,
            5 => -10.0,
            6 => f32::NAN,
            7 => f32::INFINITY,
            8 => f32::NEG_INFINITY,
            9 => f32::MIN_POSITIVE,
            10 => 1e-40, // subnormal
            _ => self.next_f32_unit(),
        }
    }

    fn next_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let chunk = self.next_u64().to_le_bytes();
            let take = (len - out.len()).min(chunk.len());
            out.extend_from_slice(&chunk[..take]);
        }
        out
    }

    fn choose<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
        &slice[self.next_usize(slice.len())]
    }

    fn next_profile_name(&mut self) -> String {
        const FIXED: &[&str] = &[
            "Alice",
            "  Bob  ",
            "Narrator 01",
            "日本語ボイス",
            "한국어 음성",
            "مرحبا بالعالم",
            "Voice 🎙️🔥✨",
            "e\u{0301}clair café",
            "quote\"and\\slash/name",
            "line1\nline2\ttab",
            "../looks-like-path",
            "  🎭  Studio Voice  🎭  ",
        ];
        match self.next_usize(5) {
            0..=2 => (*self.choose(FIXED)).to_string(),
            3 => {
                // Random ASCII + unicode mix.
                const ALPHABET: &[char] = &[
                    'a', 'Z', '0', ' ', '-', '_', '.', 'é', '中', 'Ω', '🎤', '♫',
                ];
                let len = 1 + self.next_usize(32);
                let s: String = (0..len).map(|_| *self.choose(ALPHABET)).collect();
                if s.trim().is_empty() {
                    "fallback".to_string()
                } else {
                    s
                }
            }
            _ => {
                // Long name (128..=1024 chars).
                let len = 128 + self.next_usize(897);
                let unit = *self.choose(&['A', 'x', '声', '🎙']);
                std::iter::repeat_n(unit, len).collect()
            }
        }
    }

    fn next_opt_field(&mut self) -> Option<String> {
        match self.next_usize(4) {
            0 => None,
            1 => Some(String::new()),
            2 => Some("   \t\n  ".to_string()),
            _ => Some(format!("opt-{:x}-🎙", self.next_u64() & 0xFFFF)),
        }
    }

    fn next_reference_text(&mut self) -> String {
        const SAMPLES: &[&str] = &[
            "hello world",
            "  trimmed text  ",
            "",
            "   ",
            "こんにちは世界 🌍",
            "Testing \"quotes\", \\backslashes\\, and\nnewlines.",
        ];
        if self.next_usize(4) == 0 {
            "long-ref ".repeat(40)
        } else {
            (*self.choose(SAMPLES)).to_string()
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn build_wav_bytes(
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    sample_format: SampleFormat,
    frame_count: usize,
) -> Vec<u8> {
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample,
        sample_format,
    };
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut writer = WavWriter::new(&mut cursor, spec).expect("valid WavSpec");
        for i in 0..(frame_count * channels as usize) {
            let phase = (i as f32 * 0.13).sin();
            match (sample_format, bits_per_sample) {
                (SampleFormat::Float, 32) => writer.write_sample(phase * 0.75).unwrap(),
                (SampleFormat::Int, 8) => writer.write_sample((phase * 100.0) as i8).unwrap(),
                (SampleFormat::Int, 16) => writer.write_sample((phase * 20_000.0) as i16).unwrap(),
                (SampleFormat::Int, 24) => {
                    writer.write_sample((phase * 4_000_000.0) as i32).unwrap()
                }
                (SampleFormat::Int, 32) => {
                    writer.write_sample((phase * 1_000_000_000.0) as i32).unwrap()
                }
                _ => unreachable!(),
            }
        }
        writer.finalize().unwrap();
    }
    cursor.into_inner()
}

#[allow(clippy::too_many_arguments)]
fn craft_raw_wav(
    riff_magic: &[u8; 4],
    riff_size: u32,
    wave_magic: &[u8; 4],
    fmt_size: u32,
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    byte_rate: u32,
    block_align: u16,
    bits_per_sample: u16,
    data_size: u32,
    payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(44 + payload.len());
    out.extend_from_slice(riff_magic);
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(wave_magic);
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&fmt_size.to_le_bytes());
    out.extend_from_slice(&audio_format.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_size.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn find_tmp_files(root: &Path, out: &mut Vec<PathBuf>) {
    if !root.exists() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            find_tmp_files(&path, out);
        } else if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".tmp"))
        {
            out.push(path);
        }
    }
}

fn assert_no_tmp_files(data_dir: &Path, ctx: &str) {
    let mut tmps = Vec::new();
    find_tmp_files(data_dir, &mut tmps);
    assert!(
        tmps.is_empty(),
        "{ctx}: orphaned .tmp files found: {tmps:?}"
    );
}

fn assert_no_parent_escape(parent_dir: &Path, ctx: &str) {
    let entries: Vec<String> = std::fs::read_dir(parent_dir)
        .expect("read parent_dir")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        entries,
        vec!["data".to_string()],
        "{ctx}: unexpected entries escaped data_dir into parent: {entries:?}"
    );
}

fn normalize_opt(value: Option<String>) -> Option<String> {
    value.and_then(|s| {
        let t = s.trim();
        if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        }
    })
}

fn assert_invalid_input(err: &anyhow::Error, ctx: &str) {
    let pe = err.downcast_ref::<ProfileError>();
    assert_eq!(
        pe.map(|e| e.kind),
        Some(ProfileErrorKind::InvalidInput),
        "{ctx}: expected ProfileError::InvalidInput, got: {err:#}"
    );
}

// ---------------------------------------------------------------------------
// 1. WAV Encoder / Decoder Property & Fuzz Tests
// ---------------------------------------------------------------------------

#[test]
fn wav_pcm16_roundtrip_properties() {
    const SEED: u64 = 0x5EED_CAFE_0001_2026;
    let mut rng = SplitMix64::new(SEED);
    let sample_rates = [8_000u32, 16_000, 22_050, 24_000, 44_100, 48_000];
    let fixed_lengths = [0usize, 1, 2, 3, 7, 15, 16, 127, 255, 256, 1_023, 2_048, 4_096];

    // Sample rate 0 must be rejected.
    assert!(encode_wav_pcm16(&AudioBuffer::new(vec![0.0], 0)).is_err());
    assert!(encode_wav_pcm16(&AudioBuffer::new(vec![], 0)).is_err());

    let mut cases = 0usize;

    // Exhaustive grid of sample rates x representative lengths with random + extreme amplitudes.
    for &sr in &sample_rates {
        for &len in &fixed_lengths {
            let samples: Vec<f32> = (0..len).map(|_| rng.next_f32_with_extremes()).collect();
            verify_pcm16_roundtrip(sr, &samples, SEED, cases);
            cases += 1;
        }
    }

    // Targeted uniform extreme vectors across all sample rates.
    let extreme_vals = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        10.0,
        -10.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for &sr in &sample_rates {
        verify_pcm16_roundtrip(sr, &extreme_vals, SEED, cases);
        cases += 1;
    }

    // Additional randomized property iterations.
    for _ in 0..80 {
        let sr = *rng.choose(&sample_rates);
        let len = match rng.next_usize(4) {
            0 => rng.next_usize(17),
            1 => 17 + rng.next_usize(250),
            2 => 267 + rng.next_usize(1500),
            _ => 2000 + rng.next_usize(3000),
        };
        let samples: Vec<f32> = (0..len).map(|_| rng.next_f32_with_extremes()).collect();
        verify_pcm16_roundtrip(sr, &samples, SEED, cases);
        cases += 1;
    }

    assert!(cases >= 160);
}

fn verify_pcm16_roundtrip(sample_rate: u32, samples: &[f32], seed: u64, case_idx: usize) {
    let buf = AudioBuffer::new(samples.to_vec(), sample_rate);
    let encoded = encode_wav_pcm16(&buf)
        .unwrap_or_else(|e| panic!("seed={seed:#x} case={case_idx} encode failed: {e:#}"));
    assert!(
        encoded.len() >= 44 && &encoded[0..4] == b"RIFF" && &encoded[8..12] == b"WAVE",
        "seed={seed:#x} case={case_idx}: invalid WAV magic/len={}",
        encoded.len()
    );

    let decoded = decode_wav(&encoded)
        .unwrap_or_else(|e| panic!("seed={seed:#x} case={case_idx} decode failed: {e:#}"));
    assert_eq!(
        decoded.sample_rate, sample_rate,
        "seed={seed:#x} case={case_idx}: sample_rate mismatch"
    );
    assert_eq!(
        decoded.samples.len(),
        samples.len(),
        "seed={seed:#x} case={case_idx}: length mismatch"
    );

    let max_expected_err = (1.5 / 32_768.0) + 1e-6;
    let clamped_pos = i16::MAX as f32 / 32_768.0;
    let clamped_neg = -(i16::MAX as f32) / 32_768.0;

    for (i, (&orig, &got)) in samples.iter().zip(decoded.samples.iter()).enumerate() {
        assert!(
            got.is_finite() && (-1.0..=1.0).contains(&got),
            "seed={seed:#x} case={case_idx} idx={i}: decoded {got} out of [-1, 1] or non-finite"
        );
        if orig.is_nan() {
            assert_eq!(
                got, 0.0,
                "seed={seed:#x} case={case_idx} idx={i}: NaN should encode to 0.0, got {got}"
            );
        } else if orig >= 1.0 {
            assert!(
                (got - clamped_pos).abs() <= 1e-6,
                "seed={seed:#x} case={case_idx} idx={i}: orig={orig} got={got} expected={clamped_pos}"
            );
        } else if orig <= -1.0 {
            assert!(
                (got - clamped_neg).abs() <= 1e-6,
                "seed={seed:#x} case={case_idx} idx={i}: orig={orig} got={got} expected={clamped_neg}"
            );
        } else {
            let err = (got - orig).abs();
            assert!(
                err <= max_expected_err,
                "seed={seed:#x} case={case_idx} idx={i}: orig={orig} got={got} err={err} > {max_expected_err}"
            );
        }
    }
}

#[test]
fn wav_decode_multi_format_and_channels_properties() {
    let formats = [
        (SampleFormat::Int, 8u16),
        (SampleFormat::Int, 16),
        (SampleFormat::Int, 24),
        (SampleFormat::Int, 32),
        (SampleFormat::Float, 32),
    ];
    let channels_list = [1u16, 2, 4];
    let sample_rates = [16_000u32, 24_000, 48_000];

    for &(fmt, bits) in &formats {
        for &ch in &channels_list {
            for &sr in &sample_rates {
                let frames = 137;
                let wav = build_wav_bytes(sr, ch, bits, fmt, frames);
                let decoded = decode_wav(&wav).unwrap_or_else(|e| {
                    panic!("decode failed for {fmt:?} {bits}-bit {ch}ch {sr}Hz: {e:#}")
                });
                assert_eq!(decoded.sample_rate, sr);
                assert_eq!(decoded.samples.len(), frames);
                assert!(decoded.samples.iter().all(|s| s.is_finite()));
            }
        }
    }
}

#[test]
fn wav_resample_linear_properties() {
    const SEED: u64 = 0x5EED_CAFE_0002_2026;
    let mut rng = SplitMix64::new(SEED);
    let rates = [8_000u32, 16_000, 22_050, 24_000, 44_100, 48_000];

    assert!(resample_linear(&[], 24_000, 16_000).is_empty());
    assert!(resample_linear(&[0.5], 0, 16_000).is_empty());
    assert!(resample_linear(&[0.5], 16_000, 0).is_empty());

    for iter in 0..100 {
        let from = *rng.choose(&rates);
        let to = *rng.choose(&rates);
        let len = 1 + rng.next_usize(1_000);
        let input: Vec<f32> = (0..len).map(|_| rng.next_f32_unit()).collect();
        let out = resample_linear(&input, from, to);

        let expected_len = if from == to {
            len
        } else {
            ((len as f64) * (to as f64) / (from as f64))
                .round()
                .max(1.0) as usize
        };
        assert_eq!(out.len(), expected_len, "seed={SEED:#x} iter={iter}");

        if from == to {
            assert_eq!(out, input);
        }

        let min_in = input.iter().copied().fold(f32::INFINITY, f32::min) - 1e-5;
        let max_in = input.iter().copied().fold(f32::NEG_INFINITY, f32::max) + 1e-5;
        for &s in &out {
            assert!(
                s.is_finite() && s >= min_in && s <= max_in,
                "seed={SEED:#x} iter={iter}: out sample {s} outside [{min_in}, {max_in}]"
            );
        }
    }
}

#[test]
fn wav_decode_fuzz_corpus_panic_free() {
    const SEED: u64 = 0x5EED_CAFE_0003_2026;
    let mut rng = SplitMix64::new(SEED);
    let mut corpus: Vec<(&'static str, Vec<u8>)> = Vec::with_capacity(800);

    // 1. Canonical valid templates used for truncation & mutation.
    let pcm16_mono = encode_wav_pcm16(&AudioBuffer::new(vec![0.1, -0.2, 0.3, -0.4], 24_000))
        .expect("encode template");
    let f32_stereo = build_wav_bytes(16_000, 2, 32, SampleFormat::Float, 8);
    let pcm24_mono = build_wav_bytes(22_050, 1, 24, SampleFormat::Int, 5);

    // 2. Empty & every truncation of valid PCM16 WAV.
    for cut in 0..pcm16_mono.len() {
        corpus.push(("truncated_pcm16", pcm16_mono[..cut].to_vec()));
    }
    // Truncations of stereo float WAV.
    for cut in (0..f32_stereo.len()).step_by(3) {
        corpus.push(("truncated_f32_stereo", f32_stereo[..cut].to_vec()));
    }

    // 3. Corrupt RIFF / WAVE magic headers.
    for (riff, wave) in [
        (b"RIFX", b"WAVE"),
        (b"RF64", b"WAVE"),
        (b"RIFF", b"AVI "),
        (b"RIFF", b"WEBP"),
        (b"JUNK", b"JUNK"),
        (b"\0\0\0\0", b"\0\0\0\0"),
    ] {
        corpus.push((
            "corrupt_magic",
            craft_raw_wav(riff, 36, wave, 16, 1, 1, 16_000, 32_000, 2, 16, 0, &[]),
        ));
    }

    // 4. Huge / pathological chunk sizes (must NOT panic or OOM).
    for huge in [u32::MAX, 0x8000_0000, 0x7FFF_FFFF, 0x4000_0000, 0x0100_0000, 12] {
        corpus.push((
            "huge_riff_size",
            craft_raw_wav(b"RIFF", huge, b"WAVE", 16, 1, 1, 16_000, 32_000, 2, 16, 4, &[0, 0, 0, 0]),
        ));
        corpus.push((
            "huge_fmt_size",
            craft_raw_wav(b"RIFF", 64, b"WAVE", huge, 1, 1, 16_000, 32_000, 2, 16, 0, &[]),
        ));
        corpus.push((
            "huge_data_size",
            craft_raw_wav(b"RIFF", 64, b"WAVE", 16, 1, 1, 16_000, 32_000, 2, 16, huge, &[1, 2, 3, 4]),
        ));
    }

    // 5. Bad bits_per_sample values.
    for bits in [0u16, 1, 4, 7, 12, 15, 20, 31, 33, 48, 64, 128, 255, u16::MAX] {
        let ba = bits / 8;
        corpus.push((
            "bad_bits_int",
            craft_raw_wav(b"RIFF", 44, b"WAVE", 16, 1, 1, 16_000, 16_000 * ba as u32, ba, bits, 8, &[0; 8]),
        ));
        corpus.push((
            "bad_bits_float",
            craft_raw_wav(b"RIFF", 44, b"WAVE", 16, 3, 1, 16_000, 16_000 * ba as u32, ba, bits, 8, &[0; 8]),
        ));
    }

    // 6. Bad channel counts.
    for ch in [0u16, 3, 5, 8, 64, 255, u16::MAX] {
        let ba = ch.wrapping_mul(2);
        let br = 16_000u32.wrapping_mul(ba as u32);
        corpus.push((
            "bad_channels",
            craft_raw_wav(b"RIFF", 48, b"WAVE", 16, 1, ch, 16_000, br, ba, 16, 12, &[0x11; 12]),
        ));
    }

    // 7. Bad audio_format codes, zero sample_rate, zero byte_rate, zero block_align.
    for fmt in [0u16, 2, 6, 7, 0x0011, 0xFFFE, 0xFFFF] {
        corpus.push((
            "bad_audio_format",
            craft_raw_wav(b"RIFF", 44, b"WAVE", 16, fmt, 1, 16_000, 32_000, 2, 16, 8, &[0; 8]),
        ));
    }
    corpus.push((
        "zero_sample_rate",
        craft_raw_wav(b"RIFF", 40, b"WAVE", 16, 1, 1, 0, 0, 2, 16, 4, &[0; 4]),
    ));
    corpus.push((
        "zero_byte_rate",
        craft_raw_wav(b"RIFF", 40, b"WAVE", 16, 1, 1, 16_000, 0, 2, 16, 4, &[0; 4]),
    ));
    corpus.push((
        "zero_block_align",
        craft_raw_wav(b"RIFF", 40, b"WAVE", 16, 1, 1, 16_000, 32_000, 0, 16, 4, &[0; 4]),
    ));
    corpus.push((
        "odd_data_len_pcm16",
        craft_raw_wav(b"RIFF", 39, b"WAVE", 16, 1, 1, 16_000, 32_000, 2, 16, 3, &[1, 2, 3]),
    ));
    corpus.push((
        "partial_stereo_frame",
        craft_raw_wav(b"RIFF", 42, b"WAVE", 16, 1, 2, 16_000, 64_000, 4, 16, 6, &[1, 2, 3, 4, 5, 6]),
    ));

    // 8. Non-WAV garbage & extra/duplicate chunks.
    for garbage in [
        &b""[..],
        b"not-a-wav",
        b"RIFF",
        b"RIFF\0\0\0\0WAVE",
        b"RIFF\x24\0\0\0WAVEfmt \x10\0\0\0",
        b"RIFF\x24\0\0\0WAVEdata\x00\x00\x00\x00",
        b"RIFF\x24\0\0\0WAVEJUNK\x04\0\0\0abcd",
    ] {
        corpus.push(("garbage", garbage.to_vec()));
    }
    let mut dup_fmt = pcm16_mono.clone();
    dup_fmt.extend_from_slice(&pcm16_mono[12..36]);
    corpus.push(("duplicate_fmt_chunk", dup_fmt));

    // 9. Deterministic mutation fuzzing (400 cases).
    let templates = [&pcm16_mono, &f32_stereo, &pcm24_mono];
    for _ in 0..400 {
        let mut buf = (*rng.choose(&templates)).clone();
        let ops = 1 + rng.next_usize(5);
        for _ in 0..ops {
            if buf.is_empty() {
                break;
            }
            match rng.next_usize(5) {
                0 => {
                    // Single byte overwrite.
                    let idx = rng.next_usize(buf.len());
                    buf[idx] = (rng.next_u64() & 0xFF) as u8;
                }
                1 => {
                    // Bit flip.
                    let idx = rng.next_usize(buf.len());
                    let bit = 1u8 << rng.next_usize(8);
                    buf[idx] ^= bit;
                }
                2 => {
                    // Truncate.
                    let cut = rng.next_usize(buf.len());
                    buf.truncate(cut);
                }
                3 => {
                    // Smash a 4-byte field with edge integer.
                    if buf.len() >= 4 {
                        let idx = rng.next_usize(buf.len() - 3);
                        let val = *rng.choose(&[0u32, 1, 0xFFFF, 0x7FFF_FFFF, u32::MAX]);
                        buf[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
                    }
                }
                _ => {
                    // Append random bytes.
                    let extra = rng.next_usize(24);
                    buf.extend_from_slice(&rng.next_bytes(extra));
                }
            }
        }
        corpus.push(("mutated", buf));
    }

    // 10. Pure random byte blobs (180 cases).
    for _ in 0..180 {
        let len = rng.next_usize(512);
        corpus.push(("random_bytes", rng.next_bytes(len)));
    }

    assert!(
        corpus.len() >= 600,
        "expected >= 600 fuzz cases, got {}",
        corpus.len()
    );

    // Execute every case under catch_unwind: zero panics allowed!
    for (idx, (kind, bytes)) in corpus.iter().enumerate() {
        let res = catch_unwind(AssertUnwindSafe(|| decode_wav(bytes)));
        assert!(
            res.is_ok(),
            "PANIC in decode_wav! seed={SEED:#x} case={idx} kind={kind} len={}",
            bytes.len()
        );
    }

    // Sanity check: obviously invalid inputs must return Err.
    assert!(decode_wav(b"").is_err());
    assert!(decode_wav(b"not-a-wav").is_err());
    assert!(decode_wav(&craft_raw_wav(
        b"RIFF", 44, b"WAVE", 16, 1, 1, 16_000, 0, 0, 0, 0, &[]
    ))
    .is_err());
    assert!(decode_wav(&craft_raw_wav(
        b"RIFF", 44, b"WAVE", 16, 1, 1, 16_000, 128_000, 8, 64, 8, &[0; 8]
    ))
    .is_err());
}

// ---------------------------------------------------------------------------
// 2. ProfileStore Stateful CRUD Oracle Property Test (200+ sequences)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct OracleSample {
    id: String,
    profile_id: String,
    audio_path: String,
    reference_text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OracleProfile {
    id: String,
    name: String,
    description: Option<String>,
    language: String,
    voice_type: String,
    default_engine: Option<String>,
    samples: Vec<OracleSample>,
}

fn verify_store_matches_oracle(
    store: &ProfileStore,
    oracle: &BTreeMap<String, OracleProfile>,
    data_dir: &Path,
    ctx: &str,
) {
    let listed = store
        .list_profiles()
        .unwrap_or_else(|e| panic!("{ctx}: list_profiles failed: {e:#}"));
    assert_eq!(
        listed.len(),
        oracle.len(),
        "{ctx}: profile count mismatch (store={} oracle={})",
        listed.len(),
        oracle.len()
    );

    let mut seen = BTreeMap::new();
    for p in listed {
        let exp = oracle
            .get(&p.id)
            .unwrap_or_else(|| panic!("{ctx}: unexpected profile {} in store", p.id));
        assert_eq!(p.name, exp.name, "{ctx}: name mismatch for {}", p.id);
        assert_eq!(
            p.description, exp.description,
            "{ctx}: description mismatch for {}",
            p.id
        );
        assert_eq!(p.language, exp.language, "{ctx}: language mismatch for {}", p.id);
        assert_eq!(
            p.voice_type, exp.voice_type,
            "{ctx}: voice_type mismatch for {}",
            p.id
        );
        assert_eq!(
            p.default_engine, exp.default_engine,
            "{ctx}: default_engine mismatch for {}",
            p.id
        );
        assert_eq!(
            p.sample_count,
            exp.samples.len(),
            "{ctx}: sample_count mismatch for {}",
            p.id
        );
        assert_eq!(
            p.samples.len(),
            exp.samples.len(),
            "{ctx}: samples.len() mismatch for {}",
            p.id
        );
        for (got_s, exp_s) in p.samples.iter().zip(exp.samples.iter()) {
            assert_eq!(got_s.id, exp_s.id, "{ctx}: sample id mismatch");
            assert_eq!(
                got_s.profile_id, exp_s.profile_id,
                "{ctx}: sample profile_id mismatch"
            );
            assert_eq!(
                got_s.audio_path, exp_s.audio_path,
                "{ctx}: sample audio_path mismatch"
            );
            assert_eq!(
                got_s.reference_text, exp_s.reference_text,
                "{ctx}: sample reference_text mismatch"
            );
            let resolved = got_s
                .resolved_path
                .as_ref()
                .unwrap_or_else(|| panic!("{ctx}: missing resolved_path for {}", got_s.id));
            assert!(
                resolved.starts_with(data_dir) && resolved.is_file(),
                "{ctx}: resolved sample path invalid or escaped: {}",
                resolved.display()
            );
        }
        assert!(
            seen.insert(p.id.clone(), ()).is_none(),
            "{ctx}: duplicate profile id {} in list_profiles",
            p.id
        );
    }
}

#[test]
fn profile_store_stateful_crud_oracle() {
    const SEED: u64 = 0x5EED_CAFE_0004_2026;
    const NUM_SEQUENCES: usize = 220;
    const OPS_PER_SEQ: usize = 12;

    let started = Instant::now();
    let mut rng = SplitMix64::new(SEED);

    let valid_wav = encode_wav_pcm16(&AudioBuffer::new(vec![0.1, -0.1, 0.25, -0.25], 24_000))
        .expect("encode valid wav");
    let bad_wavs: &[&[u8]] = &[
        b"",
        b"not-a-wav",
        b"RIFF\0\0\0\0WAVE",
        b"RIFF\x24\0\0\0WAVEfmt \x10\0\0\0",
        b"RIFX\x24\0\0\0WAVEfmt \x10\0\0\0",
    ];
    let traversal_ids = [
        "",
        "   ",
        ".",
        "..",
        "../evil",
        "  ../evil  ",
        "../../etc/passwd",
        "sub/evil",
        "sub\\evil",
        "..\\evil",
        "foo\0bar",
        "../profiles",
    ];

    let mut total_ops = 0usize;

    for seq in 0..NUM_SEQUENCES {
        let parent = tempfile::tempdir().expect("tempdir");
        let data_dir = parent.path().join("data");
        std::fs::create_dir_all(&data_dir).expect("create data_dir");
        let store = ProfileStore::new(&data_dir);

        let mut oracle: BTreeMap<String, OracleProfile> = BTreeMap::new();
        let mut deleted_ids: Vec<String> = Vec::new();

        for step in 0..OPS_PER_SEQ {
            let ctx = format!("seed={SEED:#x} seq={seq} step={step}");
            total_ops += 1;

            match rng.next_usize(10) {
                // Create profile (valid or whitespace-only).
                0..=2 => {
                    if rng.next_usize(8) == 0 {
                        let bad_name = *rng.choose(&["", "   ", "\t\n  "]);
                        let res = store.create_profile(CreateProfileInput {
                            name: bad_name.to_string(),
                            ..Default::default()
                        });
                        assert!(res.is_err(), "{ctx}: blank name must fail");
                        assert_invalid_input(res.as_ref().unwrap_err(), &ctx);
                    } else {
                        let name = rng.next_profile_name();
                        let description = rng.next_opt_field();
                        let language = rng.next_opt_field();
                        let voice_type = rng.next_opt_field();
                        let default_engine = rng.next_opt_field();
                        let created = store
                            .create_profile(CreateProfileInput {
                                name: name.clone(),
                                description: description.clone(),
                                language: language.clone(),
                                voice_type: voice_type.clone(),
                                default_engine: default_engine.clone(),
                            })
                            .unwrap_or_else(|e| panic!("{ctx}: create_profile failed: {e:#}"));

                        let exp_name = name.trim().to_string();
                        let exp_desc = normalize_opt(description);
                        let exp_lang = normalize_opt(language).unwrap_or_else(|| "en".to_string());
                        let exp_vtype =
                            normalize_opt(voice_type).unwrap_or_else(|| "cloned".to_string());
                        let exp_eng = normalize_opt(default_engine);

                        assert_eq!(created.name, exp_name, "{ctx}");
                        assert_eq!(created.description, exp_desc, "{ctx}");
                        assert_eq!(created.language, exp_lang, "{ctx}");
                        assert_eq!(created.voice_type, exp_vtype, "{ctx}");
                        assert_eq!(created.default_engine, exp_eng, "{ctx}");
                        assert_eq!(created.sample_count, 0, "{ctx}");
                        assert!(created.samples.is_empty(), "{ctx}");

                        assert!(
                            oracle
                                .insert(
                                    created.id.clone(),
                                    OracleProfile {
                                        id: created.id,
                                        name: exp_name,
                                        description: exp_desc,
                                        language: exp_lang,
                                        voice_type: exp_vtype,
                                        default_engine: exp_eng,
                                        samples: Vec::new(),
                                    },
                                )
                                .is_none(),
                            "{ctx}: store generated duplicate profile id"
                        );
                    }
                }
                // Get profile (existing, padded, deleted, nonexistent, traversal).
                3..=4 => {
                    let target = match rng.next_usize(4) {
                        0 if !oracle.is_empty() => {
                            let keys: Vec<_> = oracle.keys().cloned().collect();
                            let id = rng.choose(&keys).clone();
                            if rng.next_bool() {
                                format!("  {id}  ")
                            } else {
                                id
                            }
                        }
                        1 if !deleted_ids.is_empty() => rng.choose(&deleted_ids).clone(),
                        2 => (*rng.choose(&traversal_ids)).to_string(),
                        _ => format!("missing-{:x}", rng.next_u64()),
                    };
                    let got = store
                        .get_profile(&target)
                        .unwrap_or_else(|e| panic!("{ctx}: get_profile failed: {e:#}"));
                    let expected_exists = oracle.contains_key(target.trim());
                    assert_eq!(
                        got.is_some(),
                        expected_exists,
                        "{ctx}: get_profile({target:?}) existence mismatch"
                    );
                    if let Some(prof) = got {
                        let exp = &oracle[target.trim()];
                        assert_eq!(prof.id, exp.id, "{ctx}");
                        assert_eq!(prof.sample_count, exp.samples.len(), "{ctx}");
                    }
                }
                // List profiles & compare full state against oracle.
                5 => {
                    verify_store_matches_oracle(&store, &oracle, &data_dir, &ctx);
                }
                // Add sample (valid, malformed WAV, traversal ID, missing/deleted ID).
                6..=7 => match rng.next_usize(4) {
                    0 if !oracle.is_empty() => {
                        let keys: Vec<_> = oracle.keys().cloned().collect();
                        let pid = rng.choose(&keys).clone();
                        let ref_text = rng.next_reference_text();
                        let sample = store
                            .add_sample(&pid, &valid_wav, &ref_text)
                            .unwrap_or_else(|e| panic!("{ctx}: add_sample failed: {e:#}"));
                        assert_eq!(sample.profile_id, pid, "{ctx}");
                        assert_eq!(sample.reference_text, ref_text.trim(), "{ctx}");
                        let full = data_dir.join(&sample.audio_path);
                        assert!(
                            full.starts_with(&data_dir) && full.is_file(),
                            "{ctx}: sample file missing or escaped: {}",
                            full.display()
                        );
                        oracle.get_mut(&pid).unwrap().samples.push(OracleSample {
                            id: sample.id,
                            profile_id: sample.profile_id,
                            audio_path: sample.audio_path,
                            reference_text: sample.reference_text,
                        });
                    }
                    1 if !oracle.is_empty() => {
                        let keys: Vec<_> = oracle.keys().cloned().collect();
                        let pid = rng.choose(&keys).clone();
                        let bad = *rng.choose(bad_wavs);
                        let res = store.add_sample(&pid, bad, "bad");
                        assert!(res.is_err(), "{ctx}: malformed WAV must fail");
                        assert_invalid_input(res.as_ref().unwrap_err(), &ctx);
                    }
                    2 => {
                        let bad_id = *rng.choose(&traversal_ids);
                        let res = store.add_sample(bad_id, &valid_wav, "escape");
                        assert!(res.is_err(), "{ctx}: traversal id {bad_id:?} must fail");
                        assert_invalid_input(res.as_ref().unwrap_err(), &ctx);
                    }
                    _ => {
                        let missing = if !deleted_ids.is_empty() && rng.next_bool() {
                            rng.choose(&deleted_ids).clone()
                        } else {
                            format!("missing-{:x}", rng.next_u64())
                        };
                        let res = store.add_sample(&missing, &valid_wav, "nope");
                        assert!(res.is_err(), "{ctx}: missing profile {missing:?} must fail");
                        let pe = res.as_ref().unwrap_err().downcast_ref::<ProfileError>();
                        assert_eq!(
                            pe.map(|e| e.kind),
                            Some(ProfileErrorKind::NotFound),
                            "{ctx}: expected NotFound for missing profile"
                        );
                    }
                },
                // Delete profile (valid, duplicate, nonexistent, traversal).
                _ => match rng.next_usize(4) {
                    0 if !oracle.is_empty() => {
                        let keys: Vec<_> = oracle.keys().cloned().collect();
                        let pid = rng.choose(&keys).clone();
                        let deleted = store
                            .delete_profile(&pid)
                            .unwrap_or_else(|e| panic!("{ctx}: delete_profile failed: {e:#}"));
                        assert!(deleted, "{ctx}: expected delete({pid}) == true");
                        oracle.remove(&pid);
                        deleted_ids.push(pid.clone());
                        assert!(
                            !data_dir.join("profiles").join(&pid).exists(),
                            "{ctx}: profile directory not removed for {pid}"
                        );
                    }
                    1 if !deleted_ids.is_empty() => {
                        let pid = rng.choose(&deleted_ids).clone();
                        let deleted = store
                            .delete_profile(&pid)
                            .unwrap_or_else(|e| panic!("{ctx}: duplicate delete failed: {e:#}"));
                        assert!(!deleted, "{ctx}: duplicate delete({pid}) must return false");
                    }
                    2 => {
                        let bad_id = *rng.choose(&traversal_ids);
                        let deleted = store
                            .delete_profile(bad_id)
                            .unwrap_or_else(|e| panic!("{ctx}: traversal delete failed: {e:#}"));
                        assert!(!deleted, "{ctx}: traversal delete({bad_id:?}) must return false");
                    }
                    _ => {
                        let missing = format!("missing-{:x}", rng.next_u64());
                        let deleted = store
                            .delete_profile(&missing)
                            .unwrap_or_else(|e| panic!("{ctx}: missing delete failed: {e:#}"));
                        assert!(!deleted, "{ctx}: missing delete must return false");
                    }
                },
            }
        }

        // End-of-sequence invariants: exact oracle parity via fresh handle, valid JSON,
        // zero .tmp files, zero escapes outside data_dir.
        let seq_ctx = format!("seed={SEED:#x} seq={seq} final");
        let reopened = ProfileStore::new(&data_dir);
        verify_store_matches_oracle(&reopened, &oracle, &data_dir, &seq_ctx);
        assert_no_tmp_files(&data_dir, &seq_ctx);
        assert_no_parent_escape(parent.path(), &seq_ctx);

        let json_path = data_dir.join("profiles.json");
        if json_path.is_file() {
            let raw = std::fs::read_to_string(&json_path).expect("read profiles.json");
            let parsed: serde_json::Value =
                serde_json::from_str(&raw).expect("profiles.json must be valid JSON");
            assert!(
                parsed.is_array() || parsed.is_object(),
                "{seq_ctx}: unexpected JSON root"
            );
        }
    }

    assert!(total_ops == NUM_SEQUENCES * OPS_PER_SEQ);
    // Guard against unexpected hangs while leaving plenty of headroom on slow CI disks.
    assert!(
        started.elapsed().as_secs() < 30,
        "stateful oracle test took unexpectedly long: {:?}",
        started.elapsed()
    );
}

// ---------------------------------------------------------------------------
// 3. Concurrent Multi-Task Read/Write Stress Test (8 Tokio tasks)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn profile_store_concurrent_stress_test() {
    const TASKS: usize = 8;
    const ITERS_PER_TASK: usize = 25;
    const BASE_SEED: u64 = 0x5EED_CAFE_0005_2026;

    let parent = tempfile::tempdir().expect("tempdir");
    let data_dir = parent.path().join("data");
    std::fs::create_dir_all(&data_dir).expect("create data_dir");

    let store = ProfileStore::new(&data_dir);
    let valid_wav = Arc::new(
        encode_wav_pcm16(&AudioBuffer::new(vec![0.2, -0.2, 0.4, -0.4], 24_000))
            .expect("encode wav"),
    );

    let surviving_ids = Arc::new(Mutex::new(Vec::<String>::new()));
    let shared_ids = Arc::new(Mutex::new(Vec::<String>::new()));

    let mut handles = Vec::with_capacity(TASKS);
    for task_idx in 0..TASKS {
        let store = store.clone();
        let wav = Arc::clone(&valid_wav);
        let surviving_ids = Arc::clone(&surviving_ids);
        let shared_ids = Arc::clone(&shared_ids);

        handles.push(tokio::spawn(async move {
            let mut rng = SplitMix64::new(BASE_SEED ^ ((task_idx as u64 + 1) * 0x9E37_79B9));
            let mut owned: Vec<String> = Vec::new();

            for i in 0..ITERS_PER_TASK {
                // Phase A: per-task owned profile lifecycle.
                let created = store
                    .create_profile_async(CreateProfileInput {
                        name: format!("task-{task_idx}-prof-{i}-🎙"),
                        description: Some("concurrent stress".to_string()),
                        language: Some("en".to_string()),
                        ..Default::default()
                    })
                    .await
                    .expect("concurrent create_profile_async failed");

                // Add a valid sample and confirm invalid/traversal inputs are rejected.
                let sample = store
                    .add_sample_async(&created.id, &wav, &format!("ref {task_idx}-{i}"))
                    .await
                    .expect("concurrent add_sample_async failed");
                assert_eq!(sample.profile_id, created.id);
                assert!(store
                    .add_sample_async(&created.id, b"corrupt", "bad")
                    .await
                    .is_err());
                assert!(store
                    .add_sample_async("../evil", &wav, "escape")
                    .await
                    .is_err());

                // Read back own profile and full list while other tasks mutate.
                let fetched = store
                    .get_profile_async(&created.id)
                    .await
                    .expect("concurrent get_profile_async failed")
                    .expect("owned profile must exist");
                assert_eq!(fetched.id, created.id);
                assert_eq!(fetched.sample_count, 1);
                let _all = store
                    .list_profiles_async()
                    .await
                    .expect("concurrent list_profiles_async failed");

                // Publish some IDs to a shared pool so tasks race on add_sample/delete too.
                match i % 3 {
                    0 => {
                        let deleted = store
                            .delete_profile_async(&created.id)
                            .await
                            .expect("concurrent delete owned failed");
                        assert!(deleted, "owned profile delete should return true");
                        assert!(!store
                            .delete_profile_async(&created.id)
                            .await
                            .expect("concurrent duplicate delete failed"));
                    }
                    1 => {
                        shared_ids.lock().unwrap().push(created.id);
                    }
                    _ => {
                        owned.push(created.id);
                    }
                }

                // Contend on a random shared ID (Ok or NotFound are both valid).
                let candidate = {
                    let guard = shared_ids.lock().unwrap();
                    if guard.is_empty() {
                        None
                    } else {
                        Some(rng.choose(&guard).clone())
                    }
                };
                if let Some(cid) = candidate {
                    if rng.next_bool() {
                        let res = store.add_sample_async(&cid, &wav, "race-sample").await;
                        if let Err(e) = res {
                            let pe = e.downcast_ref::<ProfileError>();
                            assert_eq!(
                                pe.map(|x| x.kind),
                                Some(ProfileErrorKind::NotFound),
                                "unexpected error during concurrent add_sample race: {e:#}"
                            );
                        }
                    } else {
                        let _ = store
                            .delete_profile_async(&cid)
                            .await
                            .expect("concurrent shared delete failed");
                    }
                }
            }

            surviving_ids.lock().unwrap().extend(owned);
        }));
    }

    for h in handles {
        h.await.expect("concurrent task panicked");
    }

    assert_no_tmp_files(&data_dir, "concurrent_stress");
    assert_no_parent_escape(parent.path(), "concurrent_stress");

    // Verify JSON on disk is valid and uncorrupted.
    let json_path = data_dir.join("profiles.json");
    let raw = std::fs::read_to_string(&json_path).expect("read profiles.json");
    let parsed: serde_json::Value =
        serde_json::from_str(&raw).expect("profiles.json corrupted after concurrent stress");
    assert!(parsed.is_array() || parsed.is_object());

    // Reopen fresh store and verify all surviving owned profiles and samples.
    let reopened = ProfileStore::new(&data_dir);
    let final_profiles = reopened
        .list_profiles_async()
        .await
        .expect("reopened list_profiles_async failed");
    let surviving = surviving_ids.lock().unwrap();
    for id in surviving.iter() {
        let p = final_profiles
            .iter()
            .find(|p| &p.id == id)
            .unwrap_or_else(|| panic!("surviving owned profile {id} missing"));
        assert_eq!(p.sample_count, 1);
        assert_eq!(p.samples.len(), 1);
    }
    for p in &final_profiles {
        assert_eq!(p.sample_count, p.samples.len());
        for s in &p.samples {
            let full = data_dir.join(&s.audio_path);
            assert!(
                full.starts_with(&data_dir) && full.is_file(),
                "sample file missing after concurrent stress: {}",
                full.display()
            );
        }
    }
}
