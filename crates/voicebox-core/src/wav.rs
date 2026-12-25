//! WAV encoding/decoding (PCM 16-bit mono) and simple linear resampling.

use std::io::Cursor;

use anyhow::{bail, Context, Result};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};

use crate::AudioBuffer;

/// Minimum supported sample rate for decoded WAV inputs (Hz).
pub const MIN_SAMPLE_RATE: u32 = 4_000;
/// Maximum supported sample rate for decoded WAV inputs (Hz).
pub const MAX_SAMPLE_RATE: u32 = 192_000;
/// Maximum output sample count permitted by [`try_resample_linear`] (10 min @ 48 kHz).
pub const MAX_RESAMPLED_SAMPLES: usize = 10 * 60 * 48_000;

/// Encode a mono [`AudioBuffer`] as a 16-bit signed little-endian PCM WAV file.
pub fn encode_wav_pcm16(audio: &AudioBuffer) -> Result<Vec<u8>> {
    if audio.sample_rate == 0 {
        bail!("cannot encode WAV with sample_rate = 0");
    }
    let spec = WavSpec {
        channels: 1,
        sample_rate: audio.sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(44 + audio.samples.len() * 2));
    {
        let mut writer = WavWriter::new(&mut cursor, spec).context("failed to init WAV writer")?;
        for &s in &audio.samples {
            let clamped = s.clamp(-1.0, 1.0);
            let sample = (clamped * i16::MAX as f32).round() as i16;
            writer
                .write_sample(sample)
                .context("failed to write WAV sample")?;
        }
        writer.finalize().context("failed to finalize WAV")?;
    }
    Ok(cursor.into_inner())
}

/// Decode a WAV byte buffer (8/16/24/32-bit int or 32-bit float) into mono `f32` samples.
pub fn decode_wav(bytes: &[u8]) -> Result<AudioBuffer> {
    let reader = WavReader::new(Cursor::new(bytes)).context("invalid WAV header")?;
    let spec = reader.spec();
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&spec.sample_rate) {
        bail!(
            "unsupported WAV sample rate {} Hz (expected {MIN_SAMPLE_RATE}..={MAX_SAMPLE_RATE} Hz)",
            spec.sample_rate
        );
    }
    let channels = spec.channels.max(1) as usize;
    let raw: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => reader
            .into_samples::<f32>()
            .map(|s| {
                let v = s.context("bad f32 WAV sample")?;
                if !v.is_finite() {
                    bail!("non-finite f32 WAV sample");
                }
                Ok(v)
            })
            .collect::<Result<Vec<_>>>()?,
        (SampleFormat::Int, 8) => reader
            .into_samples::<i8>()
            .map(|s| s.map(|v| v as f32 / 128.0).context("bad i8 WAV sample"))
            .collect::<Result<Vec<_>>>()?,
        (SampleFormat::Int, 16) => reader
            .into_samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0).context("bad i16 WAV sample"))
            .collect::<Result<Vec<_>>>()?,
        (SampleFormat::Int, 24) => reader
            .into_samples::<i32>()
            .map(|s| {
                s.map(|v| v as f32 / 8_388_608.0)
                    .context("bad i24 WAV sample")
            })
            .collect::<Result<Vec<_>>>()?,
        (SampleFormat::Int, 32) => reader
            .into_samples::<i32>()
            .map(|s| {
                s.map(|v| v as f32 / 2_147_483_648.0)
                    .context("bad i32 WAV sample")
            })
            .collect::<Result<Vec<_>>>()?,
        (fmt, bits) => bail!("unsupported WAV format: {fmt:?} {bits}-bit"),
    };

    let samples = if channels == 1 {
        raw
    } else {
        raw.chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    };

    Ok(AudioBuffer::new(samples, spec.sample_rate))
}

/// Linearly resample mono `f32` samples from `from_rate` to `to_rate`,
/// returning an error if the output would exceed [`MAX_RESAMPLED_SAMPLES`].
pub fn try_resample_linear(samples: &[f32], from_rate: u32, to_rate: u32) -> Result<Vec<f32>> {
    if samples.is_empty() || from_rate == 0 || to_rate == 0 {
        return Ok(Vec::new());
    }
    if from_rate == to_rate {
        if samples.len() > MAX_RESAMPLED_SAMPLES {
            bail!(
                "resampled audio length {} exceeds maximum ({MAX_RESAMPLED_SAMPLES} samples)",
                samples.len()
            );
        }
        return Ok(samples.to_vec());
    }
    let raw_out_len = (samples.len() as f64) * (to_rate as f64) / (from_rate as f64);
    if !raw_out_len.is_finite() || raw_out_len > MAX_RESAMPLED_SAMPLES as f64 {
        bail!(
            "resampled audio length exceeds maximum ({MAX_RESAMPLED_SAMPLES} samples)"
        );
    }
    let out_len = raw_out_len.round().max(1.0) as usize;
    if out_len > MAX_RESAMPLED_SAMPLES {
        bail!(
            "resampled audio length {out_len} exceeds maximum ({MAX_RESAMPLED_SAMPLES} samples)"
        );
    }
    let ratio = from_rate as f64 / to_rate as f64;
    let last = samples.len() - 1;
    Ok((0..out_len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let idx = (pos.floor() as usize).min(last);
            let next = (idx + 1).min(last);
            let frac = (pos - idx as f64) as f32;
            samples[idx] * (1.0 - frac) + samples[next] * frac
        })
        .collect())
}

/// Linearly resample mono `f32` samples from `from_rate` to `to_rate`.
///
/// Returns an empty `Vec` if the output would exceed [`MAX_RESAMPLED_SAMPLES`].
/// Prefer [`try_resample_linear`] when handling untrusted audio inputs.
pub fn resample_linear(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    try_resample_linear(samples, from_rate, to_rate).unwrap_or_default()
}
