//! Exact pure-Rust CPU reference implementation of [`ComputeBackend`].

use anyhow::{bail, Result};
use half::bf16;

use crate::{BackendKind, ComputeBackend, DeviceInfo};

/// Reference CPU backend used as the fallback compute path and the golden
/// baseline for differential backend parity tests.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

impl CpuBackend {
    pub fn new() -> Self {
        Self
    }
}

fn check_len(name: &str, got: usize, expected: usize) -> Result<()> {
    if got != expected {
        bail!("{name}: length mismatch (got {got}, expected {expected})");
    }
    Ok(())
}

impl ComputeBackend for CpuBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn device_info(&self) -> DeviceInfo {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        DeviceInfo {
            kind: BackendKind::Cpu,
            name: format!("CPU Reference ({threads} threads)"),
            vram_bytes: None,
            compute_capability: None,
            driver_note: Some("Pure-Rust scalar reference backend".to_string()),
        }
    }

    fn matmul_f32(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
        check_len("matmul_f32 a", a.len(), m * k)?;
        check_len("matmul_f32 b", b.len(), k * n)?;
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let out_row = &mut out[i * n..(i + 1) * n];
            for (p, &a_val) in a_row.iter().enumerate() {
                let b_row = &b[p * n..(p + 1) * n];
                for j in 0..n {
                    out_row[j] += a_val * b_row[j];
                }
            }
        }
        Ok(out)
    }

    fn matmul_bf16(
        &self,
        a: &[bf16],
        b: &[bf16],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<bf16>> {
        check_len("matmul_bf16 a", a.len(), m * k)?;
        check_len("matmul_bf16 b", b.len(), k * n)?;
        let mut out = vec![bf16::ZERO; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a[i * k + p].to_f32() * b[p * n + j].to_f32();
                }
                out[i * n + j] = bf16::from_f32(acc);
            }
        }
        Ok(out)
    }

    fn rms_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        check_len("rms_norm x", x.len(), rows * cols)?;
        check_len("rms_norm weight", weight.len(), cols)?;
        if cols == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0.0f32; rows * cols];
        let inv_cols = 1.0f64 / cols as f64;
        for r in 0..rows {
            let xr = &x[r * cols..(r + 1) * cols];
            let or = &mut out[r * cols..(r + 1) * cols];
            let mean_sq = xr.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() * inv_cols;
            let inv_rms = (1.0f64 / (mean_sq + eps as f64).sqrt()) as f32;
            for c in 0..cols {
                or[c] = xr[c] * inv_rms * weight[c];
            }
        }
        Ok(out)
    }

    fn rope(
        &self,
        x: &[f32],
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> Result<Vec<f32>> {
        check_len("rope x", x.len(), seq_len * num_heads * head_dim)?;
        if !head_dim.is_multiple_of(2) {
            bail!("rope head_dim must be even, got {head_dim}");
        }
        let half = head_dim / 2;
        let mut out = x.to_vec();
        let inv_freqs: Vec<f64> = (0..half)
            .map(|i| 1.0f64 / (theta as f64).powf((2 * i) as f64 / head_dim as f64))
            .collect();
        for t in 0..seq_len {
            let pos = (pos_offset + t) as f64;
            let (cos_vals, sin_vals): (Vec<f32>, Vec<f32>) = inv_freqs
                .iter()
                .map(|&f| {
                    let angle = pos * f;
                    (angle.cos() as f32, angle.sin() as f32)
                })
                .unzip();
            for h in 0..num_heads {
                let base = (t * num_heads + h) * head_dim;
                for i in 0..half {
                    let x0 = x[base + i];
                    let x1 = x[base + i + half];
                    let c = cos_vals[i];
                    let s = sin_vals[i];
                    out[base + i] = x0 * c - x1 * s;
                    out[base + i + half] = x0 * s + x1 * c;
                }
            }
        }
        Ok(out)
    }

    fn sdpa(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        batch: usize,
        num_heads: usize,
        q_len: usize,
        kv_len: usize,
        head_dim: usize,
        causal: bool,
    ) -> Result<Vec<f32>> {
        check_len("sdpa q", q.len(), batch * num_heads * q_len * head_dim)?;
        check_len("sdpa k", k.len(), batch * num_heads * kv_len * head_dim)?;
        check_len("sdpa v", v.len(), batch * num_heads * kv_len * head_dim)?;
        if head_dim == 0 || kv_len == 0 {
            return Ok(vec![0.0f32; batch * num_heads * q_len * head_dim]);
        }
        if causal && kv_len < q_len {
            bail!("sdpa causal mask requires kv_len ({kv_len}) >= q_len ({q_len})");
        }
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let shift = kv_len.saturating_sub(q_len);
        let mut out = vec![0.0f32; batch * num_heads * q_len * head_dim];
        let mut scores = vec![0.0f32; kv_len];

        for b in 0..batch {
            for h in 0..num_heads {
                let bh_q = (b * num_heads + h) * q_len * head_dim;
                let bh_kv = (b * num_heads + h) * kv_len * head_dim;
                for qi in 0..q_len {
                    let q_slice = &q[bh_q + qi * head_dim..bh_q + (qi + 1) * head_dim];
                    let max_ki = if causal { qi + shift } else { kv_len - 1 };
                    let mut max_score = f32::NEG_INFINITY;
                    for (ki, score) in scores.iter_mut().enumerate().take(max_ki + 1) {
                        let k_slice = &k[bh_kv + ki * head_dim..bh_kv + (ki + 1) * head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += q_slice[d] * k_slice[d];
                        }
                        let s = dot * scale;
                        *score = s;
                        if s > max_score {
                            max_score = s;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for score in scores.iter_mut().take(max_ki + 1) {
                        let e = (*score - max_score).exp();
                        *score = e;
                        sum_exp += e;
                    }
                    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                    let out_slice = &mut out[bh_q + qi * head_dim..bh_q + (qi + 1) * head_dim];
                    for (ki, &w_raw) in scores.iter().enumerate().take(max_ki + 1) {
                        let w = w_raw * inv_sum;
                        let v_slice = &v[bh_kv + ki * head_dim..bh_kv + (ki + 1) * head_dim];
                        for d in 0..head_dim {
                            out_slice[d] += w * v_slice[d];
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn conv1d(
        &self,
        x: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        in_channels: usize,
        out_channels: usize,
        seq_len: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Vec<f32>> {
        if groups == 0 || stride == 0 || dilation == 0 || kernel_size == 0 {
            bail!("conv1d groups, stride, dilation, and kernel_size must be > 0");
        }
        if !in_channels.is_multiple_of(groups) || !out_channels.is_multiple_of(groups) {
            bail!(
                "conv1d channels ({in_channels}, {out_channels}) must be divisible by groups ({groups})"
            );
        }
        let in_per_group = in_channels / groups;
        let out_per_group = out_channels / groups;
        check_len("conv1d x", x.len(), in_channels * seq_len)?;
        check_len(
            "conv1d weight",
            weight.len(),
            out_channels * in_per_group * kernel_size,
        )?;
        if let Some(b) = bias {
            check_len("conv1d bias", b.len(), out_channels)?;
        }
        let eff_k = dilation * (kernel_size - 1) + 1;
        let padded = seq_len + 2 * padding;
        if padded < eff_k {
            bail!("conv1d effective kernel ({eff_k}) exceeds padded sequence length ({padded})");
        }
        let out_len = (padded - eff_k) / stride + 1;
        let mut out = vec![0.0f32; out_channels * out_len];

        for g in 0..groups {
            let ic_start = g * in_per_group;
            let oc_start = g * out_per_group;
            for oc_local in 0..out_per_group {
                let oc = oc_start + oc_local;
                let b_val = bias.map(|b| b[oc]).unwrap_or(0.0);
                for t in 0..out_len {
                    let mut acc = b_val;
                    let base_pos = (t * stride) as isize - padding as isize;
                    for ic_local in 0..in_per_group {
                        let ic = ic_start + ic_local;
                        let w_base = (oc * in_per_group + ic_local) * kernel_size;
                        let x_base = ic * seq_len;
                        for k in 0..kernel_size {
                            let pos = base_pos + (k * dilation) as isize;
                            if pos >= 0 && (pos as usize) < seq_len {
                                acc += x[x_base + pos as usize] * weight[w_base + k];
                            }
                        }
                    }
                    out[oc * out_len + t] = acc;
                }
            }
        }
        Ok(out)
    }

    fn softmax(&self, x: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
        check_len("softmax x", x.len(), rows * cols)?;
        if cols == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let xr = &x[r * cols..(r + 1) * cols];
            let or = &mut out[r * cols..(r + 1) * cols];
            let max_v = xr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for c in 0..cols {
                let e = (xr[c] - max_v).exp();
                or[c] = e;
                sum += e;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for v in or.iter_mut() {
                *v *= inv;
            }
        }
        Ok(out)
    }
}
