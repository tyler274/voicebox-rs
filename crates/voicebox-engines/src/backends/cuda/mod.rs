//! Candle-CUDA compute backend targeting SM 8.9 (RTX 4090).
//!
//! Requires building with `--features cuda` in an environment providing the
//! CUDA toolkit (`nvcc`, `cuda.h`, `libcudart`, `libcublas`). On NixOS hosts
//! without `nvcc` on `PATH`, enter a CUDA dev shell (e.g.
//! `nix shell nixpkgs#cudaPackages.cudatoolkit`).

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::softmax_last_dim;
use voicebox_core::{bf16, BackendKind, ComputeBackend, DeviceInfo};

/// Candle CUDA backend executing [`ComputeBackend`] ops on a CUDA device.
pub struct CandleCudaBackend {
    device: Device,
    ordinal: usize,
}

impl CandleCudaBackend {
    /// Initialize Candle CUDA on device `ordinal` (typically `0` for RTX 4090).
    pub fn new(ordinal: usize) -> Result<Self> {
        let device = Device::new_cuda(ordinal)
            .with_context(|| format!("failed to initialize Candle CUDA device {ordinal}"))?;
        Ok(Self { device, ordinal })
    }

    /// Access the underlying Candle CUDA device.
    pub fn device(&self) -> &Device {
        &self.device
    }
}

impl ComputeBackend for CandleCudaBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cuda
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            kind: BackendKind::Cuda,
            name: format!("Candle CUDA device {}", self.ordinal),
            vram_bytes: None,
            compute_capability: Some((8, 9)),
            driver_note: Some("candle-core CUDA backend (requires nvcc / CUDA toolkit)".to_string()),
        }
    }

    fn matmul_f32(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
        if a.len() != m * k || b.len() != k * n {
            bail!("matmul_f32 shape mismatch");
        }
        let ta = Tensor::from_slice(a, (m, k), &self.device)?;
        let tb = Tensor::from_slice(b, (k, n), &self.device)?;
        let tc = ta.matmul(&tb)?;
        Ok(tc.flatten_all()?.to_vec1::<f32>()?)
    }

    fn matmul_bf16(
        &self,
        a: &[bf16],
        b: &[bf16],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<bf16>> {
        if a.len() != m * k || b.len() != k * n {
            bail!("matmul_bf16 shape mismatch");
        }
        let ta = Tensor::from_slice(a, (m, k), &self.device)?;
        let tb = Tensor::from_slice(b, (k, n), &self.device)?;
        let tc = ta.matmul(&tb)?;
        Ok(tc.flatten_all()?.to_vec1::<bf16>()?)
    }

    fn rms_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        if x.len() != rows * cols || weight.len() != cols {
            bail!("rms_norm shape mismatch");
        }
        if cols == 0 {
            return Ok(Vec::new());
        }
        let tx = Tensor::from_slice(x, (rows, cols), &self.device)?;
        let tw = Tensor::from_slice(weight, (1, cols), &self.device)?;
        let norm_x = tx.sqr()?.mean_keepdim(1)?.affine(1.0, eps as f64)?.sqrt()?;
        let out = tx.broadcast_div(&norm_x)?.broadcast_mul(&tw)?;
        Ok(out.flatten_all()?.to_vec1::<f32>()?)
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
        if x.len() != seq_len * num_heads * head_dim {
            bail!("rope shape mismatch");
        }
        if !head_dim.is_multiple_of(2) {
            bail!("rope head_dim must be even, got {head_dim}");
        }
        let half = head_dim / 2;
        let mut cos_v = Vec::with_capacity(seq_len * half);
        let mut sin_v = Vec::with_capacity(seq_len * half);
        for t in 0..seq_len {
            let pos = (pos_offset + t) as f64;
            for i in 0..half {
                let inv_freq = 1.0f64 / (theta as f64).powf((2 * i) as f64 / head_dim as f64);
                let ang = pos * inv_freq;
                cos_v.push(ang.cos() as f32);
                sin_v.push(ang.sin() as f32);
            }
        }
        // [seq_len, num_heads, head_dim]
        let tx = Tensor::from_slice(x, (seq_len, num_heads, head_dim), &self.device)?;
        let x1 = tx.narrow(2, 0, half)?;
        let x2 = tx.narrow(2, half, half)?;
        let cos = Tensor::from_slice(&cos_v, (seq_len, 1, half), &self.device)?;
        let sin = Tensor::from_slice(&sin_v, (seq_len, 1, half), &self.device)?;
        let out1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let out2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
        let out = Tensor::cat(&[&out1, &out2], 2)?;
        Ok(out.flatten_all()?.to_vec1::<f32>()?)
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
        if q.len() != batch * num_heads * q_len * head_dim
            || k.len() != batch * num_heads * kv_len * head_dim
            || v.len() != batch * num_heads * kv_len * head_dim
        {
            bail!("sdpa shape mismatch");
        }
        if head_dim == 0 || kv_len == 0 {
            return Ok(vec![0.0f32; batch * num_heads * q_len * head_dim]);
        }
        if causal && kv_len < q_len {
            bail!("sdpa causal mask requires kv_len >= q_len");
        }
        let tq = Tensor::from_slice(q, (batch, num_heads, q_len, head_dim), &self.device)?;
        let tk = Tensor::from_slice(k, (batch, num_heads, kv_len, head_dim), &self.device)?;
        let tv = Tensor::from_slice(v, (batch, num_heads, kv_len, head_dim), &self.device)?;
        let scale = 1.0 / (head_dim as f64).sqrt();
        let mut att = (tq.matmul(&tk.transpose(2, 3)?)? * scale)?;
        if causal {
            let shift = kv_len - q_len;
            let mut mask = vec![0.0f32; q_len * kv_len];
            for qi in 0..q_len {
                for ki in (qi + shift + 1)..kv_len {
                    mask[qi * kv_len + ki] = f32::NEG_INFINITY;
                }
            }
            let mask_t = Tensor::from_slice(&mask, (1, 1, q_len, kv_len), &self.device)?;
            att = att.broadcast_add(&mask_t)?;
        }
        let probs = softmax_last_dim(&att)?;
        let out = probs.matmul(&tv)?;
        Ok(out.flatten_all()?.to_vec1::<f32>()?)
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
        let in_per_group = in_channels / groups;
        let tx = Tensor::from_slice(x, (1, in_channels, seq_len), &self.device)?;
        let tw = Tensor::from_slice(
            weight,
            (out_channels, in_per_group, kernel_size),
            &self.device,
        )?;
        let mut out = tx.conv1d(&tw, padding, stride, dilation, groups)?;
        if let Some(b) = bias {
            let tb = Tensor::from_slice(b, (1, out_channels, 1), &self.device)?;
            out = out.broadcast_add(&tb)?;
        }
        Ok(out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
    }

    fn softmax(&self, x: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
        if x.len() != rows * cols {
            bail!("softmax shape mismatch");
        }
        if cols == 0 {
            return Ok(Vec::new());
        }
        let tx = Tensor::from_slice(x, (rows, cols), &self.device)?;
        let out = softmax_last_dim(&tx)?;
        Ok(out.flatten_all()?.to_vec1::<f32>()?)
    }

    fn sync(&self) -> Result<()> {
        self.device.synchronize()?;
        Ok(())
    }

    fn transfer_roundtrip_f32(&self, data: &[f32]) -> Result<Vec<f32>> {
        let t = Tensor::from_slice(data, data.len(), &self.device)?;
        Ok(t.to_vec1::<f32>()?)
    }
}
