//! Official **NVIDIA `cuda-rust` (`cutile-rs`)** compute backend targeting
//! SM 8.9 (RTX 4090) via `tileiras` 13.4.92.
//!
//! Uses upstream `cutile-kernels` directly:
//! - `matmul_f32` / `matmul_bf16`: `cutile_kernels::cutile::linalg::kernels::gemm`
//! - `rms_norm`: `cutile_kernels::cutile::rowwise::kernels::rms_norm`
//! - `softmax`: `cutile_kernels::cutile::rowwise::kernels::softmax`
//! - `sdpa`: `cutile_kernels::cutile::attention_f32::kernels::fmha`
//! - `rope`: custom `#[cutile::module]` `rope_seq_f32` kernel (GPT-NeoX rotate-half)
//! - `conv1d`: grouped im2col lowering dispatched through `cutile_kernels::...::gemm`

use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{bail, Result};
use cuda_async::device_operation::DeviceOp;
use cuda_core::{Context as CudaContext, Stream};
use cutile::prelude::*;
use cutile_kernels::cutile::attention_f32::kernels::fmha;
use cutile_kernels::cutile::linalg::kernels::gemm;
use cutile_kernels::cutile::rowwise::kernels::{rms_norm as ct_rms_norm, softmax as ct_softmax};
use voicebox_core::{bf16, BackendKind, ComputeBackend, DeviceInfo};

const NIX_TILEIRAS: &str =
    "/nix/store/0pzgh349nwwly0329r2cy5ql1qqwi6c4-cuda13.4-cuda_tileiras-13.4.92/bin/tileiras";

/// Custom `#[cutile::module]` implementing GPT-NeoX rotate-half RoPE in FP32.
#[cutile::module]
pub mod voicebox_rope_f32_module {
    use cutile::core::*;

    /// Applies rotate-half RoPE over `[seq_len, num_heads, head_dim]`.
    /// Grid: `(seq_len, num_heads, 2)` where `pid.2 == 0` writes the lower half
    /// and `pid.2 == 1` writes the upper half.
    #[cutile::entry(print_ir = false)]
    pub fn rope_seq_f32<const D: i32, const HALF_D: i32>(
        out: &mut Tensor<f32, { [1, 1, HALF_D] }>,
        x: &Tensor<f32, { [-1, -1, D] }>,
        inv_freq: &Tensor<f32, { [HALF_D] }>,
        pos_offset: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let seq_idx = pid.0;
        let head_idx = pid.1;
        let half_idx = pid.2;

        let x_part: Partition<f32, { [1, 1, HALF_D] }> = x.partition(const_shape![1, 1, HALF_D]);
        let x_lo: Tile<f32, { [1, 1, HALF_D] }> = x_part.load([seq_idx, head_idx, 0i32]);
        let x_hi: Tile<f32, { [1, 1, HALF_D] }> = x_part.load([seq_idx, head_idx, 1i32]);

        let inv_part = inv_freq.partition(const_shape![HALF_D]);
        let freq: Tile<f32, { [HALF_D] }> = inv_part.load([0i32]);
        let pos_i: i32 = pos_offset + seq_idx;
        let pos: f32 = convert_scalar(pos_i);
        let pos: Tile<f32, { [HALF_D] }> = pos.broadcast(const_shape![HALF_D]);
        let theta: Tile<f32, { [1, 1, HALF_D] }> =
            (pos * freq).reshape(const_shape![1, 1, HALF_D]);
        let cos_t = cos(theta);
        let sin_t = sin(theta);

        if half_idx == 0i32 {
            out.store(x_lo * cos_t - x_hi * sin_t);
        } else {
            out.store(x_hi * cos_t + x_lo * sin_t);
        }
    }
}

use voicebox_rope_f32_module::rope_seq_f32;

/// Compute backend powered by official NVIDIA `cuda-rust` (`cutile-rs`).
pub struct CuTileBackend {
    ctx: Arc<CudaContext>,
    stream: Arc<Stream>,
    device_name: String,
    cc: (u32, u32),
    lock: Mutex<()>,
}

// `cutile` stream operations are serialized behind `self.lock`.
unsafe impl Send for CuTileBackend {}
unsafe impl Sync for CuTileBackend {}

fn ensure_tileiras_env() {
    if std::env::var_os("CUTILE_TILEIRAS_PATH").is_none() && Path::new(NIX_TILEIRAS).is_file() {
        // SAFETY: called once during backend initialization before launching JIT compiles.
        unsafe {
            std::env::set_var("CUTILE_TILEIRAS_PATH", NIX_TILEIRAS);
        }
    }
}

fn pad_2d(src: &[f32], rows: usize, cols: usize, pad_rows: usize, pad_cols: usize) -> Vec<f32> {
    if rows == pad_rows && cols == pad_cols {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; pad_rows * pad_cols];
    for r in 0..rows {
        out[r * pad_cols..r * pad_cols + cols].copy_from_slice(&src[r * cols..(r + 1) * cols]);
    }
    out
}

fn unpad_2d(src: &[f32], rows: usize, cols: usize, pad_cols: usize) -> Vec<f32> {
    if cols == pad_cols && src.len() == rows * cols {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        out.extend_from_slice(&src[r * pad_cols..r * pad_cols + cols]);
    }
    out
}

fn round_up(x: usize, mult: usize) -> usize {
    x.max(1).div_ceil(mult) * mult
}

impl CuTileBackend {
    pub fn new(ordinal: usize) -> Result<Self> {
        ensure_tileiras_env();
        let ctx = CudaContext::new(ordinal)
            .map_err(|e| anyhow::anyhow!("cuTile Context::new({ordinal}) failed: {e}"))?;
        let stream = ctx
            .new_stream()
            .map_err(|e| anyhow::anyhow!("cuTile new_stream failed: {e}"))?;
        let (maj, min) = ctx
            .compute_capability()
            .map_err(|e| anyhow::anyhow!("cuTile compute_capability failed: {e}"))?;
        let device_name = ctx.name().unwrap_or_else(|_| format!("CUDA device {ordinal}"));
        Ok(Self {
            ctx,
            stream,
            device_name,
            cc: (maj as u32, min as u32),
            lock: Mutex::new(()),
        })
    }

    fn upload_f32(&self, data: &[f32], shape: &[usize]) -> Result<Tensor<f32>> {
        api::copy_host_vec_to_device(&Arc::new(data.to_vec()))
            .reshape(shape)
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile upload failed: {e}"))
    }

    fn gemm_f32_internal(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        let (bm, bn, bk) = (16usize, 32usize, 16usize);
        let mp = round_up(m, bm);
        let np = round_up(n, bn);
        let kp = round_up(k, bk);

        let a_pad = pad_2d(a, m, k, mp, kp);
        let b_pad = pad_2d(b, k, n, kp, np);

        let x = self.upload_f32(&a_pad, &[mp, kp])?;
        let y = self.upload_f32(&b_pad, &[kp, np])?;
        let z = api::zeros::<f32>(&[mp, np])
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile zeros failed: {e}"))?
            .partition([bm, bn]);
        let grid = z
            .grid()
            .map_err(|e| anyhow::anyhow!("cuTile grid failed: {e}"))?;
        let out_pad = gemm(z, &x, &y)
            .generics(vec![
                "f32".into(),
                "f32".into(),
                bm.to_string(),
                bn.to_string(),
                bk.to_string(),
                mp.to_string(),
                np.to_string(),
                kp.to_string(),
                "0".into(),
            ])
            .const_grid(grid)
            .first()
            .unpartition()
            .to_host_vec()
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile gemm failed: {e}"))?;
        Ok(unpad_2d(&out_pad, m, n, np))
    }
}

impl ComputeBackend for CuTileBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::CuTile
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            kind: BackendKind::CuTile,
            name: self.device_name.clone(),
            vram_bytes: None,
            compute_capability: Some(self.cc),
            driver_note: Some(format!(
                "NVIDIA cuda-rust cutile-rs 0.6.0 + tileiras (SM {}.{})",
                self.cc.0, self.cc.1
            )),
        }
    }

    fn matmul_f32(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
        if a.len() != m * k || b.len() != k * n {
            bail!("matmul_f32 shape mismatch");
        }
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        let _guard = self.lock.lock().expect("cutile mutex poisoned");
        self.gemm_f32_internal(a, b, m, k, n)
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
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        let _guard = self.lock.lock().expect("cutile mutex poisoned");
        let (bm, bn, bk) = (16usize, 32usize, 16usize);
        let mp = round_up(m, bm);
        let np = round_up(n, bn);
        let kp = round_up(k, bk);

        let mut a_pad = vec![bf16::ZERO; mp * kp];
        for r in 0..m {
            a_pad[r * kp..r * kp + k].copy_from_slice(&a[r * k..(r + 1) * k]);
        }
        let mut b_pad = vec![bf16::ZERO; kp * np];
        for r in 0..k {
            b_pad[r * np..r * np + n].copy_from_slice(&b[r * n..(r + 1) * n]);
        }

        // Mixed-precision bf16 inputs accumulated in f32 via cuTile tensor MMA.
        let x = api::copy_host_vec_to_device(&Arc::new(a_pad))
            .reshape(&[mp, kp])
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile bf16 upload a failed: {e}"))?;
        let y = api::copy_host_vec_to_device(&Arc::new(b_pad))
            .reshape(&[kp, np])
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile bf16 upload b failed: {e}"))?;
        let z = api::zeros::<f32>(&[mp, np])
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile zeros failed: {e}"))?
            .partition([bm, bn]);
        let grid = z
            .grid()
            .map_err(|e| anyhow::anyhow!("cuTile grid failed: {e}"))?;
        let out_pad = gemm(z, &x, &y)
            .generics(vec![
                "f32".into(),
                "bf16".into(),
                bm.to_string(),
                bn.to_string(),
                bk.to_string(),
                mp.to_string(),
                np.to_string(),
                kp.to_string(),
                "0".into(),
            ])
            .const_grid(grid)
            .first()
            .unpartition()
            .to_host_vec()
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile bf16 gemm failed: {e}"))?;
        let out_f32 = unpad_2d(&out_pad, m, n, np);
        Ok(out_f32.into_iter().map(bf16::from_f32).collect())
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
        if rows == 0 || cols == 0 {
            return Ok(Vec::new());
        }
        let _guard = self.lock.lock().expect("cutile mutex poisoned");
        let width = cols.next_power_of_two();
        let x_t: Arc<Tensor<f32>> = Arc::new(self.upload_f32(x, &[rows, cols])?);
        let w_t: Arc<Tensor<f32>> = Arc::new(self.upload_f32(weight, &[cols])?);
        let out = api::zeros::<f32>(&[rows, cols])
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile zeros failed: {e}"))?
            .partition([1, width]);
        let (out, _, _, _) = ct_rms_norm(out, x_t, w_t, eps)
            .generics(vec!["1".into(), width.to_string(), cols.to_string()])
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile rms_norm failed: {e}"))?;
        out.unpartition()
            .to_host_vec()
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile rms_norm readback failed: {e}"))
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
        if x.is_empty() {
            return Ok(Vec::new());
        }
        let _guard = self.lock.lock().expect("cutile mutex poisoned");
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| (1.0f64 / (theta as f64).powf((2 * i) as f64 / head_dim as f64)) as f32)
            .collect();
        let x_t = self.upload_f32(x, &[seq_len, num_heads, head_dim])?;
        let f_t = self.upload_f32(&inv_freq, &[half])?;
        let out = api::zeros::<f32>(&[seq_len, num_heads, head_dim])
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile zeros failed: {e}"))?
            .partition([1, 1, half]);
        rope_seq_f32(out, &x_t, &f_t, pos_offset as i32)
            .generics(vec![head_dim.to_string(), half.to_string()])
            .first()
            .unpartition()
            .to_host_vec()
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile rope_seq_f32 failed: {e}"))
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
        if head_dim == 0 || kv_len == 0 || q_len == 0 {
            return Ok(vec![0.0f32; batch * num_heads * q_len * head_dim]);
        }
        if causal && kv_len < q_len {
            bail!("sdpa causal mask requires kv_len >= q_len");
        }
        let _guard = self.lock.lock().expect("cutile mutex poisoned");
        let bh = batch * num_heads;
        let d_pad = head_dim.next_power_of_two().max(16);
        let bm = 16usize;
        let bn = 16usize;
        let q_pad_len = round_up(q_len, bm);

        // Layout for fmha:
        // Q & out: [bh, 1, q_pad_len * d_pad], partitioned by [1, 1, bm * d_pad]
        // K & V:   [bh, kv_len, d_pad] (fmha masks offs_n >= N natively when N % BN != 0!)
        let mut q_buf = vec![0.0f32; bh * q_pad_len * d_pad];
        let mut k_buf = vec![0.0f32; bh * kv_len * d_pad];
        let mut v_buf = vec![0.0f32; bh * kv_len * d_pad];
        for h in 0..bh {
            for qi in 0..q_len {
                let src = (h * q_len + qi) * head_dim;
                let dst = (h * q_pad_len + qi) * d_pad;
                q_buf[dst..dst + head_dim].copy_from_slice(&q[src..src + head_dim]);
            }
            for ki in 0..kv_len {
                let src = (h * kv_len + ki) * head_dim;
                let dst = (h * kv_len + ki) * d_pad;
                k_buf[dst..dst + head_dim].copy_from_slice(&k[src..src + head_dim]);
                v_buf[dst..dst + head_dim].copy_from_slice(&v[src..src + head_dim]);
            }
        }
        let q_t = self.upload_f32(&q_buf, &[bh, 1, q_pad_len * d_pad])?;
        let k_t = self.upload_f32(&k_buf, &[bh, kv_len, d_pad])?;
        let v_t = self.upload_f32(&v_buf, &[bh, kv_len, d_pad])?;
        let qel = bm * d_pad;
        let out_part = api::zeros::<f32>(&[bh, 1, q_pad_len * d_pad])
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile zeros failed: {e}"))?
            .partition([1, 1, qel]);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let input_pos = if causal { (kv_len - q_len) as i32 } else { 0 };
        let causal_flag = if causal { "1" } else { "0" };

        let out_pad = fmha(out_part, &q_t, &k_t, &v_t, scale, input_pos)
            .generics(vec![
                bm.to_string(),
                bn.to_string(),
                d_pad.to_string(),
                kv_len.to_string(),
                qel.to_string(),
                causal_flag.into(),
            ])
            .first()
            .unpartition()
            .to_host_vec()
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile fmha failed: {e}"))?;

        let mut out = vec![0.0f32; q.len()];
        for h in 0..bh {
            for qi in 0..q_len {
                let src = (h * q_pad_len + qi) * d_pad;
                let dst = (h * q_len + qi) * head_dim;
                out[dst..dst + head_dim].copy_from_slice(&out_pad[src..src + head_dim]);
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
            bail!("conv1d channels must be divisible by groups");
        }
        let in_pg = in_channels / groups;
        let out_pg = out_channels / groups;
        let eff_k = dilation * (kernel_size - 1) + 1;
        let padded = seq_len + 2 * padding;
        if padded < eff_k {
            bail!("conv1d effective kernel exceeds padded sequence length");
        }
        let out_len = (padded - eff_k) / stride + 1;
        let k_dim = in_pg * kernel_size;

        let _guard = self.lock.lock().expect("cutile mutex poisoned");
        let mut out = vec![0.0f32; out_channels * out_len];
        for g in 0..groups {
            let ic_start = g * in_pg;
            let oc_start = g * out_pg;
            // im2col: [k_dim, out_len]
            let mut col = vec![0.0f32; k_dim * out_len];
            for ic_l in 0..in_pg {
                let ic = ic_start + ic_l;
                for k in 0..kernel_size {
                    let row = ic_l * kernel_size + k;
                    for t in 0..out_len {
                        let pos = (t * stride + k * dilation) as isize - padding as isize;
                        if pos >= 0 && (pos as usize) < seq_len {
                            col[row * out_len + t] = x[ic * seq_len + pos as usize];
                        }
                    }
                }
            }
            let w_slice = &weight[oc_start * k_dim..(oc_start + out_pg) * k_dim];
            let y_g = self.gemm_f32_internal(w_slice, &col, out_pg, k_dim, out_len)?;
            for oc_l in 0..out_pg {
                let oc = oc_start + oc_l;
                let b_val = bias.map(|b| b[oc]).unwrap_or(0.0);
                for t in 0..out_len {
                    out[oc * out_len + t] = y_g[oc_l * out_len + t] + b_val;
                }
            }
        }
        Ok(out)
    }

    fn softmax(&self, x: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
        if x.len() != rows * cols {
            bail!("softmax shape mismatch");
        }
        if rows == 0 || cols == 0 {
            return Ok(Vec::new());
        }
        let _guard = self.lock.lock().expect("cutile mutex poisoned");
        let bn = cols.next_power_of_two();
        let x_t = self.upload_f32(x, &[rows, cols])?;
        let y_t = api::zeros::<f32>(&[rows, cols])
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile zeros failed: {e}"))?
            .partition([1, bn]);
        ct_softmax(y_t, x_t)
            .generics(vec!["1".into(), bn.to_string(), cols.to_string()])
            .first()
            .unpartition()
            .to_host_vec()
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile softmax failed: {e}"))
    }

    fn sync(&self) -> Result<()> {
        let _guard = self.lock.lock().expect("cutile mutex poisoned");
        let _ = self.ctx.synchronize();
        Ok(())
    }

    fn transfer_roundtrip_f32(&self, data: &[f32]) -> Result<Vec<f32>> {
        if data.is_empty() {
            return Ok(Vec::new());
        }
        let _guard = self.lock.lock().expect("cutile mutex poisoned");
        self.upload_f32(data, &[data.len()])?
            .to_host_vec()
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("cuTile transfer roundtrip failed: {e}"))
    }
}
