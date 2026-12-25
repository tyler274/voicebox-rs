//! CPU fallback backend delegating directly to [`voicebox_core::CpuBackend`].

use voicebox_core::{bf16, BackendKind, ComputeBackend, CpuBackend, DeviceInfo, Result};

/// Thin wrapper over [`voicebox_core::CpuBackend`] so `voicebox-engines`
/// presents a uniform backend surface across `cpu`, `wgpu`, `cudarc`, and `cuda`.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuEngineBackend(pub CpuBackend);

impl CpuEngineBackend {
    pub fn new() -> Self {
        Self(CpuBackend::new())
    }
}

impl ComputeBackend for CpuEngineBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn device_info(&self) -> DeviceInfo {
        self.0.device_info()
    }

    fn matmul_f32(&self, a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>> {
        self.0.matmul_f32(a, b, m, k, n)
    }

    fn matmul_bf16(
        &self,
        a: &[bf16],
        b: &[bf16],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<bf16>> {
        self.0.matmul_bf16(a, b, m, k, n)
    }

    fn rms_norm(
        &self,
        x: &[f32],
        weight: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        self.0.rms_norm(x, weight, rows, cols, eps)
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
        self.0
            .rope(x, seq_len, num_heads, head_dim, pos_offset, theta)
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
        self.0
            .sdpa(q, k, v, batch, num_heads, q_len, kv_len, head_dim, causal)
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
        self.0.conv1d(
            x,
            weight,
            bias,
            in_channels,
            out_channels,
            seq_len,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
        )
    }

    fn softmax(&self, x: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
        self.0.softmax(x, rows, cols)
    }
}
