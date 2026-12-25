//! Dynamic CUDA Driver API (`libcuda.so.1`) compute backend with embedded
//! PTX 7.8 kernels (tiled GEMM, bf16 GEMM, RMSNorm, RoPE, fused RMSNorm+RoPE,
//! softmax, causal/non-causal SDPA, and grouped/dilated Conv1d).
//!
//! Loads `/run/opengl-driver/lib/libcuda.so.1` directly at runtime via
//! `libloading` so it executes real SASS JIT-compiled kernels on RTX 4090 (SM 8.9)
//! without requiring `nvcc` or `libnvrtc.so`. If `libnvrtc.so` is present,
//! [`driver::try_compile_nvrtc`] is also available for runtime CUDA C compilation.

pub mod driver;

use std::ffi::c_void;
use std::ptr;
use std::sync::Mutex;

use anyhow::{bail, Result};
use voicebox_core::{bf16, BackendKind, ComputeBackend, DeviceInfo};

use self::driver::{CUcontext, CUfunction, CUmodule, CudaDriver, DeviceBuf};

const KERNELS_PTX: &str = include_str!("kernels.ptx");

struct KernelTable {
    matmul_f32: CUfunction,
    matmul_bf16: CUfunction,
    rms_norm: CUfunction,
    rope: CUfunction,
    rms_norm_rope_fused: CUfunction,
    softmax: CUfunction,
    sdpa: CUfunction,
    conv1d: CUfunction,
}

/// Real GPU backend loaded dynamically from `/run/opengl-driver/lib/libcuda.so.1`.
pub struct CudarcBackend {
    drv: CudaDriver,
    ctx: CUcontext,
    module: CUmodule,
    kernels: KernelTable,
    device_name: String,
    vram_bytes: u64,
    compute_capability: (u32, u32),
    lock: Mutex<()>,
}

// CUDA contexts can be bound on any OS thread via cuCtxSetCurrent; access is
// strictly serialized by `self.lock`.
unsafe impl Send for CudarcBackend {}
unsafe impl Sync for CudarcBackend {}

impl Drop for CudarcBackend {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.drv.fns.cu_ctx_set_current)(self.ctx);
            if !self.module.is_null() {
                let _ = (self.drv.fns.cu_module_unload)(self.module);
            }
            if !self.ctx.is_null() {
                let _ = (self.drv.fns.cu_ctx_destroy_v2)(self.ctx);
            }
        }
    }
}

impl CudarcBackend {
    /// Initialize on CUDA device ordinal `ordinal` (typically `0` for RTX 4090).
    pub fn new(ordinal: usize) -> Result<Self> {
        let drv = CudaDriver::load()?;
        let mut dev = 0;
        drv.check(
            unsafe { (drv.fns.cu_device_get)(&mut dev, ordinal as i32) },
            "cuDeviceGet",
        )?;
        let (device_name, vram_bytes, compute_capability) = drv.device_info(dev)?;

        let mut ctx: CUcontext = ptr::null_mut();
        drv.check(
            unsafe { (drv.fns.cu_ctx_create_v2)(&mut ctx, 0, dev) },
            "cuCtxCreate_v2",
        )?;

        let module = match drv.load_ptx_module(KERNELS_PTX) {
            Ok(m) => m,
            Err(e) => {
                unsafe {
                    let _ = (drv.fns.cu_ctx_destroy_v2)(ctx);
                }
                return Err(e);
            }
        };

        let kernels = KernelTable {
            matmul_f32: drv.get_function(module, "matmul_f32_tiled")?,
            matmul_bf16: drv.get_function(module, "matmul_bf16_tiled")?,
            rms_norm: drv.get_function(module, "rms_norm_f32")?,
            rope: drv.get_function(module, "rope_f32")?,
            rms_norm_rope_fused: drv.get_function(module, "rms_norm_rope_fused_f32")?,
            softmax: drv.get_function(module, "softmax_f32")?,
            sdpa: drv.get_function(module, "sdpa_f32")?,
            conv1d: drv.get_function(module, "conv1d_f32")?,
        };

        Ok(Self {
            drv,
            ctx,
            module,
            kernels,
            device_name,
            vram_bytes,
            compute_capability,
            lock: Mutex::new(()),
        })
    }

    fn bind_ctx(&self) -> Result<()> {
        self.drv
            .check(unsafe { (self.drv.fns.cu_ctx_set_current)(self.ctx) }, "cuCtxSetCurrent")
    }

    fn launch(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<()> {
        self.drv.check(
            unsafe {
                (self.drv.fns.cu_launch_kernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }

    /// Fused RMSNorm + RoPE kernel over `[seq_len, num_heads, head_dim]` where
    /// `weight` has length `head_dim`. Eliminates the intermediate global-memory
    /// round-trip between normalization and rotary embedding.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_rope_fused(
        &self,
        x: &[f32],
        weight: &[f32],
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
        eps: f32,
    ) -> Result<Vec<f32>> {
        if x.len() != seq_len * num_heads * head_dim || weight.len() != head_dim {
            bail!("rms_norm_rope_fused shape mismatch");
        }
        if !head_dim.is_multiple_of(2) {
            bail!("rms_norm_rope_fused head_dim must be even, got {head_dim}");
        }
        if x.is_empty() {
            return Ok(Vec::new());
        }
        let inv_freq = compute_inv_freq(head_dim, theta);
        let _guard = self.lock.lock().expect("cudarc mutex poisoned");
        self.bind_ctx()?;

        let d_x = DeviceBuf::from_slice(&self.drv, x)?;
        let d_w = DeviceBuf::from_slice(&self.drv, weight)?;
        let d_f = DeviceBuf::from_slice(&self.drv, &inv_freq)?;
        let d_out = DeviceBuf::alloc(&self.drv, x.len() * 4)?;

        let mut p_x = d_x.ptr;
        let mut p_w = d_w.ptr;
        let mut p_f = d_f.ptr;
        let mut p_out = d_out.ptr;
        let mut p_sl = seq_len as u32;
        let mut p_nh = num_heads as u32;
        let mut p_hd = head_dim as u32;
        let mut p_po = pos_offset as u32;
        let mut p_eps = eps;

        let mut args: [*mut c_void; 9] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_f as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_sl as *mut _ as *mut c_void,
            &mut p_nh as *mut _ as *mut c_void,
            &mut p_hd as *mut _ as *mut c_void,
            &mut p_po as *mut _ as *mut c_void,
            &mut p_eps as *mut _ as *mut c_void,
        ];
        self.launch(
            self.kernels.rms_norm_rope_fused,
            ((seq_len * num_heads) as u32, 1, 1),
            (128, 1, 1),
            &mut args,
        )?;
        self.drv
            .check(unsafe { (self.drv.fns.cu_ctx_synchronize)() }, "cuCtxSynchronize")?;
        d_out.to_vec::<f32>(x.len())
    }
}

fn compute_inv_freq(head_dim: usize, theta: f32) -> Vec<f32> {
    let half = head_dim / 2;
    (0..half)
        .map(|i| (1.0f64 / (theta as f64).powf((2 * i) as f64 / head_dim as f64)) as f32)
        .collect()
}

impl ComputeBackend for CudarcBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cudarc
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            kind: BackendKind::Cudarc,
            name: self.device_name.clone(),
            vram_bytes: Some(self.vram_bytes),
            compute_capability: Some(self.compute_capability),
            driver_note: Some(format!(
                "dynamic {} (embedded PTX 7.8 -> SM {}.{}, nvrtc={})",
                self.drv.lib_path,
                self.compute_capability.0,
                self.compute_capability.1,
                self.drv.nvrtc_available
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
        let _guard = self.lock.lock().expect("cudarc mutex poisoned");
        self.bind_ctx()?;

        let d_a = DeviceBuf::from_slice(&self.drv, a)?;
        let d_b = DeviceBuf::from_slice(&self.drv, b)?;
        let d_c = DeviceBuf::alloc(&self.drv, m * n * 4)?;

        let mut p_a = d_a.ptr;
        let mut p_b = d_b.ptr;
        let mut p_c = d_c.ptr;
        let mut p_m = m as u32;
        let mut p_k = k as u32;
        let mut p_n = n as u32;
        let mut args: [*mut c_void; 6] = [
            &mut p_a as *mut _ as *mut c_void,
            &mut p_b as *mut _ as *mut c_void,
            &mut p_c as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
        ];
        self.launch(
            self.kernels.matmul_f32,
            ((n as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
            (16, 16, 1),
            &mut args,
        )?;
        self.drv
            .check(unsafe { (self.drv.fns.cu_ctx_synchronize)() }, "cuCtxSynchronize")?;
        d_c.to_vec::<f32>(m * n)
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
        let a_bits: Vec<u16> = a.iter().map(|v| v.to_bits()).collect();
        let b_bits: Vec<u16> = b.iter().map(|v| v.to_bits()).collect();

        let _guard = self.lock.lock().expect("cudarc mutex poisoned");
        self.bind_ctx()?;

        let d_a = DeviceBuf::from_slice(&self.drv, &a_bits)?;
        let d_b = DeviceBuf::from_slice(&self.drv, &b_bits)?;
        let d_c = DeviceBuf::alloc(&self.drv, m * n * 2)?;

        let mut p_a = d_a.ptr;
        let mut p_b = d_b.ptr;
        let mut p_c = d_c.ptr;
        let mut p_m = m as u32;
        let mut p_k = k as u32;
        let mut p_n = n as u32;
        let mut args: [*mut c_void; 6] = [
            &mut p_a as *mut _ as *mut c_void,
            &mut p_b as *mut _ as *mut c_void,
            &mut p_c as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
        ];
        self.launch(
            self.kernels.matmul_bf16,
            ((n as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
            (16, 16, 1),
            &mut args,
        )?;
        self.drv
            .check(unsafe { (self.drv.fns.cu_ctx_synchronize)() }, "cuCtxSynchronize")?;
        let out_bits = d_c.to_vec::<u16>(m * n)?;
        Ok(out_bits.into_iter().map(bf16::from_bits).collect())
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
        let _guard = self.lock.lock().expect("cudarc mutex poisoned");
        self.bind_ctx()?;

        let d_x = DeviceBuf::from_slice(&self.drv, x)?;
        let d_w = DeviceBuf::from_slice(&self.drv, weight)?;
        let d_out = DeviceBuf::alloc(&self.drv, x.len() * 4)?;

        let mut p_x = d_x.ptr;
        let mut p_w = d_w.ptr;
        let mut p_out = d_out.ptr;
        let mut p_rows = rows as u32;
        let mut p_cols = cols as u32;
        let mut p_eps = eps;
        let mut args: [*mut c_void; 6] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_rows as *mut _ as *mut c_void,
            &mut p_cols as *mut _ as *mut c_void,
            &mut p_eps as *mut _ as *mut c_void,
        ];
        self.launch(self.kernels.rms_norm, (rows as u32, 1, 1), (128, 1, 1), &mut args)?;
        self.drv
            .check(unsafe { (self.drv.fns.cu_ctx_synchronize)() }, "cuCtxSynchronize")?;
        d_out.to_vec::<f32>(x.len())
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
        let inv_freq = compute_inv_freq(head_dim, theta);
        let _guard = self.lock.lock().expect("cudarc mutex poisoned");
        self.bind_ctx()?;

        let d_x = DeviceBuf::from_slice(&self.drv, x)?;
        let d_f = DeviceBuf::from_slice(&self.drv, &inv_freq)?;
        let d_out = DeviceBuf::alloc(&self.drv, x.len() * 4)?;

        let mut p_x = d_x.ptr;
        let mut p_f = d_f.ptr;
        let mut p_out = d_out.ptr;
        let mut p_sl = seq_len as u32;
        let mut p_nh = num_heads as u32;
        let mut p_hd = head_dim as u32;
        let mut p_po = pos_offset as u32;
        let mut args: [*mut c_void; 7] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_f as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_sl as *mut _ as *mut c_void,
            &mut p_nh as *mut _ as *mut c_void,
            &mut p_hd as *mut _ as *mut c_void,
            &mut p_po as *mut _ as *mut c_void,
        ];
        let pairs = (seq_len * num_heads * (head_dim / 2)) as u32;
        self.launch(
            self.kernels.rope,
            (pairs.div_ceil(128), 1, 1),
            (128, 1, 1),
            &mut args,
        )?;
        self.drv
            .check(unsafe { (self.drv.fns.cu_ctx_synchronize)() }, "cuCtxSynchronize")?;
        d_out.to_vec::<f32>(x.len())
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
        let _guard = self.lock.lock().expect("cudarc mutex poisoned");
        self.bind_ctx()?;

        let d_q = DeviceBuf::from_slice(&self.drv, q)?;
        let d_k = DeviceBuf::from_slice(&self.drv, k)?;
        let d_v = DeviceBuf::from_slice(&self.drv, v)?;
        let d_out = DeviceBuf::alloc(&self.drv, q.len() * 4)?;

        let mut p_q = d_q.ptr;
        let mut p_k = d_k.ptr;
        let mut p_v = d_v.ptr;
        let mut p_out = d_out.ptr;
        let mut p_b = batch as u32;
        let mut p_nh = num_heads as u32;
        let mut p_ql = q_len as u32;
        let mut p_kvl = kv_len as u32;
        let mut p_hd = head_dim as u32;
        let mut p_causal = u32::from(causal);
        let mut p_scale = 1.0 / (head_dim as f32).sqrt();
        let mut args: [*mut c_void; 11] = [
            &mut p_q as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_v as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_b as *mut _ as *mut c_void,
            &mut p_nh as *mut _ as *mut c_void,
            &mut p_ql as *mut _ as *mut c_void,
            &mut p_kvl as *mut _ as *mut c_void,
            &mut p_hd as *mut _ as *mut c_void,
            &mut p_causal as *mut _ as *mut c_void,
            &mut p_scale as *mut _ as *mut c_void,
        ];
        let total_q = (batch * num_heads * q_len) as u32;
        self.launch(
            self.kernels.sdpa,
            (total_q.div_ceil(64), 1, 1),
            (64, 1, 1),
            &mut args,
        )?;
        self.drv
            .check(unsafe { (self.drv.fns.cu_ctx_synchronize)() }, "cuCtxSynchronize")?;
        d_out.to_vec::<f32>(q.len())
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
        let in_per_group = in_channels / groups;
        if x.len() != in_channels * seq_len
            || weight.len() != out_channels * in_per_group * kernel_size
        {
            bail!("conv1d shape mismatch");
        }
        let eff_k = dilation * (kernel_size - 1) + 1;
        let padded = seq_len + 2 * padding;
        if padded < eff_k {
            bail!("conv1d effective kernel exceeds padded sequence length");
        }
        let out_len = (padded - eff_k) / stride + 1;
        let dummy_bias = [0.0f32; 1];
        let b_slice = bias.unwrap_or(&dummy_bias);

        let _guard = self.lock.lock().expect("cudarc mutex poisoned");
        self.bind_ctx()?;

        let d_x = DeviceBuf::from_slice(&self.drv, x)?;
        let d_w = DeviceBuf::from_slice(&self.drv, weight)?;
        let d_b = DeviceBuf::from_slice(&self.drv, b_slice)?;
        let d_out = DeviceBuf::alloc(&self.drv, out_channels * out_len * 4)?;

        let mut p_x = d_x.ptr;
        let mut p_w = d_w.ptr;
        let mut p_b = d_b.ptr;
        let mut p_out = d_out.ptr;
        let mut p_ic = in_channels as u32;
        let mut p_oc = out_channels as u32;
        let mut p_sl = seq_len as u32;
        let mut p_ol = out_len as u32;
        let mut p_k = kernel_size as u32;
        let mut p_s = stride as u32;
        let mut p_p = padding as u32;
        let mut p_d = dilation as u32;
        let mut p_g = groups as u32;
        let mut p_hb = u32::from(bias.is_some());
        let mut args: [*mut c_void; 14] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_b as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_ic as *mut _ as *mut c_void,
            &mut p_oc as *mut _ as *mut c_void,
            &mut p_sl as *mut _ as *mut c_void,
            &mut p_ol as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_s as *mut _ as *mut c_void,
            &mut p_p as *mut _ as *mut c_void,
            &mut p_d as *mut _ as *mut c_void,
            &mut p_g as *mut _ as *mut c_void,
            &mut p_hb as *mut _ as *mut c_void,
        ];
        let total = (out_channels * out_len) as u32;
        self.launch(
            self.kernels.conv1d,
            (total.div_ceil(128), 1, 1),
            (128, 1, 1),
            &mut args,
        )?;
        self.drv
            .check(unsafe { (self.drv.fns.cu_ctx_synchronize)() }, "cuCtxSynchronize")?;
        d_out.to_vec::<f32>(out_channels * out_len)
    }

    fn softmax(&self, x: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
        if x.len() != rows * cols {
            bail!("softmax shape mismatch");
        }
        if rows == 0 || cols == 0 {
            return Ok(Vec::new());
        }
        let _guard = self.lock.lock().expect("cudarc mutex poisoned");
        self.bind_ctx()?;

        let d_x = DeviceBuf::from_slice(&self.drv, x)?;
        let d_out = DeviceBuf::alloc(&self.drv, x.len() * 4)?;

        let mut p_x = d_x.ptr;
        let mut p_out = d_out.ptr;
        let mut p_rows = rows as u32;
        let mut p_cols = cols as u32;
        let mut args: [*mut c_void; 4] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_rows as *mut _ as *mut c_void,
            &mut p_cols as *mut _ as *mut c_void,
        ];
        self.launch(self.kernels.softmax, (rows as u32, 1, 1), (128, 1, 1), &mut args)?;
        self.drv
            .check(unsafe { (self.drv.fns.cu_ctx_synchronize)() }, "cuCtxSynchronize")?;
        d_out.to_vec::<f32>(x.len())
    }

    fn sync(&self) -> Result<()> {
        let _guard = self.lock.lock().expect("cudarc mutex poisoned");
        self.bind_ctx()?;
        self.drv
            .check(unsafe { (self.drv.fns.cu_ctx_synchronize)() }, "cuCtxSynchronize")
    }

    fn transfer_roundtrip_f32(&self, data: &[f32]) -> Result<Vec<f32>> {
        if data.is_empty() {
            return Ok(Vec::new());
        }
        let _guard = self.lock.lock().expect("cudarc mutex poisoned");
        self.bind_ctx()?;
        let buf = DeviceBuf::from_slice(&self.drv, data)?;
        buf.to_vec::<f32>(data.len())
    }
}
