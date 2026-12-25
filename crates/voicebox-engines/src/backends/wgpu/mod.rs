//! WGPU (Vulkan / DX12 / Metal) compute backend using WGSL compute shaders.

use std::sync::Mutex;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use voicebox_core::{bf16, BackendKind, ComputeBackend, DeviceInfo};

const SHADERS_WGSL: &str = include_str!("shaders.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatmulParams {
    m: u32,
    k: u32,
    n: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormParams {
    rows: u32,
    cols: u32,
    eps: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeParams {
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    theta: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SoftmaxParams {
    rows: u32,
    cols: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SdpaParams {
    batch: u32,
    num_heads: u32,
    q_len: u32,
    kv_len: u32,
    head_dim: u32,
    causal: u32,
    scale: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Conv1dParams {
    in_channels: u32,
    out_channels: u32,
    seq_len: u32,
    out_len: u32,
    kernel_size: u32,
    stride: u32,
    padding: u32,
    dilation: u32,
    groups: u32,
    has_bias: u32,
    pad0: u32,
    pad1: u32,
}

struct Pipelines {
    matmul_f32: wgpu::ComputePipeline,
    matmul_bf16: wgpu::ComputePipeline,
    rms_norm: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    softmax: wgpu::ComputePipeline,
    sdpa: wgpu::ComputePipeline,
    conv1d: wgpu::ComputePipeline,
}

/// GPU compute backend backed by `wgpu` (Vulkan on RTX 4090 Linux).
pub struct WgpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    pipelines: Pipelines,
    // Serializes command submission + synchronous readback safely across threads.
    _lock: Mutex<()>,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn build_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    label: &str,
    entry_point: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::ComputePipeline {
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

impl WgpuBackend {
    /// Initialize a `wgpu` backend selecting the highest-performance adapter.
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    pub async fn new_async() -> Result<Self> {
        let desc = wgpu::InstanceDescriptor::new_without_display_handle();
        let instance = wgpu::Instance::new(desc);
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .context("no compatible wgpu GPU adapter found")?;

        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("voicebox-engines-wgpu"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: Default::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: Default::default(),
            })
            .await
            .context("failed to create wgpu logical device")?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voicebox-engines-wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADERS_WGSL.into()),
        });

        let pipelines = Pipelines {
            matmul_f32: build_pipeline(
                &device,
                &shader,
                "matmul_f32",
                "matmul_f32",
                &[
                    uniform_entry(0),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, false),
                ],
            ),
            matmul_bf16: build_pipeline(
                &device,
                &shader,
                "matmul_bf16",
                "matmul_bf16",
                &[
                    uniform_entry(0),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, false),
                ],
            ),
            rms_norm: build_pipeline(
                &device,
                &shader,
                "rms_norm",
                "rms_norm",
                &[
                    uniform_entry(0),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, false),
                ],
            ),
            rope: build_pipeline(
                &device,
                &shader,
                "rope",
                "rope",
                &[
                    uniform_entry(0),
                    storage_entry(1, true),
                    storage_entry(2, false),
                ],
            ),
            softmax: build_pipeline(
                &device,
                &shader,
                "softmax",
                "softmax",
                &[
                    uniform_entry(0),
                    storage_entry(1, true),
                    storage_entry(2, false),
                ],
            ),
            sdpa: build_pipeline(
                &device,
                &shader,
                "sdpa",
                "sdpa",
                &[
                    uniform_entry(0),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    storage_entry(4, false),
                ],
            ),
            conv1d: build_pipeline(
                &device,
                &shader,
                "conv1d",
                "conv1d",
                &[
                    uniform_entry(0),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, true),
                    storage_entry(4, false),
                ],
            ),
        };

        Ok(Self {
            device,
            queue,
            info,
            pipelines,
            _lock: Mutex::new(()),
        })
    }

    fn upload_bytes(&self, bytes: &[u8], usage: wgpu::BufferUsages, label: &str) -> wgpu::Buffer {
        let padded_len = bytes.len().max(4).div_ceil(4) * 4;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: padded_len as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !bytes.is_empty() {
            let mut tmp;
            let data = if bytes.len() == padded_len {
                bytes
            } else {
                tmp = vec![0u8; padded_len];
                tmp[..bytes.len()].copy_from_slice(bytes);
                &tmp
            };
            self.queue.write_buffer(&buffer, 0, data);
        }
        buffer
    }

    fn output_buffer(&self, byte_len: usize, label: &str) -> wgpu::Buffer {
        let size = byte_len.max(4) as u64;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn dispatch_and_read_f32(
        &self,
        pipeline: &wgpu::ComputePipeline,
        buffers: &[&wgpu::Buffer],
        workgroups: (u32, u32, u32),
        out_buf: &wgpu::Buffer,
        out_elems: usize,
    ) -> Result<Vec<f32>> {
        if out_elems == 0 {
            return Ok(Vec::new());
        }
        let _guard = self._lock.lock().expect("wgpu mutex poisoned");

        let bgl = pipeline.get_bind_group_layout(0);
        let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
            .iter()
            .enumerate()
            .map(|(i, buf)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buf.as_entire_binding(),
            })
            .collect();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &entries,
        });

        let byte_len = (out_elems * std::mem::size_of::<f32>()) as u64;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
        }
        encoder.copy_buffer_to_buffer(out_buf, 0, &readback, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .context("wgpu map_async channel dropped")?
            .context("wgpu map_async failed")?;

        let mapped = slice.get_mapped_range().context("wgpu get_mapped_range failed")?;
        let out: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        readback.unmap();
        Ok(out)
    }
}

fn pack_bf16_words(vals: &[bf16]) -> Vec<u32> {
    let mut words = vec![0u32; vals.len().div_ceil(2)];
    for (i, v) in vals.iter().enumerate() {
        let bits = v.to_bits() as u32;
        if i % 2 == 0 {
            words[i / 2] |= bits;
        } else {
            words[i / 2] |= bits << 16;
        }
    }
    words
}

impl ComputeBackend for WgpuBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Wgpu
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            kind: BackendKind::Wgpu,
            name: format!("{} ({:?})", self.info.name, self.info.backend),
            vram_bytes: None,
            compute_capability: None,
            driver_note: Some(format!(
                "wgpu {:?} / {} {}",
                self.info.device_type, self.info.driver, self.info.driver_info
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
        let params = MatmulParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            pad: 0,
        };
        let u_buf = self.upload_bytes(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM, "mm_u");
        let a_buf = self.upload_bytes(bytemuck::cast_slice(a), wgpu::BufferUsages::STORAGE, "mm_a");
        let b_buf = self.upload_bytes(bytemuck::cast_slice(b), wgpu::BufferUsages::STORAGE, "mm_b");
        let out_buf = self.output_buffer(m * n * 4, "mm_c");
        let wg_x = (n as u32).div_ceil(16);
        let wg_y = (m as u32).div_ceil(16);
        self.dispatch_and_read_f32(
            &self.pipelines.matmul_f32,
            &[&u_buf, &a_buf, &b_buf, &out_buf],
            (wg_x, wg_y, 1),
            &out_buf,
            m * n,
        )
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
        let params = MatmulParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            pad: 0,
        };
        let a_words = pack_bf16_words(a);
        let b_words = pack_bf16_words(b);
        let u_buf = self.upload_bytes(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM, "mmbf_u");
        let a_buf = self.upload_bytes(bytemuck::cast_slice(&a_words), wgpu::BufferUsages::STORAGE, "mmbf_a");
        let b_buf = self.upload_bytes(bytemuck::cast_slice(&b_words), wgpu::BufferUsages::STORAGE, "mmbf_b");
        let out_buf = self.output_buffer(m * n * 4, "mmbf_c");
        let wg_x = (n as u32).div_ceil(16);
        let wg_y = (m as u32).div_ceil(16);
        let out_f32 = self.dispatch_and_read_f32(
            &self.pipelines.matmul_bf16,
            &[&u_buf, &a_buf, &b_buf, &out_buf],
            (wg_x, wg_y, 1),
            &out_buf,
            m * n,
        )?;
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
        let params = RmsNormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            pad: 0,
        };
        let u_buf = self.upload_bytes(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM, "rn_u");
        let x_buf = self.upload_bytes(bytemuck::cast_slice(x), wgpu::BufferUsages::STORAGE, "rn_x");
        let w_buf = self.upload_bytes(bytemuck::cast_slice(weight), wgpu::BufferUsages::STORAGE, "rn_w");
        let out_buf = self.output_buffer(rows * cols * 4, "rn_out");
        self.dispatch_and_read_f32(
            &self.pipelines.rms_norm,
            &[&u_buf, &x_buf, &w_buf, &out_buf],
            (rows as u32, 1, 1),
            &out_buf,
            rows * cols,
        )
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
        let params = RopeParams {
            seq_len: seq_len as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            pos_offset: pos_offset as u32,
            theta,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let u_buf = self.upload_bytes(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM, "rp_u");
        let x_buf = self.upload_bytes(bytemuck::cast_slice(x), wgpu::BufferUsages::STORAGE, "rp_x");
        let out_buf = self.output_buffer(x.len() * 4, "rp_out");
        let pairs = (seq_len * num_heads * (head_dim / 2)) as u32;
        self.dispatch_and_read_f32(
            &self.pipelines.rope,
            &[&u_buf, &x_buf, &out_buf],
            (pairs.div_ceil(64), 1, 1),
            &out_buf,
            x.len(),
        )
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
        let params = SdpaParams {
            batch: batch as u32,
            num_heads: num_heads as u32,
            q_len: q_len as u32,
            kv_len: kv_len as u32,
            head_dim: head_dim as u32,
            causal: u32::from(causal),
            scale: 1.0 / (head_dim as f32).sqrt(),
            pad: 0,
        };
        let u_buf = self.upload_bytes(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM, "sd_u");
        let q_buf = self.upload_bytes(bytemuck::cast_slice(q), wgpu::BufferUsages::STORAGE, "sd_q");
        let k_buf = self.upload_bytes(bytemuck::cast_slice(k), wgpu::BufferUsages::STORAGE, "sd_k");
        let v_buf = self.upload_bytes(bytemuck::cast_slice(v), wgpu::BufferUsages::STORAGE, "sd_v");
        let out_buf = self.output_buffer(q.len() * 4, "sd_out");
        let total_q = (batch * num_heads * q_len) as u32;
        self.dispatch_and_read_f32(
            &self.pipelines.sdpa,
            &[&u_buf, &q_buf, &k_buf, &v_buf, &out_buf],
            (total_q.div_ceil(64), 1, 1),
            &out_buf,
            q.len(),
        )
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
        let params = Conv1dParams {
            in_channels: in_channels as u32,
            out_channels: out_channels as u32,
            seq_len: seq_len as u32,
            out_len: out_len as u32,
            kernel_size: kernel_size as u32,
            stride: stride as u32,
            padding: padding as u32,
            dilation: dilation as u32,
            groups: groups as u32,
            has_bias: u32::from(bias.is_some()),
            pad0: 0,
            pad1: 0,
        };
        let dummy_bias = [0.0f32; 1];
        let b_slice = bias.unwrap_or(&dummy_bias);
        let u_buf = self.upload_bytes(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM, "cv_u");
        let x_buf = self.upload_bytes(bytemuck::cast_slice(x), wgpu::BufferUsages::STORAGE, "cv_x");
        let w_buf = self.upload_bytes(bytemuck::cast_slice(weight), wgpu::BufferUsages::STORAGE, "cv_w");
        let b_buf = self.upload_bytes(bytemuck::cast_slice(b_slice), wgpu::BufferUsages::STORAGE, "cv_b");
        let out_buf = self.output_buffer(out_channels * out_len * 4, "cv_out");
        let total = (out_channels * out_len) as u32;
        self.dispatch_and_read_f32(
            &self.pipelines.conv1d,
            &[&u_buf, &x_buf, &w_buf, &b_buf, &out_buf],
            (total.div_ceil(64), 1, 1),
            &out_buf,
            out_channels * out_len,
        )
    }

    fn softmax(&self, x: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
        if x.len() != rows * cols {
            bail!("softmax shape mismatch");
        }
        if rows == 0 || cols == 0 {
            return Ok(Vec::new());
        }
        let params = SoftmaxParams {
            rows: rows as u32,
            cols: cols as u32,
            pad0: 0,
            pad1: 0,
        };
        let u_buf = self.upload_bytes(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM, "sm_u");
        let x_buf = self.upload_bytes(bytemuck::cast_slice(x), wgpu::BufferUsages::STORAGE, "sm_x");
        let out_buf = self.output_buffer(rows * cols * 4, "sm_out");
        self.dispatch_and_read_f32(
            &self.pipelines.softmax,
            &[&u_buf, &x_buf, &out_buf],
            (rows as u32, 1, 1),
            &out_buf,
            rows * cols,
        )
    }

    fn sync(&self) -> Result<()> {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        Ok(())
    }

    fn transfer_roundtrip_f32(&self, data: &[f32]) -> Result<Vec<f32>> {
        if data.is_empty() {
            return Ok(Vec::new());
        }
        let byte_len = (data.len() * 4) as u64;
        let src = self.upload_bytes(
            bytemuck::cast_slice(data),
            wgpu::BufferUsages::COPY_SRC,
            "rt_src",
        );
        let dst = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt_dst"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(&src, 0, &dst, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = dst.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()?.context("wgpu transfer roundtrip map failed")?;
        let mapped = slice.get_mapped_range().context("wgpu get_mapped_range failed")?;
        let out: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        dst.unmap();
        Ok(out)
    }
}
