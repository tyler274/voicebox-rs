// WGSL compute kernels for voicebox-engines Contract B ComputeBackend.
//
// Each entry point has its own binding group layout (set 0) to keep buffer
// binding simple and portable across Vulkan, DX12, Metal, and WebGPU.

// ---------------------------------------------------------------------------
// 1. Tiled f32 GEMM: C[M, N] = A[M, K] @ B[K, N]
// ---------------------------------------------------------------------------
struct MatmulParams {
    m: u32,
    k: u32,
    n: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> mm_params: MatmulParams;
@group(0) @binding(1) var<storage, read> mm_a: array<f32>;
@group(0) @binding(2) var<storage, read> mm_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> mm_c: array<f32>;

var<workgroup> tile_a: array<f32, 256>; // 16 x 16
var<workgroup> tile_b: array<f32, 256>; // 16 x 16

@compute @workgroup_size(16, 16, 1)
fn matmul_f32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.y * 16u + lid.y;
    let col = wg_id.x * 16u + lid.x;
    let m = mm_params.m;
    let k = mm_params.k;
    let n = mm_params.n;

    var acc: f32 = 0.0;
    let num_tiles = (k + 15u) / 16u;
    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * 16u + lid.x;
        let b_row = t * 16u + lid.y;
        let t_idx = lid.y * 16u + lid.x;

        if (row < m && a_col < k) {
            tile_a[t_idx] = mm_a[row * k + a_col];
        } else {
            tile_a[t_idx] = 0.0;
        }
        if (b_row < k && col < n) {
            tile_b[t_idx] = mm_b[b_row * n + col];
        } else {
            tile_b[t_idx] = 0.0;
        }
        workgroupBarrier();

        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            acc = acc + tile_a[lid.y * 16u + p] * tile_b[p * 16u + lid.x];
        }
        workgroupBarrier();
    }

    if (row < m && col < n) {
        mm_c[row * n + col] = acc;
    }
}

// ---------------------------------------------------------------------------
// 2. bf16 GEMM (unpacked f32 compute for exact accumulation parity)
//    We pass bf16 values as u32 words containing two bf16 lanes (low/high 16).
// ---------------------------------------------------------------------------
fn bf16_to_f32(bits: u32) -> f32 {
    return bitcast<f32>(bits << 16u);
}

fn load_bf16(buf_idx: u32, is_a: bool) -> f32 {
    let word_idx = buf_idx >> 1u;
    let word = select(mm_bf_b[word_idx], mm_bf_a[word_idx], is_a);
    let half_bits = select((word >> 16u) & 0xFFFFu, word & 0xFFFFu, (buf_idx & 1u) == 0u);
    return bf16_to_f32(half_bits);
}

@group(0) @binding(0) var<uniform> mm_bf_params: MatmulParams;
@group(0) @binding(1) var<storage, read> mm_bf_a: array<u32>;
@group(0) @binding(2) var<storage, read> mm_bf_b: array<u32>;
@group(0) @binding(3) var<storage, read_write> mm_bf_c: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn matmul_bf16(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.y * 16u + lid.y;
    let col = wg_id.x * 16u + lid.x;
    let m = mm_bf_params.m;
    let k = mm_bf_params.k;
    let n = mm_bf_params.n;

    var acc: f32 = 0.0;
    let num_tiles = (k + 15u) / 16u;
    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * 16u + lid.x;
        let b_row = t * 16u + lid.y;
        let t_idx = lid.y * 16u + lid.x;

        if (row < m && a_col < k) {
            tile_a[t_idx] = load_bf16(row * k + a_col, true);
        } else {
            tile_a[t_idx] = 0.0;
        }
        if (b_row < k && col < n) {
            tile_b[t_idx] = load_bf16(b_row * n + col, false);
        } else {
            tile_b[t_idx] = 0.0;
        }
        workgroupBarrier();

        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            acc = acc + tile_a[lid.y * 16u + p] * tile_b[p * 16u + lid.x];
        }
        workgroupBarrier();
    }

    if (row < m && col < n) {
        mm_bf_c[row * n + col] = acc;
    }
}

// ---------------------------------------------------------------------------
// 3. RMSNorm: one workgroup per row, 128 threads parallel reduction
// ---------------------------------------------------------------------------
struct RmsNormParams {
    rows: u32,
    cols: u32,
    eps: f32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> rn_params: RmsNormParams;
@group(0) @binding(1) var<storage, read> rn_x: array<f32>;
@group(0) @binding(2) var<storage, read> rn_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> rn_out: array<f32>;

var<workgroup> reduce_buf: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn rms_norm(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.x;
    if (row >= rn_params.rows) {
        return;
    }
    let cols = rn_params.cols;
    let base = row * cols;

    var sum_sq: f32 = 0.0;
    for (var c: u32 = lid.x; c < cols; c = c + 128u) {
        let v = rn_x[base + c];
        sum_sq = sum_sq + v * v;
    }
    reduce_buf[lid.x] = sum_sq;
    workgroupBarrier();

    var stride: u32 = 64u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid.x < stride) {
            reduce_buf[lid.x] = reduce_buf[lid.x] + reduce_buf[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let inv_rms = inverseSqrt(reduce_buf[0] / f32(cols) + rn_params.eps);
    for (var c: u32 = lid.x; c < cols; c = c + 128u) {
        rn_out[base + c] = rn_x[base + c] * inv_rms * rn_w[c];
    }
}

// ---------------------------------------------------------------------------
// 4. RoPE (rotate-half / NeoX layout): [seq_len, num_heads, head_dim]
// ---------------------------------------------------------------------------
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

@group(0) @binding(0) var<uniform> rope_params: RopeParams;
@group(0) @binding(1) var<storage, read> rope_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> rope_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn rope(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half = rope_params.head_dim >> 1u;
    let total = rope_params.seq_len * rope_params.num_heads * half;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let i = idx % half;
    let th = idx / half;
    let h = th % rope_params.num_heads;
    let t = th / rope_params.num_heads;

    let pos = f32(rope_params.pos_offset + t);
    let exp_val = f32(2u * i) / f32(rope_params.head_dim);
    let inv_freq = 1.0 / pow(rope_params.theta, exp_val);
    let angle = pos * inv_freq;
    let c = cos(angle);
    let s = sin(angle);

    let base = (t * rope_params.num_heads + h) * rope_params.head_dim;
    let x0 = rope_x[base + i];
    let x1 = rope_x[base + i + half];
    rope_out[base + i] = x0 * c - x1 * s;
    rope_out[base + i + half] = x0 * s + x1 * c;
}

// ---------------------------------------------------------------------------
// 5. Softmax: one workgroup per row, 128 threads parallel max + sum reduction
// ---------------------------------------------------------------------------
struct SoftmaxParams {
    rows: u32,
    cols: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> sm_params: SoftmaxParams;
@group(0) @binding(1) var<storage, read> sm_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> sm_out: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn softmax(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.x;
    if (row >= sm_params.rows) {
        return;
    }
    let cols = sm_params.cols;
    let base = row * cols;

    var local_max: f32 = -3.402823466e+38;
    for (var c: u32 = lid.x; c < cols; c = c + 128u) {
        local_max = max(local_max, sm_x[base + c]);
    }
    reduce_buf[lid.x] = local_max;
    workgroupBarrier();

    var stride: u32 = 64u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid.x < stride) {
            reduce_buf[lid.x] = max(reduce_buf[lid.x], reduce_buf[lid.x + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let row_max = reduce_buf[0];

    var local_sum: f32 = 0.0;
    for (var c: u32 = lid.x; c < cols; c = c + 128u) {
        let e = exp(sm_x[base + c] - row_max);
        sm_out[base + c] = e;
        local_sum = local_sum + e;
    }
    reduce_buf[lid.x] = local_sum;
    workgroupBarrier();

    stride = 64u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (lid.x < stride) {
            reduce_buf[lid.x] = reduce_buf[lid.x] + reduce_buf[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv_sum = select(0.0, 1.0 / reduce_buf[0], reduce_buf[0] > 0.0);
    for (var c: u32 = lid.x; c < cols; c = c + 128u) {
        sm_out[base + c] = sm_out[base + c] * inv_sum;
    }
}

// ---------------------------------------------------------------------------
// 6. Scaled Dot-Product Attention (online softmax, causal & non-causal)
//    One invocation per (batch, head, q_idx)
// ---------------------------------------------------------------------------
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

@group(0) @binding(0) var<uniform> sdpa_params: SdpaParams;
@group(0) @binding(1) var<storage, read> sdpa_q: array<f32>;
@group(0) @binding(2) var<storage, read> sdpa_k: array<f32>;
@group(0) @binding(3) var<storage, read> sdpa_v: array<f32>;
@group(0) @binding(4) var<storage, read_write> sdpa_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn sdpa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_q = sdpa_params.batch * sdpa_params.num_heads * sdpa_params.q_len;
    let q_global = gid.x;
    if (q_global >= total_q) {
        return;
    }
    let q_len = sdpa_params.q_len;
    let kv_len = sdpa_params.kv_len;
    let hd = sdpa_params.head_dim;

    let qi = q_global % q_len;
    let bh = q_global / q_len;
    let q_base = (bh * q_len + qi) * hd;
    let kv_base_bh = bh * kv_len * hd;

    let shift = kv_len - q_len;
    let max_ki = select(kv_len - 1u, qi + shift, sdpa_params.causal != 0u);

    // Pass 1: find max score
    var m_score: f32 = -3.402823466e+38;
    for (var ki: u32 = 0u; ki <= max_ki; ki = ki + 1u) {
        let k_base = kv_base_bh + ki * hd;
        var dot: f32 = 0.0;
        for (var d: u32 = 0u; d < hd; d = d + 1u) {
            dot = dot + sdpa_q[q_base + d] * sdpa_k[k_base + d];
        }
        m_score = max(m_score, dot * sdpa_params.scale);
    }

    // Pass 2: accumulate exp sum and weighted V
    var denom: f32 = 0.0;
    for (var d: u32 = 0u; d < hd; d = d + 1u) {
        sdpa_out[q_base + d] = 0.0;
    }
    for (var ki: u32 = 0u; ki <= max_ki; ki = ki + 1u) {
        let k_base = kv_base_bh + ki * hd;
        var dot: f32 = 0.0;
        for (var d: u32 = 0u; d < hd; d = d + 1u) {
            dot = dot + sdpa_q[q_base + d] * sdpa_k[k_base + d];
        }
        let w = exp(dot * sdpa_params.scale - m_score);
        denom = denom + w;
        let v_base = kv_base_bh + ki * hd;
        for (var d: u32 = 0u; d < hd; d = d + 1u) {
            sdpa_out[q_base + d] = sdpa_out[q_base + d] + w * sdpa_v[v_base + d];
        }
    }

    let inv_denom = select(0.0, 1.0 / denom, denom > 0.0);
    for (var d: u32 = 0u; d < hd; d = d + 1u) {
        sdpa_out[q_base + d] = sdpa_out[q_base + d] * inv_denom;
    }
}

// ---------------------------------------------------------------------------
// 7. Conv1d (channel-first, groups, dilation, stride, padding, optional bias)
// ---------------------------------------------------------------------------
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

@group(0) @binding(0) var<uniform> cv_params: Conv1dParams;
@group(0) @binding(1) var<storage, read> cv_x: array<f32>;
@group(0) @binding(2) var<storage, read> cv_w: array<f32>;
@group(0) @binding(3) var<storage, read> cv_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> cv_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn conv1d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = cv_params.out_channels * cv_params.out_len;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let t = idx % cv_params.out_len;
    let oc = idx / cv_params.out_len;

    let in_per_group = cv_params.in_channels / cv_params.groups;
    let out_per_group = cv_params.out_channels / cv_params.groups;
    let g = oc / out_per_group;
    let ic_start = g * in_per_group;

    var acc: f32 = select(0.0, cv_b[oc], cv_params.has_bias != 0u);
    let base_pos = i32(t * cv_params.stride) - i32(cv_params.padding);

    for (var ic_local: u32 = 0u; ic_local < in_per_group; ic_local = ic_local + 1u) {
        let ic = ic_start + ic_local;
        let x_base = ic * cv_params.seq_len;
        let w_base = (oc * in_per_group + ic_local) * cv_params.kernel_size;
        for (var k: u32 = 0u; k < cv_params.kernel_size; k = k + 1u) {
            let pos = base_pos + i32(k * cv_params.dilation);
            if (pos >= 0 && u32(pos) < cv_params.seq_len) {
                acc = acc + cv_x[x_base + u32(pos)] * cv_w[w_base + k];
            }
        }
    }
    cv_out[idx] = acc;
}
