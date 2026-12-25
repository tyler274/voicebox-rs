//! Differential numerical parity helpers comparing any [`ComputeBackend`]
//! against [`CpuBackend`] on deterministic tensors.

use anyhow::Result;
use half::bf16;
use serde::{Deserialize, Serialize};

use crate::{BackendKind, ComputeBackend, CpuBackend};

pub const DEFAULT_TOL_F32: f64 = 1e-3;
pub const DEFAULT_TOL_BF16: f64 = 1e-2;

/// Summary of comparing a single operator output against [`CpuBackend`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParityReport {
    pub op: String,
    pub backend: BackendKind,
    pub max_abs_diff: f64,
    pub mean_abs_diff: f64,
    pub tolerance: f64,
    pub passed: bool,
}

impl ParityReport {
    fn from_slices(
        op: &str,
        backend: BackendKind,
        expected: &[f32],
        actual: &[f32],
        tolerance: f64,
    ) -> Self {
        let max_d = max_abs_diff(expected, actual);
        let mean_d = mean_abs_diff(expected, actual);
        let passed = expected.len() == actual.len() && max_d.is_finite() && max_d <= tolerance;
        Self {
            op: op.to_string(),
            backend,
            max_abs_diff: max_d,
            mean_abs_diff: mean_d,
            tolerance,
            passed,
        }
    }
}

pub fn max_abs_diff(expected: &[f32], actual: &[f32]) -> f64 {
    if expected.len() != actual.len() {
        return f64::INFINITY;
    }
    expected
        .iter()
        .zip(actual.iter())
        .map(|(&a, &b)| ((a as f64) - (b as f64)).abs())
        .fold(0.0f64, f64::max)
}

pub fn mean_abs_diff(expected: &[f32], actual: &[f32]) -> f64 {
    if expected.len() != actual.len() || expected.is_empty() {
        return if expected.is_empty() && actual.is_empty() {
            0.0
        } else {
            f64::INFINITY
        };
    }
    let sum: f64 = expected
        .iter()
        .zip(actual.iter())
        .map(|(&a, &b)| ((a as f64) - (b as f64)).abs())
        .sum();
    sum / expected.len() as f64
}

/// Deterministic pseudo-random f32 generator (xorshift64*) so parity tests
/// stay reproducible without extra RNG dependencies.
pub fn deterministic_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let val = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let unit = ((val >> 40) as f32) / ((1u32 << 24) as f32);
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Run parity checks for every operator in [`ComputeBackend`] against
/// [`CpuBackend`] using fixed deterministic shapes and seeds.
pub fn run_parity_suite(
    backend: &dyn ComputeBackend,
    tol_f32: f64,
    tol_bf16: f64,
) -> Result<Vec<ParityReport>> {
    let cpu = CpuBackend::new();
    let kind = backend.kind();
    let mut reports = Vec::with_capacity(8);

    // 1. transfer_roundtrip_f32
    let tx_in = deterministic_f32(256, 1, 2.0);
    let tx_out = backend.transfer_roundtrip_f32(&tx_in)?;
    reports.push(ParityReport::from_slices(
        "transfer_roundtrip_f32",
        kind,
        &tx_in,
        &tx_out,
        0.0,
    ));

    // 2. matmul_f32
    let (m, k, n) = (32, 48, 24);
    let a = deterministic_f32(m * k, 11, 0.5);
    let b = deterministic_f32(k * n, 12, 0.5);
    let ref_mm = cpu.matmul_f32(&a, &b, m, k, n)?;
    let got_mm = backend.matmul_f32(&a, &b, m, k, n)?;
    reports.push(ParityReport::from_slices(
        "matmul_f32",
        kind,
        &ref_mm,
        &got_mm,
        tol_f32,
    ));

    // 3. matmul_bf16
    let a_bf: Vec<bf16> = a.iter().map(|&v| bf16::from_f32(v)).collect();
    let b_bf: Vec<bf16> = b.iter().map(|&v| bf16::from_f32(v)).collect();
    let ref_bf: Vec<f32> = cpu
        .matmul_bf16(&a_bf, &b_bf, m, k, n)?
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    let got_bf: Vec<f32> = backend
        .matmul_bf16(&a_bf, &b_bf, m, k, n)?
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    reports.push(ParityReport::from_slices(
        "matmul_bf16",
        kind,
        &ref_bf,
        &got_bf,
        tol_bf16,
    ));

    // 4. rms_norm
    let (rows, cols) = (16, 64);
    let rn_x = deterministic_f32(rows * cols, 21, 1.5);
    let rn_w = deterministic_f32(cols, 22, 1.0);
    let ref_rn = cpu.rms_norm(&rn_x, &rn_w, rows, cols, 1e-6)?;
    let got_rn = backend.rms_norm(&rn_x, &rn_w, rows, cols, 1e-6)?;
    reports.push(ParityReport::from_slices(
        "rms_norm", kind, &ref_rn, &got_rn, tol_f32,
    ));

    // 5. rope
    let (seq_len, heads, head_dim) = (12, 4, 32);
    let rope_x = deterministic_f32(seq_len * heads * head_dim, 31, 1.0);
    let ref_rope = cpu.rope(&rope_x, seq_len, heads, head_dim, 5, 10000.0)?;
    let got_rope = backend.rope(&rope_x, seq_len, heads, head_dim, 5, 10000.0)?;
    reports.push(ParityReport::from_slices(
        "rope", kind, &ref_rope, &got_rope, tol_f32,
    ));

    // 6. softmax
    let sm_x = deterministic_f32(rows * cols, 41, 3.0);
    let ref_sm = cpu.softmax(&sm_x, rows, cols)?;
    let got_sm = backend.softmax(&sm_x, rows, cols)?;
    reports.push(ParityReport::from_slices(
        "softmax", kind, &ref_sm, &got_sm, tol_f32,
    ));

    // 7. sdpa (causal)
    let (batch, q_heads, q_len, kv_len, q_dim) = (2, 4, 8, 12, 16);
    let q = deterministic_f32(batch * q_heads * q_len * q_dim, 51, 0.7);
    let k_t = deterministic_f32(batch * q_heads * kv_len * q_dim, 52, 0.7);
    let v = deterministic_f32(batch * q_heads * kv_len * q_dim, 53, 0.7);
    let ref_sdpa = cpu.sdpa(&q, &k_t, &v, batch, q_heads, q_len, kv_len, q_dim, true)?;
    let got_sdpa = backend.sdpa(&q, &k_t, &v, batch, q_heads, q_len, kv_len, q_dim, true)?;
    reports.push(ParityReport::from_slices(
        "sdpa_causal",
        kind,
        &ref_sdpa,
        &got_sdpa,
        tol_f32,
    ));

    // 8. conv1d
    let (in_c, out_c, len, ks, stride, pad, dil, groups) = (8, 12, 32, 5, 2, 2, 1, 2);
    let cx = deterministic_f32(in_c * len, 61, 1.0);
    let cw = deterministic_f32(out_c * (in_c / groups) * ks, 62, 0.4);
    let cb = deterministic_f32(out_c, 63, 0.1);
    let ref_conv = cpu.conv1d(
        &cx,
        &cw,
        Some(&cb),
        in_c,
        out_c,
        len,
        ks,
        stride,
        pad,
        dil,
        groups,
    )?;
    let got_conv = backend.conv1d(
        &cx,
        &cw,
        Some(&cb),
        in_c,
        out_c,
        len,
        ks,
        stride,
        pad,
        dil,
        groups,
    )?;
    reports.push(ParityReport::from_slices(
        "conv1d", kind, &ref_conv, &got_conv, tol_f32,
    ));

    backend.sync()?;
    Ok(reports)
}
