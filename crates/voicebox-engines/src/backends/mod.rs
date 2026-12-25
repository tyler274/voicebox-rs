//! Feature-gated compute backends implementing [`voicebox_core::ComputeBackend`].

pub mod cpu;

#[cfg(feature = "cuda")]
pub mod cuda;

#[cfg(feature = "wgpu")]
pub mod wgpu;

#[cfg(feature = "cudarc")]
pub mod cudarc;

#[cfg(feature = "cutile")]
pub mod cutile;

#[cfg(feature = "cuda-oxide")]
pub mod cuda_oxide;

pub use cpu::CpuEngineBackend;
#[cfg(feature = "cuda")]
pub use cuda::CandleCudaBackend;
#[cfg(feature = "cuda-oxide")]
pub use cuda_oxide::CudaOxideBackend;
#[cfg(feature = "cudarc")]
pub use cudarc::CudarcBackend;
#[cfg(feature = "cutile")]
pub use cutile::CuTileBackend;
#[cfg(feature = "wgpu")]
pub use wgpu::WgpuBackend;

use std::sync::Arc;

use anyhow::{bail, Result};
use voicebox_core::{BackendKind, ComputeBackend};

/// Return the list of backends compiled into this build of `voicebox-engines`.
pub fn compiled_backends() -> Vec<BackendKind> {
    #[allow(unused_mut)]
    let mut out = vec![BackendKind::Cpu];
    #[cfg(feature = "wgpu")]
    out.push(BackendKind::Wgpu);
    #[cfg(feature = "cudarc")]
    out.push(BackendKind::Cudarc);
    #[cfg(feature = "cutile")]
    out.push(BackendKind::CuTile);
    #[cfg(feature = "cuda")]
    out.push(BackendKind::Cuda);
    #[cfg(feature = "cuda-oxide")]
    out.push(BackendKind::CudaOxide);
    out
}

/// Instantiate the requested [`ComputeBackend`], failing clearly if the feature
/// is not enabled or the GPU driver/adapter is unavailable.
pub fn create_backend(kind: BackendKind) -> Result<Arc<dyn ComputeBackend>> {
    match kind {
        BackendKind::Cpu => Ok(Arc::new(CpuEngineBackend::new())),
        BackendKind::Wgpu => {
            #[cfg(feature = "wgpu")]
            {
                Ok(Arc::new(WgpuBackend::new()?))
            }
            #[cfg(not(feature = "wgpu"))]
            {
                bail!("backend 'wgpu' is not enabled; rebuild with --features wgpu")
            }
        }
        BackendKind::Cudarc => {
            #[cfg(feature = "cudarc")]
            {
                Ok(Arc::new(CudarcBackend::new(0)?))
            }
            #[cfg(not(feature = "cudarc"))]
            {
                bail!("backend 'cudarc' is not enabled; rebuild with --features cudarc")
            }
        }
        BackendKind::Cuda => {
            #[cfg(feature = "cuda")]
            {
                Ok(Arc::new(CandleCudaBackend::new(0)?))
            }
            #[cfg(not(feature = "cuda"))]
            {
                bail!(
                    "backend 'cuda' is not enabled; rebuild with --features cuda in a CUDA toolkit shell (nvcc required)"
                )
            }
        }
        BackendKind::CuTile => {
            #[cfg(feature = "cutile")]
            {
                Ok(Arc::new(CuTileBackend::new(0)?))
            }
            #[cfg(not(feature = "cutile"))]
            {
                bail!(
                    "backend 'cutile' is not enabled; rebuild with --features cutile (uses NVIDIA cuda-rust cutile-rs + tileiras)"
                )
            }
        }
        BackendKind::CudaOxide => {
            #[cfg(feature = "cuda-oxide")]
            {
                Ok(Arc::new(CudaOxideBackend::new(0)?))
            }
            #[cfg(not(feature = "cuda-oxide"))]
            {
                bail!(
                    "backend 'cuda-oxide' is not enabled; rebuild with --features cuda-oxide (uses NVIDIA cuda-rust SIMT)"
                )
            }
        }
    }
}

/// Probe and instantiate every backend compiled in and runnable on this host.
pub fn probe_available_backends() -> Vec<Arc<dyn ComputeBackend>> {
    let mut out = Vec::new();
    for kind in compiled_backends() {
        match create_backend(kind) {
            Ok(b) => out.push(b),
            Err(e) => {
                tracing::warn!(backend = %kind, error = %e, "backend unavailable at runtime");
            }
        }
    }
    out
}
