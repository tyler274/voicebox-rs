//! Contract B GPU compute backends (`cpu`, `cuda`, `wgpu`, `cudarc`, `cutile`,
//! `cuda-oxide`) and TTS engines (`OmniVoice`, `Qwen3-TTS`).

pub mod backends;
pub mod engines;

#[cfg(feature = "cuda")]
pub use backends::CandleCudaBackend;
#[cfg(feature = "cutile")]
pub use backends::CuTileBackend;
#[cfg(feature = "cuda-oxide")]
pub use backends::CudaOxideBackend;
#[cfg(feature = "cudarc")]
pub use backends::CudarcBackend;
#[cfg(feature = "wgpu")]
pub use backends::WgpuBackend;
pub use backends::{compiled_backends, create_backend, probe_available_backends, CpuEngineBackend};

pub use engines::omnivoice::{
    OmniVoiceConfig, OmniVoiceEngine, OmniVoiceGenerationConfig, OmniVoiceModel,
    OMNIVOICE_HF_REPO, OMNIVOICE_SAMPLE_RATE,
};
pub use engines::omnivoice_real::{
    resolve_omnivoice_weights_dir, OmniVoiceHfConfig, OmniVoiceReal, OmniVoiceSnapshotInfo,
    OmniVoiceSynthStats, DEFAULT_OMNIVOICE_WEIGHTS_DIR,
};
pub use engines::qwen_real::Qwen3TtsReal;
pub use engines::qwen_tts::{
    Qwen12HzDecoder, QwenTtsConfig, QwenTtsEngine, QwenTtsModel, QwenTtsSnapshotInfo,
    QwenTtsVariant, QWEN_TTS_0_6B_REPO, QWEN_TTS_1_7B_REPO, QWEN_TTS_SAMPLE_RATE,
};
pub use engines::{EngineError, SafetensorsManifest};
pub use voicebox_core::{BackendKind, ComputeBackend, TtsEngine};
