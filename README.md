<div align="center">
  <h1>Voicebox-RS</h1>
  <p><strong>Pure-Rust Local Neural TTS, STT &amp; Multi-Backend GPU Inference Engine</strong></p>

[![Rust](https://img.shields.io/badge/Rust-stable%20%7C%20edition%202024-f4a6c6?style=for-the-badge&labelColor=2e1e48)](Cargo.toml)
[![License](https://img.shields.io/badge/license-MIT-f5d69b?style=for-the-badge&labelColor=2e1e48)](Cargo.toml)
[![Elysian Stack](https://img.shields.io/badge/Elysian%20Stack-Voicebox--RS-e2ba6f?style=for-the-badge&labelColor=2e1e48)](https://github.com/tyler274/voicebox-rs)

<sub>**Elysian Stack:** [Elysian-Realm](https://github.com/tyler274/elysian-realm) · [Elysia](https://github.com/tyler274/Elysia) · [PhiLia093](https://github.com/tyler274/PhiLia093) · [ElyLD](https://github.com/tyler274/ElyLD) · [ElyMalloc](https://github.com/tyler274/ElyMalloc) · [Elysian Studio](https://github.com/tyler274/elysian-studio) · [Irontomb](https://github.com/tyler274/irontomb) · [Genesis](https://github.com/tyler274/genesis) · [Voicebox-RS](https://github.com/tyler274/voicebox-rs)</sub>

  <p>Companion pure-Rust speech synthesis and transcription workspace powering <a href="https://github.com/tyler274/genesis"><strong>Genesis: As I've Written</strong></a> (<code>calibre-rs</code>), with pluggable compute backends (<code>cpu</code>, <code>wgpu</code>, <code>cudarc</code>, <code>cutile</code>, <code>cuda</code>), SeaORM 2.0 SQLite persistence, and an HTTP server.</p>
</div>

## Crates

```text
voicebox-rs/
├── crates/
│   ├── voicebox-core/      # ComputeBackend trait, CPU reference ops, SeaORM 2.0 entities, profiles & WAV I/O
│   ├── voicebox-engines/   # OmniVoice, Qwen3-TTS, Kokoro engines + wgpu / cudarc / cutile / cuda backends
│   ├── voicebox-whisper/   # Whisper STT + mel spectrogram extraction & alignment
│   └── voicebox-server/    # Axum HTTP server, scheduler, model registry & Genesis integration API
```

## Compute Backends (`voicebox-engines`)

| Feature | Implementation | Notes |
| --- | --- | --- |
| `cpu` *(default)* | Pure-Rust scalar reference (`voicebox-core`) | Portable default; zero GPU deps |
| `wgpu` | WGSL compute shaders (`wgpu` 30) | Cross-platform Vulkan / DX12 / Metal |
| `cudarc` | Dynamic `libcuda.so.1` + embedded PTX | Zero compile-time CUDA SDK requirement |
| `cutile` | Optional NVIDIA `cuda-rust` (`cutile-rs`) | Requires `tileiras` 13.4+ (fetched via git dep) |
| `cuda` | `candle-core` + `candle-nn` CUDA | Requires CUDA toolkit (`nvcc`) |
| `cuda-oxide` | Placeholder feature | Reserved for future SIMT Rust-to-PTX toolchain |

See [BENCHMARKS.md](BENCHMARKS.md) for measured kernel microbenchmarks and RTF numbers.

## Quickstart

```bash
# Run clippy and workspace tests
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Property & fuzz tests + Genesis integration tests
cargo test -p voicebox-core --test property_and_fuzz
cargo test -p voicebox-server --test calibre_integration
```

When developing alongside [Genesis (`calibre-rs`)](https://github.com/tyler274/genesis), place both repositories as sibling directories (`genesis/` and `voicebox-rs/`, or `calibre-rs/` and `voicebox-rs/`) so relative Cargo path dependencies resolve cleanly.

## Governance & Hygiene

- **Zero AI attribution** in commits, PRs, or generated headers.
- **DCO 1.1 sign-off** (`git commit -s`) and canonical 6-section PR template verified by `scripts/check-traceability.sh`.
- **No weights or audio artifacts committed** (`.safetensors`, `.gguf`, `.bin`, `.pt`, `.onnx`, `.wav`, `.mp3`, `.flac` are gitignored).
- Compatible with [tyler274/agent-skills](https://github.com/tyler274/agent-skills) drift checks (`.github/workflows/skills-drift.yml`).
