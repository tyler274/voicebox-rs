# `voicebox-rs` Benchmarks & Real-Weight Verification (`DAB-791` / `DAB-792`)

Measured on workstation **NVIDIA GeForce RTX 4090 (SM 8.9, 24,564 MiB total, driver 620.85.02 / CUDA UMD 13.5)**, built with `rustup run 1.100.1` (`--release --offline`) against `/nix/store/xh9znrn93n93yfz375biwm21a2v6121h-cuda-merged-13.2` and `tileiras` 13.4.92.

## 1. Runnable Compute Backends

| Backend | Crate / Implementation | Device | Compute Cap | Status |
| :--- | :--- | :--- | :--- | :--- |
| `cpu` | Pure-Rust scalar reference (`voicebox-core::CpuBackend`) | Host CPU (32 threads) | — | **Verified** |
| `wgpu` | WGSL compute shaders via `wgpu` 30 (Vulkan) | RTX 4090 (DiscreteGpu) | — | **Verified** |
| `cudarc` | Dynamic `libcuda.so.1` + embedded PTX 7.8 (+ optional NVRTC) | RTX 4090 (24,129 MiB reported) | SM 8.9 | **Verified** |
| `cutile` | Official NVIDIA `cuda-rust` (`cutile-rs` 0.6.0) + `tileiras` 13.4.92 | RTX 4090 | SM 8.9 | **Verified** |
| `cuda` | `candle-core` 0.11 + `candle-kernels` (`nvcc` SM 8.9) | RTX 4090 (device 0) | SM 8.9 | **Verified** |
| `cuda-oxide` | NVIDIA `cuda-rust` SIMT `#[kernel]` Rust-to-PTX | — | — | **Isolated toolchain (see §5)** |

## 2. Kernel Microbenchmarks (`bench_backends`, 5-iter avg after warmup)

Shapes: `matmul_f32`/`matmul_bf16` = `[256×256]×[256×256]`, `rms_norm`/`softmax` = `[128×1024]`, `sdpa_causal` = `B=2, H=8, L=64, D=64`, `conv1d` = `C=64→64, L=256, K=5`.

| Backend | `matmul_f32` | `matmul_bf16` | `rms_norm` | `softmax` | `sdpa_causal` | `conv1d` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu` | 1.03 ms (33 GFLOP/s) | 14.72 ms (2 GFLOP/s) | 0.24 ms | 0.50 ms | 0.66 ms | 3.68 ms |
| `wgpu` | 0.77 ms (43 GFLOP/s) | 0.39 ms (86 GFLOP/s) | 0.48 ms | 0.59 ms | 1.28 ms | 0.26 ms |
| `cudarc` | 0.25 ms (136 GFLOP/s) | 0.14 ms (243 GFLOP/s) | 0.46 ms | 0.38 ms | 0.93 ms | 0.20 ms |
| `cutile` | 0.34 ms (99 GFLOP/s) | 0.26 ms (129 GFLOP/s) | 0.82 ms | 0.53 ms | 0.49 ms | 0.32 ms |
| `cuda` | **0.17 ms (203 GFLOP/s)** | **0.12 ms (286 GFLOP/s)** | 0.63 ms | 0.50 ms | **0.26 ms** | **0.17 ms** |

*(Small shapes include host↔device copy + synchronous readback per operator call; `cuda` leads raw matmul, SDPA, and conv1d throughput while `cpu` avoids transfer latency on tiny `rms_norm`.)*

## 3. Warmed Synthetic Graph Steady-State RTF (`bench_backends`, `batch = 1 / 4 / 8`)

Uses `OmniVoiceConfig::tiny_test()` (4 diffusion steps) and `QwenTtsConfig::tiny_test()` (8 frames) dispatching through `ComputeBackend` (host-bound per-op sync across tiny tensors).

| Backend | Engine | B=1 Latency (RTF) | B=4 Latency (RTF) | B=8 Latency (RTF) |
| :--- | :--- | ---: | ---: | ---: |
| `cpu` | OmniVoice | 3.0 ms (0.009) | 10.9 ms (0.009) | 21.5 ms (0.008) |
| `cpu` | Qwen3-TTS | 1.5 ms (0.002) | 6.4 ms (0.003) | 12.1 ms (0.002) |
| `wgpu` | OmniVoice | 57.5 ms (0.180) | 288.9 ms (0.226) | 534.6 ms (0.209) |
| `wgpu` | Qwen3-TTS | 113.8 ms (0.178) | 423.5 ms (0.165) | 984.5 ms (0.192) |
| `cudarc` | OmniVoice | **31.7 ms (0.099)** | **122.2 ms (0.095)** | **253.5 ms (0.099)** |
| `cudarc` | Qwen3-TTS | **54.8 ms (0.086)** | **222.6 ms (0.087)** | **445.2 ms (0.087)** |
| `cutile` | OmniVoice | 72.0 ms (0.225) | 272.2 ms (0.213) | 495.9 ms (0.194) |
| `cutile` | Qwen3-TTS | 112.4 ms (0.176) | 454.9 ms (0.178) | 833.9 ms (0.163) |
| `cuda` | OmniVoice | 37.8 ms (0.118) | 155.3 ms (0.121) | 310.3 ms (0.121) |
| `cuda` | Qwen3-TTS | 69.1 ms (0.108) | 262.3 ms (0.102) | 513.1 ms (0.100) |

## 4. Real-Weight RTX 4090 CUDA Smoke & `voicebox-whisper` WER (`real_smoke_wer`)

Prompt: `"Hello from Voicebox Rust running on the RTX 4090."` (9 words, seed `42`).
Transcription/WER: `voicebox-whisper` (`openai/whisper-base`, CPU, 16 kHz resampled).
Baseline VRAM before run: `8,525 MiB` (desktop + existing host Python process; Ollama `/api/ps` empty).

### OmniVoice (`k2-fsa/OmniVoice`, `omnivoice_real.rs`, BF16 backbone + F32 Higgs Audio V2 DAC decoder)

Weights loaded from offline `/home/luluco/models/omnivoice-design/weights/` (`model.safetensors` 2.45 GB + `audio_tokenizer/model.safetensors` 805 MB), 32 diffusion steps, `guidance_scale = 2.0`, `instruct = "female, young adult, moderate pitch"`.

- **Load time**: `8.97 s`
- **VRAM delta**: `+1,667 MiB` loaded / `+2,126 MiB` peak
- **Audio**: `3.68 s` @ `24,000 Hz` mono PCM (`rms = 0.0701`, `peak = 0.5000`, all samples finite)
- **Whisper transcript**: `"Hello from VoiceBox Rust running on the RTX 4090."`
- **English WER**: **`0.00%` (`0/9`)**

| Batch | TTFA | Diffusion (32 steps) | Higgs DAC Decode | Total | Audio Produced | RTF | VRAM Delta |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B=1 (cold) | 615.2 ms | 4,688.5 ms | 46.5 ms | 4,739.4 ms | 3.68 s | 1.288 | +2,126 MiB |
| **B=1 (warm)** | **90.4 ms** | 3,947.9 ms | 29.1 ms | 3,978.4 ms | 3.68 s | **1.081** | +2,021 MiB |
| **B=4 (warm)** | **120.4 ms** | 5,639.8 ms | 112.0 ms | 5,755.7 ms | 14.72 s | **0.391** | +2,036 MiB |
| **B=8 (warm)** | **201.7 ms** | 8,464.4 ms | 215.8 ms | 8,690.6 ms | 29.44 s | **0.295** | +1,960 MiB |

*(True batched `2*B` cond+uncond CFG diffusion yields **3.66× throughput scaling** from B=1 to B=8 within ~2.0 GiB VRAM delta.)*

### Qwen3-TTS 1.7B (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `qwen_real.rs`, BF16 backbone + F32 12.5 Hz decoder)

Weights loaded from local HF cache (`~/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-1.7B-Base/`), `max_frames = 64`, `language = "english"`, streaming dual-track mode (`non_streaming_mode = false`, matching upstream `Qwen3TTSForConditionalGeneration.generate`).

- **Load time**: `13.48 s` (cold page cache; `4.00–4.33 s` warm)
- **VRAM delta**: `+4,492 MiB` loaded / `+5,156 MiB` peak (warm repeat: `+4,513 MiB` / `+5,125 MiB`)
- **Total / Audio / RTF**: `9,416.2 ms` (`9,832.4 ms` cold) / `3.44 s` @ `24,000 Hz` (EOS stop) / **`RTF = 2.737`** (`2.858` cold; `rms = 0.0985`, `peak = 0.5045`, all samples finite)
- **Whisper transcript**: `"Hello from VoiceBox Rust running on the RTX 4090."`
- **English WER**: **`0.00%` (`0/9`)** *(improved from `88.89%` / `8/9` before `DAB-1109`)*
- **Generalization check** (`"The quick brown fox jumps over the lazy dog near the quiet river bank."`, `max_frames = 96`): `12,475.5 ms` / `4.64 s` (`RTF = 2.689`, `+4,480 / +5,258 MiB` VRAM delta), Whisper hyp `"The quick brown fox jumps over the lazy dog near the quiet riverbank."` (every word spoken cleanly; `14.29%` / `2/14` from `"river bank"` → `"riverbank"` tokenization).
- **Root-cause fixes (`DAB-1109`)**: Added Qwen2 `Split` + `ByteLevel` pre-tokenizer (`add_prefix_space = false`, single-digit `\p{N}` splitting), parsed special token IDs from `config.json`, aligned role-only text prefix (`<|im_start|>assistant\n`) + dual-track codec header (`[codec_think, codec_think_bos, english, codec_think_eos, codec_pad]` summed with `[tts_pad*4, tts_bos]`) + `text[0] + codec_bos`, streamed `trailing_text_hidden` (`text[1..] + tts_eos`) one token per AR step before falling back to `tts_pad`, deduplicated repetition-penalty token tracking (`HashSet`), and lowered `min_new_tokens` to `2`.
- *(Optional `--qwen-non-streaming` mode also verified: `10,746.2 ms` / `3.92 s`, `RTF = 2.741`, `WER = 11.11%` / `1/9` `"RTX 40090."`, `+4,491 / +5,175 MiB` VRAM delta.)*

## 5. Isolated `cuda-oxide` Toolchain Requirements

The `cuda-oxide` feature compiles cleanly on the workspace-pinned `rustc 1.100.1` (`rust-toolchain.toml`) and returns a structured runtime error explaining its isolated requirements rather than panicking or silently falling back:

- Requires Rust **`1.99.1`** with the **`rustc-dev`** and **`llvm-tools`** components installed (separate from the workspace's `1.100.1` toolchain).
- Requires the **`cargo-oxide`** CLI (not installed in `~/.cargo/bin/` on this host).
- A prebuilt `~/.cargo/cuda-oxide/librustc_codegen_cuda.so` targeting `rustc 1.99.1` (commit `6450374d9b346a46c0de11f283ebd4d8db036622`) is present on disk, so enabling SIMT `#[kernel]` compilation should be done in a dedicated `1.99.1` kernel sub-crate invoked via `cargo oxide` without destabilizing the `1.100.1` workspace.

## 6. Reproducing These Commands

```bash
# Offline workspace verification (no GPU or weights required)
cd /home/luluco/code/voicebox-rs && rustup run 1.100.1 cargo test --workspace --offline

# CUDA toolkit environment (NixOS store paths)
export CUDA_HOME=/nix/store/xh9znrn93n93yfz375biwm21a2v6121h-cuda-merged-13.2
export CUDA_TOOLKIT_PATH="$CUDA_HOME" CUDA_ROOT="$CUDA_HOME" CUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME"
export CUDA_COMPUTE_CAP=89 CUDA_INCLUDE_DIR="$CUDA_HOME/include"
export CPATH="$CUDA_HOME/include" CPLUS_INCLUDE_PATH="$CUDA_HOME/include" C_INCLUDE_PATH="$CUDA_HOME/include"
export NVCC_PREPEND_FLAGS="-I$CUDA_HOME/include"
export PATH="$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib/stubs:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="/run/opengl-driver/lib:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export LIBCLANG_PATH="$(dirname "$(ls -1 /nix/store/*clang*-lib/lib/libclang.so | head -1)")"
export BINDGEN_EXTRA_CLANG_ARGS="-isystem /nix/store/2f69qaci676cq5kr8svry3gbf6i6iqzi-glibc-2.44-57-dev/include -isystem $(ls -d /nix/store/*clang*-21*/lib/clang/*/include | head -1)"
export CUTILE_TILEIRAS_PATH="/nix/store/0pzgh349nwwly0329r2cy5ql1qqwi6c4-cuda13.4-cuda_tileiras-13.4.92/bin/tileiras"

# All 5 backends microbenchmark + synthetic B=1/4/8 RTF
rustup run 1.100.1 cargo run --release --offline -p voicebox-engines --features "wgpu,cudarc,cutile,cuda" --bin bench_backends

# Real-weight RTX 4090 CUDA smoke + Whisper WER + OmniVoice B=1/4/8 RTF
rustup run 1.100.1 cargo run --release --offline -p voicebox-server --features cuda --bin real_smoke_wer -- --engine all --num-step 32 --qwen-max-frames 64 --bench-batches
```
