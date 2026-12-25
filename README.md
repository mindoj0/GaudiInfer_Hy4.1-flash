<div align="center">

# GaudiInfer — Hy4.1-flash

**A high-performance native C++ inference engine for `tencent/Hy4.1-flash` (220B-A12B) on 2× Intel® Gaudi®2 + Host RAM**

0-Synapse Direct-SCAL PP-2 · 50 Custom Gaudi2 TPC-C Kernels · Host-RAM FP8 Engram · Native DFly2.1-b8 Speculation · 27L ViT Vision · Multi-Slot Mixed Prefill+Decode

[![Hardware](https://img.shields.io/badge/hardware-2%C3%97%20Intel%20Gaudi2-0071C5)](#requirements)
[![Language](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)](#build)
[![SDK](https://img.shields.io/badge/SynapseAI-1.24%20(Direct--SCAL)-6E40C9)](#requirements)
[![API](https://img.shields.io/badge/API-OpenAI%20Compatible-10A37F)](#api)
[![Model](https://img.shields.io/badge/model-Hy4.1--flash%20(220B--A12B)-FF6A00)](#model-conversion)

**English** · [한국어](README.ko.md)

</div>

---

**GaudiInfer_Hy4.1-flash** is a focused, standalone extraction of [GaudiInfer](https://github.com/JChen-318/GaudiInfer) containing everything needed to convert, verify, benchmark, and serve **`tencent/Hy4.1-flash`** (`220B` total / `12B` active parameters, 42-layer Hybrid MLA + SWA + 4× Compressed Sparse Indexer + 512-expert LatentMoE + 4× Engram N-gram tables + built-in 5-layer **DFly2.1** drafter + 27-layer **ViT-1152** Vision Tower) on **two Intel Gaudi2 cards (2 × 96 GiB HBM2E)** plus **Host RAM** — with **zero PyTorch or Python on the inference path**.

Built directly on **0-Synapse Direct-SCAL** (direct MME descriptor templates + 48 MiB on-die SRAM ping-pong + 50 custom Gaudi2 TPC-C kernels), the server warms up in **~3.4 s** after weight load, sustains **`14.2K tok/s`** single-stream prefill (`15.3K tok/s` aggregate at `C=2`), decodes at **`156–182 tok/s`** (`C=1`) and **`226–246 tok/s`** (`C=2` aggregate), and works even over consumer **Thunderbolt 4 / Thunderbolt 5 eGPU docks** with zero host-to-card P2P requirement.

## Highlights

| | |
|---|---|
| ⚡ **0-Synapse Direct-SCAL PP-2** | Runs all 42 layers (`Card 0: L0..19 + Vision`, `Card 1: L20..41 + LM Head + 5L DFly2.1`) via pre-captured MME templates and hardware-chained ECB plans (`[pb(l), pa(l+1)]`) — ~3.4 s warm-up, no graph recompilation stalls. |
| 🚀 **14.2K tok/s Prefill & `T_strip = 2048`** | Single-strip `T_strip = 2048` Attention + 48 MiB SRAM ping-pong (`SWA QT=128`, `SPA QT_idx=64`, `chunk_cap=8192`) + FP8 MME MoE overlapped with Shared Expert (`defer_sh_to_pb`) + 3-slot async host Engram/RoPE preparation (`tprep ‖ C0 ‖ C1`). |
| 🎯 **Built-in DFly2.1-b8 Speculation** | On-device Card-1 embedding lookup (`hy4_dfly_embed_lookup`) + hardware-chained 7-token drafting (`~2.2 ms/round` flat from 1K to 128K) + lossless rejection sampling (`T=0.9, top_p=1.0` exact distribution) + on-device sparse tail rollback (`hy4_idx_tail_rollback`). |
| 🔀 **Multi-Slot Continuous Batching & Mixed P+D** | Up to **8 resident in-HBM slots** (`169,984 tok/slot` with 8 slots, up to `266K+` with fewer slots), 2-microbatch async PP-2 (`Card 0 ‖ Card 1`), Sarathi/PipeSwift-style chunked prefill piggybacked with decode, SJF short-prompt priority, and instant HBM-to-HBM prefix cloning (`copy_slot_prefix_hbm`). |
| 🧠 **Zero-HBM Host-RAM Engram** | Streams the 4 massive Engram N-gram tables (`60.24 GiB` exact IEEE `float8_e4m3fn`, 2 MiB THP zero-fault mmap) from Host RAM overlapped behind Layer 0 compute — saving 60 GiB of Gaudi2 HBM with zero accuracy loss. |
| 👁️ **Native 27L ViT-1152 Vision Tower** | Full BF16 Vision encoder (`0.83 GiB` on Card 0, `cos = 0.9996–0.9998` vs PyTorch) supporting base64 `image_url` inputs with in-RAM feature caching and 3D M-RoPE positioning. |
| 🌐 **OpenAI-Compatible Server** | `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/stats` with streaming SSE, `reasoning_effort` (`high` / `no_think`), `<think:opensource>` reasoning separation, and `<tool_calls:opensource>` XML tool-call parsing. |

---

## Performance

Measured with **[llm_speedtest](https://github.com/gengchaogit/llm_speedtest)** over the live OpenAI-compatible HTTP API (`g2e_hy4_flash_server`, `slots=8`, Vision loaded, `DFly2.1-b8` enabled, `code` workload, `temperature=0.9`, `top_p=1.0`, `max_tokens=128`, 9 prompt lengths from `512` to `131,072` tokens on **2× Gaudi2 via TB4 + TB5 eGPU docks**). **All 18 runs (`C=1` & `C=2`) succeeded with zero loops or faults (`MAJFL = 0`).**

Raw CSVs: [C=1 CSV](docs/benchmarks/hy41-flash_llm_speedtest_c1_512-128k.csv) · [C=2 CSV](docs/benchmarks/hy41-flash_llm_speedtest_c2_512-128k.csv) · [20 Hz Power CSV](docs/benchmarks/hy41-flash_power_20hz.csv)

| Peak Prefill (`C=1`) | Peak Prefill (`C=2` agg) | 128K TTFT (`C=1`) | Decode (`C=1`, 512–128K) | Decode (`C=2` agg) |
|:---:|:---:|:---:|:---:|:---:|
| **14,191 tok/s**<br><sub>64K prompt (`14,142` @ 128K)</sub> | **15,260 tok/s**<br><sub>64K (`14,770` mean, `14,234` @ 128K)</sub> | **9.30 s**<br><sub>131,072 tokens</sub> | **156.7 tok/s**<br><sub>mean (`129–182 tok/s`, ITL `25–27 ms`)</sub> | **226.4 tok/s**<br><sub>mean (up to `245–296 tok/s`)</sub> |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hy4-prefill-dark.svg">
  <img alt="Hy4.1-flash prefill throughput from 512 to 128K (C=1 and C=2)" src="docs/images/hy4-prefill-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hy4-decode-dark.svg">
  <img alt="Hy4.1-flash decode throughput from 512 to 128K (C=1 and C=2)" src="docs/images/hy4-decode-light.svg" width="760">
</picture>

### `llm_speedtest` Breakdown (`512` to `128K`, `code`, `T=0.9, top_p=1.0`)

| Prompt (tokens) | `C=1` Prefill (tok/s) | `C=1` TTFT | `C=1` Decode (tok/s) | `C=2` Agg Prefill (tok/s) | `C=2` TTFT | `C=2` Agg Decode (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 3,774 | 148.5 ms | 155.4 | 5,600 | 221.1 ms | 295.8 |
| 1,024 | 5,363 | 200.0 ms | 159.6 | 8,169 | 294.1 ms | 228.2 |
| 2,048 | 7,418 | 284.2 ms | 167.9 | 11,211 | 419.1 ms | 209.0 |
| 4,096 | 9,591 | 434.9 ms | 182.2 | 11,652 | 736.4 ms | 221.2 |
| 8,192 | 11,205 | 739.7 ms | 143.0 | 12,723 | 1,315.3 ms | 191.4 |
| 16,384 | 12,817 | 1,286.6 ms | 163.7 | 13,581 | 2,438.1 ms | 240.2 |
| 32,768 | 13,513 | 2,437.4 ms | 165.0 | 14,420 | 4,588.0 ms | 235.4 |
| 65,536 | **14,191** | **4,638.1 ms** | 144.7 | **14,770** | 9,193.9 ms | 207.0 |
| 131,072 | **14,142** | **9,304.3 ms** | 129.2 | **14,234** | 18,776.0 ms | 208.8 |

### Per-Card Power & AIP Utilization (20 Hz `hl-smi` Telemetry, 550 W TDP Cap)

| Workload | Throughput | Card 0 (`L0..19`, TB4) | Card 1 (`L20..41+DFly`, TB5) | Total Mean Power | C0 / C1 AIP% |
|---|---:|---:|---:|---:|---:|
| **IDLE** | — | 121.9 W (max 125 W) | 92.1 W (max 94 W) | 214.1 W | 0% / 0% |
| **C=1 PF 64K** (`108K tok`, warm) | **13,723 tok/s** | 339.4 W (peak **401 W**) | 337.4 W (peak **377 W**) | **676.8 W** | **56.5% / 53.7%** |
| **C=2 PF 2×64K** (`216K tok`) | **13,583 tok/s** | 351.2 W (peak **407 W**) | 341.3 W (peak **385 W**) | **692.5 W** | **52.9% / 54.7%** |
| **C=1 DEC @ 2K** (`no_think`) | **173.4 tok/s** | 182.1 W | 168.9 W | 351.0 W | 10.6% / 11.6% |
| **C=1 DEC @ 64K** (`no_think`) | **152.8 tok/s** | 183.1 W | 170.7 W | 353.8 W | 15.5% / 11.9% |
| **C=2 DEC @ 64K** (`no_think`) | **245.5 tok/s** | 233.8 W | 227.1 W | **460.9 W** | **29.6% / 37.6%** |

---

## Architecture

```mermaid
flowchart LR
    U[OpenAI API Client<br/>Chat · Tools · Vision] --> F[C++ HTTP Frontend<br/>Jinja · Hy4Parser · Prefix Cache]
    F --> S[Multi-Slot Scheduler<br/>8 HBM Slots · 2-MB Async PP-2 · Mixed P+D]
    S -->|3-Slot Async tprep| E[(Host RAM<br/>60.2 GiB FP8 Engram<br/>2MiB THP 0-fault)]
    E -.->|Overlapped H2D| C0
    S --> C0[[Card 0 · Gaudi2 96 GiB<br/>27L ViT Vision · L0 Dense · L1..19 MoE<br/>68.4 GiB W + KV + 48 MiB SRAM]]
    C0 -->|G256-I8 PP Transfer<br/>~0.1 ms / decode| C1[[Card 1 · Gaudi2 96 GiB<br/>L20..41 MoE · LM Head · 5L DFly2.1-b8<br/>81.7 GiB W + KV + 48 MiB SRAM]]
    C1 -->|Direct On-Device<br/>Draft + Verify + Sample| S
```

- **Asymmetric Hardware-Balanced PP-2 (`split = 20`)**: Card 0 holds `L0..19` (1 Dense + 19 MoE + 6 Sparse + 14 SWA + 2 Engram + 27L Vision ≈ `69.2 GiB`), while Card 1 holds `L20..41` + `lm_head` + `embed_c1` + 5L `DFly2.1` (`81.7 GiB`). This achieves **99.4% power & latency balance** even on mixed TB4/TB5 links and compresses inter-card activations via group-256 INT8 (`G256-I8`) so interconnect bandwidth is never the bottleneck.
- **Zero-Loss Precision Policy**:
  - **BF16 / F32 (lossless)**: Layer 0 (full Sparse MLA + Dense FFN), all 42L `q_a`/`kv_a`/`w_uk`/`w_uv`/sinks/norms/iHC, all 12 Sparse Compressed Indexers, all 41 MoE routers/`pre_proj`/`post_proj`/Shared Experts, all 4 Engram projections, `lm_head`, all 5 `DFly2.1` draft layers, and the entire 27L `ViT-1152` Vision Tower.
  - **Gaudi2 Native FP8 (`fp8_143`, per-row F32 scales)**: 41L routed MoE experts (`512E`, linear `[E, K, N]` layout for 865 TFLOPS Prefill MME `tb=false`) + L1..41 large Attention projections (`q_b`, `gate`, `o`).
  - **Host-RAM IEEE `float8_e4m3fn` + BF16 row scale**: 4 Engram N-gram tables (`60.24 GiB` vs `118 GiB` BF16, bit-exact to PyTorch).

---

## Requirements

- **2× Intel Gaudi2** accelerators (2 × 96 GiB HBM2E) with the Habana Linux driver (`habanalabs`, `/dev/accel*`).
- **Host RAM**: **≥ 96 GiB recommended** (`~60.2 GiB` for the 4 Host-RAM Engram tables + `~12–32 GiB` for optional Host Prefix Cache).
- **SynapseAI 1.24** (headers under `/usr/include/habanalabs` & `/opt/habanalabs/src/hl-thunk/include`, `libSynapse`, `libscal`, `libhl-thunk`) and the Gaudi2 TPC compiler **`tpc-clang`**.
- **CMake ≥ 3.24**, a **C++20** compiler (`g++ 13+`), `libpng` dev headers (`/usr/include/libpng16`), and Ninja (optional).
- **Python 3 + NumPy** (for the one-time `.g2w` weight converters only; `torch` + `safetensors` only if running `tools/hy4_ref_golden.py`).

---

## Build

```bash
git clone https://github.com/mindoj0/GaudiInfer_Hy4.1-flash.git
cd GaudiInfer_Hy4.1-flash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j16
```

In ~30 seconds this compiles all **50 custom Gaudi2 TPC-C kernels** (`build/tpc/*.o`) and builds 3 executables:
- `build/g2e_hy4_flash_server` — OpenAI-compatible multi-slot PP-2 inference server
- `build/test_hy4_flash` — Parity, multi-slot concurrency, vision, profile sweep & microbenchmark suite
- `build/hy4_mme_capture` — One-time SynapseAI MME descriptor capture utility *(all 325 pre-captured templates are already bundled in `tools/mme_descs_hy4/`, so you only need to re-run this if upgrading SynapseAI!)*

Set `SYNAPSEAI_ROOT` if SynapseAI is installed outside `/usr`.

---

## Model Conversion

Download the official **`tencent/Hy4.1-flash`** Hugging Face checkpoint to `/models/Hy4.1-flash`, then convert the LLM and Vision Tower once into `.g2w` weight packs:

```bash
mkdir -p packs

# 1. Main LLM + 4x Host-RAM Engram + 5L DFly2.1 Drafter (~210 GiB .g2w)
python3 tools/convert_hy4_flash.py /models/Hy4.1-flash packs/hy41-flash.g2w --workers 12

# 2. Optional: 27L ViT-1152 Vision Tower + Perceive 2x2 Merger (~0.87 GiB .g2w)
python3 tools/convert_hy4_vision.py /models/Hy4.1-flash packs/hy41-flash-vision.g2w
```

> **Tip**: Pass `--attn-bf16` to `convert_hy4_flash.py` to keep all attention projections in pure BF16 (only MoE in FP8).

### (Optional) Re-capturing MME Descriptors

Pre-captured SynapseAI 1.24 MME descriptor templates are already included under `tools/mme_descs_hy4/`. If you run a different SynapseAI version and want to regenerate them cleanly (~35 s on a single free Gaudi2 card):

```bash
rm -rf tools/mme_descs_hy4
./build/hy4_mme_capture
```

---

## Run

Launch the OpenAI-compatible server across both Gaudi2 cards:

```bash
G2E_PREFIX_CACHE_GB=32 ./build/g2e_hy4_flash_server \
    --model-dir         /models/Hy4.1-flash \
    --target-pack       packs/hy41-flash.g2w \
    --vision-pack       packs/hy41-flash-vision.g2w \
    --served-model-name hy4.1-flash \
    --host 0.0.0.0 --port 8009 \
    --max-model-len     266240 \
    --slots             8 \
    --spec-mode         auto \
    --reasoning-parser  hy4
```

- Startup loads the 60.2 GiB Host-RAM Engram tables (~16 s) + 2×Gaudi2 HBM weights (~100 s) + Vision Tower (`0.76 s`), followed by a **`3.4 s` warm-up**.
- With `--slots 8` and Vision loaded, per-slot HBM KV capacity auto-sizes to **`169,984 tokens/slot`** (`1.36M` total resident KV tokens across 8 slots). Lower `--slots` (e.g., `--slots 4`) to reach full `266,240+` tokens per slot.

### CLI Options

| Option | Default | Description |
|---|---|---|
| `--model-dir` | *(required)* | Hugging Face checkpoint directory (`tokenizer.json`, `chat_template.jinja`) |
| `--target-pack` | *(required)* | Converted `hy41-flash.g2w` pack |
| `--vision-pack` | none | Optional `hy41-flash-vision.g2w` pack to enable image input |
| `--served-model-name` | `hy4.1-flash` | Model ID advertised by `/v1/models` |
| `--port` / `--host` | `8000` / `0.0.0.0` | HTTP bind address |
| `--max-model-len` | `32768` | Target maximum context length (auto-capped to available HBM KV budget) |
| `--slots` | `8` | Persistent in-HBM concurrent request slots (`1..8`) |
| `--spec-mode` | `auto` | `auto` (DFly2.1-b8 lossless speculation) or `off` |
| `--reasoning-parser` | `hy4` | Splits `<think:opensource>` into `reasoning_content` & parses `<tool_calls:opensource>` |
| `--api-key` | none | Optional `Authorization: Bearer <key>` enforcement |

---

## API Usage

### Chat & Reasoning (`high` / `no_think`)

```bash
curl http://127.0.0.1:8009/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "hy4.1-flash",
    "messages": [{"role": "user", "content": "Explain pipeline parallelism in two sentences."}],
    "temperature": 0.9,
    "top_p": 1.0,
    "max_tokens": 256,
    "chat_template_kwargs": {"reasoning_effort": "high"},
    "stream": true
  }'
```

Set `"reasoning_effort": "no_think"` for fast direct answers without chain-of-thought.

### Vision Input (`image_url` Base64)

```bash
IMG_B64=$(base64 -w0 photo.png)
curl http://127.0.0.1:8009/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"hy4.1-flash\",
    \"max_tokens\": 128,
    \"chat_template_kwargs\": {\"reasoning_effort\": \"no_think\"},
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,${IMG_B64}\"}},
        {\"type\": \"text\", \"text\": \"Describe this image concisely.\"}
      ]
    }]
  }"
```

### Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat completions (streaming SSE, tool calling, reasoning, base64 images) |
| `POST /v1/completions` | Raw text completions |
| `GET /v1/models`, `/health`, `/version` | Model catalog and readiness probes |
| `GET /stats` | Live slot activity, KV usage, DFly2.1 accept rate, HBM/Host prefix-cache hits |

---

## Configuration Switches

| Environment Variable | Default | Effect |
|---|---|---|
| `G2E_PREFIX_CACHE_GB` | `0` | Host-RAM prefix snapshot cache budget in GiB (e.g., `32` for multi-turn agents) |
| `G2E_HY4_LIMIT_LAYERS` | `42` | Load only the first `N` layers (e.g., `4` for fast 10-second parity / CI testing) |
| `G2E_HY4_NO_PREFAULT_ENGRAM` | `0` | Set `1` to skip upfront 2 MiB THP prefaulting during quick dev tests |
| `G2E_HY4_SPLIT` | `20` | Override PP-2 layer split between Card 0 (`0..split-1`) and Card 1 (`split..41`) |
| `G2E_HY4_MAX_CHUNK` | auto | Force prefill macro-chunk size (`256`, `512`, `1024`, `2048`, or `4096`) |
| `G2E_HY4_DEC_TPC_MOE` | `0` | Set `1` to force legacy TPC decode MoE instead of FP8 MME MoE |

---

## Verification & Benchmarking

`build/test_hy4_flash` includes built-in accuracy, concurrency, vision, and profiling tests:

```bash
# 1. Fast 4-layer multi-slot concurrency + mixed P+D + HBM clone test (~15 s)
G2E_HY4_LIMIT_LAYERS=4 G2E_HY4_NO_PREFAULT_ENGRAM=1 \
  ./build/test_hy4_flash --mb-test packs/hy41-flash.g2w

# 2. Fast 4-layer parity test against PyTorch golden (short, SWA ring >512, Sparse >2048)
#    (Generate golden once via: python3 tools/hy4_ref_golden.py /models/Hy4.1-flash tests/hy4_golden/parity4.npz)
G2E_HY4_LIMIT_LAYERS=4 G2E_HY4_NO_PREFAULT_ENGRAM=1 \
  ./build/test_hy4_flash packs/hy41-flash.g2w tests/hy4_golden/parity4.npz --no-dump

# 3. Full 42-layer end-to-end T=1 vs DFly2.1 + snapshot resume test
./build/test_hy4_flash --full-test packs/hy41-flash.g2w /models/Hy4.1-flash --gen 64

# 4. 4-layer TPC/MME kernel microbenchmark
G2E_HY4_LIMIT_LAYERS=4 G2E_HY4_NO_PREFAULT_ENGRAM=1 \
  ./build/test_hy4_flash --op-prof packs/hy41-flash.g2w
```

Verified silicon parity on this codebase:
- **`parity4.npz` (short / SWA ring / Sparse >2048)**: `cos = 0.999103–0.999855`, **100% exact argmax**
- **`--mb-test` (C=4 batched verify + Mixed P+D + 2-MB async PP-2 + deferred C0 rollback + HBM clone)**: `min_cos = 0.999475–0.999886`, HBM prefix clone `cos = 1.000000 EXACT`
- **`--vit-test` (27L ViT-1152 + Perceive)**: `cos = 0.999569 / 0.999811` vs PyTorch

---

## Repository Layout

```
apps/
  g2e_hy4_flash_server.cpp       OpenAI-compatible server entry point
  hy4_mme_capture.cpp            SynapseAI MME descriptor generator
  server/                        HTTP frontend + Hy4.1-flash multi-slot PP-2 scheduler
cmake/                           FindSynapseAI.cmake
docs/
  benchmarks/                    Verified llm_speedtest (C=1, C=2) & 20 Hz power CSVs
  images/                        Dark & light SVG throughput charts
include/g2e/, src/               Direct-SCAL runtime, Hy4.1-flash engine & plans, ViT Vision, Hy4Parser, tokenizer
tests/
  test_hy4_flash.cpp             Parity, multi-slot, vision, full-42L & op-prof suite
tools/
  convert_hy4_flash.py           LLM + Engram + DFly2.1 -> .g2w converter
  convert_hy4_vision.py          27L ViT Vision -> .g2w converter
  hy4_ref_golden.py              PyTorch reference parity4.npz generator
  scal-g2e-direct.json           Direct-SCAL hardware config
  mme_descs_hy4/                 325 pre-captured Gaudi2 MME descriptor templates
tpc/
  CMakeLists.txt                 Builds the 50 Hy4.1-flash Gaudi2 TPC-C kernels
  kernels/                       49 hy4_*_gaudi2.c + m5_logits_topk_f32_gaudi2.c + 4 headers
third_party/                     Vendored OSS libraries (gaudi2_direct, cpp-httplib, nlohmann/json, stb_image, llama.cpp unicode/jinja)
```

---

## Acknowledgements

- Built upon the [GaudiInfer](https://github.com/JChen-318/GaudiInfer) Direct-SCAL & TPC architecture.
- Tencent for releasing **`tencent/Hy4.1-flash`** (`220B-A12B` + `DFly2.1` + Vision).
- [llm_speedtest](https://github.com/gengchaogit/llm_speedtest) for standardized `512–128K` OpenAI API benchmarking.
- [cpp-httplib](https://github.com/yhirose/cpp-httplib), [nlohmann/json](https://github.com/nlohmann/json), [stb_image](https://github.com/nothings/stb), and the unicode/Jinja modules of [llama.cpp](https://github.com/ggml-org/llama.cpp) (vendored under `third_party/`).
- Intel Habana for the Gaudi2 SynapseAI SDK and `tpc-clang` toolchain.
