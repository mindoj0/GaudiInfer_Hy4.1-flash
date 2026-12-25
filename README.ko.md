<div align="center">

# GaudiInfer — Hy4.1-flash

**2× Intel® Gaudi®2 + Host RAM 환경에서 `tencent/Hy4.1-flash` (220B-A12B)를 구동하는 고성능 네이티브 C++ 추론 엔진**

0-Synapse Direct-SCAL PP-2 · 커스텀 Gaudi2 TPC-C 커널 50종 · Host-RAM FP8 Engram · 내장 DFly2.1-b8 스페큘레이션 · 27L ViT 비전 · 멀티슬롯 Mixed P+D

[![Hardware](https://img.shields.io/badge/hardware-2%C3%97%20Intel%20Gaudi2-0071C5)](#요구-사항)
[![Language](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)](#빌드)
[![SDK](https://img.shields.io/badge/SynapseAI-1.24%20(Direct--SCAL)-6E40C9)](#요구-사항)
[![API](https://img.shields.io/badge/API-OpenAI%20Compatible-10A37F)](#api-사용법)
[![Model](https://img.shields.io/badge/model-Hy4.1--flash%20(220B--A12B)-FF6A00)](#모델-변환)

[English](README.md) · **한국어**

</div>

---

**GaudiInfer_Hy4.1-flash**는 [GaudiInfer](https://github.com/JChen-318/GaudiInfer)에서 **`tencent/Hy4.1-flash`**(`220B` 전체 / `12B` 활성, 42레이어 Hybrid MLA + SWA + 4× 압축 Sparse Indexer + 512E LatentMoE + 4× Engram 테이블 + 내장 5레이어 **DFly2.1** 드래프터 + 27레이어 **ViT-1152** 비전 타워)의 변환·검증·벤치마크·서빙에 꼭 필요한 코드만 깔끔하게 분리한 독립 레포지토리입니다.

추론 경로에 PyTorch·Python 없이 **0-Synapse Direct-SCAL**(사전 캡처 MME 템플릿 + 48 MiB 온칩 SRAM 핑퐁 + 커스텀 Gaudi2 TPC-C 커널 50종)으로 직접 구동되며, **Thunderbolt 4 / 5 eGPU 독**으로 연결된 2× Gaudi2에서도 P2P 없이 **단일 스트림 프리필 `14.2K tok/s` (`C=2` 합산 `15.3K tok/s`)**, **디코드 `156–182 tok/s` (`C=1`) / `226–246 tok/s` (`C=2` 합산)**를 달성합니다.

## 주요 특징

| | |
|---|---|
| ⚡ **0-Synapse Direct-SCAL PP-2** | 42레이어(`Card 0: L0..19 + Vision`, `Card 1: L20..41 + LM Head + 5L DFly2.1`)를 하드웨어 체이닝 ECB 플랜(`[pb(l), pa(l+1)]`)으로 실행해 워밍업 `~3.4초`, 그래프 재컴파일 멈춤 없음. |
| 🚀 **`14.2K tok/s` 프리필 (`T_strip = 2048`)** | 단일 스트립 `T_strip=2048` Attention + 48 MiB SRAM 핑퐁(`SWA QT=128`, `SPA QT_idx=64`) + Shared Expert 중첩(`defer_sh_to_pb`) + 3-슬롯 비동기 호스트 Engram/RoPE 준비(`tprep ‖ C0 ‖ C1`). |
| 🎯 **내장 DFly2.1-b8 무손실 스페큘레이션** | Card-1 온디바이스 임베딩 조회(`hy4_dfly_embed_lookup`) + 하드웨어 체이닝 7-토큰 드래프트(`1K~128K` 전 구간 `~2.2 ms`) + 확률 분포 무손실 검증 + 온디바이스 Sparse tail 롤백(`hy4_idx_tail_rollback`). |
| 🔀 **8슬롯 연속 배칭 & Mixed P+D** | 최대 **8개 HBM 상주 슬롯**(8슬롯 기준 슬롯당 `169,984` 토큰), 2-MB 비동기 PP-2(`Card 0 ‖ Card 1`), Sarathi/PipeSwift 방식 청크 프리필+디코드 혼재 실행, 짧은 에이전트 프롬프트 SJF 우선 처리, HBM-to-HBM 프리픽스 복제(`copy_slot_prefix_hbm`). |
| 🧠 **Zero-HBM Host-RAM Engram** | 60.24 GiB 규모의 4개 Engram 테이블을 정확도 무손실 IEEE `float8_e4m3fn`(2 MiB THP 0-fault mmap)으로 Host RAM에 상주시키고 Layer 0 연산 뒤로 비동기 전송해 Gaudi2 HBM 60 GiB 절약. |
| 👁️ **네이티브 27L ViT-1152 비전 인코더** | Card 0 상주 BF16 비전 타워(`0.83 GiB`, PyTorch 대비 `cos = 0.9996~0.9998`), Base64 `image_url` 입력·피처 캐시·3D M-RoPE 지원. |
| 🌐 **OpenAI 호환 서버** | `/v1/chat/completions`, `/v1/completions`, `/stats` 스트리밍 SSE, `reasoning_effort`(`high`/`no_think`), `<think:opensource>` 추론 분리 및 `<tool_calls:opensource>` 툴콜 파서 내장. |

---

## 성능 (`llm_speedtest` 512~128K & 20 Hz 카드별 전력)

**[llm_speedtest](https://github.com/gengchaogit/llm_speedtest)**(`code` 워크로드, `T=0.9`, `top_p=1.0`, `max_tokens=128`, `slots=8`, Vision 로드, TB4+TB5 2×Gaudi2) 기준 실측 결과입니다. **18개 전 구간(`C=1`, `C=2`) 100% 성공, `MAJFL = 0`.**

원본 CSV: [C=1 CSV](docs/benchmarks/hy41-flash_llm_speedtest_c1_512-128k.csv) · [C=2 CSV](docs/benchmarks/hy41-flash_llm_speedtest_c2_512-128k.csv) · [20 Hz 전력 CSV](docs/benchmarks/hy41-flash_power_20hz.csv)

| 최대 프리필 (`C=1`) | 최대 프리필 (`C=2` 합산) | 128K TTFT (`C=1`) | 디코드 (`C=1`, 512~128K) | 디코드 (`C=2` 합산) |
|:---:|:---:|:---:|:---:|:---:|
| **14,191 tok/s**<br><sub>64K (`14,142` @ 128K)</sub> | **15,260 tok/s**<br><sub>64K (평균 `14,770`, `14,234` @ 128K)</sub> | **9.30초**<br><sub>131,072 토큰</sub> | **156.7 tok/s**<br><sub>평균 (`129–182 tok/s`, ITL `25–27 ms`)</sub> | **226.4 tok/s**<br><sub>평균 (최대 `245–296 tok/s`)</sub> |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hy4-prefill-dark.svg">
  <img alt="Hy4.1-flash 프리필 처리량 (512~128K, C=1 및 C=2)" src="docs/images/hy4-prefill-light.svg" width="760">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hy4-decode-dark.svg">
  <img alt="Hy4.1-flash 디코드 처리량 (512~128K, C=1 및 C=2)" src="docs/images/hy4-decode-light.svg" width="760">
</picture>

| 컨텍스트 | `C=1` 프리필 | `C=1` TTFT | `C=1` 디코드 | `C=2` 합산 프리필 | `C=2` TTFT | `C=2` 합산 디코드 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 3,774 tok/s | 148.5 ms | 155.4 tok/s | 5,600 tok/s | 221.1 ms | 295.8 tok/s |
| 1,024 | 5,363 tok/s | 200.0 ms | 159.6 tok/s | 8,169 tok/s | 294.1 ms | 228.2 tok/s |
| 2,048 | 7,418 tok/s | 284.2 ms | 167.9 tok/s | 11,211 tok/s | 419.1 ms | 209.0 tok/s |
| 4,096 | 9,591 tok/s | 434.9 ms | 182.2 tok/s | 11,652 tok/s | 736.4 ms | 221.2 tok/s |
| 8,192 | 11,205 tok/s | 739.7 ms | 143.0 tok/s | 12,723 tok/s | 1,315.3 ms | 191.4 tok/s |
| 16,384 | 12,817 tok/s | 1,286.6 ms | 163.7 tok/s | 13,581 tok/s | 2,438.1 ms | 240.2 tok/s |
| 32,768 | 13,513 tok/s | 2,437.4 ms | 165.0 tok/s | 14,420 tok/s | 4,588.0 ms | 235.4 tok/s |
| 65,536 | **14,191 tok/s** | **4,638.1 ms** | 144.7 tok/s | **14,770 tok/s** | 9,193.9 ms | 207.0 tok/s |
| 131,072 | **14,142 tok/s** | **9,304.3 ms** | 129.2 tok/s | **14,234 tok/s** | 18,776.0 ms | 208.8 tok/s |

### 20 Hz 카드별 전력 & AIP 가동률 (550 W TDP 기준)

| 워크로드 | 처리량 | Card 0 (`L0..19`, TB4) | Card 1 (`L20..41+DFly`, TB5) | 합계 전력 | C0 / C1 AIP% |
|---|---:|---:|---:|---:|---:|
| **IDLE** | — | 121.9 W | 92.1 W | 214.1 W | 0% / 0% |
| **C=1 PF 64K** (`108K tok`) | **13,723 tok/s** | 339.4 W (피크 **401 W**) | 337.4 W (피크 **377 W**) | **676.8 W** | **56.5% / 53.7%** |
| **C=2 PF 2×64K** (`216K tok`) | **13,583 tok/s** | 351.2 W (피크 **407 W**) | 341.3 W (피크 **385 W**) | **692.5 W** | **52.9% / 54.7%** |
| **C=1 DEC @ 64K** (`no_think`) | **152.8 tok/s** | 183.1 W | 170.7 W | 353.8 W | 15.5% / 11.9% |
| **C=2 DEC @ 64K** (`no_think`) | **245.5 tok/s** | 233.8 W | 227.1 W | **460.9 W** | **29.6% / 37.6%** |

---

## 요구 사항

- **2× Intel Gaudi2** (각 96 GiB HBM2E) + Habana 드라이버 (`/dev/accel*`)
- **Host RAM ≥ 96 GiB 권장** (`Engram` 테이블 `60.2 GiB` + 호스트 프리픽스 캐시 `12~32 GiB`)
- **SynapseAI 1.24** (`libSynapse`, `libscal`, `libhl-thunk`) 및 Gaudi2 TPC 컴파일러 **`tpc-clang`**
- **CMake ≥ 3.24**, **C++20** 컴파일러 (`g++ 13+`), `libpng` 개발 헤더
- **Python 3 + NumPy** (최초 1회 `.g2w` 가중치 변환용)

---

## 빌드

```bash
git clone https://github.com/mindoj0/GaudiInfer_Hy4.1-flash.git
cd GaudiInfer_Hy4.1-flash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j16
```

약 30초 만에 **50개 Gaudi2 TPC 커널(`build/tpc/*.o`)**과 3개 바이너리(`build/g2e_hy4_flash_server`, `build/test_hy4_flash`, `build/hy4_mme_capture`)가 빌드됩니다. 325종의 SynapseAI 1.24 MME 디스크립터 템플릿(`tools/mme_descs_hy4/`)이 이미 포함되어 있어 별도 캡처 없이 바로 실행할 수 있습니다(다른 SynapseAI 버전에서는 `./build/hy4_mme_capture`로 재생성 가능).

---

## 모델 변환

Hugging Face에서 **`tencent/Hy4.1-flash`** 체크포인트를 `/models/Hy4.1-flash`에 받은 뒤 1회 변환합니다:

```bash
mkdir -p packs

# 1. 메인 LLM + 4x Host-RAM Engram + 5L DFly2.1 드래프터 (~210 GiB .g2w)
python3 tools/convert_hy4_flash.py /models/Hy4.1-flash packs/hy41-flash.g2w --workers 12

# 2. 선택: 27L ViT-1152 비전 타워 (~0.87 GiB .g2w)
python3 tools/convert_hy4_vision.py /models/Hy4.1-flash packs/hy41-flash-vision.g2w
```

---

## 실행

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

- `--slots 8` + Vision 기준 슬롯당 최대 **`169,984` 토큰**(`8슬롯 합계 136만 토큰`)이 HBM에 동시 상주합니다. 단일 256K+ 컨텍스트가 필요하면 `--slots 4` 이하로 설정하세요.

---

## API 사용법

```bash
curl http://127.0.0.1:8009/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "hy4.1-flash",
    "messages": [{"role": "user", "content": "파이프라인 병렬화를 두 문장으로 설명해줘."}],
    "temperature": 0.9,
    "top_p": 1.0,
    "max_tokens": 256,
    "chat_template_kwargs": {"reasoning_effort": "high"},
    "stream": true
  }'
```

- 빠른 일반 응답은 `"reasoning_effort": "no_think"`, 이미지 입력은 OpenAI 표준 `data:image/png;base64,...` `image_url` 형식을 그대로 사용합니다.
- 상세 옵션·환경 변수·정합성 테스트 명령(`--mb-test`, `--full-test`, `--op-prof`)은 [README.md](README.md)를 참고하세요.

---

## 감사의 말

- [GaudiInfer](https://github.com/JChen-318/GaudiInfer)의 Direct-SCAL 및 TPC 커널 아키텍처를 기반으로 구축되었습니다.
- Tencent(`Hy4.1-flash`), [llm_speedtest](https://github.com/gengchaogit/llm_speedtest), Intel Habana SynapseAI 팀, 그리고 `third_party/` 오픈소스 라이브러리 제작자분들께 감사드립니다.
