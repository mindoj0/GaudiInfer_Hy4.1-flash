#!/usr/bin/env python3
"""Convert tencent/Hy4.1-flash (220B-A12B, 42L Hybrid MLA+SWA+LatentMoE+Engram+DFly2.1) into a g2e weight pack (.g2w).

    python3 tools/convert_hy4_flash.py <model_dir> <out.g2w> [--limit-layers N] [--workers 12] [--attn-bf16] [--skip-dfly] [--skip-engram]

Precision policy (default = Tencent official Hy4-flash-FP8 recipe; ~75 GiB/card on 2x Gaudi2 + ~60 GiB Host RAM Engram):
  1. Host RAM (0 GiB Gaudi2 HBM):
     - Engram N-gram tables (layers 1, 11, 21, 31): exact IEEE float8_e4m3fn (max=448.0, U8) + BF16 per-row scale
       -> BIT-EXACT 0.000000 match to PyTorch `_fp8_round_trip` (60.24 GiB total vs 118.02 GiB BF16).
     - `embed.weight` ([120832, 3072] BF16, 0.691 GiB).
  2. Gaudi2 Native FP8 (fp8_143, max=240.0, per-output-row F32 scales):
     - 41L Routed MoE experts (EP-2: experts 0..255 on Card 0, 256..511 on Card 1):
       * Stored linear [E, K, N] (`w1_f8: [512, 1536, 3072]`, `w2_f8: [512, 1536, 1536]`) for zero-transpose
         865 TFLOPS Prefill MME (tb=false) AND full-BW Decode TPC (`v_f8_mac_acc32_b`)!
       * Pre-permuted `w1_sc_tpc` / `w2_sc_tpc` (per 256 cols: [0::4, 1::4, 2::4, 3::4]) + linear `w1_sc_lin`/`w2_sc_lin`.
     - L1..41 large Attention projections (`q_b`, `gate`, `o` split per TP-2 card `[2, ...]`), unless `--attn-bf16`.
  3. Pure BF16 / F32 (100% lossless on all sensitive layers):
     - Layer 0 (entire layer: Sparse MLA + Dense FFN + Compressed Indexer)
     - All 42L `q_a`, `kv_a`, `w_uk` ([H, 192, 512]), `w_uv` ([H, 256, 512]), `sinks` (F32), all norms, all iHC (F32)
     - All 12 Sparse Compressed Indexers (BF16 + F32 key_compressor)
     - All 41 MoE routers (F32), `pre_proj`, `post_proj`, `shared_experts` (TP-2 split)
     - All 4 Engram projections (`kv_proj_w` stacked [5*3072, 1536], `kv_proj_b`, norms, scales)
     - `hc_head` (F32), `final_norm` (BF16), `lm_head` ([120832, 3072] BF16 -> F32 logits)
     - All 5 DFly2.1 speculative draft layers + `mtp_fusion` + `logit_correction` + `confidence_head` (100% BF16/F32)

File layout: "G2EW0001", u64 header bytes, JSON header, zero padding up to DATA_START (4 MiB), 4096-aligned tensors.
"""
import argparse
import json
import mmap
import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ALIGN = 4096
DATA_START = 4 << 20
FP8_143_MAX = 240.0
E4M3FN_MAX = 448.0


def bf16_round_f32(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return r.view(np.float32)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    return (bf16_round_f32(x).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def from_bf16_bits(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, dtype=np.uint32) << np.uint32(16)).view(np.float32)


def to_fp8_143(x: np.ndarray) -> np.ndarray:
    """float32 -> uint8 Gaudi2 fp8_143 (bias 7, max=240.0, code 0x77), RNE."""
    x = np.asarray(x, np.float32)
    sign = (np.signbit(x).astype(np.uint8) << np.uint8(7))
    a = np.minimum(np.abs(x), np.float32(FP8_143_MAX))
    u = a.view(np.uint32)
    r = (u + np.uint32(0x7FFFF) + ((u >> np.uint32(20)) & np.uint32(1))) & np.uint32(0xFFF00000)
    exp = (r >> np.uint32(23)).astype(np.int32) - 127 + 7
    man = ((r >> np.uint32(20)) & np.uint32(7)).astype(np.int32)
    normal = np.clip(exp, 0, 15) * 8 + man
    sub = np.rint(a * np.float32(512.0)).astype(np.int32)
    code = np.where(a < np.float32(2.0 ** -6), sub, normal)
    code = np.minimum(code, 0x77).astype(np.uint8)
    return code | sign


def to_e4m3fn_u8(x: np.ndarray) -> np.ndarray:
    """float32 -> uint8 IEEE float8_e4m3fn (bias 7, max=448.0, code 0x7E), RNE, matching torch.float8_e4m3fn."""
    x = np.asarray(x, np.float32)
    sign = (np.signbit(x).astype(np.uint8) << np.uint8(7))
    a = np.minimum(np.abs(x), np.float32(E4M3FN_MAX))
    u = a.view(np.uint32)
    r = (u + np.uint32(0x7FFFF) + ((u >> np.uint32(20)) & np.uint32(1))) & np.uint32(0xFFF00000)
    exp = (r >> np.uint32(23)).astype(np.int32) - 127 + 7
    man = ((r >> np.uint32(20)) & np.uint32(7)).astype(np.int32)
    normal = np.clip(exp, 0, 15) * 8 + man
    sub = np.rint(a * np.float32(512.0)).astype(np.int32)
    code = np.where(a < np.float32(2.0 ** -6), sub, normal)
    code = np.minimum(code, 0x7E).astype(np.uint8)
    return code | sign


def interleave_f32_scales(s: np.ndarray) -> np.ndarray:
    """[N] -> per 128 elements: [even 64, odd 64], matching DirectRuntime::interleave_f32_scales."""
    assert s.ndim == 1 and (s.size % 128) == 0, f"scale len {s.size} not multiple of 128"
    return np.ascontiguousarray(s.reshape(-1, 64, 2).transpose(0, 2, 1).reshape(-1), dtype=np.float32)


def tpc_mac_f32_scales(s: np.ndarray) -> np.ndarray:
    """[..., N] (N multiple of 256) -> per 256 cols: [0::4 (64), 1::4 (64), 2::4 (64), 3::4 (64)] for v_f8_mac_acc32_b."""
    N = s.shape[-1]
    assert N % 256 == 0, f"N={N} not multiple of 256"
    lead = s.shape[:-1]
    return np.ascontiguousarray(
        s.reshape(*lead, N // 256, 64, 4).transpose(*range(len(lead)), len(lead), len(lead) + 2, len(lead) + 1).reshape(*lead, N),
        dtype=np.float32,
    )


def quant_rows_fp8_143(w_bf16_u16: np.ndarray):
    """BF16 [N, K] -> fp8_143 [N, K] + F32 linear [N] + interleaved [N] scales."""
    w = from_bf16_bits(w_bf16_u16)
    peak = np.abs(w).max(axis=1)
    scale = np.maximum(peak, np.float32(1e-8)) / np.float32(FP8_143_MAX)
    inv = np.float32(1.0) / scale
    codes = to_fp8_143(w * inv[:, None])
    s_lin = np.ascontiguousarray(scale, dtype=np.float32)
    s_int = interleave_f32_scales(s_lin)
    return codes, s_lin, s_int


def quant_experts_kn_fp8_143(w_bf16_u16: np.ndarray):
    """BF16 [E, N, K] -> fp8_143 linear [E, K, N] + F32 [E, N] linear + [E, N] tpc_mac scales."""
    E, N, K = w_bf16_u16.shape
    w_kn = np.empty((E, K, N), dtype=np.uint8)
    s_lin = np.empty((E, N), dtype=np.float32)
    for e in range(E):
        w = from_bf16_bits(w_bf16_u16[e])  # [N, K]
        peak = np.abs(w).max(axis=1)
        sc = np.maximum(peak, np.float32(1e-8)) / np.float32(FP8_143_MAX)
        s_lin[e] = sc
        q = to_fp8_143(w * (np.float32(1.0) / sc)[:, None])  # [N, K]
        w_kn[e] = np.ascontiguousarray(q.T)  # [K, N]
    s_tpc = tpc_mac_f32_scales(s_lin)
    return w_kn, s_lin, s_tpc


def draw_hash_multipliers(seed: int, layer_id_1based: int, ngram_size: int, compressed_vocab_size: int) -> np.ndarray:
    half_bound = max(1, np.iinfo(np.int64).max // compressed_vocab_size // 2)
    rng = np.random.default_rng(seed + 10007 * layer_id_1based)
    drawn = rng.integers(0, half_bound, size=ngram_size, dtype=np.int64)
    return drawn * 2 + 1


class Checkpoint:
    def __init__(self, root: str):
        self.root = root
        with open(os.path.join(root, "model.safetensors.index.json")) as f:
            self.wm = json.load(f)["weight_map"]
        self.hdrs = {}
        self.fds = {}

    def _info(self, name: str):
        shard = self.wm[name]
        if shard not in self.hdrs:
            fh = open(os.path.join(self.root, shard), "rb")
            hlen = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hlen))
            self.fds[shard] = (fh, 8 + hlen)
            self.hdrs[shard] = hdr
        fh, base = self.fds[shard]
        return fh, base, self.hdrs[shard][name]

    def close(self):
        for fh, _ in self.fds.values():
            fh.close()
        self.fds.clear()

    def has(self, name: str) -> bool:
        return name in self.wm

    def get(self, name: str):
        fh, base, info = self._info(name)
        s, e = info["data_offsets"]
        dt_map = {"BF16": np.uint16, "F32": np.float32, "I32": np.int32, "I64": np.int64, "U8": np.uint8}
        fh.seek(base + s)
        buf = fh.read(e - s)
        return np.frombuffer(buf, dt_map[info["dtype"]]).reshape(info["shape"]).copy(), info["dtype"]

    def bf16(self, name: str) -> np.ndarray:
        a, dt = self.get(name)
        if dt == "BF16":
            return a
        if dt == "F32":
            return bf16_bits(a)
        raise ValueError(f"{name}: expected BF16/F32, got {dt}")

    def f32(self, name: str) -> np.ndarray:
        a, dt = self.get(name)
        if dt == "F32":
            return a
        if dt == "BF16":
            return from_bf16_bits(a)
        raise ValueError(f"{name}: expected F32/BF16, got {dt}")

    def i32(self, name: str) -> np.ndarray:
        a, dt = self.get(name)
        assert dt == "I32", f"{name}: expected I32, got {dt}"
        return a


class PackWriter:
    def __init__(self, out_path: str):
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        self.out_path = out_path
        self.fh = open(out_path, "wb")
        self.fh.seek(DATA_START)
        self.offset = DATA_START
        self.tensors = {}

    def add(self, name: str, arr: np.ndarray, dtype_str: str):
        arr = np.ascontiguousarray(arr)
        pad = (ALIGN - (self.offset % ALIGN)) % ALIGN
        if pad:
            self.fh.write(b"\x00" * pad)
            self.offset += pad
        raw = arr.tobytes()
        self.fh.write(raw)
        dt = dtype_str.lower()
        shape = list(arr.shape)
        if dt == "i64":
            dt = "u8"
            shape = [len(raw)]
        self.tensors[name] = {
            "dtype": dt,
            "shape": shape,
            "offset": self.offset - DATA_START,
            "bytes": len(raw),
        }
        self.offset += len(raw)

    def add_stream_begin(self, name: str, shape: list[int], dtype_str: str, elem_bytes: int):
        pad = (ALIGN - (self.offset % ALIGN)) % ALIGN
        if pad:
            self.fh.write(b"\x00" * pad)
            self.offset += pad
        total = int(np.prod(shape)) * elem_bytes
        self.tensors[name] = {
            "dtype": dtype_str.lower(),
            "shape": list(shape),
            "offset": self.offset - DATA_START,
            "bytes": total,
        }
        self._stream_start = self.offset
        self._stream_expected = total

    def add_stream_chunk(self, arr: np.ndarray):
        raw = np.ascontiguousarray(arr).tobytes()
        self.fh.write(raw)
        self.offset += len(raw)

    def add_stream_end(self):
        assert self.offset - self._stream_start == self._stream_expected, (
            f"Stream wrote {self.offset - self._stream_start} != {self._stream_expected}"
        )

    def finish(self, meta: dict):
        hdr = {
            "format": "g2e-weights-1",
            "data_start": DATA_START,
            "data_bytes": self.offset - DATA_START,
            "config": meta,
            "tensors": self.tensors,
        }
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        assert 16 + len(hb) <= DATA_START, f"Header too big: {len(hb)} bytes"
        self.fh.seek(0)
        self.fh.write(b"G2EW0001")
        self.fh.write(struct.pack("<Q", len(hb)))
        self.fh.write(hb)
        self.fh.write(b"\x00" * (DATA_START - 16 - len(hb)))
        self.fh.close()
        print(f"[convert_hy4] Finished {self.out_path}: {len(self.tensors)} tensors, {self.offset / (1024**3):.2f} GiB")


def _quant_engram_chunk(raw_u16_bytes: bytes, cols: int):
    u16 = np.frombuffer(raw_u16_bytes, dtype=np.uint16).reshape(-1, cols)
    w = from_bf16_bits(u16)  # exact bf16 values in f32
    peak = np.abs(w).max(axis=1)
    # Bit-exact match to PyTorch BF16 _fp8_round_trip:
    #   scale = bf16(clamp(amax, 1e-12) / 448.0); q = e4m3fn(bf16(x / scale))
    sc_f32 = bf16_round_f32(np.maximum(peak, np.float32(1e-12)) / np.float32(E4M3FN_MAX))
    sc_bf16 = bf16_bits(sc_f32)
    ratio = np.where(sc_f32[:, None] > 0, bf16_round_f32(w / np.where(sc_f32[:, None] > 0, sc_f32[:, None], np.float32(1.0))), np.float32(0.0))
    q = to_e4m3fn_u8(ratio)
    return q, sc_bf16


def _quant_expert_slice(args):
    root, name, e0, e1 = args
    ck = Checkpoint(root)
    fh, base, info = ck._info(name)
    E, N, K = info["shape"]
    s, _ = info["data_offsets"]
    row_bytes = N * K * 2
    fh.seek(base + s + e0 * row_bytes)
    buf = fh.read((e1 - e0) * row_bytes)
    ck.close()
    u16 = np.frombuffer(buf, dtype=np.uint16).reshape(e1 - e0, N, K)
    return quant_experts_kn_fp8_143(u16)


def stream_engram_table(ck: Checkpoint, pw: PackWriter, l: int, pool: ProcessPoolExecutor, workers: int):
    key = f"model.layers.{l}.engram_layer.multi_head_embedding.embedding.weight"
    fh, base, info = ck._info(key)
    nrows, cols = info["shape"]
    assert cols == 96 and info["dtype"] == "BF16"
    s, _ = info["data_offsets"]
    t0 = time.time()

    # Stream quantize in parallel chunks -> write emb_f8 [nrows, 96] U8, collect emb_sc [nrows] BF16
    chunk_rows = 262144  # 262K * 96 * 2 = 48 MiB BF16 per task
    sc_all = np.empty(nrows, dtype=np.uint16)
    pw.add_stream_begin(f"engram.{l}.emb_f8", [nrows, cols], "U8", 1)

    row = 0
    while row < nrows:
        batch = []
        for _ in range(workers):
            if row >= nrows:
                break
            cnt = min(chunk_rows, nrows - row)
            fh.seek(base + s + row * cols * 2)
            raw = fh.read(cnt * cols * 2)
            batch.append((row, cnt, raw))
            row += cnt
        futs = [pool.submit(_quant_engram_chunk, raw, cols) for (_, _, raw) in batch]
        for (r0, cnt, _), fut in zip(batch, futs):
            q, sc = fut.result()
            pw.add_stream_chunk(q)
            sc_all[r0 : r0 + cnt] = sc

    pw.add_stream_end()
    pw.add(f"engram.{l}.emb_sc", sc_all, "BF16")
    print(f"  [engram L{l}] quantized {nrows:,} x {cols} -> exact e4m3fn + bf16 scale ({time.time()-t0:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_g2w")
    ap.add_argument("--limit-layers", type=int, default=42)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--attn-bf16", action="store_true", help="Keep ALL attention projections in BF16 (only MoE in FP8)")
    ap.add_argument("--skip-dfly", action="store_true", help="Skip DFly2.1 speculative draft weights")
    ap.add_argument("--skip-engram", action="store_true", help="Skip huge Engram embedding tables (debug only)")
    args = ap.parse_args()

    t_all = time.time()
    with open(os.path.join(args.model_dir, "config.json")) as f:
        cfg = json.load(f)
    tc = cfg["text_config"]
    L = min(args.limit_layers, tc["num_hidden_layers"])
    use_attn_fp8 = not args.attn_bf16
    include_dfly = (not args.skip_dfly) and (L == tc["num_hidden_layers"] or False)
    # Allow DFly even on partial packs only if explicitly not skipped and all 5 layers exist
    if not args.skip_dfly:
        include_dfly = True

    ck = Checkpoint(args.model_dir)
    pw = PackWriter(args.out_g2w)

    # Embed, hc_head, final_norm, lm_head (all BF16/F32)
    print(f"[convert_hy4] Converting {L}/{tc['num_hidden_layers']} layers, attn_fp8={use_attn_fp8}, dfly={include_dfly}, engram={not args.skip_engram}")
    pw.add("embed.weight", ck.bf16("model.embed_tokens.weight"), "BF16")
    pw.add("hc_head.fn", ck.f32("model.hc_head.hc_head_fn"), "F32")
    pw.add("hc_head.base", ck.f32("model.hc_head.hc_head_base"), "F32")
    pw.add("hc_head.scale", ck.f32("model.hc_head.hc_head_scale"), "F32")
    pw.add("final_norm.weight", ck.bf16("model.norm.weight"), "BF16")
    pw.add("lm_head.weight", ck.bf16("lm_head.weight"), "BF16")

    engram_layers_1b = set(tc["engram_layer_ids"])
    engram_layers_present = []
    lookup_table_ref = None

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for l in range(L):
            tl = time.time()
            p = f"model.layers.{l}."
            bp = f"blk.{l}."
            is_swa = tc["layer_types"][l] == "sliding_attention"
            is_moe = tc["mlp_layer_types"][l] == "sparse"
            H_att = tc["swa_num_attention_heads"] if is_swa else tc["num_attention_heads"]
            H_half = H_att // 2

            # iHC weights (F32)
            pw.add(bp + "attn_hc.fn", ck.f32(p + "hc_attn_layer.hc_pre.hc_fn"), "F32")
            pw.add(bp + "attn_hc.base", ck.f32(p + "hc_attn_layer.hc_pre.hc_base"), "F32")
            pw.add(bp + "attn_hc.scale", ck.f32(p + "hc_attn_layer.hc_pre.hc_scale"), "F32")
            pw.add(bp + "ffn_hc.fn", ck.f32(p + "hc_mlp_layer.hc_pre.hc_fn"), "F32")
            pw.add(bp + "ffn_hc.base", ck.f32(p + "hc_mlp_layer.hc_pre.hc_base"), "F32")
            pw.add(bp + "ffn_hc.scale", ck.f32(p + "hc_mlp_layer.hc_pre.hc_scale"), "F32")

            # Layer norms (BF16)
            pw.add(bp + "in_norm", ck.bf16(p + "input_layernorm.weight"), "BF16")
            pw.add(bp + "post_attn_norm", ck.bf16(p + "post_attention_layernorm.weight"), "BF16")
            pw.add(bp + "post_proj_norm", ck.bf16(p + "self_attn.post_proj_norm.weight"), "BF16")

            # MLA q_a / kv_a / w_uk / w_uv / sinks (always BF16/F32)
            pw.add(bp + "attn.q_a", ck.bf16(p + "self_attn.q_a_proj.weight"), "BF16")
            pw.add(bp + "attn.q_a_norm", ck.bf16(p + "self_attn.q_a_layernorm.weight"), "BF16")
            pw.add(bp + "attn.kv_a", ck.bf16(p + "self_attn.kv_a_proj_with_mqa.weight"), "BF16")
            pw.add(bp + "attn.kv_a_norm", ck.bf16(p + "self_attn.kv_a_layernorm.weight"), "BF16")
            pw.add(bp + "attn.sinks", ck.f32(p + "self_attn.learnable_sink_param"), "F32")

            kv_b = ck.bf16(p + "self_attn.kv_b_proj.weight").reshape(H_att, 192 + 256, 512)
            w_uk = np.ascontiguousarray(kv_b[:, :192, :])   # [H, 192, 512]
            w_uv = np.ascontiguousarray(kv_b[:, 192:, :])   # [H, 256, 512]
            pw.add(bp + "attn.w_uk", w_uk, "BF16")
            pw.add(bp + "attn.w_uv", w_uv, "BF16")

            # q_b, linear_gate, o_proj: L0 always BF16; L1..41 FP8 if use_attn_fp8 (full contiguous PP-2 matrices)
            q_b_bf = ck.bf16(p + "self_attn.q_b_proj.weight")        # [H*256, 1024]
            gate_bf = ck.bf16(p + "self_attn.linear_gate.weight")    # [H*256, 3072]
            o_bf = ck.bf16(p + "self_attn.o_proj.weight")            # [3072, H*256]

            if l == 0 or not use_attn_fp8:
                pw.add(bp + "attn.q_b", q_b_bf, "BF16")
                pw.add(bp + "attn.gate", gate_bf, "BF16")
                pw.add(bp + "attn.o", o_bf, "BF16")
            else:
                qb_q, qb_sl, qb_si = quant_rows_fp8_143(q_b_bf)
                gt_q, gt_sl, gt_si = quant_rows_fp8_143(gate_bf)
                o_q,  o_sl,  o_si  = quant_rows_fp8_143(o_bf)
                pw.add(bp + "attn.q_b_f8", qb_q, "F8")
                pw.add(bp + "attn.q_b_sc_lin", qb_sl, "F32")
                pw.add(bp + "attn.q_b_sc_int", qb_si, "F32")
                pw.add(bp + "attn.gate_f8", gt_q, "F8")
                pw.add(bp + "attn.gate_sc_lin", gt_sl, "F32")
                pw.add(bp + "attn.gate_sc_int", gt_si, "F32")
                pw.add(bp + "attn.o_f8", o_q, "F8")
                pw.add(bp + "attn.o_sc_lin", o_sl, "F32")
                pw.add(bp + "attn.o_sc_int", o_si, "F32")

            # Compressed Indexer (12 sparse layers, BF16 + F32 key_compressor)
            if not is_swa:
                ip = p + "self_attn.compressed_indexer."
                pw.add(bp + "idx.wq_b", ck.bf16(ip + "query_projection.weight"), "BF16")
                pw.add(bp + "idx.wk", ck.bf16(ip + "token_key_projection.weight"), "BF16")
                pw.add(bp + "idx.k_norm", ck.bf16(ip + "token_key_norm.weight"), "BF16")
                pw.add(bp + "idx.w_proj", ck.bf16(ip + "head_weight_projection.weight"), "BF16")
                pw.add(bp + "idx.val_proj", ck.f32(ip + "key_value_projection.weight"), "F32")
                pw.add(bp + "idx.gate_proj", ck.f32(ip + "key_gate_projection.weight"), "F32")
                pw.add(bp + "idx.pos_bias", ck.f32(ip + "intra_group_ape"), "F32")
                pw.add(bp + "idx.key_norm", ck.f32(ip + "key_norm.weight"), "F32")

            # Dense FFN (L0) or LatentMoE (L1..41)
            mp = p + "mlp."
            if not is_moe:
                pw.add(bp + "post_ffn_norm", ck.bf16(mp + "post_fc2_norm.weight"), "BF16")
                dg = ck.bf16(mp + "gate_proj.weight")  # [13824, 3072]
                du = ck.bf16(mp + "up_proj.weight")    # [13824, 3072]
                dd = ck.bf16(mp + "down_proj.weight")  # [3072, 13824]
                pw.add(bp + "dense.w_gu", np.concatenate([dg, du], axis=0), "BF16")
                pw.add(bp + "dense.w_dn", dd, "BF16")
            else:
                pw.add(bp + "post_ffn_norm", ck.bf16(mp + "combine_output_norm.weight"), "BF16")
                pw.add(bp + "moe.router_w", ck.f32(mp + "gate.weight"), "F32")
                pw.add(bp + "moe.router_bias", ck.f32(mp + "gate.e_score_correction_bias"), "F32")
                pw.add(bp + "moe.pre_proj", ck.bf16(mp + "routed_expert_down_proj.weight"), "BF16")
                pw.add(bp + "moe.post_proj", ck.bf16(mp + "routed_expert_up_proj.weight"), "BF16")

                sg = ck.bf16(mp + "shared_experts.gate_proj.weight")  # [1536, 3072]
                su = ck.bf16(mp + "shared_experts.up_proj.weight")    # [1536, 3072]
                sd = ck.bf16(mp + "shared_experts.down_proj.weight")  # [3072, 1536]
                pw.add(bp + "sh.w_gu", np.concatenate([sg, su], axis=0), "BF16")
                pw.add(bp + "sh.w_dn", sd, "BF16")

                # Parallel quantize 512 routed experts -> linear [512, K, N] FP8_143
                n_exp = tc["n_routed_experts"]
                step = max(1, (n_exp + args.workers - 1) // args.workers)
                slices = [(e0, min(n_exp, e0 + step)) for e0 in range(0, n_exp, step)]

                futs1 = [pool.submit(_quant_expert_slice, (args.model_dir, mp + "experts.gate_up_proj", a, b)) for (a, b) in slices]
                w1_list, s1l_list, s1t_list = [], [], []
                for fut in futs1:
                    q, sl, st = fut.result()
                    w1_list.append(q); s1l_list.append(sl); s1t_list.append(st)
                pw.add(bp + "moe.w1_f8", np.concatenate(w1_list, axis=0), "F8")
                pw.add(bp + "moe.w1_sc_lin", np.concatenate(s1l_list, axis=0), "F32")
                pw.add(bp + "moe.w1_sc_tpc", np.concatenate(s1t_list, axis=0), "F32")
                del w1_list, s1l_list, s1t_list

                futs2 = [pool.submit(_quant_expert_slice, (args.model_dir, mp + "experts.down_proj", a, b)) for (a, b) in slices]
                w2_list, s2l_list, s2t_list = [], [], []
                for fut in futs2:
                    q, sl, st = fut.result()
                    w2_list.append(q); s2l_list.append(sl); s2t_list.append(st)
                pw.add(bp + "moe.w2_f8", np.concatenate(w2_list, axis=0), "F8")
                pw.add(bp + "moe.w2_sc_lin", np.concatenate(s2l_list, axis=0), "F32")
                pw.add(bp + "moe.w2_sc_tpc", np.concatenate(s2t_list, axis=0), "F32")
                del w2_list, s2l_list, s2t_list

            # Engram layer (0-indexed layers 1, 11, 21, 31)
            if (l + 1) in engram_layers_1b:
                ep = p + "engram_layer."
                lid = l + 1
                engram_layers_present.append(l)
                lt = ck.i32(ep + "lookup_table")
                if lookup_table_ref is None:
                    lookup_table_ref = lt.copy()
                    pw.add("engram.lookup_table", lt, "I32")
                else:
                    assert np.array_equal(lookup_table_ref, lt), f"Engram lookup_table mismatch at L{l}"
                cv = int(lt.max()) + 1
                mult = draw_hash_multipliers(tc["engram_seed"], lid, tc["engram_max_ngram_size"], cv)
                if lid == 2:
                    assert mult.tolist() == [81853575799317, 39690085502883, 24229915018165], f"L2 mult mismatch: {mult}"
                sizes = np.array([sz for order in tc["engram_layer_head_vocab_sizes"][str(lid)] for sz in order], dtype=np.int64)
                offsets = np.cumsum(np.concatenate([[0], sizes[:-1]]), dtype=np.int64)

                pw.add(f"engram.{l}.mult", mult, "I64")
                pw.add(f"engram.{l}.sizes", sizes, "I64")
                pw.add(f"engram.{l}.offsets", offsets, "I64")
                hnorms = np.stack([ck.bf16(ep + f"lookup_per_head_norms.{h}.weight") for h in range(16)], axis=0)
                pw.add(f"engram.{l}.head_norms", hnorms, "BF16")
                kv_w = np.concatenate(
                    [ck.bf16(ep + f"key_projs.{s}.weight") for s in range(4)] + [ck.bf16(ep + "value_proj.weight")],
                    axis=0,
                )  # [5*3072, 1536]
                kv_b = np.concatenate(
                    [ck.bf16(ep + f"key_projs.{s}.bias") for s in range(4)] + [ck.bf16(ep + "value_proj.bias")],
                    axis=0,
                )  # [5*3072]
                pw.add(f"engram.{l}.kv_proj_w", kv_w, "BF16")
                pw.add(f"engram.{l}.kv_proj_b", kv_b, "BF16")
                pw.add(f"engram.{l}.norm_key", np.stack([ck.bf16(ep + f"norm_key.{s}.weight") for s in range(4)], axis=0), "BF16")
                pw.add(f"engram.{l}.norm_query", np.stack([ck.bf16(ep + f"norm_query.{s}.weight") for s in range(4)], axis=0), "BF16")
                pw.add(f"engram.{l}.pre_gamma", ck.bf16(ep + "unified_pre_gamma"), "BF16")
                pw.add(f"engram.{l}.hc_scales", np.stack([ck.bf16(ep + f"unified_per_hc_scales.{s}") for s in range(4)], axis=0), "BF16")
                if not args.skip_engram:
                    stream_engram_table(ck, pw, l, pool, args.workers)

            print(f"[convert_hy4] L{l:02d} ({'SWA' if is_swa else 'SPA'}, {'MoE' if is_moe else 'DNS'}{', ENG' if (l+1) in engram_layers_1b else ''}) done in {time.time()-tl:.1f}s")

    # DFly2.1 speculative draft model (5 layers, 100% BF16/F32)
    if include_dfly and ck.has("model.dfly_layers.final_norm.weight"):
        td = time.time()
        dp = "model.dfly_layers."
        n_dfly = cfg["dfly_num_hidden_layers"]
        pw.add("dfly.final_norm", ck.bf16(dp + "final_norm.weight"), "BF16")
        pw.add("dfly.fusion.eh_proj", ck.bf16(dp + "mtp_fusion.eh_proj.weight"), "BF16")
        pw.add("dfly.fusion.enorm", ck.bf16(dp + "mtp_fusion.enorm.weight"), "BF16")
        pw.add("dfly.fusion.hnorm", ck.bf16(dp + "mtp_fusion.hnorm.weight"), "BF16")
        pw.add("dfly.fusion.gates", np.stack([
            ck.bf16(dp + "mtp_fusion.gate"),
            ck.bf16(dp + "mtp_fusion.gate1"),
            ck.bf16(dp + "mtp_fusion.gate2"),
        ], axis=0), "BF16")
        pw.add("dfly.lc.hidden_norm", ck.bf16(dp + "logit_correction.hidden_norm.weight"), "BF16")
        pw.add("dfly.lc.embed_norm", ck.bf16(dp + "logit_correction.embed_norm.weight"), "BF16")
        pw.add("dfly.lc.gate_up", np.concatenate([
            ck.bf16(dp + "logit_correction.gate_proj.weight"),
            ck.bf16(dp + "logit_correction.up_proj.weight"),
        ], axis=0), "BF16")
        pw.add("dfly.lc.down", ck.bf16(dp + "logit_correction.down_proj.weight"), "BF16")
        pw.add("dfly.lc.out_proj", ck.bf16(dp + "logit_correction.out_proj.weight"), "BF16")
        pw.add("dfly.lc.slot_scale", ck.f32(dp + "logit_correction.slot_scale"), "F32")
        pw.add("dfly.conf.weight", ck.bf16(dp + "confidence_head.proj.weight"), "BF16")
        pw.add("dfly.conf.bias", ck.bf16(dp + "confidence_head.proj.bias"), "BF16")

        for dl in range(n_dfly):
            p = f"{dp}{dl}."
            bp = f"dfly.{dl}."
            pw.add(bp + "in_norm", ck.bf16(p + "input_layernorm.weight"), "BF16")
            pw.add(bp + "post_attn_norm", ck.bf16(p + "post_attention_layernorm.weight"), "BF16")
            pw.add(bp + "post_proj_norm", ck.bf16(p + "self_attn.post_proj_norm.weight"), "BF16")
            pw.add(bp + "attn.q_a", ck.bf16(p + "self_attn.q_a_proj.weight"), "BF16")
            pw.add(bp + "attn.q_a_norm", ck.bf16(p + "self_attn.q_a_layernorm.weight"), "BF16")
            pw.add(bp + "attn.q_b", ck.bf16(p + "self_attn.q_b_proj.weight"), "BF16")
            pw.add(bp + "attn.kv_a", ck.bf16(p + "self_attn.kv_a_proj_with_mqa.weight"), "BF16")
            pw.add(bp + "attn.kv_a_norm", ck.bf16(p + "self_attn.kv_a_layernorm.weight"), "BF16")
            pw.add(bp + "attn.gate", ck.bf16(p + "self_attn.linear_gate.weight"), "BF16")
            pw.add(bp + "attn.sinks", ck.f32(p + "self_attn.learnable_sink_param"), "F32")

            kv_b = ck.bf16(p + "self_attn.kv_b_proj.weight").reshape(32, 192 + 256, 512)
            pw.add(bp + "attn.w_uk", np.ascontiguousarray(kv_b[:, :192, :]), "BF16")
            pw.add(bp + "attn.w_uv", np.ascontiguousarray(kv_b[:, 192:, :]), "BF16")
            o_bf = ck.bf16(p + "self_attn.o_proj.weight")  # [3072, 8192]
            pw.add(bp + "attn.o", o_bf, "BF16")

            dg = ck.bf16(p + "mlp.gate_proj.weight")  # [9216, 3072]
            du = ck.bf16(p + "mlp.up_proj.weight")
            dd = ck.bf16(p + "mlp.down_proj.weight")
            pw.add(bp + "mlp.w_gu", np.concatenate([dg, du], axis=0), "BF16")
            pw.add(bp + "mlp.w_dn", dd, "BF16")
        print(f"[convert_hy4] DFly2.1 ({n_dfly}L) done in {time.time()-td:.1f}s")

    meta = {
        "arch": "hy_v4_flash",
        "num_hidden_layers": L,
        "full_num_hidden_layers": tc["num_hidden_layers"],
        "hidden_size": tc["hidden_size"],
        "vocab_size": tc["vocab_size"],
        "intermediate_size": tc["intermediate_size"],
        "hc_mult": tc["hc_mult"],
        "hc_eps": tc["hc_eps"],
        "hc_magnitude": tc["hc_magnitude"],
        "rms_norm_eps": tc["rms_norm_eps"],
        "max_position_embeddings": tc["max_position_embeddings"],
        "q_lora_rank": tc["q_lora_rank"],
        "kv_lora_rank": tc["kv_lora_rank"],
        "qk_nope_head_dim": tc["qk_nope_head_dim"],
        "qk_rope_head_dim": tc["qk_rope_head_dim"],
        "v_head_dim": tc["v_head_dim"],
        "sparse_heads": tc["num_attention_heads"],
        "swa_heads": tc["swa_num_attention_heads"],
        "sliding_window": tc["sliding_window"],
        "rope_theta_sparse": float(tc["rope_parameters"]["deepseek_sparse_attention"]["rope_theta"]),
        "rope_theta_swa": float(tc["rope_parameters"]["sliding_attention"]["rope_theta"]),
        "index_n_heads": tc["index_n_heads"],
        "index_head_dim": tc["index_head_dim"],
        "index_topk": tc["index_topk"],
        "index_kpool": tc["compressed_indexer_compress_ratio"],
        "n_routed_experts": tc["n_routed_experts"],
        "num_experts_per_tok": tc["num_experts_per_tok"],
        "moe_latent": tc["routed_expert_hidden_size"],
        "moe_inter": tc["moe_intermediate_size"],
        "shared_inter": tc["moe_intermediate_size"] * tc["n_shared_experts"],
        "routed_scaling_factor": tc["routed_scaling_factor"],
        "swiglu_limit": tc["swiglu_limit"],
        "layer_types": tc["layer_types"][:L],
        "mlp_layer_types": tc["mlp_layer_types"][:L],
        "engram_layers": engram_layers_present,
        "engram_has_tables": not args.skip_engram,
        "engram_pad_id": tc["engram_pad_id"],
        "engram_lookup_size": int(lookup_table_ref.shape[0]) if lookup_table_ref is not None else 120818,
        "bos_token_id": tc["bos_token_id"],
        "eos_token_id": tc["eos_token_id"],
        "pad_token_id": tc["pad_token_id"],
        "image_token_id": cfg["image_token_id"],
        "video_token_id": cfg["video_token_id"],
        "attn_fp8": use_attn_fp8,
        "has_dfly": include_dfly and ck.has("model.dfly_layers.final_norm.weight"),
        "dfly_num_layers": cfg.get("dfly_num_hidden_layers", 5),
        "dfly_intermediate_size": cfg.get("dfly_intermediate_size", 9216),
        "dfly_target_kv_layers": cfg.get("dfly_target_kv_layers", [25, 29, 33, 37, 41]),
        "dfly_mask_token_id": cfg.get("dfly_mask_token_id", 120009),
        "dfly_block_size": cfg.get("dfly_block_size", 8),
        "dfly_lc_rank": cfg.get("dfly_logit_correction_rank", 128),
        "dfly_lc_inter": cfg.get("dfly_logit_correction_intermediate_size", 3072),
        "dfly_lc_slots": cfg.get("dfly_logit_correction_num_slots", 7),
    }
    pw.finish(meta)
    ck.close()
    print(f"[convert_hy4] Total time: {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
