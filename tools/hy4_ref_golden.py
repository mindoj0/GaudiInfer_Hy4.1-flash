#!/usr/bin/env python3
"""Standalone zero-transformers PyTorch reference oracle for tencent/Hy4.1-flash.

Implements the exact math of `modeling_hy_v4_flash.py` (HF PR #50903) directly from local
safetensors shards, supporting `--limit-layers 4` (L0 Dense+Sparse, L1 Engram+Sparse+MoE,
L2 SWA+MoE, L3 SWA+MoE) so every architectural mechanism is verified bit-accurately against
the 2x Gaudi2 Direct-SCAL C++ engine.

Usage:
    python3 tools/hy4_ref_golden.py /models/Hy4.1-flash tests/hy4_golden/parity4.npz \
        --limit-layers 4 --decode-steps 8 --swa-len 560 --sparse-len 2100
"""
import argparse
import json
import math
import mmap
import os
import struct
import time
import numpy as np
import torch
import torch.nn.functional as F


class SafeReader:
    def __init__(self, root: str):
        self.root = root
        with open(os.path.join(root, "model.safetensors.index.json")) as f:
            wm = json.load(f)["weight_map"]
        self.wm = wm
        self.headers = {}
        self.mmaps = {}
        self.fds = {}

    def _open_shard(self, shard: str):
        if shard not in self.mmaps:
            path = os.path.join(self.root, shard)
            fh = open(path, "rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            hlen = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hlen])
            self.fds[shard] = fh
            self.mmaps[shard] = (mm, 8 + hlen)
            self.headers[shard] = hdr
        return self.mmaps[shard], self.headers[shard]

    def close(self):
        for mm, _ in self.mmaps.values():
            mm.close()
        for fh in self.fds.values():
            fh.close()
        self.mmaps.clear()
        self.fds.clear()

    def get_torch(self, name: str) -> torch.Tensor:
        shard = self.wm[name]
        (mm, base), hdr = self._open_shard(shard)
        info = hdr[name]
        s, e = info["data_offsets"]
        dt = info["dtype"]
        shape = tuple(info["shape"])
        buf = memoryview(mm)[base + s : base + e]
        if dt == "BF16":
            arr = np.frombuffer(buf, dtype=np.uint16).copy()
            return torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)
        if dt == "F32":
            arr = np.frombuffer(buf, dtype=np.float32).copy()
            return torch.from_numpy(arr).reshape(shape)
        if dt == "I32":
            arr = np.frombuffer(buf, dtype=np.int32).copy()
            return torch.from_numpy(arr).reshape(shape)
        raise ValueError(f"Unsupported dtype {dt} for {name}")

    def gather_bf16_rows(self, name: str, row_ids: np.ndarray) -> torch.Tensor:
        """Zero-copy mmap gather of arbitrary rows from huge BF16 tables (e.g. 30 GiB Engram)."""
        shard = self.wm[name]
        (mm, base), hdr = self._open_shard(shard)
        info = hdr[name]
        assert info["dtype"] == "BF16" and len(info["shape"]) == 2
        cols = info["shape"][1]
        row_bytes = cols * 2
        s, _ = info["data_offsets"]
        tbase = base + s
        flat = row_ids.reshape(-1)
        out = np.empty((flat.size, cols), dtype=np.uint16)
        for i, r in enumerate(flat):
            off = tbase + int(r) * row_bytes
            out[i] = np.frombuffer(mm, dtype=np.uint16, count=cols, offset=off)
        return torch.from_numpy(out).view(torch.bfloat16).reshape(*row_ids.shape, cols)


def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float = 1e-5) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    v = xf.pow(2).mean(dim=-1, keepdim=True)
    y = (xf * torch.rsqrt(v + eps)).to(dt)
    return y if w is None else (y * w.to(dt))


def torch_nn_rmsnorm(x: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
    """Exact match to PyTorch nn.RMSNorm(eps=None), which uses finfo(x.dtype).eps in F.rms_norm."""
    return F.rms_norm(x, (x.shape[-1],), weight=None if w is None else w.to(x.dtype), eps=None)


def fp8_round_trip(x: torch.Tensor) -> torch.Tensor:
    """Exact match to HYV4Flash _fp8_round_trip (per-vector e4m3fn max=448.0)."""
    info = torch.finfo(torch.float8_e4m3fn)
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
    quantized = (x / scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn).to(x.dtype) * scale
    return quantized


def build_rope_cos_sin(positions: torch.Tensor, theta: float, dim: int = 64):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [T, 32]
    cos = freqs.cos().repeat_interleave(2, dim=-1)  # [T, 64]
    sin = freqs.sin().repeat_interleave(2, dim=-1)  # [T, 64]
    return cos, sin


def apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [..., T, H, 64] or [T, 64]; cos/sin: [T, 64] (already repeat_interleaved)."""
    dt = x.dtype
    xf = x.float()
    x1 = xf[..., 0::2]
    x2 = xf[..., 1::2]
    rot = torch.stack((-x2, x1), dim=-1).flatten(-2)
    c = cos
    s = sin
    if xf.ndim == 3:  # [T, H, 64]
        c = c.unsqueeze(1)
        s = s.unsqueeze(1)
    return (xf * c + rot * s).to(dt)


def draw_hash_multipliers(seed: int, layer_id_1based: int, ngram_size: int, compressed_vocab_size: int) -> np.ndarray:
    half_bound = max(1, np.iinfo(np.int64).max // compressed_vocab_size // 2)
    rng = np.random.default_rng(seed + 10007 * layer_id_1based)
    drawn = rng.integers(0, half_bound, size=ngram_size, dtype=np.int64)
    return drawn * 2 + 1


class Hy4RefModel:
    def __init__(self, model_dir: str, limit_layers: int):
        with open(os.path.join(model_dir, "config.json")) as f:
            cfg = json.load(f)
        self.tc = cfg["text_config"]
        self.reader = SafeReader(model_dir)
        self.L = min(limit_layers, self.tc["num_hidden_layers"])
        self.H = self.tc["hidden_size"]
        self.hc_mult = self.tc["hc_mult"]
        self.hc_eps = self.tc["hc_eps"]
        self.hc_mag = self.tc["hc_magnitude"]
        self.eps = self.tc["rms_norm_eps"]
        self.pad_id = self.tc["engram_pad_id"]
        self.image_id = cfg["image_token_id"]
        self.video_id = cfg["video_token_id"]
        self.swiglu_limit = self.tc["swiglu_limit"]
        self.routed_scale = self.tc["routed_scaling_factor"]
        self.topk = self.tc["num_experts_per_tok"]
        self.sliding_window = self.tc["sliding_window"]
        self.index_topk = self.tc["index_topk"]
        self.index_kpool = self.tc["compressed_indexer_compress_ratio"]

        t0 = time.time()
        self.embed = self.reader.get_torch("model.embed_tokens.weight")
        self.hc_head_fn = self.reader.get_torch("model.hc_head.hc_head_fn").float()
        self.hc_head_base = self.reader.get_torch("model.hc_head.hc_head_base").float()
        self.hc_head_scale = self.reader.get_torch("model.hc_head.hc_head_scale").float()
        self.norm_w = self.reader.get_torch("model.norm.weight")
        self.lm_head = self.reader.get_torch("lm_head.weight").float()

        self.engram_layers_1b = set(self.tc["engram_layer_ids"])
        self.layers = []
        for l in range(self.L):
            p = f"model.layers.{l}."
            is_swa = self.tc["layer_types"][l] == "sliding_attention"
            is_moe = self.tc["mlp_layer_types"][l] == "sparse"
            ld = {
                "idx": l,
                "is_swa": is_swa,
                "is_moe": is_moe,
                "num_heads": self.tc["swa_num_attention_heads"] if is_swa else self.tc["num_attention_heads"],
                "theta": float(self.tc["rope_parameters"]["sliding_attention" if is_swa else "deepseek_sparse_attention"]["rope_theta"]),
                "attn_hc_fn": self.reader.get_torch(p + "hc_attn_layer.hc_pre.hc_fn").float(),
                "attn_hc_base": self.reader.get_torch(p + "hc_attn_layer.hc_pre.hc_base").float(),
                "attn_hc_scale": self.reader.get_torch(p + "hc_attn_layer.hc_pre.hc_scale").float(),
                "ffn_hc_fn": self.reader.get_torch(p + "hc_mlp_layer.hc_pre.hc_fn").float(),
                "ffn_hc_base": self.reader.get_torch(p + "hc_mlp_layer.hc_pre.hc_base").float(),
                "ffn_hc_scale": self.reader.get_torch(p + "hc_mlp_layer.hc_pre.hc_scale").float(),
                "in_norm": self.reader.get_torch(p + "input_layernorm.weight"),
                "post_attn_norm": self.reader.get_torch(p + "post_attention_layernorm.weight"),
                "post_proj_norm": self.reader.get_torch(p + "self_attn.post_proj_norm.weight"),
                "q_a": self.reader.get_torch(p + "self_attn.q_a_proj.weight"),
                "q_a_norm": self.reader.get_torch(p + "self_attn.q_a_layernorm.weight"),
                "q_b": self.reader.get_torch(p + "self_attn.q_b_proj.weight"),
                "kv_a": self.reader.get_torch(p + "self_attn.kv_a_proj_with_mqa.weight"),
                "kv_a_norm": self.reader.get_torch(p + "self_attn.kv_a_layernorm.weight"),
                "kv_b": self.reader.get_torch(p + "self_attn.kv_b_proj.weight"),
                "gate_proj": self.reader.get_torch(p + "self_attn.linear_gate.weight"),
                "o_proj": self.reader.get_torch(p + "self_attn.o_proj.weight"),
                "sinks": self.reader.get_torch(p + "self_attn.learnable_sink_param").float(),
            }
            if not is_swa:
                ip = p + "self_attn.compressed_indexer."
                ld["idx_wq_b"] = self.reader.get_torch(ip + "query_projection.weight")
                ld["idx_wk"] = self.reader.get_torch(ip + "token_key_projection.weight")
                ld["idx_k_norm"] = self.reader.get_torch(ip + "token_key_norm.weight")
                ld["idx_w_proj"] = self.reader.get_torch(ip + "head_weight_projection.weight")
                ld["idx_val"] = self.reader.get_torch(ip + "key_value_projection.weight").float()
                ld["idx_gate"] = self.reader.get_torch(ip + "key_gate_projection.weight").float()
                ld["idx_ape"] = self.reader.get_torch(ip + "intra_group_ape").float()
                ld["idx_knorm_g"] = self.reader.get_torch(ip + "key_norm.weight").float()
            if is_moe:
                mp = p + "mlp."
                ld["router_w"] = self.reader.get_torch(mp + "gate.weight").float()
                ld["router_bias"] = self.reader.get_torch(mp + "gate.e_score_correction_bias").float()
                ld["pre_proj"] = self.reader.get_torch(mp + "routed_expert_down_proj.weight")
                ld["post_proj"] = self.reader.get_torch(mp + "routed_expert_up_proj.weight")
                ld["sh_gate"] = self.reader.get_torch(mp + "shared_experts.gate_proj.weight")
                ld["sh_up"] = self.reader.get_torch(mp + "shared_experts.up_proj.weight")
                ld["sh_down"] = self.reader.get_torch(mp + "shared_experts.down_proj.weight")
                ld["post_ffn_norm"] = self.reader.get_torch(mp + "combine_output_norm.weight")
                # Keep expert tensors lazy-loaded via mmap or in memory (410M/layer -> 3 layers = 1.2B? Wait: 3*512*7M*2 = 21GB -> keep in RAM easily on 187 GiB host!)
                ld["exp_gu"] = self.reader.get_torch(mp + "experts.gate_up_proj")
                ld["exp_dn"] = self.reader.get_torch(mp + "experts.down_proj")
            else:
                mp = p + "mlp."
                ld["dense_gate"] = self.reader.get_torch(mp + "gate_proj.weight")
                ld["dense_up"] = self.reader.get_torch(mp + "up_proj.weight")
                ld["dense_down"] = self.reader.get_torch(mp + "down_proj.weight")
                ld["post_ffn_norm"] = self.reader.get_torch(mp + "post_fc2_norm.weight")
            if (l + 1) in self.engram_layers_1b:
                ep = p + "engram_layer."
                lt = self.reader.get_torch(ep + "lookup_table").numpy()
                cv = int(lt.max()) + 1
                lid = l + 1
                mult = draw_hash_multipliers(self.tc["engram_seed"], lid, self.tc["engram_max_ngram_size"], cv)
                if lid == 2:
                    assert mult.tolist() == [81853575799317, 39690085502883, 24229915018165], f"Mult mismatch: {mult}"
                sizes = [sz for order in self.tc["engram_layer_head_vocab_sizes"][str(lid)] for sz in order]
                offsets = np.cumsum([0] + sizes[:-1], dtype=np.int64)
                ld["engram"] = {
                    "emb_name": ep + "multi_head_embedding.embedding.weight",
                    "lookup_table": lt,
                    "mult": mult,
                    "sizes": np.array(sizes, dtype=np.int64),
                    "offsets": offsets,
                    "head_norms": [self.reader.get_torch(ep + f"lookup_per_head_norms.{h}.weight") for h in range(16)],
                    "key_projs_w": [self.reader.get_torch(ep + f"key_projs.{s}.weight") for s in range(4)],
                    "key_projs_b": [self.reader.get_torch(ep + f"key_projs.{s}.bias") for s in range(4)],
                    "val_proj_w": self.reader.get_torch(ep + "value_proj.weight"),
                    "val_proj_b": self.reader.get_torch(ep + "value_proj.bias"),
                    "norm_key": [self.reader.get_torch(ep + f"norm_key.{s}.weight") for s in range(4)],
                    "norm_query": [self.reader.get_torch(ep + f"norm_query.{s}.weight") for s in range(4)],
                    "pre_gamma": self.reader.get_torch(ep + "unified_pre_gamma"),
                    "hc_scales": [self.reader.get_torch(ep + f"unified_per_hc_scales.{s}") for s in range(4)],
                }
            self.layers.append(ld)
        print(f"[hy4_ref] Loaded {self.L} layers in {time.time()-t0:.1f}s")

    def _hc_pre(self, x: torch.Tensor, fn: torch.Tensor, base: torch.Tensor, scale: torch.Tensor):
        # x: [T, 4, H] bf16
        flat = x.flatten(1).float()  # [T, 4*H]
        inv_rms = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + self.eps)
        mixes = F.linear(flat, fn) * inv_rms  # [T, 8]
        pre_l, post_l = mixes.split(4, dim=-1)
        pre_b, post_b = base.split(4, dim=-1)
        pre = torch.sigmoid(pre_l * scale[0] + pre_b) + self.hc_eps
        post = self.hc_mag * torch.sigmoid(post_l * scale[1] + post_b) + self.hc_eps
        out = (pre.unsqueeze(-1) * x.float()).sum(dim=1).to(x.dtype)
        return post, out

    def _engram_forward(self, x: torch.Tensor, eng: dict, all_ids: list[int], start_pos: int):
        T = x.shape[0]
        lt = eng["lookup_table"]
        tsize = lt.shape[0]
        pad_c = int(lt[self.pad_id])
        ple_ids = np.full((T, 3), self.pad_id, dtype=np.int64)
        ple_mask = np.ones(T, dtype=bool)
        for i in range(T):
            p = start_pos + i
            tok = all_ids[p]
            ple_ids[i, 0] = tok
            if p >= 1:
                ple_ids[i, 1] = all_ids[p - 1]
            if p >= 2:
                ple_ids[i, 2] = all_ids[p - 2]
            if tok == self.pad_id or tok == self.image_id or tok == self.video_id:
                ple_mask[i] = False
        comp = np.where(ple_ids < tsize, lt[np.minimum(ple_ids, tsize - 1)], pad_c).astype(np.int64)
        mixed = comp * eng["mult"][None, :]  # [T, 3]
        mix2 = np.bitwise_xor(mixed[:, 0], mixed[:, 1])  # [T]
        mix3 = np.bitwise_xor(mix2, mixed[:, 2])         # [T]
        row_ids = np.empty((T, 16), dtype=np.int64)
        for h in range(8):
            row_ids[:, h] = eng["offsets"][h] + (mix2 % eng["sizes"][h])
        for h in range(8, 16):
            row_ids[:, h] = eng["offsets"][h] + (mix3 % eng["sizes"][h])
        raw = self.reader.gather_bf16_rows(eng["emb_name"], row_ids)  # [T, 16, 96] bf16
        embs = fp8_round_trip(raw)
        embs = torch.stack([torch_nn_rmsnorm(embs[:, h, :], eng["head_norms"][h]) for h in range(16)], dim=1)
        embs = embs.flatten(1)  # [T, 1536] bf16

        gates = []
        for s in range(4):
            key = torch_nn_rmsnorm(F.linear(embs, eng["key_projs_w"][s], eng["key_projs_b"][s]), eng["norm_key"][s])
            qry = torch_nn_rmsnorm(x[:, s, :], eng["norm_query"][s])
            g = (key * qry).sum(dim=-1) * (self.H ** -0.5)
            g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
            gates.append(g.sigmoid())
        gates = torch.stack(gates, dim=1).unsqueeze(-1)  # [T, 4, 1]
        main_sig = eng["pre_gamma"] * torch_nn_rmsnorm(F.linear(embs, eng["val_proj_w"], eng["val_proj_b"]), None)
        branch = torch.stack([eng["hc_scales"][s] * main_sig for s in range(4)], dim=1)
        out = gates * main_sig.unsqueeze(1) + branch
        mask_t = torch.from_numpy(ple_mask)[:, None, None]
        out = out.masked_fill(~mask_t, 0.0).to(x.dtype)
        return x + out

    @torch.no_grad()
    def forward_sequence(self, token_ids: list[int], dump_layers: bool = True, want_all_logits: bool = False):
        """Run exact full-sequence forward (equivalent to cached prefill + decode)."""
        T = len(token_ids)
        ids_t = torch.tensor(token_ids, dtype=torch.long)
        pos = torch.arange(T, dtype=torch.long)
        cos_sp, sin_sp = build_rope_cos_sin(pos, 10000000.0, 64)
        cos_sw, sin_sw = build_rope_cos_sin(pos, 10000.0, 64)

        emb = self.embed[ids_t]  # [T, 3072] bf16
        x = emb.unsqueeze(1).expand(T, 4, self.H).contiguous()
        layer_dumps = []

        for ld in self.layers:
            if "engram" in ld:
                x = self._engram_forward(x, ld["engram"], token_ids, 0)

            res = x
            post, h_in = self._hc_pre(x, ld["attn_hc_fn"], ld["attn_hc_base"], ld["attn_hc_scale"])
            h_norm = rms_norm(h_in, ld["in_norm"], self.eps)

            H_att = ld["num_heads"]
            cos, sin = (cos_sw, sin_sw) if ld["is_swa"] else (cos_sp, sin_sp)

            gate = F.linear(h_norm, ld["gate_proj"]).view(T, H_att, 256)
            q_resid = rms_norm(F.linear(h_norm, ld["q_a"]), ld["q_a_norm"], self.eps)
            q = F.linear(q_resid, ld["q_b"]).view(T, H_att, 256)
            q_nope, q_rope = q.split([192, 64], dim=-1)
            q_rope = apply_rope_interleaved(q_rope, cos, sin)

            kv_raw = F.linear(h_norm, ld["kv_a"])
            kv_c, k_rope = kv_raw.split([512, 64], dim=-1)
            kv_c = rms_norm(kv_c, ld["kv_a_norm"], self.eps)
            k_rope = apply_rope_interleaved(k_rope, cos, sin)

            # Absorbed MLA (100% mathematically equivalent to expanded MLA, much faster on CPU!)
            kv_b = ld["kv_b"].view(H_att, 192 + 256, 512)
            w_uk = kv_b[:, :192, :]  # [H, 192, 512]
            w_uv = kv_b[:, 192:, :]  # [H, 256, 512]
            # q_abs[t, h, 512] = q_nope[t, h, 192] @ w_uk[h, 192, 512]
            q_abs = torch.einsum("thd,hdr->thr", q_nope.float(), w_uk.float()).to(torch.bfloat16)
            q_full = torch.cat([q_abs, q_rope], dim=-1)  # [T, H, 576]
            kv_full = torch.cat([kv_c, k_rope], dim=-1)  # [T, 576]

            # Build allowed mask / indices
            if ld["is_swa"]:
                # Causal + sliding window 512 (j in [i - 511 .. i])
                scores = torch.einsum("thd,sd->hts", q_full.float(), kv_full.float()) * (256.0 ** -0.5)
                qi = pos[:, None]
                ki = pos[None, :]
                invalid = (ki > qi) | (ki < qi - (self.sliding_window - 1))
                scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
                sinks = ld["sinks"].view(H_att, 1, 1).expand(H_att, T, 1)
                scores_s = torch.cat([scores, sinks], dim=-1)
                scores_s = scores_s - scores_s.max(dim=-1, keepdim=True).values
                probs = F.softmax(scores_s, dim=-1)[..., :-1].to(torch.bfloat16)
                ctx_c = torch.einsum("hts,sr->thr", probs.float(), kv_c.float()).to(torch.bfloat16)
            else:
                # 4x Compressed Indexer
                iq = F.linear(q_resid, ld["idx_wq_b"]).view(T, 16, 128)
                iq_p, iq_r = iq.split([64, 64], dim=-1)
                iq_r = apply_rope_interleaved(iq_r, cos, sin)
                iq = torch.cat([iq_p, iq_r], dim=-1)  # [T, 16, 128]

                tk = rms_norm(F.linear(h_norm, ld["idx_wk"]), ld["idx_k_norm"], self.eps)  # [T, 128]
                n_groups = T // 4
                idx_topk_list = None
                if T > self.index_topk:
                    grp_tk = tk[: n_groups * 4].view(n_groups, 4, 128).float()
                    val_g = F.linear(grp_tk, ld["idx_val"])
                    gate_g = F.linear(grp_tk, ld["idx_gate"]) + ld["idx_ape"].unsqueeze(0)
                    pooled = (val_g * gate_g.softmax(dim=1)).sum(dim=1)  # [G, 128] f32
                    gk = rms_norm(pooled, ld["idx_knorm_g"], self.eps).to(torch.bfloat16)
                    gk_p, gk_r = gk.split([64, 64], dim=-1)
                    gk_r = apply_rope_interleaved(gk_r, cos[0 : n_groups * 4 : 4], sin[0 : n_groups * 4 : 4])
                    gk = torch.cat([gk_p, gk_r], dim=-1)  # [G, 128]

                    iw = F.linear(h_norm, ld["idx_w_proj"]).float() * (16.0 ** -0.5) * (128.0 ** -0.5)  # [T, 16]
                    # Score per query against all G groups: [T, 16, G]
                    raw_sc = F.relu(torch.einsum("qhd,gd->qhg", iq.float(), gk.float()))
                    g_sc = torch.einsum("qh,qhg->qg", iw, raw_sc)  # [T, G]

                    own_g = pos // 4
                    cand_g = torch.arange(n_groups)[None, :]
                    g_sc = g_sc.masked_fill(cand_g >= own_g[:, None], float("-inf"))
                    prior_k = (self.index_topk - 4) // 4  # 511
                    k_take = min(prior_k, n_groups)
                    top_vals, top_g = g_sc.topk(k_take, dim=-1)
                    top_g = top_g.masked_fill(top_vals == float("-inf"), -1)
                    offs = torch.arange(4)
                    prior_toks = (top_g.unsqueeze(-1) * 4 + offs).flatten(-2).clamp_min(-1)
                    own_toks = own_g.unsqueeze(-1) * 4 + offs
                    own_toks = own_toks.masked_fill(own_toks > pos.unsqueeze(-1), -1)
                    sel = torch.cat([prior_toks, own_toks], dim=-1)  # [T, <=2048]
                    idx_topk_list = sel

                # Compute sparse/dense attention
                if idx_topk_list is None:
                    scores = torch.einsum("thd,sd->hts", q_full.float(), kv_full.float()) * (256.0 ** -0.5)
                    invalid = pos[None, :] > pos[:, None]
                    scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
                    sinks = ld["sinks"].view(H_att, 1, 1).expand(H_att, T, 1)
                    scores_s = torch.cat([scores, sinks], dim=-1)
                    scores_s = scores_s - scores_s.max(dim=-1, keepdim=True).values
                    probs = F.softmax(scores_s, dim=-1)[..., :-1].to(torch.bfloat16)
                    ctx_c = torch.einsum("hts,sr->thr", probs.float(), kv_c.float()).to(torch.bfloat16)
                else:
                    # Only compute last 8 tokens (or all tokens if small) — actually vectorize over chunks of 64 queries!
                    ctx_c = torch.empty((T, H_att, 512), dtype=torch.bfloat16)
                    sinks = ld["sinks"].view(H_att, 1)
                    for q0 in range(0, T, 64):
                        q1 = min(T, q0 + 64)
                        sel_b = idx_topk_list[q0:q1]  # [B, K]
                        valid_b = sel_b >= 0
                        kv_b_sel = kv_full[sel_b.clamp_min(0)]  # [B, K, 576]
                        sc_b = torch.einsum("bhd,bkd->bhk", q_full[q0:q1].float(), kv_b_sel.float()) * (256.0 ** -0.5)
                        sc_b = sc_b.masked_fill(~valid_b.unsqueeze(1), float("-inf"))
                        sc_s = torch.cat([sc_b, sinks.unsqueeze(0).expand(q1 - q0, -1, -1)], dim=-1)
                        sc_s = sc_s - sc_s.max(dim=-1, keepdim=True).values
                        pr_b = F.softmax(sc_s, dim=-1)[..., :-1].to(torch.bfloat16)
                        ctx_c[q0:q1] = torch.einsum("bhk,bkr->bhr", pr_b.float(), kv_b_sel[..., :512].float()).to(torch.bfloat16)

            attn_out = torch.einsum("thr,hvr->thv", ctx_c.float(), w_uv.float()).to(torch.bfloat16)
            attn_out = (attn_out * torch.sigmoid(gate)).reshape(T, H_att * 256)
            attn_out = F.linear(attn_out, ld["o_proj"])
            attn_out = rms_norm(attn_out, ld["post_proj_norm"], self.eps)
            x = (post.unsqueeze(-1) * attn_out.float().unsqueeze(1) + res.float()).to(torch.bfloat16)

            # MLP / LatentMoE
            res = x
            post, h_in = self._hc_pre(x, ld["ffn_hc_fn"], ld["ffn_hc_base"], ld["ffn_hc_scale"])
            h_norm = rms_norm(h_in, ld["post_attn_norm"], self.eps)
            if not ld["is_moe"]:
                mlp_out = F.linear(F.silu(F.linear(h_norm, ld["dense_gate"])) * F.linear(h_norm, ld["dense_up"]), ld["dense_down"])
                mlp_out = rms_norm(mlp_out, ld["post_ffn_norm"], self.eps)
            else:
                r_logits = F.linear(h_norm.float(), ld["router_w"])  # [T, 512] f32
                r_scores = r_logits.sigmoid()
                r_choice = r_scores + ld["router_bias"]
                topk_idx = r_choice.topk(self.topk, dim=-1, sorted=False).indices  # [T, 16]
                topk_w = r_scores.gather(1, topk_idx)
                topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scale

                lat = F.linear(h_norm, ld["pre_proj"])  # [T, 1536] bf16
                routed = torch.zeros_like(lat)
                for e in topk_idx.unique().tolist():
                    t_mask, k_pos = torch.where(topk_idx == e)
                    gu = F.linear(lat[t_mask], ld["exp_gu"][e])
                    g, u = gu.chunk(2, dim=-1)
                    g = g.clamp(max=self.swiglu_limit)
                    u = u.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
                    y = F.linear(F.silu(g) * u, ld["exp_dn"][e])
                    routed.index_add_(0, t_mask, (y * topk_w[t_mask, k_pos, None]).to(torch.bfloat16))
                routed = F.linear(routed, ld["post_proj"])
                sh = F.linear(F.silu(F.linear(h_norm, ld["sh_gate"])) * F.linear(h_norm, ld["sh_up"]), ld["sh_down"])
                mlp_out = rms_norm(routed + sh, ld["post_ffn_norm"], self.eps)
            x = (post.unsqueeze(-1) * mlp_out.float().unsqueeze(1) + res.float()).to(torch.bfloat16)

            if dump_layers:
                layer_dumps.append(x[-1].view(torch.uint16).numpy().copy())  # last token [4, 3072] bf16 bits

        # Final hc_head + norm + F32 lm_head
        flat = x.flatten(1).float()
        inv_rms = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + self.eps)
        mixes = F.linear(flat, self.hc_head_fn) * inv_rms
        pre = torch.sigmoid(mixes * self.hc_head_scale + self.hc_head_base) + self.hc_eps
        h_fin = rms_norm((pre.unsqueeze(-1) * x.float()).sum(dim=1).to(torch.bfloat16), self.norm_w, self.eps)
        if want_all_logits:
            logits = F.linear(h_fin.float(), self.lm_head)
        else:
            logits = F.linear(h_fin[-1:].float(), self.lm_head)[0]
        return layer_dumps, h_fin[-1].view(torch.uint16).numpy().copy(), logits.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_npz")
    ap.add_argument("--limit-layers", type=int, default=4)
    ap.add_argument("--decode-steps", type=int, default=8)
    ap.add_argument("--swa-len", type=int, default=560)
    ap.add_argument("--sparse-len", type=int, default=2100)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    m = Hy4RefModel(args.model_dir, args.limit_layers)

    # 1. Short prefill (T=8) + greedy decode steps
    prompt = [120000, 1000, 2000, 3000, 4000, 5000, 6000, 7000]
    seq = list(prompt)
    pf_layers, pf_hfin, pf_logits = m.forward_sequence(seq)
    next_tok = int(np.argmax(pf_logits))
    print(f"[short pf T={len(seq)}] argmax={next_tok} max={pf_logits[next_tok]:.4f}")

    dec_toks = [next_tok]
    dec_logits = [pf_logits.astype(np.float32)]
    dec_hfins = [pf_hfin]
    dec_layer_dumps = [np.stack(pf_layers, axis=0)]
    for step in range(args.decode_steps):
        seq.append(next_tok)
        ld, hf, lg = m.forward_sequence(seq)
        next_tok = int(np.argmax(lg))
        dec_toks.append(next_tok)
        dec_logits.append(lg.astype(np.float32))
        dec_hfins.append(hf)
        dec_layer_dumps.append(np.stack(ld, axis=0))
        print(f"[dec step {step} T={len(seq)}] argmax={next_tok} max={lg[next_tok]:.4f}")

    save_dict = {
        "limit_layers": np.int32(args.limit_layers),
        "short_prompt": np.array(prompt, dtype=np.int32),
        "short_seq": np.array(seq, dtype=np.int32),
        "short_dec_toks": np.array(dec_toks, dtype=np.int32),
        "short_logits": np.stack(dec_logits, axis=0),      # [1+decode_steps, V] f32
        "short_hfin": np.stack(dec_hfins, axis=0),         # [1+decode_steps, 3072] u16 bf16
        "short_layers": np.stack(dec_layer_dumps, axis=0), # [1+decode_steps, L, 4, 3072] u16 bf16
    }

    # 2. SWA wrap test (> 512 tokens)
    if args.swa_len > 0:
        rng = np.random.default_rng(1234)
        swa_seq = [120000] + rng.integers(100, 50000, size=args.swa_len - 1).tolist()
        t0 = time.time()
        ld, hf, lg = m.forward_sequence(swa_seq)
        t1 = int(np.argmax(lg))
        print(f"[swa T={args.swa_len}] argmax={t1} max={lg[t1]:.4f} ({time.time()-t0:.1f}s)")
        save_dict["swa_seq"] = np.array(swa_seq, dtype=np.int32)
        save_dict["swa_logits"] = lg.astype(np.float32)
        save_dict["swa_hfin"] = hf
        save_dict["swa_layers"] = np.stack(ld, axis=0)

    # 3. Sparse compressed indexer test (> 2048 tokens)
    if args.sparse_len > 0:
        rng = np.random.default_rng(5678)
        sp_seq = [120000] + rng.integers(100, 50000, size=args.sparse_len - 1).tolist()
        t0 = time.time()
        ld, hf, lg = m.forward_sequence(sp_seq)
        t1 = int(np.argmax(lg))
        print(f"[sparse T={args.sparse_len}] argmax={t1} max={lg[t1]:.4f} ({time.time()-t0:.1f}s)")
        save_dict["sparse_seq"] = np.array(sp_seq, dtype=np.int32)
        save_dict["sparse_logits"] = lg.astype(np.float32)
        save_dict["sparse_hfin"] = hf
        save_dict["sparse_layers"] = np.stack(ld, axis=0)

    np.savez(args.out_npz, **save_dict)
    m.reader.close()
    print(f"[hy4_ref] Saved golden oracle -> {args.out_npz}")


if __name__ == "__main__":
    main()
