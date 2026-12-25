#!/usr/bin/env python3
"""Convert Tencent Hy4.1-flash Vision Tower (vit.*, 27L ViT-1152 + perceive merger) to .g2w.

Usage:
    python3 tools/convert_hy4_vision.py /models/Hy4.1-flash packs/hy41-flash-vision.g2w

Packs all 441 BF16 vit.* tensors losslessly (~0.87 GiB, G2EW0001, 4096-aligned):
  - patch_embed.w [1152, 768], patch_embed.b [1152]
  - pos_embed [16384, 1152] (rows 1..16384 = 128x128 spatial grid; row 0 unused CLS dropped)
  - L{0..26}:
      ln1.w [1152], ln1.b [1152], ln2.w [1152], ln2.b [1152]
      qkv.w [3456, 1152], qkv.b [3456]  (fused [q, k, v])
      o.w   [1152, 1152], o.b   [1152]
      fc1.w [4304, 1152], fc1.b [4304]
      fc2.w [1152, 4304], fc2.b [1152]
  - perceive.norm.w [1152] (RMSNorm eps=1e-5)
  - perceive.proj0.w [4608, 4608] (Conv2d [4608, 1152, 2, 2] -> transpose(0,2,3,1) -> [4608, 4608]), perceive.proj0.b [4608]
  - perceive.proj2.w [3072, 4608] (Conv2d [3072, 4608, 1, 1] -> [3072, 4608]), perceive.proj2.b [3072]
  - perceive.image_newline [3072]
"""
import argparse
import json
import os
import struct
import time

import numpy as np

ALIGN = 4096
DATA_START = 4 << 20


class Checkpoint:
    def __init__(self, root: str):
        self.root = root
        idx_path = os.path.join(root, "model.safetensors.index.json")
        idx = json.load(open(idx_path, "r", encoding="utf-8"))["weight_map"]
        vit_files = sorted(set(v for k, v in idx.items() if k.startswith("vit.")))
        self.where = {}
        self.fds = {}
        for fn in vit_files:
            with open(os.path.join(root, fn), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            h.pop("__metadata__", None)
            base = 8 + n
            for k, info in h.items():
                if k.startswith("vit."):
                    self.where[k] = (fn, base, info)

    def get_u16(self, name: str) -> np.ndarray:
        fn, base, info = self.where[name]
        assert info["dtype"] == "BF16", f"expected BF16 for {name}, got {info['dtype']}"
        fh = self.fds.get(fn)
        if fh is None:
            fh = open(os.path.join(self.root, fn), "rb")
            self.fds[fn] = fh
        a, b = info["data_offsets"]
        fh.seek(base + a)
        return np.frombuffer(fh.read(b - a), np.uint16).reshape(info["shape"]).copy()

    def close(self):
        for fh in self.fds.values():
            fh.close()
        self.fds.clear()


def main():
    ap = argparse.ArgumentParser(description="Convert Hy4.1-flash vision tower to .g2w")
    ap.add_argument("model_dir")
    ap.add_argument("out")
    args = ap.parse_args()

    t0 = time.time()
    cfg = json.load(open(os.path.join(args.model_dir, "config.json"), "r", encoding="utf-8"))
    vc = cfg["vision_config"]
    proc_path = os.path.join(args.model_dir, "processor_config.json")
    proc = json.load(open(proc_path, "r", encoding="utf-8")) if os.path.isfile(proc_path) else {}
    img_proc = proc.get("image_processor", {})

    L = int(vc["num_hidden_layers"])
    H = int(vc["hidden_size"])
    I = int(vc["intermediate_size"])
    ps = int(vc["patch_size"])
    ms = int(vc["spatial_merge_size"])
    max_img = int(vc["max_image_size"])
    pos_edge = max_img // ps

    ckpt = Checkpoint(args.model_dir)
    entries = {}
    offset = 0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    with open(args.out, "wb") as f:
        f.seek(DATA_START)

        def write_bf16(name: str, arr: np.ndarray):
            nonlocal offset
            arr = np.ascontiguousarray(arr, dtype=np.uint16)
            raw = arr.tobytes()
            pad = (-offset) % ALIGN
            if pad:
                f.write(b"\0" * pad)
                offset += pad
            entries[name] = {
                "dtype": "bf16",
                "shape": [int(d) for d in arr.shape],
                "offset": int(offset),
                "bytes": int(len(raw)),
            }
            f.write(raw)
            offset += len(raw)

        # 1. Patch embedding + learned spatial position grid [1..16384]
        pe_w = ckpt.get_u16("vit.embeddings.patch_embedding.weight")  # [1152, 3, 16, 16]
        assert list(pe_w.shape) == [H, 3, ps, ps], f"unexpected patch_embedding shape {pe_w.shape}"
        write_bf16("patch_embed.w", pe_w.reshape(H, 3 * ps * ps))
        write_bf16("patch_embed.b", ckpt.get_u16("vit.embeddings.patch_embedding.bias"))

        pos_w = ckpt.get_u16("vit.embeddings.position_embedding.weight")  # [16385, 1152]
        assert list(pos_w.shape) == [pos_edge * pos_edge + 1, H], f"unexpected pos_embed shape {pos_w.shape}"
        write_bf16("pos_embed", pos_w[1:])  # [16384, 1152] = [128*128, 1152]

        # 2. 27 bidirectional ViT blocks
        for i in range(L):
            p = f"vit.layers.{i}."
            write_bf16(f"L{i}.ln1.w", ckpt.get_u16(p + "input_layernorm.weight"))
            write_bf16(f"L{i}.ln1.b", ckpt.get_u16(p + "input_layernorm.bias"))
            write_bf16(f"L{i}.ln2.w", ckpt.get_u16(p + "post_attention_layernorm.weight"))
            write_bf16(f"L{i}.ln2.b", ckpt.get_u16(p + "post_attention_layernorm.bias"))
            qkv_w = np.concatenate([
                ckpt.get_u16(p + "self_attn.q_proj.weight"),
                ckpt.get_u16(p + "self_attn.k_proj.weight"),
                ckpt.get_u16(p + "self_attn.v_proj.weight"),
            ], axis=0)
            qkv_b = np.concatenate([
                ckpt.get_u16(p + "self_attn.q_proj.bias"),
                ckpt.get_u16(p + "self_attn.k_proj.bias"),
                ckpt.get_u16(p + "self_attn.v_proj.bias"),
            ], axis=0)
            write_bf16(f"L{i}.qkv.w", qkv_w)
            write_bf16(f"L{i}.qkv.b", qkv_b)
            write_bf16(f"L{i}.o.w", ckpt.get_u16(p + "self_attn.o_proj.weight"))
            write_bf16(f"L{i}.o.b", ckpt.get_u16(p + "self_attn.o_proj.bias"))
            write_bf16(f"L{i}.fc1.w", ckpt.get_u16(p + "mlp.dense_h_to_4h.weight"))
            write_bf16(f"L{i}.fc1.b", ckpt.get_u16(p + "mlp.dense_h_to_4h.bias"))
            write_bf16(f"L{i}.fc2.w", ckpt.get_u16(p + "mlp.dense_4h_to_h.weight"))
            write_bf16(f"L{i}.fc2.b", ckpt.get_u16(p + "mlp.dense_4h_to_h.bias"))

        # 3. Perceive 2x2 merger: RMSNorm(1152) -> Conv2d(k=2,s=2 -> 4608) -> GELU -> Conv2d(k=1 -> 3072) + image_newline
        write_bf16("perceive.norm.w", ckpt.get_u16("vit.perceive.norm.weight"))
        p0_w = ckpt.get_u16("vit.perceive.proj.0.weight")  # [4608, 1152, 2, 2]
        assert list(p0_w.shape) == [H * ms * ms, H, ms, ms]
        # Transpose to [O, dy, dx, C] so flat 2x2 gather (dy, dx, C) matches Conv2d bit-for-bit!
        write_bf16("perceive.proj0.w", p0_w.transpose(0, 2, 3, 1).reshape(H * ms * ms, H * ms * ms))
        write_bf16("perceive.proj0.b", ckpt.get_u16("vit.perceive.proj.0.bias"))

        p2_w = ckpt.get_u16("vit.perceive.proj.2.weight")  # [3072, 4608, 1, 1]
        out_h = int(vc["out_hidden_size"])
        assert list(p2_w.shape) == [out_h, H * ms * ms, 1, 1]
        write_bf16("perceive.proj2.w", p2_w.reshape(out_h, H * ms * ms))
        write_bf16("perceive.proj2.b", ckpt.get_u16("vit.perceive.proj.2.bias"))
        write_bf16("perceive.image_newline", ckpt.get_u16("vit.perceive.image_newline"))

        pad = (-offset) % ALIGN
        if pad:
            f.write(b"\0" * pad)
            offset += pad

        header = {
            "format": "g2e-weights-1",
            "model_type": "hy4_vision",
            "pack_version": 1,
            "model": os.path.basename(os.path.normpath(args.model_dir)),
            "layers": L,
            "hidden_size": H,
            "intermediate_size": I,
            "num_attention_heads": int(vc["num_attention_heads"]),
            "head_dim": H // int(vc["num_attention_heads"]),
            "layer_norm_eps": float(vc.get("layer_norm_eps", 1e-6)),
            "rms_norm_eps": float(vc.get("rms_norm_eps", 1e-5)),
            "patch_size": ps,
            "spatial_merge_size": ms,
            "max_image_size": max_img,
            "position_edge": pos_edge,
            "out_hidden_size": out_h,
            "min_pixels": int(img_proc.get("min_pixels", 4096)),
            "max_pixels": int(img_proc.get("max_pixels", 4194304)),
            "image_mean": list(img_proc.get("image_mean", [0.5, 0.5, 0.5])),
            "image_std": list(img_proc.get("image_std", [0.5, 0.5, 0.5])),
            "image_token_id": int(cfg.get("image_token_id", 120120)),
            "image_start_token_id": int(cfg.get("image_start_token_id", 120118)),
            "image_end_token_id": int(cfg.get("image_end_token_id", 120119)),
            "video_token_id": int(cfg.get("video_token_id", 120124)),
            "data_start": DATA_START,
            "data_bytes": int(offset),
            "tensors": entries,
        }
        hj = json.dumps(header).encode("utf-8")
        head = b"G2EW0001" + struct.pack("<Q", len(hj)) + hj
        if len(head) > DATA_START:
            raise SystemExit(f"header {len(head)} > DATA_START {DATA_START}")
        f.seek(0)
        f.write(head)

    ckpt.close()
    print(f"wrote {args.out}: {len(entries)} tensors, {offset / 2**30:.3f} GiB in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
