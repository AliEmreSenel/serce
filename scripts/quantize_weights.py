#!/usr/bin/env python3
"""Convert a SERCEW01 FP32 weight file to SERCEW02 mixed-precision quantized format.

Matches serce_quant_policy() in src/nn.h:
  dtype 0 = fp32   (raw float32)
  dtype 1 = fp16   (IEEE binary16, unpacked to fp32 at load)
  dtype 2 = s8_col (per-output-col symmetric int8 [-127, 127] + float32 scale[out])
  dtype 3 = s6_col (per-output-col symmetric int6 [-31, 31], packed 6-bit (q+31) LSB-first + float32 scale[out])
"""
import argparse
import os
import struct
import sys
import numpy as np


DT_FP32 = 0
DT_FP16 = 1
DT_S8_COL = 2
DT_S6_COL = 3


def parse_sercew01(path):
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:8] != b"SERCEW01":
        raise ValueError(f"{path}: expected SERCEW01 magic, got {buf[:8]!r}")
    (n,) = struct.unpack_from("<I", buf, 8)
    pos = 12
    entries = []
    for _ in range(n):
        (nl,) = struct.unpack_from("<H", buf, pos)
        pos += 2
        name = buf[pos : pos + nl].decode("utf-8")
        pos += nl
        ndim = buf[pos]
        pos += 1
        dims = struct.unpack_from(f"<{ndim}I", buf, pos)
        pos += 4 * ndim
        pos = (pos + 3) & ~3
        cnt = int(np.prod(dims))
        data = np.frombuffer(buf, dtype=np.float32, count=cnt, offset=pos).copy()
        pos += cnt * 4
        entries.append((name, dims, data))
    return entries


def policy(name, dims, is_fast_tr):
    if not name.endswith(".w"):
        return DT_FP32
    base = name[:-2]
    if len(dims) != 2 and not (len(dims) == 4 and base in ("wh.low", "wh.high")):
        return DT_FP32
    out_dim = dims[-1]
    in_dim = int(np.prod(dims[:-1]))
    if in_dim < 32 or out_dim <= 8:
        return DT_FP32
    # Sensitive tiny/timing/frontend modules, slice-read linears, and 3D convs stay FP32
    if (
        base.startswith(("dur.", "f0.", "prosody.", "enc.", "spk_", "wh.mel_"))
        or base in (
            "wh.f0_head", "wh.cond", "wh.inp", "wh.out",
            "mel.inp", "mel.time1", "mel.time2", "mel.spk", "mel.cond1", "mel.cond2", "mel.out",
            "flow.in", "prosody.in", "voc.inp", "inp", "head",
        )
        or base.startswith("sub")
    ):
        return DT_FP32
    if base == "voc.out":
        return DT_S8_COL
    # Bilingual decoder stays FP16 (0.8% FLOPs, cuts mel error ~5x); fast TR decoder is 40% FLOPs -> S8_COL
    if base.startswith(("dec.", "dec_film.", "mel_to_latent.")) or base == "enc_to_dec":
        return DT_S8_COL if is_fast_tr else DT_FP16
    # MelFlow & pitch Flow: 8-bit
    if base.startswith(("mel.", "flow.")):
        return DT_S8_COL
    # Compute-heavy / insensitive body: 6-bit packed (S6_COL)
    if (
        base.startswith(("wh.mid.", "wh.enc.", "wh.dec.", "lang.", "voc.", "looped.", "first.", "bridge.", "last.", "tr."))
        or base in ("wh.low", "wh.high", "out", "inter_proj", "inter_proj0", "inter_proj1")
    ):
        return DT_S6_COL
    return DT_FP32


def pack_u6(vals_u8):
    """Pack uint8 values in [0, 62] (q + 31) into 6-bit LSB-first bitstream."""
    n = vals_u8.size
    out = np.zeros((n * 6 + 7) // 8, dtype=np.uint8)
    # Process 4 values -> 3 bytes vectorized
    n4 = (n // 4) * 4
    if n4:
        v = vals_u8[:n4].astype(np.uint32).reshape(-1, 4)
        w = v[:, 0] | (v[:, 1] << 6) | (v[:, 2] << 12) | (v[:, 3] << 18)
        b = out[: (n4 // 4) * 3].reshape(-1, 3)
        b[:, 0] = w & 0xFF
        b[:, 1] = (w >> 8) & 0xFF
        b[:, 2] = (w >> 16) & 0xFF
    if n > n4:
        bit_pos = n4 * 6
        for x in vals_u8[n4:]:
            val = int(x)
            byte_i = bit_pos >> 3
            shift = bit_pos & 7
            out[byte_i] |= (val << shift) & 0xFF
            if shift > 2:
                out[byte_i + 1] |= (val >> (8 - shift)) & 0xFF
            bit_pos += 6
    return out


def encode_tensor(data, dims, dtype):
    if dtype == DT_FP32:
        return data.astype(np.float32).tobytes()
    if dtype == DT_FP16:
        return data.astype(np.float16).tobytes()
    out_dim = dims[-1]
    mat = data.reshape(-1, out_dim)
    qmax = 127.0 if dtype == DT_S8_COL else 31.0
    scale = (np.maximum(np.max(np.abs(mat), axis=0), 1e-12) / qmax).astype(np.float32)
    q = np.clip(np.rint(mat / scale[None, :]), -qmax, qmax).astype(np.int8).reshape(-1)
    if dtype == DT_S8_COL:
        return q.tobytes() + scale.tobytes()
    if dtype == DT_S6_COL:
        u6 = (q.astype(np.int16) + 31).astype(np.uint8)
        return pack_u6(u6).tobytes() + scale.tobytes()
    raise ValueError(f"unsupported dtype {dtype}")


def convert(src, dst):
    entries = parse_sercew01(src)
    names = {e[0] for e in entries}
    is_fast_tr = ("wh.inp.w" not in names) and ("mel.inp.w" not in names) and ("voc.inp.w" in names)
    counts = {DT_FP32: 0, DT_FP16: 0, DT_S8_COL: 0, DT_S6_COL: 0}
    out = bytearray()
    out += b"SERCEW02"
    out += struct.pack("<I", len(entries))
    for name, dims, data in entries:
        dt = policy(name, dims, is_fast_tr)
        counts[dt] += 1
        nb = name.encode("utf-8")
        out += struct.pack("<H", len(nb)) + nb
        out += struct.pack("<BB", len(dims), dt)
        out += struct.pack(f"<{len(dims)}I", *dims)
        pad = (4 - (len(out) & 3)) & 3
        out += b"\x00" * pad
        out += encode_tensor(data, dims, dt)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    with open(dst, "wb") as f:
        f.write(out)
    src_mb = os.path.getsize(src) / (1024 * 1024)
    dst_mb = len(out) / (1024 * 1024)
    print(f"{os.path.basename(src)} -> {os.path.basename(dst)}: {src_mb:.2f} MB -> {dst_mb:.2f} MB "
          f"({src_mb/dst_mb:.2f}x) [fast_tr={is_fast_tr} fp32={counts[0]} fp16={counts[1]} s8={counts[2]} s6={counts[3]}]")


def main():
    ap = argparse.ArgumentParser(description="Convert SERCEW01 weights to SERCEW02 mixed-precision format.")
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()
    convert(args.src, args.dst)


if __name__ == "__main__":
    main()
