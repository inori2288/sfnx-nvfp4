#!/usr/bin/env python3
"""Check a rebuilt NVFP4 GGUF (nvfp4_rebuild.py): tensor inventory and types against the dense source and the
policy (weight-type-map.md), sizes against the files, byte-for-byte samples of the expert tensors and their
.scale against experts.bin, and an exact/dequantised check of the converted dense tensors.

    nvfp4_verify.py SHARD1.gguf --dense dense.gguf --experts experts.bin [--no-samples]
"""
import argparse
import mmap
import os
import re
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvfp4_rebuild import (EXP_BLOB, EXP_MAT, LAYER_STRIDE, N, NEXP, NL, FF, TYPES, DENSE_MAP, Src, nbytes_of)

REGIONS = {"ffn_gate_exps": (0, [N, FF, NEXP]), "ffn_up_exps": (1, [N, FF, NEXP]), "ffn_down_exps": (2, [FF, N, NEXP])}


def dequant_q8_0(blob, nblocks):
    a = np.frombuffer(blob, dtype=np.dtype([("d", "<f2"), ("qs", "i1", (32,))]), count=nblocks)
    return (a["d"].astype("<f4")[:, None] * a["qs"].astype("<f4")).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard1")
    ap.add_argument("--dense", required=True)
    ap.add_argument("--experts", required=True)
    ap.add_argument("--no-samples", action="store_true")
    a = ap.parse_args()

    path1 = os.path.abspath(a.shard1)
    m = re.search(r"^(.*-)(\d{5})(-of-)(\d{5})(\.gguf)$", path1)
    if not m:
        raise SystemExit(f"{path1}: not a -NNNNN-of-MMMMM.gguf first shard")
    prefix, _, total_s, suf = m.group(1), m.group(2), m.group(4), m.group(5)
    d = os.path.dirname(path1)
    shards = []
    for i in range(1, int(total_s) + 1):
        p = prefix + f"{i:05d}" + "-of-" + total_s + suf
        if not os.path.exists(p):
            raise SystemExit(f"missing shard {p}")
        print(f"shard {os.path.basename(p)} -> {os.path.realpath(p)} ({os.path.getsize(p) / 1e9:.3f} GB)")
        shards.append(Src(p))

    tensors = {}
    for i, s in enumerate(shards, 1):
        for t in s.tensors:
            if t["name"] in tensors:
                raise SystemExit(f"duplicate tensor {t['name']} (shard {i})")
            t["shard"] = i
            tensors[t["name"]] = t

    dense = Src(a.dense)
    dense_names = {t["name"] for t in dense.tensors}
    print(f"tensors: {len(tensors)} total, {len(dense_names)} in dense.gguf")

    # ---- dense: present, same dims, policy type, sane size
    for t in dense.tensors:
        name = t["name"]
        if name not in tensors:
            raise SystemExit(f"dense tensor {name} missing from the rebuild")
        r = tensors[name]
        sp = name.split(".", 2)[2] if name.startswith("blk.") else name
        src_t, dst_t = DENSE_MAP[sp]
        s = shards[r["shard"] - 1]
        if r["dims"] != t["dims"]:
            raise SystemExit(f"{name}: dims {r['dims']}, source {t['dims']}")
        if r["type"] != dst_t:
            raise SystemExit(f"{name}: type {TYPES.get(r['type'])} in rebuild, policy {TYPES[dst_t]}")
        if r["nbytes"] != nbytes_of(r["dims"], r["type"]):
            raise SystemExit(f"{name}: nbytes {r['nbytes']} does not match its dims/type")
        if s.data_start + r["offset"] + r["nbytes"] > s.size:
            raise SystemExit(f"{name}: runs past the end of shard {r['shard']}")

    # ---- experts: weight + scale per region per layer
    for l in range(NL):
        for rname, (r, dims) in REGIONS.items():
            w = tensors.get(f"blk.{l}.{rname}.weight")
            sc = tensors.get(f"blk.{l}.{rname}.scale")
            if not w or not sc:
                raise SystemExit(f"layer {l}: missing {rname} weight or scale")
            if w["type"] != 40 or w["dims"] != dims or w["nbytes"] != NEXP * EXP_MAT:
                raise SystemExit(f"{w['name']}: type {TYPES.get(w['type'])} dims {w['dims']} nbytes {w['nbytes']}")
            if sc["type"] != 0 or sc["dims"] != [NEXP] or sc["nbytes"] != NEXP * 4:
                raise SystemExit(f"{sc['name']}: type {TYPES.get(sc['type'])} dims {sc['dims']} nbytes {sc['nbytes']}")
            for x in (w, sc):
                s = shards[x["shard"] - 1]
                if s.data_start + x["offset"] + x["nbytes"] > s.size:
                    raise SystemExit(f"{x['name']}: runs past the end of shard {x['shard']}")
    expect = dense_names | {f"blk.{l}.{rn}.{k}" for l in range(NL) for rn in REGIONS for k in ("weight", "scale")}
    extra = set(tensors) - expect
    missing = expect - set(tensors)
    if missing:
        raise SystemExit(f"missing tensors: {sorted(missing)[:10]}")
    if len(extra) != 1:
        raise SystemExit(f"unexpected extra tensors: {sorted(extra)[:10]}")
    ple = tensors[next(iter(extra))]
    if ple["name"] != "per_layer_token_embd.weight" or ple["type"] != 20 or ple["dims"][0] != 160:
        raise SystemExit(f"PLE tensor: {ple['name']} type {TYPES.get(ple['type'])} dims {ple['dims']}")
    ps = shards[ple["shard"] - 1]
    if ps.data_start + ple["offset"] + ple["nbytes"] > ps.size:
        raise SystemExit("PLE tensor runs past its shard")
    print("inventory/type checks: OK")

    # ---- dense conversion samples (first block of the first row)
    def check_sample(name):
        src_t = next(t for t in dense.tensors if t["name"] == name)
        dst = tensors[name]
        sp = name.split(".", 2)[2] if name.startswith("blk.") else name
        st, dt = DENSE_MAP[sp]
        dsh = shards[dst["shard"] - 1]
        so = dsh.data_start + dst["offset"]
        ne0 = src_t["dims"][0]
        if dst["type"] == st and st in (0, 8, 30):
            if dense.data(src_t, 0, 4096) != dsh.mm[so:so + 4096]:
                raise SystemExit(f"{name}: kept type bytes differ")
            return "identical"
        if dt == 0 and st == 30:
            x = (np.frombuffer(dense.data(src_t, 0, 2 * ne0), dtype="<u2").astype("<u4") << 16).view("<f4")
            y = np.frombuffer(dsh.mm[so:so + 4 * ne0], dtype="<f4")
            if not np.array_equal(x.view("<u4"), y.view("<u4")):
                raise SystemExit(f"{name}: bf16->f32 not exact")
            return "bf16->f32 exact"
        if dt == 0 and st == 1:
            x = np.frombuffer(dense.data(src_t, 0, 2 * ne0), dtype="<f2").astype("<f4")
            y = np.frombuffer(dsh.mm[so:so + 4 * ne0], dtype="<f4")
            if not np.array_equal(x, y):
                raise SystemExit(f"{name}: f16->f32 not exact")
            return "f16->f32 exact"
        if dt == 8 and st == 30:
            x = (np.frombuffer(dense.data(src_t, 0, 2 * ne0), dtype="<u2").astype("<u4") << 16).view("<f4")
            row_bytes = ne0 // 32 * 34
            y = dequant_q8_0(dsh.mm[so:so + row_bytes], ne0 // 32)
            rel = np.sqrt(np.mean((x - y) ** 2)) / (np.sqrt(np.mean(x ** 2)) + 1e-30)
            if rel > 0.01:
                raise SystemExit(f"{name}: q8_0 relative RMS error {rel:.4f}")
            return f"bf16->q8_0 rel RMS {rel:.4f}"
        raise SystemExit(f"{name}: no sample check for {st}->{dt}")

    for nm in ["blk.0.hc_attn_down.weight", "blk.0.hc_ffn_up.weight", "blk.1.ple_key.weight", "blk.1.ple_value.weight",
               "output_hc_down.weight", "output_hc_up.weight",
               "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_inp_shexp.weight", "blk.0.ssm_alpha.weight",
               "blk.0.ssm_beta.weight", "blk.1.ple_conv1d.weight", "blk.0.attn_qkv.weight", "blk.3.attn_q.weight", "blk.0.hc_attn_inject.weight",
               "blk.3.indexer.q_proj.weight", "token_embd.weight", "output.weight", "blk.0.hc_attn_norm.weight",
               "blk.0.ssm_a"]:
        print(f"  {nm}: {check_sample(nm)}")

    # ---- expert bytes and .scale vs experts.bin
    if not a.no_samples:
        exp_fh = open(a.experts, "rb")
        exp_mm = mmap.mmap(exp_fh.fileno(), 0, access=mmap.ACCESS_READ)
        n = 0
        for l in [0, 1, 23, 46, 47]:
            for rname, (r, dims) in REGIONS.items():
                w = tensors[f"blk.{l}.{rname}.weight"]
                sc = tensors[f"blk.{l}.{rname}.scale"]
                ws, ss = shards[w["shard"] - 1], shards[sc["shard"] - 1]
                for e in [0, 1, 255, 511]:
                    so = l * LAYER_STRIDE + e * EXP_BLOB + r * EXP_MAT
                    if ws.mm[ws.data_start + w["offset"] + e * EXP_MAT: ws.data_start + w["offset"] + (e + 1) * EXP_MAT] != exp_mm[so:so + EXP_MAT]:
                        raise SystemExit(f"{w['name']} expert {e}: bytes differ from experts.bin")
                    sf = struct.unpack("<f", ss.mm[ss.data_start + sc["offset"] + 4 * e: ss.data_start + sc["offset"] + 4 * e + 4])[0]
                    tr = l * LAYER_STRIDE + e * EXP_BLOB + 3 * EXP_MAT + 4 * r
                    st = struct.unpack("<f", exp_mm[tr: tr + 4])[0]
                    if sf != st:
                        raise SystemExit(f"{sc['name']} expert {e}: scale {sf} != trailer {st}")
                    n += 1
        print(f"expert byte samples: OK ({n} weight samples of {EXP_MAT} B + scales)")
    else:
        print("expert byte samples: skipped")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
