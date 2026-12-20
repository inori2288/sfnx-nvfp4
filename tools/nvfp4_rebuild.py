#!/usr/bin/env python3
"""Rebuild an NVFP4 GGUF that sFNX's loader can read, from the RadixArk pack.

Inputs (all under radixark-1129/prepared/):
  dense.gguf             dense tensors + KV metadata (no routed experts)
  pack/experts.bin       48 layers x 512 experts, per-expert blob = [gate|up|down 921,600 B each][16 B trailer:
                          f32 weight_scale_2 (gate, up, down), 0] -- the NVFP4 blocks are already in ggml type-40 form
  ple/...-00004-of-00004.gguf   per_layer_token_embd.weight (IQ4_NL), symlinked as the last shard

Output: shards <name>-00001-of-0000M.gguf ... in a model directory. Dense tensors are type-normalised to what
sFNX's loader accepts (weight-type-map.md); the routed experts become type-40 tensors
blk.N.ffn_{gate,up,down}_exps.weight with their per-expert weight_scale_2 as F32[512] tensors
blk.N.ffn_{gate,up,down}_exps.scale.

    nvfp4_rebuild.py --dense dense.gguf --experts experts.bin \\
        --out MODEL_DIR --name Qwen38-Flash-Next-NVFP4-sfnx \\
        --shard-write 1=MODEL_DIR/<name>-00001-of-00003.gguf \\
        --shard-write 2=/other/disk/<name>-00002-of-00003.gguf \\
        --shard-link 3=ple/...-00004-of-00004.gguf \\
        --layers1 22 [--dry-run]

Shard 1 holds all dense tensors plus layers [0, layers1); shard 2 the rest. Shards written outside MODEL_DIR and
every --shard-link become symlinks in MODEL_DIR under their shard names.
"""
import argparse
import mmap
import os
import struct
import sys

import numpy as np

GGUF_MAGIC = 0x46554747
T_F32, T_F16, T_Q8_0, T_BF16, T_NVFP4 = 0, 1, 8, 30, 40
TYPES = {0: "F32", 1: "F16", 8: "Q8_0", 20: "IQ4_NL", 30: "BF16", 40: "NVFP4"}
# (elements per block, bytes per block) for single-row layout
BLOCK = {0: (1, 4), 1: (1, 2), 8: (32, 34), 20: (32, 18), 30: (1, 2), 40: (64, 36)}
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

# dense tensor suffix (after "blk.<N>."; full name if not a blk tensor) -> (source type, target type)
DENSE_MAP = {
    "attn_qkv.weight": (T_Q8_0, T_Q8_0), "attn_gate.weight": (T_Q8_0, T_Q8_0),
    "attn_k.weight": (T_Q8_0, T_Q8_0), "attn_q.weight": (T_Q8_0, T_Q8_0), "attn_v.weight": (T_Q8_0, T_Q8_0),
    "attn_output.weight": (T_Q8_0, T_Q8_0), "attn_q_norm.weight": (T_F32, T_F32), "attn_k_norm.weight": (T_F32, T_F32),
    "ssm_out.weight": (T_Q8_0, T_Q8_0), "ssm_alpha.weight": (T_BF16, T_F32), "ssm_beta.weight": (T_BF16, T_F32),
    "ssm_conv1d.weight": (T_F32, T_F32), "ssm_norm.weight": (T_F32, T_F32), "ssm_a": (T_F32, T_F32),
    "ssm_dt.bias": (T_F32, T_F32),
    "ffn_gate_shexp.weight": (T_Q8_0, T_Q8_0), "ffn_up_shexp.weight": (T_Q8_0, T_Q8_0),
    "ffn_down_shexp.weight": (T_Q8_0, T_Q8_0),
    "ffn_gate_inp.weight": (T_BF16, T_F32), "ffn_gate_inp_shexp.weight": (T_BF16, T_F32),
    "hc_attn_down.weight": (T_BF16, T_Q8_0), "hc_attn_up.weight": (T_BF16, T_Q8_0),
    "hc_ffn_down.weight": (T_BF16, T_Q8_0), "hc_ffn_up.weight": (T_BF16, T_Q8_0),
    "hc_attn_inject.weight": (T_BF16, T_BF16), "hc_ffn_inject.weight": (T_BF16, T_BF16),
    "hc_attn_norm.weight": (T_F32, T_F32), "hc_ffn_norm.weight": (T_F32, T_F32),
    "indexer.q_proj.weight": (T_BF16, T_BF16), "indexer.k_proj.weight": (T_BF16, T_BF16),
    "indexer.q_norm.weight": (T_F32, T_F32), "indexer.k_norm.weight": (T_F32, T_F32),
    "ple_conv1d.weight": (T_F16, T_F32), "ple_key.weight": (T_BF16, T_Q8_0), "ple_value.weight": (T_BF16, T_Q8_0),
    "ple_norm_conv.weight": (T_F32, T_F32), "ple_norm_key.weight": (T_F32, T_F32),
    "ple_norm_query.weight": (T_F32, T_F32),
    "output.weight": (T_Q8_0, T_Q8_0), "output_hc_down.weight": (T_BF16, T_Q8_0),
    "output_hc_up.weight": (T_BF16, T_Q8_0), "output_hc_norm.weight": (T_F32, T_F32),
    "token_embd.weight": (T_Q8_0, T_Q8_0),
}

N, FF, NEXP, NL = 2560, 640, 512, 48
EXP_BLOB = 3 * 921600 + 16          # 2,764,816
EXP_MAT = 921600                    # one expert's gate (or up, down) matrix: rows * row_bytes
LAYER_STRIDE = NEXP * EXP_BLOB


def nbytes_of(dims, t):
    ne0 = dims[0]
    b, s = BLOCK[t]
    if ne0 % b:
        raise ValueError(f"ne0 {ne0} not a multiple of the block {b} of {TYPES[t]}")
    n = s
    for d in dims:
        n *= d
    return n // b


class Src:
    """A read-only GGUF: raw KV spans (copied verbatim), tensor infos, mmap of the data."""

    def __init__(self, path):
        self.path = path
        self.fh = open(path, "rb")
        self.size = os.path.getsize(path)
        rd = self.fh.read
        magic, ver, nt, nkv = struct.unpack("<IIQQ", rd(24))
        if magic != GGUF_MAGIC or ver != 3:
            raise SystemExit(f"{path}: not a GGUF v3")
        self.kv_spans = []
        self.alignment = 32
        for _ in range(nkv):
            s = self.fh.tell()
            key = self._str(rd)
            (vt,) = struct.unpack("<I", rd(4))
            v = self._value(rd, vt, key)
            self.kv_spans.append((s, self.fh.tell()))
            if key == "general.alignment":
                if not isinstance(v, int) or v < 1:
                    raise SystemExit(f"{path}: general.alignment {v!r}")
                self.alignment = v
        self.tensors = []
        for _ in range(nt):
            name = self._str(rd)
            (nd,) = struct.unpack("<I", rd(4))
            dims = list(struct.unpack(f"<{nd}Q", rd(8 * nd)))
            t, off = struct.unpack("<IQ", rd(12))
            self.tensors.append({"name": name, "dims": dims, "type": t, "offset": off, "nbytes": nbytes_of(dims, t)})
        self.data_start = (self.fh.tell() + self.alignment - 1) // self.alignment * self.alignment
        for t in self.tensors:
            if self.data_start + t["offset"] + t["nbytes"] > self.size:
                raise SystemExit(f"{path}: tensor {t['name']} runs past the end of the file")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)

    def _str(self, rd):
        (n,) = struct.unpack("<Q", rd(8))
        return rd(n).decode("utf-8")

    def _value(self, rd, vt, key):
        if vt == 8:   # a string value: skipped, its bytes are never interpreted (tokenizer tokens need not be UTF-8)
            (n,) = struct.unpack("<Q", rd(8))
            rd(n)
            return None
        if vt in SCALAR:
            raw = rd(SCALAR[vt])
            fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[vt]
            return struct.unpack("<" + fmt, raw)[0]
        if vt == 9:
            (et,) = struct.unpack("<I", rd(4))
            (n,) = struct.unpack("<Q", rd(8))
            if et == 8:
                for _ in range(n):
                    (m,) = struct.unpack("<Q", rd(8))
                    rd(m)
            elif et in SCALAR:
                rd(SCALAR[et] * n)
            else:
                raise SystemExit(f"{self.path}: nested array in {key}")
            return None
        raise SystemExit(f"{self.path}: unknown kv type {vt} in {key}")

    def data(self, t, off, n):
        so = self.data_start + t["offset"] + off
        return self.mm[so:so + n]


def bf16_f32(u16):
    return (u16.astype("<u4") << 16).view("<f4")


def bf16_to_q8_0(u16):
    """ggml quantize_row_q8_0_ref on a flat array of whole 32-value blocks of bf16 bits."""
    x = bf16_f32(u16).reshape(-1, 32)
    amax = np.abs(x).max(axis=1)
    d = (amax / 127.0).astype("<f4")
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype("<f4")
    y = x * inv[:, None]
    q = np.copysign(np.minimum(np.floor(np.abs(y) + 0.5), 127.0), y).astype(np.int8)
    out = np.empty(len(x), dtype=np.dtype([("d", "<f2"), ("qs", "i1", (32,))]))
    out["d"] = d.astype("<f2")
    out["qs"] = q
    return out.tobytes()


def align(x, a):
    return (x + a - 1) // a * a


def str_bytes(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


class Shard:
    def __init__(self, index, path):
        self.index = index
        self.path = path
        self.items = []      # {name, dims, type, nbytes, offset, write(out, item)}
        self.data_bytes = 0

    def add(self, name, dims, type_, nbytes, write_fn):
        off = align(self.data_bytes, 32)
        self.data_bytes = off + nbytes
        self.items.append({"name": name, "dims": dims, "type": type_, "nbytes": nbytes, "offset": off, "write": write_fn})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", required=True)
    ap.add_argument("--experts", required=True)
    ap.add_argument("--ple-src", help="the prepared PLE shard; only its tensor list is checked (the shard is symlinked)")
    ap.add_argument("--out", required=True, help="model directory (created); holds symlinks to shards written elsewhere")
    ap.add_argument("--name", required=True, help="shard prefix: <name>-00001-of-0000M.gguf")
    ap.add_argument("--shard-write", action="append", default=[], metavar="I=PATH")
    ap.add_argument("--shard-link", action="append", default=[], metavar="I=PATH")
    ap.add_argument("--layers1", type=int, default=22, help="layers in shard 1 (needs exactly 2 written shards)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    dense = Src(a.dense)
    write_spec = {}
    for s in a.shard_write:
        i, p = s.split("=", 1)
        write_spec[int(i)] = p
    link_spec = {}
    for s in a.shard_link:
        i, p = s.split("=", 1)
        link_spec[int(i)] = p
    total_shards = max(list(write_spec) + list(link_spec))
    if sorted(write_spec) != [1, 2] or a.layers1 <= 0 or a.layers1 >= NL:
        raise SystemExit("need exactly two written shards (1, 2) and 0 < layers1 < 48")

    exp_path = a.experts
    exp_size = os.path.getsize(exp_path)
    if exp_size != NL * LAYER_STRIDE:
        raise SystemExit(f"{exp_path}: {exp_size} bytes, want {NL * LAYER_STRIDE}")
    exp_fh = open(exp_path, "rb")
    exp_mm = mmap.mmap(exp_fh.fileno(), 0, access=mmap.ACCESS_READ)

    shards = {i: Shard(i, p) for i, p in write_spec.items()}

    def link_name(i):
        return f"{a.name}-{i:05d}-of-{total_shards:05d}.gguf"

    # ---------------------------------------------------------------- dense tensors (shard 1)
    sh = shards[1]
    for t in dense.tensors:
        name = t["name"]
        suf = name.split(".", 2)[2] if name.startswith("blk.") else name
        if suf not in DENSE_MAP:
            raise SystemExit(f"dense tensor {name}: no policy for its type {TYPES.get(t['type'], t['type'])}")
        src_t, dst_t = DENSE_MAP[suf]
        if t["type"] != src_t:
            raise SystemExit(f"{name}: source type {TYPES.get(t['type'], t['type'])}, policy says {TYPES[src_t]}")
        dims = t["dims"]
        nb = nbytes_of(dims, dst_t)
        src = dense

        if dst_t == src_t:
            def wf(out, tinfo, t=t):
                orig = t
                n = orig["nbytes"]
                done = 0
                while done < n:
                    k = min(64 << 20, n - done)
                    out.write(dense.data(orig, done, k))
                    done += k
        elif (src_t, dst_t) == (T_BF16, T_F32):
            n_el = nb // 4

            def wf(out, tinfo, t=t, n_el=n_el):
                per = 8 << 20
                for o in range(0, n_el, per):
                    k = min(per, n_el - o)
                    u = np.frombuffer(dense.data(t, 2 * o, 2 * k), dtype="<u2")
                    out.write(bf16_f32(u).tobytes())
        elif (src_t, dst_t) == (T_F16, T_F32):
            n_el = nb // 4

            def wf(out, tinfo, t=t, n_el=n_el):
                per = 8 << 20
                for o in range(0, n_el, per):
                    k = min(per, n_el - o)
                    u = np.frombuffer(dense.data(t, 2 * o, 2 * k), dtype="<f2")
                    out.write(u.astype("<f4").tobytes())
        elif (src_t, dst_t) == (T_BF16, T_Q8_0):
            ne0 = dims[0]
            n_rows = nb // (ne0 // 32 * 34)

            def wf(out, tinfo, t=t, ne0=ne0, n_rows=n_rows):
                rows_per = max(1, (32 << 20) // (ne0 * 2))
                for r0 in range(0, n_rows, rows_per):
                    r1 = min(n_rows, r0 + rows_per)
                    u = np.frombuffer(dense.data(t, r0 * ne0 * 2, (r1 - r0) * ne0 * 2), dtype="<u2")
                    out.write(bf16_to_q8_0(u))
        else:
            raise SystemExit(f"{name}: conversion {TYPES[src_t]} -> {TYPES[dst_t]} not implemented")
        sh.add(name, dims, dst_t, nb, wf)

    # ---------------------------------------------------------------- expert tensors (shards 1 and 2)
    regions = [("ffn_gate_exps", 0, [N, FF, NEXP]), ("ffn_up_exps", 1, [N, FF, NEXP]), ("ffn_down_exps", 2, [FF, N, NEXP])]
    layer_of_shard = {}
    for l in range(NL):
        layer_of_shard[l] = 1 if l < a.layers1 else 2
    for l in range(NL):
        sh = shards[layer_of_shard[l]]
        base_layer = l * LAYER_STRIDE
        for rname, r, dims in regions:
            def wf(out, tinfo, base_layer=base_layer, r=r):
                for e in range(NEXP):
                    so = base_layer + e * EXP_BLOB + r * EXP_MAT
                    out.write(exp_mm[so:so + EXP_MAT])

            sh.add(f"blk.{l}.{rname}.weight", dims, T_NVFP4, NEXP * EXP_MAT, wf)
            # the trailer: 4 f32 at blob + 3*EXP_MAT; [r] is this tensor's weight_scale_2
            sc = np.empty(NEXP, dtype="<f4")
            for e in range(NEXP):
                so = base_layer + e * EXP_BLOB + 3 * EXP_MAT
                sc[e] = struct.unpack("<f", exp_mm[so + 4 * r: so + 4 * r + 4])[0]
            if not np.all(np.isfinite(sc)) or (sc <= 0).any():
                raise SystemExit(f"blk.{l}.{rname}: bad weight_scale_2 in the trailer")

            def wf_sc(out, tinfo, sc=sc):
                out.write(sc.tobytes())

            sh.add(f"blk.{l}.{rname}.scale", [NEXP], T_F32, NEXP * 4, wf_sc)

    # ---------------------------------------------------------------- check the PLE shard's tensor
    if a.ple_src and a.ple_src in link_spec.values():
        ple = Src(a.ple_src)
        if [t["name"] for t in ple.tensors] != ["per_layer_token_embd.weight"]:
            raise SystemExit(f"{a.ple_src}: tensors {[t['name'] for t in ple.tensors]}")
        t = ple.tensors[0]
        if t["type"] != 20 or t["dims"][0] != 160:
            raise SystemExit(f"{a.ple_src}: per_layer_token_embd is type {t['type']} dims {t['dims']}, want IQ4_NL [160, rows]")
    for i, p in write_spec.items():
        if os.path.basename(p) != link_name(i):
            raise SystemExit(f"shard {i}: path {p} does not end in {link_name(i)} (sFNX parses -NNNNN-of-MMMMM.gguf)")

    # ---------------------------------------------------------------- sizes
    kv_span_bytes = sum(e - s for s, e in dense.kv_spans)
    for i in sorted(shards):
        s = shards[i]
        hdr = 24 + kv_span_bytes
        for it in s.items:
            nd = len(it["dims"])
            hdr += 8 + len(it["name"].encode()) + 4 + 8 * nd + 12
        ds = align(hdr, 32)
        s.data_start = ds
        s.file_bytes = ds + s.data_bytes
        print(f"shard {i}: {s.path}: {len(s.items)} tensors, data {s.data_bytes / 1e9:.3f} GB, file {s.file_bytes / 1e9:.3f} GB")
    tot_written = sum(s.file_bytes for s in shards.values())
    need = {}
    for i, s in shards.items():
        d = os.path.abspath(os.path.dirname(os.path.abspath(s.path)))
        need[d] = need.get(d, 0) + s.file_bytes
    if not a.dry_run:
        os.makedirs(a.out, exist_ok=True)
    for d, b in need.items():
        probe = d
        while not os.path.isdir(probe):
            probe = os.path.dirname(probe)
        st = os.statvfs(probe)
        free = st.f_bavail * st.f_frsize
        print(f"  {d}: write {b / 1e9:.2f} GB, free on {probe} {free / 1e9:.2f} GB")
        if not a.dry_run:
            os.makedirs(d, exist_ok=True)
            if free < b + (256 << 20):
                raise SystemExit(f"{d}: not enough space ({free / 1e9:.2f} GB free, {b / 1e9:.2f} GB needed)")
    if a.dry_run:
        print(f"dry run: would write {tot_written / 1e9:.2f} GB in {len(shards)} shards, {total_shards} total")
        return

    # ---------------------------------------------------------------- write
    for i in sorted(shards):
        s = shards[i]
        with open(s.path, "wb") as out:
            out.write(struct.pack("<IIQQ", GGUF_MAGIC, 3, len(s.items), len(dense.kv_spans)))
            for sp0, sp1 in dense.kv_spans:
                out.write(dense.mm[sp0:sp1])
            for it in s.items:
                out.write(str_bytes(it["name"]))
                out.write(struct.pack("<I", len(it["dims"])))
                out.write(struct.pack(f"<{len(it['dims'])}Q", *it["dims"]))
                out.write(struct.pack("<IQ", it["type"], it["offset"]))
            if out.tell() > s.data_start:
                raise SystemExit(f"shard {i}: header {out.tell()} past data_start {s.data_start}")
            out.write(b"\0" * (s.data_start - out.tell()))
            for k, it in enumerate(s.items):
                if out.tell() != s.data_start + it["offset"]:
                    raise SystemExit(f"shard {i}: {it['name']} at {out.tell()}, planned {s.data_start + it['offset']}")
                it["write"](out, it)
                out.write(b"\0" * (align(out.tell() - s.data_start, 32) - (out.tell() - s.data_start)))
                if (k + 1) % 24 == 0 or k + 1 == len(s.items):
                    print(f"shard {i}: {k + 1}/{len(s.items)} tensors, {out.tell() / 1e9:.2f} GB", flush=True)
            if out.tell() != s.file_bytes:
                raise SystemExit(f"shard {i}: wrote {out.tell()} bytes, planned {s.file_bytes}")
        s_sym = os.path.join(a.out, link_name(i))
        if os.path.abspath(s.path) != os.path.abspath(s_sym):
            if os.path.lexists(s_sym):
                os.unlink(s_sym)
            os.symlink(os.path.abspath(s.path), s_sym)
            print(f"symlink {s_sym} -> {s.path}")
    for i, p in sorted(link_spec.items()):
        s_sym = os.path.join(a.out, link_name(i))
        if os.path.lexists(s_sym):
            os.unlink(s_sym)
        os.symlink(os.path.abspath(p), s_sym)
        print(f"symlink {s_sym} -> {p}")
    print("done")


if __name__ == "__main__":
    main()
