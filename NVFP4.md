# NVFP4 on 2×V100-32GB

This fork adds an NVFP4 weight path to sFNX for **Qwen3.8-Flash-Next** on two Tesla V100-32GB cards (sm_70, PCIe
Gen3). It is based on [johnfink8/sfnx](https://github.com/johnfink8/sfnx) at `9808733` and keeps the upstream MIT
license, NOTICE and attribution. The upstream README still describes the three-card Q4_K_XL design; this file covers
the NVFP4 port and its presets.

## What changed

- **GGUF type 40 (NVFP4):** 64 values / 36 bytes per block; E2M1 values with UE4M3 block scales and a per-expert
  `weight_scale_2`.
- **Loader:** type 40 in the GGUF type table; per-expert `ffn_{gate,up,down}_exps.scale` tensors are loaded into
  `DW::scale2`; column slicers use value offsets so 64-value NVFP4 blocks and 32-value Q8_0 blocks can be mixed.
- **Decode:** `vec_dot_nvfp4_q8_1`, NVFP4 cases in the mmvq / `moe_mm` paths, and the per-expert scale applied to
  gate, up and down results.
- **Prefill:** tensor-core NVFP4 path in `moe_mma.cuh` / `moe_mma.cu`; `FNX_PF_MOE_Q8=1` keeps the old q8_1
  fallback.
- **Presets:** `serve/sfnx-nvfp4-8001.json` (vision + expert profile) and `serve/sfnx-nvfp4-8046.json` (no vision).
- **Prebuilt binaries:** `bin/` contains the sm_70 build used for the measurements below.

The optimization pass is kept at its final W10 source state. The optimization ledger's A/B record is the source of
truth for individual experiments; the later A/B windows found the W10 change itself to be neutral, so this tree does
not claim a specific speedup from that one change.

## Model files (not in this repository)

The NVFP4 weights are about 72 GB and are not included. Rebuild the RadixArk pack into three sFNX-readable shards
with `tools/nvfp4_rebuild.py`, then check them with `tools/nvfp4_verify.py`. Both scripts document their full CLI in
their module docstrings.

Expected layout under the checkout:

```text
models/Qwen38-Flash-Next-NVFP4-sfnx/
  Qwen38-Flash-Next-NVFP4-sfnx-00001-of-00003.gguf   # dense + layers 0..21
  Qwen38-Flash-Next-NVFP4-sfnx-00002-of-00003.gguf   # layers 22..47
  Qwen38-Flash-Next-NVFP4-sfnx-00003-of-00003.gguf   # PLE shard (IQ4_NL)
data/mtp-rt/
  dense.bin
  experts.bin
data/tokenizer/
```

The MTP draft runtime can come from Strata's prepared `mtp/rt` directory (the path used for the measurements) or be
generated with `tools/mtp_experts.py`. The presets select its q2_0 experts with `FNX_MTP_EXPERTS=q2_0`. The MTP draft
layer itself is still BF16 loaded as Q8_0; it is not NVFP4.

## Build

Requirements: Linux x86-64, CUDA 12.8, `g++-12`, and llama.cpp at `a37cc46` linked as `./llama.cpp` (or pass
`LLAMA=...` to make). The Makefile in this snapshot names `g++-12`; adjust those references if your host uses a
different compiler. Python 3.12 is enough for the front end (`pyproject.toml`).

```sh
ln -s /path/to/llama.cpp-a37cc46 llama.cpp
PATH=/usr/local/cuda/bin:$PATH make FNX_NCARD=2 ARCH=70 -j24 \
  bin/sfnx bin/sfnx-vision bin/fnx_run bin/load_probe
```

`FNX_NCARD=2` and `ARCH=70` are the build parameters for this port. The binary refuses to start on a different card
count.

## Presets

Both presets use the same core settings:

| Setting | Value |
| --- | --- |
| `--max-context` | `262144` |
| `--spec` | `4` |
| `--lookup` | `4` |
| `--conversation-cache-mib` | `6144` |
| `--batch` | `3` |
| sampling | `temperature=0.6`, `top_p=0.95`, `presence_penalty=1.0` |
| `reasoning_close_retry` | `true` |
| GPUs | `[0, 1]` |
| `FNX_EXPERT_RAM_GIB` | `16` |
| `FNX_MTP_EXPERTS` | `q2_0` |
| `FNX_RING_F32` | `0` |

`serve/sfnx-nvfp4-8001.json` additionally enables `--vision` and sets `FNX_EXPERT_PROFILE` to
`data/expert-routes-edit1-1216.bin`. `serve/sfnx-nvfp4-8046.json` is the same engine configuration without vision or
the expert profile.

The presets use repository-relative paths and bind `127.0.0.1`. Change `host` to your LAN or Tailscale address if
remote clients need to reach the server. The expert profile file is included in `data/`.

## Run

Check the config and start the server directly:

```sh
PYTHONPATH=. .venv/bin/python front/check_config.py serve/sfnx-nvfp4-8001.json
PYTHONPATH=. .venv/bin/python -m front.server --engine sfnx --config serve/sfnx-nvfp4-8001.json
```

sFNX locks host-side tables and needs an unlimited memlock limit. Either run under systemd with
`LimitMEMLOCK=infinity` (the upstream `serve/run.sh` does this), or raise the limit in the shell before starting:

```sh
ulimit -l unlimited
```

## Measured results

Build host: 2×Tesla V100-32GB (PG500-216 + V100-PCIE-32GB), sm_70, PCIe Gen3 x8/x8, CUDA 12.8, `g++-12`.

| Item | Initial NVFP4 port | Tensor-core NVFP4 | Final W10 source state |
| --- | --- | --- | --- |
| Single-row greedy decode, `edit1` | 63.3 tok/s | — | 73.2 tok/s (13.65 ms/window) |
| MTP draft decode, `edit1`, 512 tokens | 145.9–146.2 tok/s | 146.2 tok/s | 209.4–211.0 tok/s |
| 114K-token prompt prefill, big-job q8_1 | 804 tok/s (141.83 s) | — | — |
| 114K-token prompt prefill, tensor-core NVFP4 | — | 2007 tok/s (56.80 s, 2.50×) | not re-run |
| 114K-context decode, MTP | 79.4 tok/s | 87.7 tok/s | not re-run |
| 683-token prompt prefill, `edit1` | 284 tok/s (2.41 s) | 288–312 tok/s (2.19–2.37 s) | not re-run |

The Tensor-core NVFP4 column is the 2026-12-15 prefill round. The final W10 tree was not re-run for the 114K or
683-token prefill. Throughput on this host varied between measurement windows; the optimization ledger records the
individual A/B controls and the drift. The initial port numbers and the final A/B numbers are observed values, not a
controlled speedup claim.

Not run in this port: numeric logits parity against llama.cpp, the 60-question quality instrument, and
`262144 × batch 3`. A 131072-token context was the largest measured. The vision smoke test passed with the 8001
preset, but the rebuilt pack's vision tensors were not type-checked.

## Prebuilt binaries

`bin/` contains:

| File | Purpose |
| --- | --- |
| `sfnx` | engine process |
| `fnx_run` | lab harness |
| `load_probe` | load / free-memory probe |
| `sfnx-vision` | CPU vision tower |

They are Linux x86-64 ELF binaries built for `FNX_NCARD=2`, `ARCH=70` with CUDA 12.8. `bin/SHA256SUMS` records their
hashes. Rebuild them if your driver or CUDA toolkit differs.

## License

Upstream sFNX is MIT; see `LICENSE` and `NOTICE`. The Python serving layer under `front/` is ported from Strata and
carries its own `front/LICENSE`. The NVFP4 model weights are not part of this repository and remain subject to their
own license.
