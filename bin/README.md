# Prebuilt binaries

These are the sm_70 binaries used for the NVFP4 port measurements in `NVFP4.md`.

- Build: `FNX_NCARD=2`, `ARCH=70`, CUDA 12.8, `g++-12`
- Target: Linux x86-64, Tesla V100 (sm_70)
- Build stamp: `fnx/2/70`

| File | Purpose |
| --- | --- |
| `sfnx` | engine process |
| `fnx_run` | lab harness |
| `load_probe` | load / free-memory probe |
| `sfnx-vision` | CPU vision tower |

`SHA256SUMS` records the hashes. Rebuild from source if your driver, CUDA toolkit or compiler differs.
