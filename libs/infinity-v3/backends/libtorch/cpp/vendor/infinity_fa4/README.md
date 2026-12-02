# InfinityFA4

Native LibTorch adapter for Dao-AILab FlashAttention-4 (BSD-3-Clause), adapted
from `michaelfeil/candle-flash-attn-v4` (MIT). Pinned revisions and changes are
recorded in `provenance.json`; retain the accompanying licenses.

With the project's pinned CUDA Torch SDK installed, run from this directory:

```sh
python -m pip install -r requirements-build.txt
python -m pip install --no-deps -r requirements-sources.txt
python build_all.py /path/to/infinityfa4 --architectures '80;86;89;90;100;120'
export INFINITY_FA4_ROOT=/path/to/infinityfa4
```

The separate source install preserves tested CuTe 4.7.1 despite Quack's older
metadata pin. Exports require no GPU; SM90/SM100 use their `a` targets.
The NVIDIA Dockerfile builds these bundles automatically. CMake installs native
libraries, manifests and license notices; serving needs no Python or JIT.

See [backend documentation](../../../../../docs/libtorch-backend.md#infinityfa4)
for supported shapes and `INFINITY_TORCH_FA4=0`. Native regression tests are
registered with `INFINITY_BUILD_NATIVE_TESTS=ON` and `INFINITY_RUN_CUDA_TESTS=ON`.

Host wrappers are exported for baseline x86-64 (or generic AArch64), independently
of the GPU SM target. Linking rejects exports without matching host provenance;
x86-64 builds also reject AVX/VEX/EVEX instructions in the wrapper objects and
library. Re-export old bundles instead of reusing build-host-specialized objects.
The LibTorch runtime falls back when a bundle lacks the portable-host marker.

All supported architecture bundles export noncausal head-width-256 GQA4 attention
for Qwen3.5 decisions across packed lengths. SM8x/SM120 use a 64x64 tile to fit
their shared-memory limits. SM100 uses its dedicated head256 ABI for self-attention;
independent K/V boundaries retain the existing provider. Older bundles fall back
through the existing capability mask.

## Optional SM100 wide global attention

The GQA512 bundle adds noncausal 512-wide attention for the 16/2 and 32/4
query/KV-head profiles on SM100. The build verifies and compiles the pinned
SGLang attention files in `gqa512_cute/`, including the Infinity edits in
`flash_fwd_mla_sm100_wide.py` and `tile_scheduler_wide.py`.
`gqa512-sources.json` records the upstream revision and source hashes.

Install the build dependencies in a CUDA LibTorch/PyTorch 2.14.1 environment:

```sh
python -m pip install -r requirements-build.txt
python -m pip install --no-deps quack-kernels==0.5.3
```

With those dependencies installed, the export can run offline:

```sh
python build_gqa512.py /path/to/gqa512 \
  --runtime-dir /path/to/cutlass-runtime --ffi-root /path/to/tvm_ffi --compile-only
```

This produces the native library, its runtime dependencies, licenses, and a
manifest covering the source and libraries. Pass `-DINFINITY_GQA512_ROOT=/path/to/gqa512`
to the native CMake build to verify and install the bundle alongside LibTorch.
For an already built server, `INFINITY_GQA512_LIB` can point to the library
directly. Keep its two runtime libraries in the same directory.
To include it in the standard CUDA image, pass
`--build-arg INFINITY_BUILD_SM100_GQA512=1` to `Dockerfile-libtorch`.

Set `INFINITY_TORCH_WIDE_GEMM_ATTENTION=1` to enable the wide route for
text-only BF16 Gemma 4 OneJev global attention. The route uses the SM100
bundle for supported shapes and standard packed attention otherwise. BF16 is
the bundle default. With shared prefixes, eligible BF16 layers use a single
noncausal launch with shared KV pages. Bundles without the paged export retain
packed attention. Set `INFINITY_TORCH_WIDE_GQA512=0` to use standard attention
while keeping compact FP32 MoE routing under the wide route's opt-in.
`INFINITY_TORCH_WIDE_GQA512_FP8=1` opts eligible layers
into E4M3 Q/K/V with per-layer RMSNorm and RoPE bounds. Validate scores on
the target checkpoint before enabling FP8. With BEIv3, use the `BEI_`
prefix for all three settings.

The initial wide GQA exports and FP8 kernel adaptations are from
[Baseten BEIv3 #43](https://github.com/basetenlabs/BEIv3/pull/43).
