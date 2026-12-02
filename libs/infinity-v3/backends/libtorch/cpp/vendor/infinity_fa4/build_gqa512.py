# SPDX-License-Identifier: MIT
# Wide exports adapted from Baseten BEIv3's SM100 GQA512 bundle (BEIv3 #43).
"""Build the separate SM100 noncausal GQA512 bundle from the pinned SGLang sources."""
import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import pathlib
import shutil
import subprocess
import sys
import types

from portable_host import export_portable, validate_host_object


VENDOR_DIR = pathlib.Path(__file__).resolve().parent
KERNEL_SOURCES = VENDOR_DIR / "gqa512_cute"


def digest(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_kernel_sources(hashes: dict[str, str]) -> None:
    for name, expected_hash in hashes.items():
        if digest(KERNEL_SOURCES / name) != expected_hash:
            raise RuntimeError(f"SHA-256 mismatch for vendored GQA512 source {name}")

    # Resolve the original imports within the vendored kernel files.
    package = ""
    for name in ("sglang", "kernels", "ops", "attention", "flash_attn", "cute"):
        package = f"{package}.{name}" if package else name
        module = types.ModuleType(package)
        module.__path__ = [str(KERNEL_SOURCES)] if name == "cute" else []
        sys.modules[package] = module


PROFILES_512_BF16 = [
    ("h32_kv4_sepv", 32, 4, True),
    ("h16_kv2_sepv", 16, 2, True),
    ("h32_kv4_keqv", 32, 4, False),
    ("h16_kv2_keqv", 16, 2, False),
]

PROFILES_512_FP8 = [
    ("h32_kv4_sepv", 32, 4),
    ("h16_kv2_sepv", 16, 2),
]


def export_all(output: pathlib.Path, arch: str, compile_only: bool = False):
    os.environ["FLASH_ATTENTION_ARCH"] = arch
    os.environ["CUTE_DSL_ARCH"] = arch
    if compile_only:
        os.environ["FLASH_ATTENTION_NUM_SMS"] = "148"
    import cutlass
    import cutlass.cute as cute
    import cuda.bindings.driver as cuda
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from sglang.kernels.ops.attention.flash_attn.cute.cute_dsl_utils import to_cute_tensor

    output.mkdir(parents=True, exist_ok=True)
    from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_mla_sm100_wide import (
        FlashAttentionMLAForwardSm100,
    )
    objects = []
    device = "cuda:0"
    fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    ctx = FakeTensorMode() if compile_only else contextlib.nullcontext()
    with ctx:
        return _export_all_body(
            output, arch, cutlass, cute, cuda, torch, to_cute_tensor,
            FlashAttentionMLAForwardSm100, objects, device, fake_stream,
        )


def _export_all_body(
    output, arch, cutlass, cute, cuda, torch, to_cute_tensor,
    FlashAttentionMLAForwardSm100, objects, device, fake_stream,
):

    # 1. d=512 BF16 GQA (with 2-CTA varlen CLC)
    for suffix, hq, hkv, sep_v in PROFILES_512_BF16:
        q = torch.zeros((256, hq, 512), device=device, dtype=torch.bfloat16)
        k = torch.zeros((256, hkv, 512), device=device, dtype=torch.bfloat16)
        v = torch.zeros((256, hkv, 512), device=device, dtype=torch.bfloat16)
        o = torch.zeros((256, hq, 512), device=device, dtype=torch.bfloat16)
        cu_q = torch.tensor([0, 128, 256], device=device, dtype=torch.int32)
        cu_k = torch.tensor([0, 128, 256], device=device, dtype=torch.int32)
        seq_q = torch.tensor([128, 128], device=device, dtype=torch.int32)
        seq_k = torch.tensor([128, 128], device=device, dtype=torch.int32)

        kernel = FlashAttentionMLAForwardSm100(
            is_causal=False,
            use_cpasync_load_KV=False,
            is_topk_gather=False,
            pack_gqa=True,
            qhead_per_kvhead=hq // hkv,
            nheads_kv=hkv,
            is_varlen_q=True,
            use_clc_scheduler=True,
            has_qk=False,
        )

        if sep_v:
            @cute.jit
            def entry(
                mQ: cute.Tensor,
                mK: cute.Tensor,
                mValue: cute.Tensor,
                mO: cute.Tensor,
                softmax_scale: cutlass.Float32,
                mCuSeqlensQ: cute.Tensor,
                mCuSeqlensK: cute.Tensor,
                mSeqUsedQ: cute.Tensor,
                mSeqUsedK: cute.Tensor,
                stream: cuda.CUstream = None,
            ):
                kernel(
                    None, mQ, None, mK, mO, None, softmax_scale,
                    mCuSeqlensQ=mCuSeqlensQ,
                    mCuSeqlensK=mCuSeqlensK,
                    mSeqUsedQ=mSeqUsedQ,
                    mSeqUsedK=mSeqUsedK,
                    mValue=mValue,
                    stream=stream,
                )

            raw_args = (q, k, v, o, 1.0, cu_q, cu_k, seq_q, seq_k)
        else:
            @cute.jit
            def entry(
                mQ: cute.Tensor,
                mK: cute.Tensor,
                mO: cute.Tensor,
                softmax_scale: cutlass.Float32,
                mCuSeqlensQ: cute.Tensor,
                mCuSeqlensK: cute.Tensor,
                mSeqUsedQ: cute.Tensor,
                mSeqUsedK: cute.Tensor,
                stream: cuda.CUstream = None,
            ):
                kernel(
                    None, mQ, None, mK, mO, None, softmax_scale,
                    mCuSeqlensQ=mCuSeqlensQ,
                    mCuSeqlensK=mCuSeqlensK,
                    mSeqUsedQ=mSeqUsedQ,
                    mSeqUsedK=mSeqUsedK,
                    mValue=None,
                    stream=stream,
                )

            raw_args = (q, k, o, 1.0, cu_q, cu_k, seq_q, seq_k)

        compile_args = [
            to_cute_tensor(t, assumed_align=4 if t.dtype == torch.int32 else 16)
            if isinstance(t, torch.Tensor)
            else t
            for t in raw_args
        ]
        compiled = cute.compile(entry, *compile_args, stream=fake_stream, options="--enable-tvm-ffi")
        symbol = f"gqa512_{suffix}_bf16"
        obj = output / f"{symbol}.o"
        export_portable(compiled, obj, symbol)
        validate_host_object(obj)
        objects.append(obj)
        print(f"Exported {obj.name}", flush=True)

    # 2. d=512 FP8 (e4m3fn) GQA with 2-CTA varlen CLC and BF16 output
    for suffix, hq, hkv in PROFILES_512_FP8:
        q = torch.zeros((256, hq, 512), device=device, dtype=torch.float8_e4m3fn)
        k = torch.zeros((256, hkv, 512), device=device, dtype=torch.float8_e4m3fn)
        v = torch.zeros((256, hkv, 512), device=device, dtype=torch.float8_e4m3fn)
        o = torch.zeros((256, hq, 512), device=device, dtype=torch.bfloat16)
        cu_q = torch.tensor([0, 128, 256], device=device, dtype=torch.int32)
        cu_k = torch.tensor([0, 128, 256], device=device, dtype=torch.int32)
        seq_q = torch.tensor([128, 128], device=device, dtype=torch.int32)
        seq_k = torch.tensor([128, 128], device=device, dtype=torch.int32)
        desc = torch.ones((3,), device=device, dtype=torch.float32)

        kernel = FlashAttentionMLAForwardSm100(
            is_causal=False,
            use_cpasync_load_KV=False,
            is_topk_gather=False,
            pack_gqa=True,
            qhead_per_kvhead=hq // hkv,
            nheads_kv=hkv,
            is_varlen_q=True,
            use_clc_scheduler=True,
            has_qk=False,
        )
        kernel.num_stages_P = 2
        kernel.num_stages_V = 6

        @cute.jit
        def entry_fp8(
            mQ: cute.Tensor,
            mK: cute.Tensor,
            mValue: cute.Tensor,
            mO: cute.Tensor,
            softmax_scale: cutlass.Float32,
            mCuSeqlensQ: cute.Tensor,
            mCuSeqlensK: cute.Tensor,
            mSeqUsedQ: cute.Tensor,
            mSeqUsedK: cute.Tensor,
            mDescale: cute.Tensor,
            stream: cuda.CUstream = None,
        ):
            kernel(
                None, mQ, None, mK, mO, None, softmax_scale,
                mCuSeqlensQ=mCuSeqlensQ,
                mCuSeqlensK=mCuSeqlensK,
                mSeqUsedQ=mSeqUsedQ,
                mSeqUsedK=mSeqUsedK,
                mValue=mValue,
                mDescale=mDescale,
                stream=stream,
            )

        raw_args = (q, k, v, o, 1.0, cu_q, cu_k, seq_q, seq_k, desc)
        compile_args = [
            to_cute_tensor(t, assumed_align=4 if t.dtype in (torch.int32, torch.float32) else 16)
            if isinstance(t, torch.Tensor)
            else t
            for t in raw_args
        ]
        compiled = cute.compile(entry_fp8, *compile_args, stream=fake_stream, options="--enable-tvm-ffi")
        symbol = f"gqa512_{suffix}_fp8"
        obj = output / f"{symbol}.o"
        export_portable(compiled, obj, symbol)
        validate_host_object(obj)
        objects.append(obj)
        print(f"Exported {obj.name}", flush=True)

    for suffix, hq, hkv in PROFILES_512_FP8:
        q = torch.zeros((256, hq, 512), device=device, dtype=torch.bfloat16)
        k = torch.zeros((5, 128, hkv, 512), device=device, dtype=torch.bfloat16)
        v = torch.zeros_like(k)
        o = torch.zeros_like(q)
        cu_q = torch.tensor([0, 128, 256], device=device, dtype=torch.int32)
        seq_q = torch.tensor([128, 128], device=device, dtype=torch.int32)
        seq_k = torch.tensor([193, 243], device=device, dtype=torch.int32)
        pages = torch.tensor([[0, 1], [0, 2]], device=device, dtype=torch.int32)
        kernel = FlashAttentionMLAForwardSm100(
            is_causal=False,
            is_topk_gather=False,
            pack_gqa=True,
            qhead_per_kvhead=hq // hkv,
            nheads_kv=hkv,
            is_varlen_q=True,
            has_qk=False,
        )

        @cute.jit
        def entry_paged(
            mQ: cute.Tensor,
            mK: cute.Tensor,
            mV: cute.Tensor,
            mO: cute.Tensor,
            scale: cutlass.Float32,
            mCuQ: cute.Tensor,
            mSeqQ: cute.Tensor,
            mSeqK: cute.Tensor,
            mPages: cute.Tensor,
            stream: cuda.CUstream = None,
        ):
            kernel(None, mQ, None, mK, mO, None, scale, mCuSeqlensQ=mCuQ,
                   mSeqUsedQ=mSeqQ, mSeqUsedK=mSeqK, mPageTable=mPages,
                   mValue=mV, stream=stream)

        args = [
            to_cute_tensor(t, assumed_align=4 if t.dtype == torch.int32 else 16)
            if isinstance(t, torch.Tensor) else t
            for t in (q, k, v, o, 1.0, cu_q, seq_q, seq_k, pages)
        ]
        compiled = cute.compile(entry_paged, *args, stream=fake_stream, options="--enable-tvm-ffi")
        symbol = f"gqa512_{suffix}_paged_bf16"
        obj = output / f"{symbol}.o"
        export_portable(compiled, obj, symbol)
        validate_host_object(obj)
        objects.append(obj)
        print(f"Exported {obj.name}", flush=True)

    return objects


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=pathlib.Path)
    p.add_argument("--runtime-dir", type=pathlib.Path, required=True)
    p.add_argument("--ffi-root", type=pathlib.Path, required=True)
    p.add_argument("--cxx", default="g++")
    p.add_argument("--arch", choices=["sm_100a"], default="sm_100a")
    p.add_argument("--compile-only", action="store_true", help="Export using FakeTensorMode without a GPU")
    a = p.parse_args()

    if importlib.metadata.version("nvidia-cutlass-dsl") != "4.7.1":
        raise RuntimeError("The wide export is validated with CuTe DSL 4.7.1")
    source = json.loads((VENDOR_DIR / "gqa512-sources.json").read_text())
    load_kernel_sources(source["sha256"])
    objects = export_all(a.output, a.arch, compile_only=a.compile_only)
    bridge = VENDOR_DIR / "bridge_gqa512.cpp"
    so_path = a.output / "libgqa512_sm100.so"
    subprocess.run(
        [
            a.cxx, "-std=c++17", "-O2", "-fPIC", "-shared",
            str(bridge), *[str(o) for o in objects],
            f"-I{a.ffi_root / 'include'}",
            f"-L{a.runtime_dir}", "-lcute_dsl_runtime",
            f"-L{a.ffi_root / 'lib'}", "-ltvm_ffi",
            "-Wl,-rpath,$ORIGIN", "-Wl,-z,defs",
            "-o", str(so_path),
        ],
        check=True,
    )
    validate_host_object(so_path)
    for src in (a.runtime_dir / "libcute_dsl_runtime.so", a.ffi_root / "lib/libtvm_ffi.so"):
        shutil.copy2(src, a.output / src.name)
    libraries = [so_path, a.output / "libcute_dsl_runtime.so", a.output / "libtvm_ffi.so"]
    manifest = {
        "name": "InfinityGQA512",
        "native_abi_version": 1,
        "architecture": a.arch,
        "sglang_revision": source["revision"],
        "source_sha256": source["sha256"],
        "exported_profiles": [obj.stem for obj in objects],
        "bridge_source_sha256": digest(bridge),
        "cutlass_dsl": importlib.metadata.version("nvidia-cutlass-dsl"),
        "tvm_ffi": importlib.metadata.version("apache-tvm-ffi"),
        "libraries": {path.name: digest(path) for path in libraries},
    }
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    notices = a.output / "licenses"
    notices.mkdir(exist_ok=True)
    for name in ("AUTHORS", "LICENSE"):
        shutil.copy2(KERNEL_SOURCES / name, notices / f"SGLang-FA4-{name}")
    for site in {a.ffi_root.parent, a.runtime_dir.resolve().parents[2]}:
        for distribution in site.glob("*.dist-info"):
            if not distribution.name.startswith(("nvidia_cutlass_dsl", "apache_tvm_ffi")):
                continue
            for notice in distribution.iterdir():
                if not notice.name.upper().startswith(("LICENSE", "NOTICE", "COPYING", "AUTHORS")):
                    continue
                destination = notices / distribution.name / notice.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                if notice.is_dir():
                    shutil.copytree(notice, destination, dirs_exist_ok=True)
                else:
                    shutil.copy2(notice, destination)
    print(f"Built {so_path}", flush=True)


if __name__ == "__main__":
    main()
