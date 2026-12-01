# SPDX-License-Identifier: MIT
# Wide exports adapted from Baseten BEIv3's SM100 GQA512 bundle (BEIv3 #43).
"""Build the separate SM100 noncausal GQA512 bundle from the pinned SGLang sources."""
import argparse
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import types

from portable_host import export_portable, validate_host_object


SGLANG_REVISION = "842b4738315fed2246b04a6fbe92fd6bb311ac25"


def load_kernel_sources(checkout: pathlib.Path):
    # SGLang's server initialization is unrelated to AOT exports. Expose only
    # the kernel package and load its ordinary modules without starting it.
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if revision != SGLANG_REVISION:
        raise RuntimeError(f"expected SGLang {SGLANG_REVISION}, got {revision}")
    package = ""
    directory = checkout / "python"
    for name in ("sglang", "kernels", "ops", "attention", "flash_attn", "cute"):
        package = f"{package}.{name}" if package else name
        directory /= name
        if not directory.is_dir():
            raise RuntimeError(f"SGLang kernel sources missing: {directory}")
        module = types.ModuleType(package)
        module.__path__ = [str(directory)]
        sys.modules[package] = module
    return directory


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


def load_patched_mla_fp8(work_dir: pathlib.Path):
    import sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_mla_sm100 as orig_mod
    import sglang.kernels.ops.attention.flash_attn.cute.tile_scheduler as ts_mod

    ts_src = pathlib.Path(ts_mod.__file__).read_text()
    old_ts_assert = """            assert (
                scheduling_mode != SchedulingMode.CLC or args.cluster_shape_mn[0] == 1
            ), "Varlen CLC currently requires cluster_shape_mn[0] == 1\""""
    assert old_ts_assert in ts_src
    ts_src = ts_src.replace(old_ts_assert, "            pass", 1)
    old_ts_ps = """    @staticmethod
    @cute.jit
    def clc_problem_shape(params: Params):
        return ClcDynamicPersistentTileSchedulerParams(
            problem_shape_ntile_mnl=SingleTileVarlenScheduler.get_grid_shape(params),
            cluster_shape_mnk=(1, 1, 1),
        )"""
    new_ts_ps = """    @staticmethod
    @cute.jit
    def clc_problem_shape(params: Params):
        return ClcDynamicPersistentTileSchedulerParams(
            problem_shape_ntile_mnl=SingleTileVarlenScheduler.get_grid_shape(params),
            cluster_shape_mnk=(params.cluster_shape_m, 1, 1),
        )"""
    assert old_ts_ps in ts_src
    ts_src = ts_src.replace(old_ts_ps, new_ts_ps, 1)
    ts_dst = work_dir / "_tile_scheduler_clc2cta_gen.py"
    ts_dst.write_text(ts_src)

    src_path = pathlib.Path(orig_mod.__file__)
    dst_path = work_dir / "_flash_fwd_mla_sm100_fp8_gen.py"
    txt = src_path.read_text()

    txt = txt.replace(
        "from sglang.kernels.ops.attention.flash_attn.cute.tile_scheduler import ClcState, SchedulingMode, SingleTileLPTScheduler, SingleTileScheduler, SingleTileVarlenScheduler, TileSchedulerArguments, TileSchedulerProtocol",
        f"import sys; sys.path.insert(0, {str(work_dir)!r}); from _tile_scheduler_clc2cta_gen import ClcState, SchedulingMode, SingleTileLPTScheduler, SingleTileScheduler, SingleTileVarlenScheduler, TileSchedulerArguments, TileSchedulerProtocol",
        1,
    )
    txt = txt.replace(
        "self.use_clc_scheduler = use_clc_scheduler and not is_varlen_q",
        "self.use_clc_scheduler = use_clc_scheduler",
        1,
    )

    # FP8 uses a dedicated BF16 output buffer instead of overlaying the V buffer.
    old1 = """        self.overlap_sO_sV = True
        if const_expr(self.overlap_sO_sV):
            num_stages_sO = self.num_stages_V
        else:
            num_stages_sO = self.num_hdimv_splits
        sO_layout = sm100_utils.make_smem_layout_epi(
            self.dtype_O, self.o_layout, self.epi_tile, num_stages_sO
        )"""
    new1 = """        self.dedicated_sO = self.dtype_V.width == 8
        self.overlap_sO_sV = not self.dedicated_sO
        if const_expr(self.overlap_sO_sV):
            num_stages_sO = self.num_stages_V
        else:
            num_stages_sO = self.num_hdimv_splits
        sO_layout = sm100_utils.make_smem_layout_epi(
            self.dtype_O, self.o_layout, self.epi_tile, num_stages_sO
        )
        self.sO_layout_dedicated = sO_layout"""
    assert old1 in txt
    txt = txt.replace(old1, new1, 1)

    old2 = """            sP: sP_struct"""
    new2 = """            sP: sP_struct
            sO_ded: sO_ded_struct"""
    assert old2 in txt
    txt = txt.replace(old2, new2, 1)

    old3 = """        sStats_struct = cute.struct.MemRange[Float32, cute.cosize(self.sStats_layout)]"""
    new3 = """        sO_ded_struct = smem_struct_align(self.dtype_O, self.sO_layout_dedicated, not self.dedicated_sO)
        sStats_struct = cute.struct.MemRange[Float32, cute.cosize(self.sStats_layout)]"""
    assert old3 in txt
    txt = txt.replace(old3, new3, 1)

    old4 = """        if const_expr(self.overlap_sO_sV):
            sO_iterator = sV.iterator
            assert cute.cosize(sO_layout) <= cute.cosize(sV_layout_staged)
        else:
            sO_iterator = sQv.iterator
            assert cute.cosize(sO_layout) <= cute.cosize(sQv_layout_staged)
        sO = cute.make_tensor(
            cute.recast_ptr(sO_iterator, sO_layout.inner, self.dtype_O), sO_layout.outer
        )"""
    new4 = """        if const_expr(self.dedicated_sO):
            sO = storage.sO_ded.get_tensor(sO_layout.outer, swizzle=sO_layout.inner)
        else:
            if const_expr(self.overlap_sO_sV):
                sO_iterator = sV.iterator
                assert cute.cosize(sO_layout) <= cute.cosize(sV_layout_staged)
            else:
                sO_iterator = sQv.iterator
                assert cute.cosize(sO_layout) <= cute.cosize(sQv_layout_staged)
            sO = cute.make_tensor(
                cute.recast_ptr(sO_iterator, sO_layout.inner, self.dtype_O), sO_layout.outer
            )"""
    assert old4 in txt
    txt = txt.replace(old4, new4, 1)

    txt = txt.replace("and not self.overlap_sO_sV", "and not self.overlap_sO_sV and not self.dedicated_sO")

    # Thread device-side Q/K/V descales through softmax and output correction.
    old_call = """        mValue: Optional[cute.Tensor] = None,
        stream: cuda.CUstream = None,"""
    new_call = """        mValue: Optional[cute.Tensor] = None,
        mDescale: Optional[cute.Tensor] = None,
        stream: cuda.CUstream = None,"""
    assert old_call in txt
    txt = txt.replace(old_call, new_call, 1)

    old_launch = """            softmax_scale,
            softmax_scale_log2,
            topk_length_dynamic,"""
    new_launch = """            softmax_scale,
            softmax_scale_log2,
            mDescale,
            topk_length_dynamic,"""
    assert old_launch in txt
    txt = txt.replace(old_launch, new_launch, 1)

    old_ksig = """        softmax_scale: Float32,
        softmax_scale_log2: Float32,
        topk_length_dynamic: Optional[Int32],"""
    new_ksig = """        softmax_scale: Float32,
        softmax_scale_log2: Float32,
        mDescale: Optional[cute.Tensor],
        topk_length_dynamic: Optional[Int32],"""
    assert old_ksig in txt
    txt = txt.replace(old_ksig, new_ksig, 1)

    old_sm_call = """            self.softmax_loop(
                softmax_scale,
                softmax_scale_log2,"""
    new_sm_call = """            self.softmax_loop(
                softmax_scale,
                softmax_scale_log2,
                mDescale,"""
    assert old_sm_call in txt
    txt = txt.replace(old_sm_call, new_sm_call, 1)

    old_sm_sig = """    def softmax_loop(
        self,
        softmax_scale: Float32,
        softmax_scale_log2: Float32,"""
    new_sm_sig = """    def softmax_loop(
        self,
        softmax_scale: Float32,
        softmax_scale_log2: Float32,
        mDescale: Optional[cute.Tensor],"""
    assert old_sm_sig in txt
    txt = txt.replace(old_sm_sig, new_sm_sig, 1)

    old_sm_create = """            softmax = SoftmaxSm100.create(
                softmax_scale_log2,
                rescale_threshold=8.0
                if const_expr(self.dtype_Q.width == 16 and not self.separate_value)
                else 0.0,
                softmax_scale=softmax_scale,
            )"""
    new_sm_create = """            qk_descale = Float32(mDescale[0]) * Float32(mDescale[1]) if const_expr(mDescale is not None) else Float32(1.0)
            max_offset = 5 if const_expr(self.dtype_P.width == 8) else 0
            softmax = SoftmaxSm100.create(
                softmax_scale_log2 * qk_descale,
                rescale_threshold=3.5
                if const_expr(self.dtype_P.width == 8)
                else (8.0 if const_expr(self.dtype_Q.width == 16 and not self.separate_value) else 0.0),
                softmax_scale=softmax_scale * qk_descale,
                max_offset=max_offset,
            )"""
    assert old_sm_create in txt
    txt = txt.replace(old_sm_create, new_sm_create, 1)

    old_corr_call = """            self.correction_loop(
                softmax_scale_log2,
                mO,"""
    new_corr_call = """            self.correction_loop(
                softmax_scale_log2,
                mDescale,
                mO,"""
    assert old_corr_call in txt
    txt = txt.replace(old_corr_call, new_corr_call, 1)

    old_corr_sig = """    def correction_loop(
        self,
        softmax_scale_log2: Float32,
        mO: cute.Tensor,"""
    new_corr_sig = """    def correction_loop(
        self,
        softmax_scale_log2: Float32,
        mDescale: Optional[cute.Tensor],
        mO: cute.Tensor,"""
    assert old_corr_sig in txt
    txt = txt.replace(old_corr_sig, new_corr_sig, 1)

    old_scale = """            scale = cute.arch.rcp_approx(row_sum if not acc_O_mn_row_is_zero_or_nan else 1.0)"""
    new_scale = """            v_descale = Float32(mDescale[2]) if const_expr(mDescale is not None) else Float32(1.0)
            scale = cute.arch.rcp_approx(row_sum if not acc_O_mn_row_is_zero_or_nan else 1.0) * v_descale"""
    assert old_scale in txt
    txt = txt.replace(old_scale, new_scale, 1)

    dst_path.write_text(txt)
    spec = importlib.util.spec_from_file_location("_flash_fwd_mla_sm100_fp8_gen", dst_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FlashAttentionMLAForwardSm100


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
    MLAFp8 = load_patched_mla_fp8(output)
    objects = []
    device = "cuda:0"
    fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    ctx = FakeTensorMode() if compile_only else contextlib.nullcontext()
    with ctx:
        return _export_all_body(
            output, arch, cutlass, cute, cuda, torch, to_cute_tensor,
            MLAFp8, objects, device, fake_stream,
        )


def _export_all_body(
    output, arch, cutlass, cute, cuda, torch, to_cute_tensor,
    MLAFp8, objects, device, fake_stream,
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

        kernel = MLAFp8(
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

        kernel = MLAFp8(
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

    return objects


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=pathlib.Path)
    p.add_argument("--sglang-source", type=pathlib.Path, required=True,
                   help="Pinned SGLang checkout used to build the wide kernel")
    p.add_argument("--runtime-dir", type=pathlib.Path, required=True)
    p.add_argument("--ffi-root", type=pathlib.Path, required=True)
    p.add_argument("--cxx", default="g++")
    p.add_argument("--arch", choices=["sm_100a"], default="sm_100a")
    p.add_argument("--compile-only", action="store_true", help="Export using FakeTensorMode without a GPU")
    a = p.parse_args()

    if importlib.metadata.version("nvidia-cutlass-dsl") != "4.7.1":
        raise RuntimeError("The wide export is validated with CuTe DSL 4.7.1")
    kernel_sources = load_kernel_sources(a.sglang_source.resolve())
    objects = export_all(a.output, a.arch, compile_only=a.compile_only)
    bridge = pathlib.Path(__file__).with_name("bridge_gqa512.cpp")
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
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    libraries = [so_path, a.output / "libcute_dsl_runtime.so", a.output / "libtvm_ffi.so"]
    manifest = {
        "name": "InfinityGQA512",
        "native_abi_version": 1,
        "architecture": a.arch,
        "sglang_revision": SGLANG_REVISION,
        "source_sha256": {path.name: digest(path) for path in sorted(kernel_sources.glob("*.py"))},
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
        shutil.copy2(kernel_sources / name, notices / f"SGLang-FA4-{name}")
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
