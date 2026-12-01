cmake_minimum_required(VERSION 3.25)
project(infinity_torch LANGUAGES CXX)
if(NOT DEFINED ENV_VAR_BASE)
  if(DEFINED ENV{ENV_VAR_BASE})
    set(ENV_VAR_BASE "$ENV{ENV_VAR_BASE}")
  else()
    set(ENV_VAR_BASE "INFINITY")
  endif()
endif()
if(NOT ENV_VAR_BASE MATCHES "^[A-Z_][A-Z0-9_]*$")
  message(FATAL_ERROR "ENV_VAR_BASE must match [A-Z_][A-Z0-9_]*")
endif()
configure_file(env_config.h.in env_config.h @ONLY)
include_directories("${CMAKE_CURRENT_BINARY_DIR}")
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90;100;120" CACHE STRING
      "CUDA architectures for portable LibTorch kernel distributions")
endif()
# Torch probes architectures before our override below. Use the same targets
# here so a narrowed build also works with older CUDA toolkits, independently
# of the build host's GPU or an inherited TORCH_CUDA_ARCH_LIST.
set(TORCH_CUDA_ARCH_LIST "")
foreach(arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(arch MATCHES "^([0-9]+)([0-9])([a-z]?)(-real|-virtual)?$")
    set(infinity_arch_number "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
    if(infinity_arch_number LESS 80)
      message(FATAL_ERROR "LibTorch CUDA requires SM80 (Ampere) or newer; SM${infinity_arch_number} is unsupported")
    endif()
    set(torch_arch "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}${CMAKE_MATCH_3}")
    if(CMAKE_MATCH_4 STREQUAL "-virtual")
      string(APPEND torch_arch "+PTX")
    endif()
    list(APPEND TORCH_CUDA_ARCH_LIST "${torch_arch}")
  else()
    message(FATAL_ERROR "Use explicit CUDA architectures >=80; all/native targets can include unsupported pre-Ampere GPUs")
  endif()
endforeach()
list(REMOVE_DUPLICATES TORCH_CUDA_ARCH_LIST)
set(INFINITY_REQUESTED_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
find_package(Torch 2.14.1 EXACT REQUIRED)
# Torch appends its own gencode flags and disables CMake architecture selection.
# Honor the caller's architectures for our kernels, retaining other Torch flags.
if(TARGET torch_cuda AND INFINITY_REQUESTED_CUDA_ARCHITECTURES)
  torch_cuda_get_nvcc_gencode_flag(INFINITY_TORCH_ARCH_FLAGS)
  string(JOIN " " INFINITY_TORCH_ARCH_FLAGS_JOINED ${INFINITY_TORCH_ARCH_FLAGS})
  string(REPLACE " ${INFINITY_TORCH_ARCH_FLAGS_JOINED}" "" CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")
  set(CMAKE_CUDA_ARCHITECTURES "${INFINITY_REQUESTED_CUDA_ARCHITECTURES}")
endif()
add_library(infinity_torch SHARED bridge.cpp kernels/wide_gqa.cpp batching/radix.cpp helpers/fp8_linear.cpp helpers/dense_mlp.cpp helpers/mxfp8_linear.cpp helpers/nvfp4_linear.cpp helpers/modern_cpu_math.cpp models/decoder_models.cpp models/decision_models.cpp models/dense_models.cpp models/encoder_models.cpp models/gemma_models.cpp models/qwen3_vl_models.cpp models/mistral3_models.cpp models/qwen35_models.cpp batching/cuda_graph.cpp kernels/moe_kernels.cpp)
target_sources(infinity_torch PRIVATE kernels/block_paged.cpp)
# Keep separately rounded adapted CPU products and sums.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(helpers/modern_cpu_math.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
target_compile_features(infinity_torch PRIVATE cxx_std_20)
target_sources(infinity_torch PRIVATE batching/prefix_cache.cpp)
target_sources(infinity_torch PRIVATE models/ultravbert_models.cpp)
target_sources(infinity_torch PRIVATE batching/prefix_lookup.cpp)
target_sources(infinity_torch PRIVATE helpers/prefix_linear.cpp)
if(UNIX)
  target_sources(infinity_torch PRIVATE helpers/weight_reader.cpp vendor/fastsafetensors/nogds_reader.cpp)
  find_package(Threads REQUIRED)
  target_link_libraries(infinity_torch PRIVATE Threads::Threads)
endif()
target_sources(infinity_torch PRIVATE kernels/infinity_fa4.cpp kernels/flashinfer_gdn.cpp)
target_include_directories(infinity_torch PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
target_link_libraries(infinity_torch PRIVATE "${TORCH_LIBRARIES}")
set_target_properties(infinity_torch PROPERTIES INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib;$ORIGIN")
install(TARGETS infinity_torch LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
# Fork license adoption by Infinity Core Contributors; retain native component notices.
install(FILES ../../../LICENSE ../../../NOTICE ../../../LICENSING.md
  ../../../THIRD_PARTY_NOTICES.md DESTINATION share/licenses/infinity_torch)
install(DIRECTORY ../../../LICENSES/ DESTINATION share/licenses/infinity_torch/LICENSES)
install(FILES vendor/xxhash/LICENSE vendor/xxhash/provenance.json
  DESTINATION share/licenses/infinity_torch/xxhash)
install(FILES vendor/fastsafetensors/LICENSE vendor/fastsafetensors/provenance.json
  DESTINATION share/licenses/infinity_torch/fastsafetensors)

install(DIRECTORY vendor/transformers_pixtral DESTINATION share/licenses/infinity_torch)

# Custom packed operators use the same current CUDA stream as ATen.
if(TARGET torch_cuda)
  enable_language(CUDA)
  set(INFINITY_GDN_ROOT "$ENV{INFINITY_GDN_ROOT}" CACHE PATH "FlashInfer native GDN bundle")
  if(INFINITY_GDN_ROOT)
    get_filename_component(INFINITY_GDN_ROOT "${INFINITY_GDN_ROOT}" ABSOLUTE)
    file(READ "${INFINITY_GDN_ROOT}/manifest.json" gdn_manifest)
    string(JSON gdn_abi GET "${gdn_manifest}" abi_version)
    if(NOT gdn_abi EQUAL 2)
      message(FATAL_ERROR "FlashInfer GDN bundle requires native ABI 2")
    endif()
    foreach(library libinfinitygdn.so libcute_dsl_runtime.so libtvm_ffi.so)
      string(JSON gdn_hash GET "${gdn_manifest}" libraries "${library}")
      file(SHA256 "${INFINITY_GDN_ROOT}/${library}" gdn_actual_hash)
      if(NOT gdn_hash STREQUAL gdn_actual_hash)
        message(FATAL_ERROR "FlashInfer GDN library differs from its manifest: ${library}")
      endif()
      install(FILES "${INFINITY_GDN_ROOT}/${library}" DESTINATION lib)
    endforeach()
    target_link_libraries(infinity_torch PRIVATE "${INFINITY_GDN_ROOT}/libinfinitygdn.so")
    target_compile_definitions(infinity_torch PRIVATE INFINITY_FLASHINFER_GDN)
    install(FILES "${INFINITY_GDN_ROOT}/manifest.json" "${INFINITY_GDN_ROOT}/provenance.json" DESTINATION share/licenses/infinity_torch/infinity_gdn)
    install(DIRECTORY "${INFINITY_GDN_ROOT}/licenses/" DESTINATION share/licenses/infinity_torch/infinity_gdn)
  endif()
  set(INFINITY_GQA512_ROOT "$ENV{INFINITY_GQA512_ROOT}" CACHE PATH "Optional SM100 wide GQA bundle")
  if(INFINITY_GQA512_ROOT)
    file(READ "${INFINITY_GQA512_ROOT}/manifest.json" gqa512_manifest)
    string(JSON gqa512_name GET "${gqa512_manifest}" name)
    string(JSON gqa512_abi GET "${gqa512_manifest}" native_abi_version)
    string(JSON gqa512_arch GET "${gqa512_manifest}" architecture)
    if(NOT gqa512_name STREQUAL "InfinityGQA512" OR NOT gqa512_abi EQUAL 1 OR
       NOT gqa512_arch STREQUAL "sm_100a")
      message(FATAL_ERROR "Unsupported InfinityGQA512 bundle")
    endif()
    foreach(library libgqa512_sm100.so libcute_dsl_runtime.so libtvm_ffi.so)
      string(JSON gqa512_hash GET "${gqa512_manifest}" libraries "${library}")
      file(SHA256 "${INFINITY_GQA512_ROOT}/${library}" actual_hash)
      if(NOT gqa512_hash STREQUAL actual_hash)
        message(FATAL_ERROR "InfinityGQA512 library differs from its manifest: ${library}")
      endif()
      install(FILES "${INFINITY_GQA512_ROOT}/${library}" DESTINATION lib/gqa512)
    endforeach()
    install(FILES "${INFINITY_GQA512_ROOT}/manifest.json" DESTINATION lib/gqa512)
    install(DIRECTORY "${INFINITY_GQA512_ROOT}/licenses/"
      DESTINATION share/licenses/infinity_torch/infinity_gqa512)
    install(FILES vendor/infinity_fa4/LICENSE-MIT
      DESTINATION share/licenses/infinity_torch/infinity_gqa512)
  endif()
  set(INFINITY_FA4_ROOT "$ENV{INFINITY_FA4_ROOT}" CACHE PATH "InfinityFA4 per-architecture native bundles")
  if(INFINITY_FA4_ROOT)
    get_filename_component(INFINITY_FA4_ROOT "${INFINITY_FA4_ROOT}" ABSOLUTE)
    set(fa4_architectures "")
    set(fa4_extended_gqa_architectures "")
    foreach(arch IN LISTS INFINITY_REQUESTED_CUDA_ARCHITECTURES)
      string(REGEX MATCH "^[0-9]+" fa4_sm "${arch}")
      list(APPEND fa4_architectures "${fa4_sm}")
      set(fa4_bundle "${INFINITY_FA4_ROOT}/sm_${fa4_sm}")
      if(NOT EXISTS "${fa4_bundle}/manifest.json" OR NOT EXISTS "${fa4_bundle}/libinfinityfa4.so")
        message(FATAL_ERROR "Missing InfinityFA4 bundle for SM${fa4_sm}: ${fa4_bundle}")
      endif()
      file(READ "${fa4_bundle}/manifest.json" fa4_manifest)
      string(JSON fa4_arch GET "${fa4_manifest}" architecture)
      string(JSON fa4_name GET "${fa4_manifest}" name)
      string(JSON fa4_abi GET "${fa4_manifest}" native_abi_version)
      string(JSON fa4_export_abi ERROR_VARIABLE fa4_export_error GET "${fa4_manifest}" abi_version)
      if(NOT fa4_export_error AND fa4_export_abi GREATER_EQUAL 5)
        list(APPEND fa4_extended_gqa_architectures "${fa4_sm}")
      endif()
      string(FIND "${fa4_manifest}" "fa4_qwen35_bf16" fa4_qwen35_export)
      if(fa4_qwen35_export GREATER_EQUAL 0)
        list(APPEND fa4_qwen35_architectures "${fa4_sm}")
      endif()
      if(NOT fa4_name STREQUAL "InfinityFA4" OR NOT fa4_abi EQUAL 1)
        message(FATAL_ERROR "Unsupported InfinityFA4 bundle ABI: ${fa4_bundle}")
      endif()
      if(NOT fa4_arch MATCHES "^sm_${fa4_sm}a?$")
        message(FATAL_ERROR "InfinityFA4 manifest architecture does not match SM${fa4_sm}")
      endif()
      foreach(library libinfinityfa4.so libcute_dsl_runtime.so libtvm_ffi.so)
        string(JSON fa4_hash GET "${fa4_manifest}" libraries "${library}")
        file(SHA256 "${fa4_bundle}/${library}" fa4_actual_hash)
        if(NOT fa4_hash STREQUAL fa4_actual_hash)
          message(FATAL_ERROR "InfinityFA4 library differs from its manifest: ${fa4_bundle}/${library}")
        endif()
        install(FILES "${fa4_bundle}/${library}" DESTINATION "lib/infinityfa4/sm_${fa4_sm}")
      endforeach()
      install(FILES "${fa4_bundle}/manifest.json" DESTINATION "lib/infinityfa4/sm_${fa4_sm}")
      install(DIRECTORY "${fa4_bundle}/licenses/"
        DESTINATION "share/licenses/infinity_torch/infinity_fa4/sm_${fa4_sm}")
    endforeach()
    list(REMOVE_DUPLICATES fa4_architectures)
    list(JOIN fa4_architectures "," fa4_architecture_list)
    set_property(SOURCE kernels/infinity_fa4.cpp APPEND PROPERTY COMPILE_DEFINITIONS
      "INFINITY_FA4_ARCHITECTURES=${fa4_architecture_list}")
    target_compile_definitions(infinity_torch PRIVATE INFINITY_FA4_ROOT="${INFINITY_FA4_ROOT}")
    install(FILES vendor/infinity_fa4/LICENSE-MIT vendor/infinity_fa4/LICENSE-UPSTREAM
      vendor/infinity_fa4/AUTHORS
      vendor/infinity_fa4/provenance.json DESTINATION share/licenses/infinity_torch/infinity_fa4)
  endif()
  target_sources(infinity_torch PRIVATE kernels/transformers_norm.cu)
  target_link_libraries(infinity_torch PRIVATE ${CMAKE_DL_LIBS})
  set_source_files_properties(kernels/transformers_norm.cu PROPERTIES
    COMPILE_OPTIONS "--fmad=false;--prec-div=true;--prec-sqrt=true")
  target_sources(infinity_torch PRIVATE kernels/fp8_fusions.cu kernels/mxfp8_fusions.cu)
  set_source_files_properties(kernels/fp8_fusions.cu kernels/mxfp8_fusions.cu kernels/nvfp4_quant.cu PROPERTIES
    COMPILE_OPTIONS "--prec-div=true;--prec-sqrt=true")
  target_sources(infinity_torch PRIVATE kernels/laya_features.cu kernels/qwen35_chunk.cu)
  install(DIRECTORY vendor/transformers_gdn DESTINATION share/licenses/infinity_torch)
  set_source_files_properties(kernels/laya_features.cu PROPERTIES COMPILE_OPTIONS "--fmad=false;--prec-div=true;--prec-sqrt=true")
  # The exact router keeps F32 subnormals; RMS kernels retain their old flags.
  target_sources(infinity_torch PRIVATE kernels/decoder_half_moe.cu)
  set_source_files_properties(kernels/decoder_half_moe.cu PROPERTIES
    COMPILE_OPTIONS "--ftz=false;--prec-div=true;--prec-sqrt=true;--expt-relaxed-constexpr")
  target_sources(infinity_torch PRIVATE kernels/gemma_score.cu)
  target_sources(infinity_torch PRIVATE kernels/prefix_state_copy.cu)
  target_sources(infinity_torch PRIVATE kernels/prefix_input.cu)
  set_source_files_properties(kernels/gemma_score.cu PROPERTIES
    COMPILE_OPTIONS "--fmad=false;--prec-div=true;--prec-sqrt=true;--expt-relaxed-constexpr")
  target_sources(infinity_torch PRIVATE kernels/radix_qkv.cu kernels/qwen35_vision.cu kernels/qwen35_reference.cu kernels/qwen35_recurrent.cu kernels/qwen35_kernels.cu kernels/fast_kernels.cu kernels/fp8_quant.cu kernels/encoder_activation.cu kernels/encoder_bias.cu kernels/encoder_norm.cu kernels/distil_embedding.cu kernels/decoder_norm.cu kernels/decoder_packed_readout.cu kernels/packed_pool.cu
    kernels/torch_flash_alibi64.cpp kernels/torch_flash_alibi64.cu
    kernels/torch_flash_fma.cpp kernels/torch_flash_fma_32.cu kernels/torch_flash_fma_64.cu kernels/torch_flash_fma_72.cu kernels/torch_flash_fma_128.cu kernels/torch_flash_fma_256.cu kernels/torch_flash_fma_512.cu kernels/torch_flash_unfused.cu)
  # Match independently verified core LayerNorm/softmax: default FMA and
  # precise exp/division, without --use_fast_math.
  set_source_files_properties(kernels/qwen35_vision.cu PROPERTIES COMPILE_OPTIONS "--fmad=true;--prec-div=true;--prec-sqrt=true")
  install(FILES vendor/qwen35_vision/LICENSE-APACHE vendor/qwen35_vision/LICENSE-MIT
    vendor/qwen35_vision/PROVENANCE.md DESTINATION share/licenses/infinity_torch/qwen35_vision)
  set_source_files_properties(kernels/qwen35_reference.cu PROPERTIES COMPILE_OPTIONS "--fmad=false;--expt-relaxed-constexpr")
  target_sources(infinity_torch PRIVATE kernels/torch_flash_exact32.cpp kernels/torch_flash_exact32.cu)
  set_source_files_properties(kernels/torch_flash_exact32.cu PROPERTIES
    COMPILE_OPTIONS "--use_fast_math;--expt-relaxed-constexpr;--expt-extended-lambda"
    COMPILE_DEFINITIONS "FLASHATTENTION_DISABLE_DROPOUT;FLASHATTENTION_DISABLE_BACKWARD;FLASHATTENTION_DISABLE_ALIBI;FLASHATTENTION_DISABLE_SOFTCAP;FLASHATTENTION_DISABLE_UNEVEN_K")
  set_source_files_properties(kernels/encoder_norm.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math;--expt-relaxed-constexpr")
  set_source_files_properties(kernels/distil_embedding.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math;--default-stream=per-thread;--expt-relaxed-constexpr;--expt-extended-lambda")
  set_source_files_properties(kernels/encoder_activation.cu PROPERTIES COMPILE_OPTIONS "--expt-relaxed-constexpr")
  set_source_files_properties(kernels/decoder_norm.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math;--expt-relaxed-constexpr")
  # Exact Torch-pinned Flash forward source, with private kernel symbols and
  # fused softmax arithmetic. This operates on actual packed tokens.
  set_source_files_properties(kernels/torch_flash_fma_64.cu kernels/torch_flash_fma_128.cu kernels/torch_flash_fma_256.cu kernels/torch_flash_fma_512.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math;--expt-relaxed-constexpr;--expt-extended-lambda"
    COMPILE_DEFINITIONS "FLASHATTENTION_DISABLE_DROPOUT;FLASHATTENTION_DISABLE_BACKWARD;FLASHATTENTION_DISABLE_ALIBI;FLASHATTENTION_DISABLE_SOFTCAP;FLASHATTENTION_DISABLE_UNEVEN_K")
  # Keep Torch's default UNFUSE_FMA softmax in a distinct namespace for head64/128
  # prefix suffixes. The existing fused specializations keep their arithmetic.
  set_source_files_properties(kernels/torch_flash_unfused.cu PROPERTIES
    COMPILE_OPTIONS "--use_fast_math;--expt-relaxed-constexpr;--expt-extended-lambda"
    COMPILE_DEFINITIONS "UNFUSE_FMA;FLASHATTENTION_DISABLE_DROPOUT;FLASHATTENTION_DISABLE_BACKWARD;FLASHATTENTION_DISABLE_ALIBI;FLASHATTENTION_DISABLE_SOFTCAP;FLASHATTENTION_DISABLE_UNEVEN_K")
  # Head72 uses internal traits96 with true-dimension bounds; uneven-K masking
  # must remain enabled rather than exposing synthetic head columns.
  set_source_files_properties(kernels/torch_flash_fma_72.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math;--expt-relaxed-constexpr;--expt-extended-lambda"
    COMPILE_DEFINITIONS "FLASHATTENTION_DISABLE_DROPOUT;FLASHATTENTION_DISABLE_BACKWARD;FLASHATTENTION_DISABLE_ALIBI;FLASHATTENTION_DISABLE_SOFTCAP")
  # Scope ALiBi to existing head32 and private JinaCode head64 specializations.
  set_source_files_properties(kernels/torch_flash_fma_32.cu kernels/torch_flash_alibi64.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math;--expt-relaxed-constexpr;--expt-extended-lambda"
    COMPILE_DEFINITIONS "FLASHATTENTION_DISABLE_DROPOUT;FLASHATTENTION_DISABLE_BACKWARD;FLASHATTENTION_DISABLE_SOFTCAP;FLASHATTENTION_DISABLE_UNEVEN_K")
  install(FILES vendor/pytorch_cublaslt/LICENSE vendor/pytorch_cublaslt/PROVENANCE.md
    DESTINATION share/licenses/infinity_torch/pytorch_cublaslt)
  install(FILES vendor/torch_flash_attention/LICENSE vendor/torch_flash_attention/AUTHORS
    vendor/torch_flash_attention/provenance.json DESTINATION share/licenses/infinity_torch/torch_flash_attention)
  install(FILES vendor/candle_kernels/layer_norm/LICENSE
    DESTINATION share/licenses/infinity_torch/candle-layer-norm)
  install(FILES vendor/candle_kernels/kernels/LICENSE.candle-MIT
    DESTINATION share/licenses/infinity_torch/candle-kernels)
  install(FILES vendor/candle_kernels/LICENSE.cublaslt-MIT
    DESTINATION share/licenses/infinity_torch/candle-cublaslt)
  target_include_directories(infinity_torch PRIVATE vendor/candle_kernels/layer_norm)
  find_package(CUDAToolkit REQUIRED)
  target_link_directories(infinity_torch PRIVATE "${CUDAToolkit_LIBRARY_DIR}")
  target_compile_definitions(infinity_torch PRIVATE INFINITY_TORCH_CUDA_KERNELS)
  set_target_properties(infinity_torch PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  target_link_libraries(infinity_torch PRIVATE torch_cuda c10_cuda CUDA::cublasLt CUDA::cudart)
  # FP4 short-type conversion is family-specific on Blackwell/Thor (10.x/12.x),
  # not on Hopper. CUDA 12.9+ understands the -f targets. Do not emit a generic
  # sm_100/sm_120 SASS image alongside the family image: the driver could prefer
  # the generic exact-major cubin and silently use the software FP4 fallback.
  # Keep family SASS plus generic-major PTX forward fallback; older non-family
  # targets keep generic SASS. Preserve explicit -real/-virtual suffixes.
  set(INFINITY_NVFP4_ARCHITECTURES "")
  set(INFINITY_NVFP4_HAS_FAMILY_TARGETS FALSE)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
    set(INFINITY_NVFP4_HAS_FAMILY_TARGETS TRUE)
  endif()
  foreach(arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    set(arch_base "${arch}")
    set(arch_suffix "")
    if(arch MATCHES "^(.+)-(real|virtual)$")
      set(arch_base "${CMAKE_MATCH_1}")
      set(arch_suffix "${CMAKE_MATCH_2}")
    endif()
    if(INFINITY_NVFP4_HAS_FAMILY_TARGETS AND arch_base MATCHES "^(100|103|110|120|121)$")
      if(NOT arch_suffix STREQUAL "real")
        list(APPEND INFINITY_NVFP4_ARCHITECTURES "${arch_base}-virtual")
      endif()
      if(NOT arch_suffix STREQUAL "virtual")
        list(APPEND INFINITY_NVFP4_ARCHITECTURES "${arch_base}f-real")
      endif()
    elseif(arch_suffix)
      list(APPEND INFINITY_NVFP4_ARCHITECTURES "${arch_base}-${arch_suffix}")
    else()
      list(APPEND INFINITY_NVFP4_ARCHITECTURES "${arch_base}-real")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES INFINITY_NVFP4_ARCHITECTURES)
  message(STATUS "NVFP4 quantizer CUDA architectures: ${INFINITY_NVFP4_ARCHITECTURES} (family targets: ${INFINITY_NVFP4_HAS_FAMILY_TARGETS})")
  add_library(infinity_nvfp4_quant OBJECT kernels/nvfp4_quant.cu)
  set_target_properties(infinity_nvfp4_quant PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${INFINITY_NVFP4_ARCHITECTURES}")
  target_include_directories(infinity_nvfp4_quant PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}"
    "${TORCH_INSTALL_PREFIX}/include"
    "${TORCH_INSTALL_PREFIX}/include/torch/csrc/api/include"
    ${CUDAToolkit_INCLUDE_DIRS})
  target_compile_definitions(infinity_nvfp4_quant PRIVATE INFINITY_TORCH_CUDA_KERNELS)
  target_compile_options(infinity_nvfp4_quant PRIVATE -DNDEBUG)
  target_sources(infinity_torch PRIVATE $<TARGET_OBJECTS:infinity_nvfp4_quant>)
  # Same pinned CUTLASS revision as Candle. Reuse its local checkout when
  # available; CUTLASS_ROOT supports offline native builds elsewhere.
  set(CUTLASS_ROOT "$ENV{CUTLASS_ROOT}" CACHE PATH "Pinned CUTLASS source root")
  if(NOT CUTLASS_ROOT AND EXISTS "$ENV{HOME}/.cudaforge/git/checkouts/cutlass-e406c186f510a150/include/cutlass/cutlass.h")
    set(CUTLASS_ROOT "$ENV{HOME}/.cudaforge/git/checkouts/cutlass-e406c186f510a150")
  endif()
  if(NOT CUTLASS_ROOT)
    include(FetchContent)
    FetchContent_Declare(infinity_cutlass URL https://github.com/NVIDIA/cutlass/archive/e406c186f510a15091cce01f782020ceb7ba8eb5.tar.gz)
    FetchContent_GetProperties(infinity_cutlass)
    if(NOT infinity_cutlass_POPULATED)
      FetchContent_Populate(infinity_cutlass)
    endif()
    set(CUTLASS_ROOT "${infinity_cutlass_SOURCE_DIR}")
  endif()
  target_sources(infinity_torch PRIVATE kernels/moe_portable.cu)
  target_sources(infinity_torch PRIVATE kernels/nomic_moe.cpp kernels/nomic_moe.cu)
  set_source_files_properties(kernels/nomic_moe.cu PROPERTIES COMPILE_OPTIONS "--expt-relaxed-constexpr")
  target_include_directories(infinity_torch PRIVATE "${CUTLASS_ROOT}/include" "${CUTLASS_ROOT}/tools/util/include")
  target_compile_definitions(infinity_torch PRIVATE INFINITY_TORCH_MOE_KERNELS)
  install(FILES vendor/candle_kernels/moe/LICENSE.cutlass
    DESTINATION share/licenses/infinity_torch)
  set_source_files_properties(kernels/moe_portable.cu PROPERTIES COMPILE_OPTIONS "--expt-relaxed-constexpr")
  if("90" IN_LIST INFINITY_REQUESTED_CUDA_ARCHITECTURES OR "90a" IN_LIST INFINITY_REQUESTED_CUDA_ARCHITECTURES OR CMAKE_CUDA_FLAGS MATCHES "compute_90[, ]")
    add_library(infinity_moe_hopper OBJECT kernels/moe_hopper.cu)
    set_target_properties(infinity_moe_hopper PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 20 CUDA_ARCHITECTURES 90a)
    target_include_directories(infinity_moe_hopper PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CUTLASS_ROOT}/include" "${CUTLASS_ROOT}/tools/util/include")
    target_compile_options(infinity_moe_hopper PRIVATE --expt-relaxed-constexpr -DNDEBUG)
    target_sources(infinity_torch PRIVATE $<TARGET_OBJECTS:infinity_moe_hopper>)
    target_compile_definitions(infinity_torch PRIVATE INFINITY_TORCH_MOE_HOPPER)
    set(FLASHINFER_ROOT "$ENV{FLASHINFER_ROOT}" CACHE PATH "FlashInfer 0.6.13 source root")
    if(NOT FLASHINFER_ROOT)
      include(FetchContent)
      FetchContent_Declare(infinity_flashinfer URL https://github.com/flashinfer-ai/flashinfer/archive/57ba7eeb7ea3003a2d6ad5d9a057c4f952709bac.tar.gz)
      FetchContent_GetProperties(infinity_flashinfer)
      if(NOT infinity_flashinfer_POPULATED)
        FetchContent_Populate(infinity_flashinfer)
      endif()
      set(FLASHINFER_ROOT "${infinity_flashinfer_SOURCE_DIR}")
    endif()
    # FlashInfer 0.6.13 caches initialization process-wide, but CUDA's shared-memory
    # opt-in belongs to the current device/context. Reapply it on every initialization.
    set(gdn_device_header "flashinfer/flat/hopper/device/device_universal.hpp")
    file(READ "${FLASHINFER_ROOT}/include/${gdn_device_header}" gdn_device_source)
    foreach(cached_call "if (is_initialized()) return Status::kSuccess;" "is_initialized(true);")
      string(FIND "${gdn_device_source}" "${cached_call}" cached_call_position)
      if(cached_call_position EQUAL -1)
        message(FATAL_ERROR "FlashInfer initialization patch no longer matches; review the device/context fix")
      endif()
      string(REPLACE "${cached_call}" "" gdn_device_source "${gdn_device_source}")
    endforeach()
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gdn_include/${gdn_device_header}" "// Modified by Infinity: initialize shared-memory opt-in for every CUDA device/context.\n${gdn_device_source}")
    add_library(infinity_gdn_hopper OBJECT kernels/qwen35_prefill.cu)
    set_target_properties(infinity_gdn_hopper PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 20 CUDA_ARCHITECTURES 90a)
    target_include_directories(infinity_gdn_hopper PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/gdn_include" "${CMAKE_CURRENT_SOURCE_DIR}" "${CUTLASS_ROOT}/include" "${CUTLASS_ROOT}/tools/util/include" "${FLASHINFER_ROOT}/include")
    target_link_libraries(infinity_gdn_hopper PRIVATE "${TORCH_LIBRARIES}")
    target_compile_options(infinity_gdn_hopper PRIVATE --expt-relaxed-constexpr --use_fast_math)
    target_compile_definitions(infinity_gdn_hopper PRIVATE FLAT_SM90A_ENABLED CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED)
    target_sources(infinity_torch PRIVATE $<TARGET_OBJECTS:infinity_gdn_hopper>)
    target_compile_definitions(infinity_torch PRIVATE INFINITY_TORCH_GDN_HOPPER)
    install(FILES "${FLASHINFER_ROOT}/LICENSE" "${FLASHINFER_ROOT}/NOTICE" DESTINATION share/licenses/infinity_torch/flashinfer)
    install(DIRECTORY "${FLASHINFER_ROOT}/licenses/" DESTINATION share/licenses/infinity_torch/flashinfer/licenses)

  endif()
  set(INFINITY_MOE_REQUESTED_ARCHITECTURES "")
  foreach(arch IN LISTS INFINITY_REQUESTED_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-(real|virtual)$" "" arch_base "${arch}")
    list(APPEND INFINITY_MOE_REQUESTED_ARCHITECTURES "${arch_base}")
  endforeach()
  list(REMOVE_DUPLICATES INFINITY_MOE_REQUESTED_ARCHITECTURES)
  set(INFINITY_MOE_SM100_REQUESTED OFF)
  foreach(arch IN LISTS INFINITY_MOE_REQUESTED_ARCHITECTURES)
    if(arch MATCHES "^10[03][af]?$")
      set(INFINITY_MOE_SM100_REQUESTED ON)
    endif()
  endforeach()
  if(INFINITY_MOE_SM100_REQUESTED OR
     CMAKE_CUDA_FLAGS MATCHES "compute_10[03][,a-f]?")
    # SM100/SM103 datacenter family. The pinned CUTLASS 4.5 config lists
    # 100f/103f as supported from CUDA 12.9, matching the NVFP4 family policy;
    # prefer the family target so one image serves both. Older toolkits fall
    # back to the SM100 architecture target. This object always emits real
    # family SASS, including for virtual-only architecture requests.
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
      set(INFINITY_MOE_SM100_ARCHITECTURES "100f-real")
      set(INFINITY_MOE_SM100_FAMILY ON)
    else()
      set(INFINITY_MOE_SM100_ARCHITECTURES "100a")
      set(INFINITY_MOE_SM100_FAMILY OFF)
    endif()
    add_library(infinity_moe_sm100 OBJECT kernels/moe_sm100_down.cu)
    set_target_properties(infinity_moe_sm100 PROPERTIES
      POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 20
      CUDA_ARCHITECTURES "${INFINITY_MOE_SM100_ARCHITECTURES}")
    target_include_directories(infinity_moe_sm100 PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}" "${CUTLASS_ROOT}/include" "${CUTLASS_ROOT}/tools/util/include")
    target_compile_options(infinity_moe_sm100 PRIVATE --expt-relaxed-constexpr -DNDEBUG)
    target_sources(infinity_torch PRIVATE $<TARGET_OBJECTS:infinity_moe_sm100>)
    target_compile_definitions(infinity_moe_sm100 PRIVATE INFINITY_TORCH_MOE_SM100)
    target_compile_definitions(infinity_torch PRIVATE INFINITY_TORCH_MOE_SM100)
    if(INFINITY_MOE_SM100_FAMILY)
      target_compile_definitions(infinity_moe_sm100 PRIVATE INFINITY_TORCH_MOE_SM100_FAMILY)
      target_compile_definitions(infinity_torch PRIVATE INFINITY_TORCH_MOE_SM100_FAMILY)
    endif()
    # Routed FP8 expert GEMMs use the same SM100 family policy and CUTLASS 4.5
    # pointer-array schedule as the proven SM100 down projection above. The
    # helper is the only ATen-facing user, so non-SM100 builds do not link it.
    add_library(infinity_moe_fp8_grouped_sm100 OBJECT kernels/gemma_moe_fp8_grouped_sm100.cu)
    set_target_properties(infinity_moe_fp8_grouped_sm100 PROPERTIES
      POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 20
      CUDA_ARCHITECTURES "${INFINITY_MOE_SM100_ARCHITECTURES}")
    target_include_directories(infinity_moe_fp8_grouped_sm100 PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}" "${CUTLASS_ROOT}/include" "${CUTLASS_ROOT}/tools/util/include")
    target_compile_options(infinity_moe_fp8_grouped_sm100 PRIVATE --expt-relaxed-constexpr -DNDEBUG)
    target_compile_definitions(infinity_moe_fp8_grouped_sm100 PRIVATE
      INFINITY_MOE_FP8_GROUPED_SM100)
    if(INFINITY_MOE_SM100_FAMILY)
      target_compile_definitions(infinity_moe_fp8_grouped_sm100 PRIVATE
        INFINITY_MOE_FP8_GROUPED_SM100_FAMILY)
    endif()
    target_sources(infinity_torch PRIVATE
      $<TARGET_OBJECTS:infinity_moe_fp8_grouped_sm100>
      kernels/moe_fp8.cu)
    target_compile_definitions(infinity_torch PRIVATE INFINITY_TORCH_MOE_FP8)
    set(INFINITY_MOE_FP8_ENABLED ON)
    # Native MXFP8 routed experts. The provider keeps FP32 down output so the
    # original weighted combine is unchanged, avoiding Torch grouped MX's
    # BF16-only down result.
    add_library(infinity_moe_mxfp8_grouped_sm100 OBJECT
      kernels/gemma_moe_mxfp8_grouped_sm100.cu)
    set_target_properties(infinity_moe_mxfp8_grouped_sm100 PROPERTIES
      POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 20
      CUDA_ARCHITECTURES "${INFINITY_MOE_SM100_ARCHITECTURES}")
    target_include_directories(infinity_moe_mxfp8_grouped_sm100 PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}" "${CUTLASS_ROOT}/include" "${CUTLASS_ROOT}/tools/util/include")
    target_compile_options(infinity_moe_mxfp8_grouped_sm100 PRIVATE
      --expt-relaxed-constexpr -DNDEBUG)
    target_compile_definitions(infinity_moe_mxfp8_grouped_sm100 PRIVATE
      INFINITY_MOE_MXFP8_GROUPED_SM100)
    if(INFINITY_MOE_SM100_FAMILY)
      target_compile_definitions(infinity_moe_mxfp8_grouped_sm100 PRIVATE
        INFINITY_MOE_MXFP8_GROUPED_SM100_FAMILY)
    endif()
    target_sources(infinity_torch PRIVATE
      $<TARGET_OBJECTS:infinity_moe_mxfp8_grouped_sm100>
      kernels/moe_mxfp8.cu)
    target_compile_definitions(infinity_torch PRIVATE INFINITY_TORCH_MOE_MXFP8)
    set(INFINITY_MOE_MXFP8_ENABLED ON)
  endif()
endif()

option(INFINITY_BUILD_NATIVE_TESTS "Build native packed model regression tests" OFF)
option(INFINITY_RUN_CUDA_TESTS "Register native tests requiring a CUDA GPU" OFF)
if(INFINITY_BUILD_NATIVE_TESTS)
  enable_testing()
  if(UNIX)
    add_executable(nogds_reader_test tests/nogds_reader_test.cpp vendor/fastsafetensors/nogds_reader.cpp)
    target_include_directories(nogds_reader_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_features(nogds_reader_test PRIVATE cxx_std_20)
    target_link_libraries(nogds_reader_test PRIVATE Threads::Threads)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      target_compile_definitions(nogds_reader_test PRIVATE INFINITY_TEST_PREAD_WRAPPER)
      target_link_options(nogds_reader_test PRIVATE "-Wl,--wrap=pread")
    endif()
    add_test(NAME nogds_reader_cpu COMMAND nogds_reader_test)
    add_executable(weight_reader_test tests/weight_reader_test.cpp)
    target_compile_features(weight_reader_test PRIVATE cxx_std_20)
    target_link_libraries(weight_reader_test PRIVATE infinity_torch "${TORCH_LIBRARIES}")
    add_test(NAME weight_reader_cpu COMMAND weight_reader_test)
    if(TARGET torch_cuda AND INFINITY_RUN_CUDA_TESTS)
      add_test(NAME weight_reader_cuda COMMAND weight_reader_test --cuda)
    endif()
  endif()
  foreach(test radix block_prefix prefix_lookup decoder_models decision_models dense_models dense_mlp encoder_models gemma_models qwen35_models qwen3_vl_models)
    add_executable(${test}_test tests/${test}_test.cpp)
    target_compile_features(${test}_test PRIVATE cxx_std_20)
    target_link_libraries(${test}_test PRIVATE infinity_torch "${TORCH_LIBRARIES}")
    add_test(NAME ${test}_cpu COMMAND ${test}_test)
  endforeach()
  if(TARGET torch_cuda)
    target_compile_definitions(dense_mlp_test PRIVATE INFINITY_TORCH_CUDA_KERNELS)
    # Match the private cache header layout even when CUDA test registration is
    # disabled: CPU fixtures can still link against a CUDA-enabled library.
    target_compile_definitions(gemma_models_test PRIVATE INFINITY_TORCH_CUDA_KERNELS)
    target_compile_definitions(decoder_models_test PRIVATE INFINITY_TORCH_CUDA_KERNELS)
    target_link_libraries(decoder_models_test PRIVATE CUDA::cudart CUDA::cublasLt)
    target_compile_definitions(qwen3_vl_models_test PRIVATE INFINITY_TORCH_CUDA_KERNELS)
    target_compile_definitions(qwen35_models_test PRIVATE INFINITY_TORCH_CUDA_KERNELS)
  endif()
  if(TARGET torch_cuda AND INFINITY_RUN_CUDA_TESTS)
    if(TARGET infinity_gdn_hopper OR INFINITY_GDN_ROOT)
      add_executable(qwen35_prefill_test tests/qwen35_prefill_test.cpp)
      if(TARGET infinity_gdn_hopper)
        target_compile_definitions(qwen35_prefill_test PRIVATE INFINITY_TORCH_GDN_HOPPER)
      endif()
      target_compile_features(qwen35_prefill_test PRIVATE cxx_std_20)
      target_link_libraries(qwen35_prefill_test PRIVATE infinity_torch "${TORCH_LIBRARIES}" CUDA::cudart)
      add_test(NAME qwen35_prefill_cuda COMMAND qwen35_prefill_test)
      set_tests_properties(qwen35_prefill_cuda PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    if(INFINITY_FA4_ROOT)
      add_executable(infinity_fa4_test tests/infinity_fa4_test.cpp)
      target_compile_features(infinity_fa4_test PRIVATE cxx_std_20)
      target_link_libraries(infinity_fa4_test PRIVATE infinity_torch "${TORCH_LIBRARIES}" CUDA::cudart)
      add_test(NAME infinity_fa4_cuda COMMAND infinity_fa4_test)
      add_test(NAME infinity_fa4_disabled COMMAND infinity_fa4_test --disabled)
      add_test(NAME infinity_fa4_extended_gqa COMMAND infinity_fa4_test --extended-gqa
        ${fa4_extended_gqa_architectures})
      add_test(NAME infinity_fa4_qwen35 COMMAND infinity_fa4_test --qwen35
        ${fa4_qwen35_architectures})
      set_tests_properties(infinity_fa4_disabled PROPERTIES
        ENVIRONMENT "${ENV_VAR_BASE}_TORCH_FA4=0")
    endif()
    foreach(test output bert_private_flash qwen35_reference qwen35_chunk fp8_linear decoder_fp8 mxfp8_linear nvfp4_mlp fast_kernels encoder_activation encoder_norm decoder_norm cuda_graph gemma_vision_kernels gemma_rotary packed_pool packed_alibi packed_relative_bias moe_kernels moe_cuda_graph torch_flash_fma laya_features)
      add_executable(${test}_test tests/${test}_test.cpp)
      target_compile_features(${test}_test PRIVATE cxx_std_20)
      target_link_libraries(${test}_test PRIVATE infinity_torch "${TORCH_LIBRARIES}")
      add_test(NAME ${test}_cuda COMMAND ${test}_test)
    endforeach()
    add_test(NAME decision_models_cuda COMMAND decision_models_test --cuda)
    add_test(NAME dense_mlp_cuda COMMAND dense_mlp_test --cuda)
    add_test(NAME decoder_mxfp8_cuda COMMAND decoder_fp8_test cuda:0 --mxfp8)
    set_tests_properties(decoder_mxfp8_cuda PROPERTIES SKIP_RETURN_CODE 77)
    target_compile_definitions(output_test PRIVATE INFINITY_TORCH_CUDA_KERNELS)
    target_compile_definitions(bert_private_flash_test PRIVATE INFINITY_TORCH_CUDA_KERNELS)
    target_compile_definitions(encoder_models_test PRIVATE INFINITY_TORCH_CUDA_KERNELS)
    target_compile_options(qwen35_reference_test PRIVATE -ffp-contract=off)
    target_link_libraries(fp8_linear_test PRIVATE CUDA::cublasLt)
    target_link_libraries(decoder_fp8_test PRIVATE CUDA::cublasLt)
    target_link_libraries(mxfp8_linear_test PRIVATE CUDA::cublasLt)
    target_compile_definitions(mxfp8_linear_test PRIVATE INFINITY_TORCH_CUDA_KERNELS)
    set_tests_properties(mxfp8_linear_cuda PROPERTIES SKIP_RETURN_CODE 77)
    target_compile_definitions(nvfp4_mlp_test PRIVATE INFINITY_TORCH_CUDA_KERNELS)
    target_link_libraries(nvfp4_mlp_test PRIVATE CUDA::cublasLt)
    set_tests_properties(nvfp4_mlp_cuda PROPERTIES SKIP_RETURN_CODE 77)
    target_link_libraries(fast_kernels_test PRIVATE CUDA::cublasLt)
    set_tests_properties(cuda_graph_cuda PROPERTIES
      ENVIRONMENT "TORCH_CUBLAS_WORKSPACE_CACHE=1")
    set_tests_properties(fast_kernels_cuda PROPERTIES
      ENVIRONMENT "TORCH_BLAS_PREFER_CUBLASLT=1;CUBLASLT_WORKSPACE_SIZE=32768")
    target_link_libraries(decoder_norm_test PRIVATE CUDA::cublasLt)
    target_link_libraries(bert_private_flash_test PRIVATE CUDA::cublasLt)
    foreach(test decoder_models encoder_models gemma_models qwen35_models qwen3_vl_models)
      add_test(NAME ${test}_cuda COMMAND ${test}_test cuda:0)
    endforeach()
    add_test(NAME gemma_models_wide_cuda COMMAND gemma_models_test cuda:0)
    set_tests_properties(gemma_models_wide_cuda PROPERTIES
      ENVIRONMENT "${ENV_VAR_BASE}_TORCH_WIDE_GEMM_ATTENTION=1")
    if(INFINITY_GQA512_ROOT)
      foreach(mode bf16 fp8)
        if(mode STREQUAL "fp8")
          set(gqa512_fp8 1)
        else()
          set(gqa512_fp8 0)
        endif()
        add_test(NAME gemma_models_wide_${mode} COMMAND gemma_models_test cuda:0)
        set_tests_properties(gemma_models_wide_${mode} PROPERTIES ENVIRONMENT
          "${ENV_VAR_BASE}_TORCH_WIDE_GEMM_ATTENTION=1;${ENV_VAR_BASE}_TORCH_WIDE_GQA512_FP8=${gqa512_fp8};${ENV_VAR_BASE}_GQA512_LIB=${INFINITY_GQA512_ROOT}/libgqa512_sm100.so")
      endforeach()
    endif()
    if(INFINITY_MOE_FP8_ENABLED)
      add_executable(gemma_moe_fp8_test tests/gemma_moe_fp8_test.cpp)
      target_compile_features(gemma_moe_fp8_test PRIVATE cxx_std_20)
      target_compile_definitions(gemma_moe_fp8_test PRIVATE
        INFINITY_TORCH_MOE_FP8 INFINITY_TORCH_CUDA_KERNELS)
      target_link_libraries(gemma_moe_fp8_test PRIVATE infinity_torch "${TORCH_LIBRARIES}"
        CUDA::cudart)
      add_test(NAME gemma_moe_fp8_cuda COMMAND gemma_moe_fp8_test 129)
      set_tests_properties(gemma_moe_fp8_cuda PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    if(INFINITY_MOE_MXFP8_ENABLED)
      add_executable(gemma_moe_mxfp8_test tests/gemma_moe_mxfp8_test.cpp)
      target_compile_features(gemma_moe_mxfp8_test PRIVATE cxx_std_20)
      target_compile_definitions(gemma_moe_mxfp8_test PRIVATE
        INFINITY_TORCH_MOE_MXFP8 INFINITY_TORCH_CUDA_KERNELS)
      target_link_libraries(gemma_moe_mxfp8_test PRIVATE infinity_torch "${TORCH_LIBRARIES}"
        CUDA::cudart)
      add_test(NAME gemma_moe_mxfp8_cuda COMMAND gemma_moe_mxfp8_test 129)
      set_tests_properties(gemma_moe_mxfp8_cuda PROPERTIES SKIP_RETURN_CODE 77)
    endif()
  endif()
endif()
