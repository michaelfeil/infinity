// SPDX-License-Identifier: MIT
// Paged export order is the native paged-mode ABI. The last field is the
// left window in tokens (-1 for global); local exports use a causal mask.
FA4_PAGED_PROFILE(qwen35, 16, 4, 256, 0, -1)
FA4_PAGED_PROFILE(wide_gqa6, 24, 4, 256, 0, -1)
FA4_PAGED_PROFILE(gemma_local1024_d256_gqa2, 16, 8, 256, 1, 1023)
