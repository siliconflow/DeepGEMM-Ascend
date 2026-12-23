#pragma once

#include <deep_gemm/common.hpp>

namespace deep_gemm::layout::mega_mhc {

// Model geometry
constexpr uint32_t kNumRoutes = 4;
constexpr uint32_t kNumHCOutputs = kNumRoutes * (kNumRoutes + 2);
constexpr uint32_t kNumFP32toBF16Splits = 3;

// Main block dimensions
constexpr uint32_t kNumSubAIVs = 2;
constexpr uint32_t BLOCK_M = 32;
constexpr uint32_t BLOCK_N = 32;
constexpr uint32_t BLOCK_K = 512;
constexpr uint32_t MAD_K = 64;
constexpr uint32_t SUB_BLOCK_M = BLOCK_M / kNumSubAIVs;
constexpr uint32_t BLOCK_H = BLOCK_K / kNumRoutes;
constexpr uint32_t kNumKSplits = 8;

// Split-K partitions (default 32-core constants preserved for backward compatibility)
constexpr __aicore__ uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

constexpr __aicore__ uint32_t get_num_k_splits(uint32_t num_ai_cores) {
    return num_ai_cores % 8 == 0 ? 8 : (num_ai_cores % 4 == 0 ? 4 : 2);
}

constexpr __aicore__ uint32_t get_num_ai_cores_per_split(uint32_t num_ai_cores, uint32_t num_k_splits = 0) {
    const uint32_t splits = num_k_splits > 0 ? num_k_splits : get_num_k_splits(num_ai_cores);
    return num_ai_cores / splits;
}

constexpr __aicore__ uint32_t get_num_aiv_cores(uint32_t num_ai_cores) {
    return num_ai_cores * kNumSubAIVs;
}

static_assert(kNumKSplits > 0 && kNumAICores >= kNumKSplits && kNumAICores % kNumKSplits == 0);
constexpr uint32_t kNumAIVCores = get_num_aiv_cores(kNumAICores);
constexpr uint32_t kNumAICoresPerSplit = get_num_ai_cores_per_split(kNumAICores);

// Fixed Prenorm L0C residency budget per AIC on 32-core; generalized chunk stages for arbitrary Split-K
constexpr uint32_t kNumPrenormL0CBytes = 32 * 1024;

constexpr __aicore__ uint32_t get_prenorm_l0c_stages(
    uint32_t num_ai_cores, uint32_t num_k_splits, uint32_t main_block_m, uint32_t epilogue_block_m,
    uint32_t min_required_tokens = 0) {
    if (num_ai_cores == kNumAICores && num_k_splits == kNumKSplits) {
        return (kNumPrenormL0CBytes / (BLOCK_N * sizeof(float))) / main_block_m;
    }
    const uint32_t step_stages = (2u * num_k_splits * epilogue_block_m) /
                                 gcd_u32(main_block_m, 2u * num_k_splits * epilogue_block_m);
    const uint32_t max_l1_stages = (main_block_m == 32) ? 8u : 24u;
    if (step_stages == 0 || step_stages > max_l1_stages) {
        return 0;
    }
    const uint32_t target_stages = 256u / main_block_m;
    uint32_t stages = (step_stages >= target_stages) ? step_stages : ((target_stages / step_stages) * step_stages);
    const uint32_t cores_per_split = num_ai_cores / num_k_splits;
    while (min_required_tokens > stages * cores_per_split * main_block_m &&
           stages + step_stages <= max_l1_stages) {
        stages += step_stages;
    }
    return stages;
}

constexpr __aicore__ uint32_t get_num_tokens_per_chunk(uint32_t num_ai_cores) {
    return kNumPrenormL0CBytes / (BLOCK_N * sizeof(float)) * get_num_ai_cores_per_split(num_ai_cores);
}

constexpr __aicore__ uint32_t get_num_tokens_per_chunk_for_splits(
    uint32_t num_ai_cores, uint32_t num_k_splits, uint32_t main_block_m, uint32_t epilogue_block_m,
    uint32_t min_required_tokens = 0) {
    const uint32_t stages = get_prenorm_l0c_stages(
        num_ai_cores, num_k_splits, main_block_m, epilogue_block_m, min_required_tokens);
    return stages * (num_ai_cores / num_k_splits) * main_block_m;
}

constexpr uint32_t kNumTokensPerChunk = get_num_tokens_per_chunk(kNumAICores);

// Host/device argument packs for the Mix and Norm/Quant consumers
struct MixArgs {
    gm_ptr<float> scales;
    gm_ptr<float> bases;
    gm_ptr<float> new_prev_mix;
    gm_ptr<float> new_post_mix;
    gm_ptr<float> new_comb_res_mix;
    float hc_norm_eps;
    float hc_pre_eps;
    float hc_post_scale;
    float sinkhorn_eps;
    uint32_t num_sinkhorn_iters;
};

struct NormArgs {
    // Host storage types have the same ABI as the device BF16/FP8 types
#ifdef __CCE__
    using bf16_t = bfloat16_t;
    using fp8_t = float8_e4m3_t;
#else
    using bf16_t = uint16_t;
    using fp8_t = uint8_t;
#endif

    uint32_t shape_m;
    gm_ptr<bf16_t> weight;
    gm_ptr<bf16_t> new_residual;
    float eps;
    float scale;
    gm_ptr<bf16_t> y_bf16;
    gm_ptr<fp8_t> y_fp8;
    // SF packs two UE8M0 scales per uint16_t; stride is the non-contiguous dimension's stride in elements
    gm_ptr<uint16_t> y_sf;
    uint32_t y_sf_stride;
    gm_ptr<uint8_t> y_fp4;
    gm_ptr<uint16_t> y_fp4_sf;
};

struct KernelArgs {
    // Pack all AIC inputs (residual, fn, workspace, norm_args.shape_m) into Line 0 (0..59B).
    gm_ptr<NormArgs::bf16_t> gm_residual;
    gm_ptr<float> gm_fn;
    __gm__ float* workspace;
    NormArgs norm_args;
    gm_ptr<NormArgs::bf16_t> gm_layer_input;
    gm_ptr<float> gm_shifted_prev_mix, gm_post_mix, gm_comb_res_mix;
    MixArgs mix_args;
};

// Workspace offsets and lengths are in FP32 elements
struct WorkspaceBuffer {
    uint64_t offset;
    uint64_t num_elements;

    constexpr __aicore__ __gm__ float* get_ptr(__gm__ float* base) const {
        return base + offset;
    }
};

constexpr uint32_t kWorkspaceBlockM = 64;

// Preserve default 32-core workspace quantum (64); use main BLOCK_M on other core topologies.
constexpr __aicore__ uint32_t get_workspace_block_m(uint32_t num_ai_cores, uint32_t main_block_m) {
    return num_ai_cores == kNumAICores ? kWorkspaceBlockM : main_block_m;
}

// Prenorm/HC workspace M order is [M block, K split, row within block]
template <uint32_t kNumKSplits, uint32_t BLOCK_M = 1, uint32_t kWSBlockM = kWorkspaceBlockM>
constexpr __aicore__ uint64_t get_workspace_m_idx(uint32_t m_idx, uint32_t k_split_idx = 0) {
    static_assert(BLOCK_M > 0 && kWSBlockM > 0 && kWSBlockM % BLOCK_M == 0);
    return (uint64_t(m_idx / kWSBlockM) * kNumKSplits + k_split_idx) * kWSBlockM + m_idx % kWSBlockM;
}

template <uint32_t SHAPE_N, uint32_t kWSBlockM = kWorkspaceBlockM>
constexpr __aicore__ uint32_t get_prenorm_split_stride_bytes() {
    return kWSBlockM * SHAPE_N * sizeof(float);
}

template <uint32_t kWSBlockM = kWorkspaceBlockM>
constexpr __aicore__ uint32_t get_sqr_sum_split_stride_bytes() {
    return kWSBlockM * sizeof(float);
}

template <uint32_t kNumKSplits, uint32_t M_STRIDE, uint32_t kWSBlockM = kWorkspaceBlockM>
constexpr __aicore__ uint32_t get_sqr_sum_m_stride_bytes() {
    static_assert(kWSBlockM > 0 && M_STRIDE % kWSBlockM == 0);
    return M_STRIDE * kNumKSplits * sizeof(float);
}

// Prenorm [ceil(M/kWSBlockM), splits, kWSBlockM, N], then HC [ceil(M/kWSBlockM), splits, kWSBlockM]
// RMS reserves the same capacity as HC, packed into smaller M groups by the kernel
template <uint32_t SHAPE_N, uint32_t kNumKSplits, uint32_t kWSBlockM = kWorkspaceBlockM>
struct MegaHCWorkspaceLayout {
    const uint64_t num_rows;
    const WorkspaceBuffer prenorm{0, num_rows * SHAPE_N};
    const WorkspaceBuffer hc_sqr_sum{prenorm.offset + prenorm.num_elements, num_rows};
    const WorkspaceBuffer rms_sqr_sum{hc_sqr_sum.offset + hc_sqr_sum.num_elements, num_rows};
    const uint64_t num_bytes = (rms_sqr_sum.offset + rms_sqr_sum.num_elements) * sizeof(float);

    constexpr __aicore__ explicit MegaHCWorkspaceLayout(uint32_t shape_m)
        : num_rows(((uint64_t(shape_m) + kWSBlockM - 1) / kWSBlockM) * kNumKSplits * kWSBlockM) {}
};

constexpr __aicore__ uint64_t get_mega_hc_workspace_bytes(
    uint32_t shape_m, uint32_t num_ai_cores, uint32_t main_block_m, uint32_t num_k_splits = 0) {
    const uint32_t splits = num_k_splits > 0 ? num_k_splits : get_num_k_splits(num_ai_cores);
    if (num_ai_cores == kNumAICores && splits == kNumKSplits)
        return MegaHCWorkspaceLayout<kNumHCOutputs, kNumKSplits, kWorkspaceBlockM>(shape_m).num_bytes;
    const uint32_t ws_bm = get_workspace_block_m(num_ai_cores, main_block_m);
    const uint64_t num_rows = ((uint64_t(shape_m) + ws_bm - 1) / ws_bm) * splits * ws_bm;
    return num_rows * (kNumHCOutputs + 2) * sizeof(float);
}

} // namespace deep_gemm::layout::mega_mhc
