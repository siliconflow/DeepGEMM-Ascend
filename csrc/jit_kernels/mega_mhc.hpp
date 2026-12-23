#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <optional>
#include <c10/core/DeviceGuard.h>
#include <torch/torch.h>

#include <deep_gemm/layout/mega_mhc.hpp>

#include "../jit/jit.hpp"
#include "../utils/math.hpp"

namespace deep_gemm::mega_mhc {

// Use M8 for small batches
static int get_epilogue_block_m(int64_t shape_m) {
    return shape_m <= 96 ? 8 : 16;
}

static uint32_t get_norm_block_h(int64_t shape_m, int64_t shape_h, int epilogue_block_m, uint32_t num_ai_cores) {
    using namespace layout::mega_mhc;

    const uint32_t num_aiv_cores = get_num_aiv_cores(num_ai_cores);
    const auto num_mix_tasks = ceil_div(shape_m, epilogue_block_m);
    const auto num_norm_tasks = num_mix_tasks * (shape_h / 1024);
    // Use H1024 when Norm/Quant and Mix fit on separate AIVs
    if (num_norm_tasks + num_mix_tasks <= num_aiv_cores)
        return 1024;
    return shape_h <= 8192 ? shape_h / 4 : (shape_h % 2048 == 0 ? 2048 : 1024);
}

struct MhcScheduleConfig {
    uint32_t block_m;
    uint32_t num_k_splits;
    uint32_t prenorm_l0c_stages;
};

static bool has_valid_mhc_schedule(int64_t shape_h, int hc_mult, uint32_t num_ai_cores, uint32_t num_aiv_cores) {
    using namespace layout::mega_mhc;
    if (hc_mult != static_cast<int>(kNumRoutes) || shape_h <= 0 || shape_h % 1024 != 0)
        return false;
    if (!is_valid_950_core_topology(num_ai_cores, num_aiv_cores))
        return false;
    const uint32_t total_h_blocks = static_cast<uint32_t>(shape_h / BLOCK_H);
    if (num_ai_cores == kNumAICores)
        return total_h_blocks >= kNumKSplits && get_prenorm_l0c_stages(kNumAICores, kNumKSplits, BLOCK_M, 16u) > 0;
    constexpr uint32_t kMaxSplitsLargeM = 9u;
    for (uint32_t s = 2; s <= std::min(total_h_blocks, std::min(num_ai_cores, kMaxSplitsLargeM)); ++s) {
        if (num_ai_cores % s != 0)
            continue;
        if (get_prenorm_l0c_stages(num_ai_cores, s, BLOCK_M, 8u) > 0 &&
            get_prenorm_l0c_stages(num_ai_cores, s, BLOCK_M, 16u) > 0)
            return true;
    }
    return false;
}

// Jointly select (BLOCK_M, kNumKSplits) to minimize busiest-AIC MAD work without L1/UB overflow.
// Preserves the baseline kNumAICores / kNumKSplits schedule bit-identically.
static MhcScheduleConfig select_mhc_schedule(int64_t shape_m, int64_t shape_h, int epilogue_block_m,
                                             uint32_t norm_block_h, uint32_t num_ai_cores, uint32_t num_aiv_cores,
                                             bool mix_on_tail_aivs) {
    using namespace layout::mega_mhc;

    const auto num_epilogue_tasks = ((shape_m + epilogue_block_m - 1) / epilogue_block_m) * (shape_h / norm_block_h);
    const bool allow_m16 = num_epilogue_tasks <= num_aiv_cores;

    if (num_ai_cores == kNumAICores) {
        const uint32_t cores_per_split = get_num_ai_cores_per_split(kNumAICores, kNumKSplits);
        uint32_t bm = BLOCK_M;
        if (allow_m16) {
            const auto max_rows_per_aic = [&](int64_t cand_bm) {
                const auto rows_per_chunk = cores_per_split * cand_bm;
                return shape_m / rows_per_chunk * cand_bm + std::min(shape_m % rows_per_chunk, cand_bm);
            };
            bm = max_rows_per_aic(BLOCK_M) - max_rows_per_aic(BLOCK_M / 2) >= BLOCK_M / 2 ? BLOCK_M / 2 : BLOCK_M;
        }
        return {bm, kNumKSplits, get_prenorm_l0c_stages(kNumAICores, kNumKSplits, bm, static_cast<uint32_t>(epilogue_block_m))};
    }

    const uint32_t total_h_blocks = static_cast<uint32_t>(shape_h / BLOCK_H);
    const uint32_t max_splits_by_ub = (epilogue_block_m == 8) ? 18u : 9u;
    const uint32_t min_req_tokens = mix_on_tail_aivs ? static_cast<uint32_t>(shape_m) : 0u;
    const uint32_t cand_bms[2] = {BLOCK_M, BLOCK_M / 2};
    const uint32_t num_cand_bms = allow_m16 ? 2u : 1u;

    MhcScheduleConfig best{BLOCK_M, 0u, 0u};
    int64_t best_cost = std::numeric_limits<int64_t>::max();

    for (uint32_t bi = 0; bi < num_cand_bms; ++bi) {
        const uint32_t bm = cand_bms[bi];
        for (uint32_t s = 2; s <= std::min(total_h_blocks, std::min(num_ai_cores, max_splits_by_ub)); ++s) {
            if (num_ai_cores % s != 0)
                continue;
            const uint32_t stages = get_prenorm_l0c_stages(
                num_ai_cores, s, bm, static_cast<uint32_t>(epilogue_block_m), min_req_tokens);
            if (stages == 0)
                continue;
            const uint32_t cores_per_split = num_ai_cores / s;
            const uint32_t tokens_per_chunk = stages * cores_per_split * bm;
            if (mix_on_tail_aivs && shape_m > static_cast<int64_t>(tokens_per_chunk))
                continue;
            const int64_t rows_per_wave = static_cast<int64_t>(cores_per_split) * bm;
            const int64_t tail = std::min<int64_t>(shape_m % rows_per_wave, bm);
            const int64_t tail_mad_rows = tail > 0 ? ((tail + FRAC_MN - 1) / FRAC_MN) * FRAC_MN : 0;
            const int64_t max_mad_rows = (shape_m / rows_per_wave) * bm + tail_mad_rows;
            const int64_t max_h_blocks = (total_h_blocks + s - 1) / s;
            const int64_t cost = max_mad_rows * max_h_blocks;
            // Strict improvement prefers smaller Split-K (less reduction) and M32 unless M16/higher-S cuts cost.
            if (cost < best_cost) {
                best_cost = cost;
                best = {bm, s, stages};
            }
        }
    }
    DJ_HOST_ASSERT(best.num_k_splits > 0 && best.prenorm_l0c_stages > 0,
                   "No valid MegaMHC schedule for M={}, H={}, cores={}", shape_m, shape_h, num_ai_cores);
    return best;
}

// Compile and launch on the current stream
static void launch_mega_mhc(const torch::Tensor& x, const torch::Tensor& residual,
                            const torch::Tensor& post_mix, const torch::Tensor& comb_res_mix,
                            const torch::Tensor& new_residual, const torch::Tensor& fn,
                            const torch::Tensor& mix_scales, const torch::Tensor& mix_bases,
                            const torch::Tensor& new_prev_mix, const torch::Tensor& new_post_mix,
                            const torch::Tensor& new_comb_res_mix,
                            float hc_norm_eps, float hc_pre_eps, float hc_post_scale,
                            float sinkhorn_eps, int num_sinkhorn_iters,
                            const torch::Tensor& shifted_prev_mix,
                            const torch::Tensor& rmsnorm_weight, float rmsnorm_eps, float rmsnorm_scale,
                            const std::optional<torch::Tensor>& y_bf16, const std::optional<torch::Tensor>& y_fp8,
                            const std::optional<torch::Tensor>& y_sf,
                            const std::optional<torch::Tensor>& y_fp4 = std::nullopt,
                            const std::optional<torch::Tensor>& y_fp4_sf = std::nullopt) {
    using namespace layout::mega_mhc;

    const auto shape_m = x.size(0);
    const auto shape_h = x.size(1);
    const bool is_sf_row_major = y_sf.has_value() && y_sf->stride(1) == 1;
    const c10::OptionalDeviceGuard device_guard(x.is_meta() ? std::nullopt : std::make_optional(x.device()));
    const uint32_t num_ai_cores = static_cast<uint32_t>(runtime->get_num_sms());
    const uint32_t num_aiv_cores = static_cast<uint32_t>(runtime->get_num_vec_cores());
    DJ_HOST_ASSERT(is_valid_950_core_topology(num_ai_cores, num_aiv_cores),
                   "Mega mHC requires aligned Ascend 950 AIC/AIV topology (AIV == 2 * AIC), got {} AIC and {} AIV",
                   num_ai_cores, num_aiv_cores);
    const int epilogue_block_m = get_epilogue_block_m(shape_m);
    const uint32_t norm_block_h = get_norm_block_h(shape_m, shape_h, epilogue_block_m, num_ai_cores);
    // Assign Mix from the last AIV if its M blocks and the Norm/Quant H tiles fit on separate cores
    const auto tasks_per_m_block = 1 + shape_h / norm_block_h;
    const bool mix_on_tail_aivs = shape_m <= epilogue_block_m * (num_aiv_cores / tasks_per_m_block);
    const auto sched = select_mhc_schedule(shape_m, shape_h, epilogue_block_m, norm_block_h,
                                           num_ai_cores, num_aiv_cores, mix_on_tail_aivs);
    const uint32_t block_m = sched.block_m;
    const uint32_t num_k_splits = sched.num_k_splits;
    const uint32_t prenorm_l0c_stages = sched.prenorm_l0c_stages;
    const uint32_t num_ai_cores_per_split = num_ai_cores / num_k_splits;
    const uint32_t num_tokens_per_chunk = prenorm_l0c_stages * num_ai_cores_per_split * block_m;
    const uint32_t workspace_block_m = get_workspace_block_m(num_ai_cores, block_m);
    // Keep one coefficient block per resident M block on the busiest AIC
    const uint32_t num_l1_coeff_stages = ceil_div(std::min<int64_t>(shape_m, num_tokens_per_chunk),
                                                  num_ai_cores_per_split * block_m);
    DJ_HOST_ASSERT(not mix_on_tail_aivs or shape_m <= num_tokens_per_chunk);
    // Keep early BF16/SF stores independent of the RMS workspace layout
    const bool split_norm_quant = y_bf16.has_value() and y_fp8.has_value() and not y_fp4.has_value() and mix_on_tail_aivs;
    const bool full_m_blocks = shape_m % block_m == 0;
    const auto code = std::format(R"(
#include <deep_gemm/mega_mhc.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_mhc::mega_mhc_kernel<
        {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", shape_h * kNumRoutes, norm_block_h, num_l1_coeff_stages,
        is_sf_row_major, y_bf16.has_value(), y_fp8.has_value(), epilogue_block_m, mix_on_tail_aivs,
        block_m, split_norm_quant, full_m_blocks, num_ai_cores, workspace_block_m, num_k_splits, prenorm_l0c_stages,
        y_fp4.has_value());
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_mhc", code, {.optimize_level = "3"});
        return;
    }
    DJ_HOST_ASSERT(not runtime->is_compile_only(),
                   "Cannot launch mega_mhc under compile-only topology specialization");
    const auto kernel = jit->compile("mega_mhc", code, {.optimize_level = "3"});

    const uint64_t workspace_bytes = get_mega_hc_workspace_bytes(
        static_cast<uint32_t>(shape_m), num_ai_cores, block_m, num_k_splits);
    // Shifted needs intermediate BF16 Y even when only FP8 is requested
    const uint64_t num_y_bytes = !y_bf16.has_value() ? uint64_t(shape_m) * shape_h * sizeof(uint16_t) : 0;
    const auto workspace = torch::empty({static_cast<int64_t>(workspace_bytes + num_y_bytes)}, x.options().dtype(torch::kByte));
    const uintptr_t y_bf16_addr = y_bf16.has_value() ? reinterpret_cast<uintptr_t>(y_bf16->data_ptr()) :
        reinterpret_cast<uintptr_t>(workspace.data_ptr()) + workspace_bytes;
    if (deep_jit::get_env<int>("DG_PRINT_CONFIGS"))
        printf("%s\n", std::format("Mega shifted mHC: M={}, H={}, cores={}, splits={}, block_m={}, ws_block_m={}, workspace={} bytes",
                                   shape_m, shape_h, num_ai_cores, num_k_splits, block_m, workspace_block_m, workspace_bytes + num_y_bytes).c_str());

    const MixArgs mix_args{
        .scales = gm_ptr<float>{3, reinterpret_cast<uintptr_t>(mix_scales.data_ptr())},
        .bases = gm_ptr<float>{kNumHCOutputs, reinterpret_cast<uintptr_t>(mix_bases.data_ptr())},
        .new_prev_mix = gm_ptr<float>{kNumRoutes, reinterpret_cast<uintptr_t>(new_prev_mix.data_ptr())},
        .new_post_mix = gm_ptr<float>{kNumRoutes, reinterpret_cast<uintptr_t>(new_post_mix.data_ptr())},
        .new_comb_res_mix = gm_ptr<float>{kNumRoutes, reinterpret_cast<uintptr_t>(new_comb_res_mix.data_ptr()), kNumRoutes * kNumRoutes},
        .hc_norm_eps = hc_norm_eps, .hc_pre_eps = hc_pre_eps, .hc_post_scale = hc_post_scale,
        .sinkhorn_eps = sinkhorn_eps, .num_sinkhorn_iters = static_cast<uint32_t>(num_sinkhorn_iters)};
    const NormArgs norm_args{
        .shape_m = static_cast<uint32_t>(shape_m),
        .weight = gm_ptr<uint16_t>{static_cast<uint64_t>(shape_h), reinterpret_cast<uintptr_t>(rmsnorm_weight.data_ptr())},
        .new_residual = gm_ptr<uint16_t>{static_cast<uint64_t>(kNumRoutes * shape_h), reinterpret_cast<uintptr_t>(new_residual.data_ptr())},
        .eps = rmsnorm_eps, .scale = rmsnorm_scale,
        .y_bf16 = gm_ptr<uint16_t>{static_cast<uint64_t>(shape_h), y_bf16_addr},
        .y_fp8 = gm_ptr<uint8_t>{static_cast<uint64_t>(shape_h), y_fp8.has_value() ? reinterpret_cast<uintptr_t>(y_fp8->data_ptr()) : 0},
        .y_sf = gm_ptr<uint16_t>{static_cast<uint64_t>(shape_h / MX_SF_DIVISOR), y_sf.has_value() ? reinterpret_cast<uintptr_t>(y_sf->data_ptr()) : 0},
        .y_sf_stride = y_sf.has_value() ? static_cast<uint32_t>(y_sf->stride(is_sf_row_major ? 0 : 1)) : 0u,
        .y_fp4 = gm_ptr<uint8_t>{static_cast<uint64_t>(shape_h / 2), y_fp4.has_value() ? reinterpret_cast<uintptr_t>(y_fp4->data_ptr()) : 0},
        .y_fp4_sf = gm_ptr<uint16_t>{static_cast<uint64_t>(shape_h / MX_SF_DIVISOR), y_fp4_sf.has_value() ? reinterpret_cast<uintptr_t>(y_fp4_sf->data_ptr()) : 0}};

    launch_replicated(kernel, {.num_blocks = static_cast<int>(num_ai_cores)}, KernelArgs{
        .gm_residual = gm_ptr<uint16_t>{static_cast<uint64_t>(kNumRoutes * shape_h), reinterpret_cast<uintptr_t>(residual.data_ptr())},
        .gm_fn = gm_ptr<float>{static_cast<uint64_t>(kNumRoutes * shape_h), reinterpret_cast<uintptr_t>(fn.data_ptr())},
        .workspace = reinterpret_cast<float*>(workspace.data_ptr()),
        .norm_args = norm_args,
        .gm_layer_input = gm_ptr<uint16_t>{static_cast<uint64_t>(shape_h), reinterpret_cast<uintptr_t>(x.data_ptr())},
        .gm_shifted_prev_mix = gm_ptr<float>{kNumRoutes, reinterpret_cast<uintptr_t>(shifted_prev_mix.data_ptr())},
        .gm_post_mix = gm_ptr<float>{kNumRoutes, reinterpret_cast<uintptr_t>(post_mix.data_ptr())},
        .gm_comb_res_mix = gm_ptr<float>{kNumRoutes, reinterpret_cast<uintptr_t>(comb_res_mix.data_ptr()), kNumRoutes * kNumRoutes},
        .mix_args = mix_args});
}

} // namespace deep_gemm::mega_mhc
