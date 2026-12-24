#pragma once

#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <c10/core/DeviceGuard.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include <deep_gemm/layout/mega_moe.hpp>

#include "../backends/hccl.hpp"
#include "../jit/jit.hpp"
#include "../jit_kernels/mega_moe.hpp"

namespace deep_gemm::mega_moe {

namespace py = pybind11;

static layout::MMAType parse_mma_type(const std::string& mma_type) {
    if (mma_type == "fp8xfp4") return layout::MMAType::kFP8xFP4;
    if (mma_type == "fp4xfp4_l1") return layout::MMAType::kFP4xFP4L1;
    if (mma_type == "fp4xfp4") return layout::MMAType::kFP4xFP4;
    DJ_HOST_ASSERT(false, "Unsupported MegaMoE mma_type: {} (expected fp8xfp4, fp4xfp4_l1, or fp4xfp4)", mma_type);
    return layout::MMAType::kFP8xFP4;
}

static layout::Workspace get_workspace(uint32_t num_ranks, uint32_t num_experts,
                                       uint32_t num_max_tokens_per_rank, uint32_t num_topk,
                                       uint32_t hidden, uint32_t intermediate_hidden, uint32_t num_shared_experts,
                                       uint32_t num_ai_cores = kNumAICores,
                                       uint32_t num_vec_cores = kNumAIVs,
                                       layout::MMAType mma_type = layout::MMAType::kFP8xFP4) {
    DJ_HOST_ASSERT(is_valid_950_core_topology(num_ai_cores, num_vec_cores),
                   "MegaMoE requires aligned Ascend 950 AIC/AIV topology (AIV == 2 * AIC), got {} AIC and {} AIV",
                   num_ai_cores, num_vec_cores);
    DJ_HOST_ASSERT(num_ranks > 0 and num_ranks < 256);
    DJ_HOST_ASSERT(num_experts > 0 and num_experts % num_ranks == 0);
    DJ_HOST_ASSERT(num_experts <= layout::kNumMaxExperts and num_experts / num_ranks <= layout::kNumMaxLocalExperts);
    DJ_HOST_ASSERT(num_max_tokens_per_rank > 0);
    DJ_HOST_ASSERT(num_topk > 0 and num_topk <= 32);
    DJ_HOST_ASSERT(num_shared_experts <= 2);
    DJ_HOST_ASSERT(hidden > 0 and hidden % (layout::BLOCK_N * kNumLocalityDomains) == 0);
    DJ_HOST_ASSERT(intermediate_hidden >= 512 and
                   intermediate_hidden % layout::BLOCK_N == 0);
    DJ_HOST_ASSERT(static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank * num_topk <
                   layout::kCountArrivalBit);
    return layout::Workspace{{num_ranks, num_experts, num_shared_experts, num_max_tokens_per_rank,
                              num_topk, hidden, intermediate_hidden, num_ai_cores, mma_type}};
}

// The root Tensor owns the HCCL lease and peer offsets; data views borrow its memory
struct SymmBuffer {
    torch::Tensor buffer;
    torch::Tensor buffer_offsets;
    std::vector<int64_t> buffer_ptrs;
    std::shared_ptr<HCCLSymmetricBuffer> allocation;
    uint32_t num_ai_cores = 0;

    SymmBuffer(uint32_t rank_idx, uint32_t num_ranks, const std::string& hccl_group_name, int64_t num_bytes) {
        DJ_HOST_ASSERT(not runtime->is_compile_only(),
                       "Cannot allocate HCCL SymmBuffer under compile-only topology specialization");
        DJ_HOST_ASSERT(num_bytes > 0 and num_ranks > 0 and rank_idx < num_ranks);
        allocation = HCCLSymmetricBuffer::acquire(hccl_group_name, rank_idx, num_ranks, num_bytes);
        int32_t device_idx;
        DJ_ACL_CHECK(aclrtGetDevice(&device_idx));
        const c10::Device device(c10::DeviceType::PrivateUse1, device_idx);
        buffer_ptrs.assign(allocation->peer_ptrs.begin(), allocation->peer_ptrs.end());
        buffer_offsets = torch::tensor(buffer_ptrs, torch::TensorOptions().dtype(torch::kInt64)).sub_(buffer_ptrs[rank_idx]).to(device);
        auto alloc_ref = allocation;
        buffer = torch::from_blob(allocation->buffer, {num_bytes}, [alloc_ref, device, offsets = buffer_offsets](void*) {
            // Wait for device work before the last owner returns the lease to the pool
            const c10::DeviceGuard guard(device);
            DJ_ACL_CHECK(aclrtSynchronizeDevice());
        }, torch::TensorOptions().dtype(torch::kInt8).device(device));
    }

    // Collective pre-capture initialization (NEVER call lazily inside forward or ACLGraph capture).
    void init_urma() {
        const uint32_t num_jetties = static_cast<uint32_t>(runtime->get_num_sms());
        DJ_HOST_ASSERT(allocation != nullptr and num_jetties > 0);
        allocation->init_urma(num_jetties);
    }

    void* urma_device_channels() const {
        return (allocation != nullptr and allocation->urma != nullptr) ? allocation->urma->device_channels : nullptr;
    }

    uint32_t urma_num_jetties() const {
        return (allocation != nullptr and allocation->urma != nullptr) ? allocation->urma->num_jetties : 0u;
    }

    // Drain device work + embedded HCCL collective barrier before destroying URMA channels.
    void release_urma() {
        if (allocation != nullptr)
            allocation->release_urma();
    }

    layout::Workspace get_workspace(layout::Config config) {
        if (num_ai_cores == 0) {
            num_ai_cores = config.num_ai_cores;
        } else {
            DJ_HOST_ASSERT(num_ai_cores == config.num_ai_cores,
                           "SymmBuffer topology mismatch: registered for {} AI cores, requested {} AI cores",
                           num_ai_cores, config.num_ai_cores);
        }
        const layout::Workspace workspace{config, num_max_progress_blocks};
        DJ_HOST_ASSERT(workspace.num_max_progress_blocks >= config.get_num_max_progress_blocks(),
                       "The view requires more progress blocks than its base reserves");
        DJ_HOST_ASSERT(buffer.nbytes() >= workspace.num_aligned_bytes);
        num_max_progress_blocks = workspace.num_max_progress_blocks;
        return workspace;
    }

    uint32_t get_num_max_progress_blocks() const {
        return num_max_progress_blocks;
    }

private:
    uint32_t num_max_progress_blocks = 0;
};

static torch::Tensor slice_buffer(const torch::Tensor& buffer, uint64_t offset,
                                  torch::IntArrayRef shape, torch::ScalarType dtype) {
    const auto num_bytes = c10::multiply_integers(shape) * c10::elementSize(dtype);
    DJ_HOST_ASSERT(offset <= buffer.nbytes() and num_bytes <= buffer.nbytes() - offset);
    return torch::from_blob(static_cast<uint8_t*>(buffer.data_ptr()) + offset, shape, buffer.options().dtype(dtype));
}

static auto get_symm_buffer_size_for_mega_moe(
    uint32_t num_ranks, uint32_t num_experts, uint32_t num_max_tokens_per_rank, uint32_t num_topk,
    uint32_t hidden, uint32_t intermediate_hidden, const std::string& mma_type,
    const std::string& activation, uint32_t num_shared_experts = 0) {
    DJ_HOST_ASSERT(activation == "swiglu");
    const auto parsed_mma_type = parse_mma_type(mma_type);
    const auto workspace = get_workspace(num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                                         hidden, intermediate_hidden, num_shared_experts,
                                         static_cast<uint32_t>(runtime->get_num_sms()),
                                         static_cast<uint32_t>(runtime->get_num_vec_cores()),
                                         parsed_mma_type);
    auto slice_input_buffers = [config = workspace.config](SymmBuffer& handle) {
        const auto workspace = handle.get_workspace(config);
        const auto& buffer = handle.buffer;
        DJ_HOST_ASSERT(buffer.dim() == 1 and buffer.scalar_type() == torch::kInt8 and buffer.is_contiguous());
        const int64_t num_tokens = config.num_max_tokens_per_rank;
        const int64_t hidden = config.hidden, intermediate_hidden = config.intermediate_hidden;
        const int64_t num_ring_tokens = config.num_ring_rows;
        const int64_t shared_intermediate_hidden = config.shared_intermediate_hidden;
        const bool is_l1_fp4 = config.is_l1_fp4();
        const bool is_l2_fp4 = config.is_l2_fp4();
        auto x = slice_buffer(buffer, workspace.input.acts.data.offset,
            {num_tokens, static_cast<int64_t>(config.get_l1_row_bytes())},
            is_l1_fp4 ? torch::kInt8 : torch::kFloat8_e4m3fn);
        auto x_sf = slice_buffer(buffer, workspace.input.acts.sf.offset, {num_tokens, config.num_input_sf_pairs}, torch::kInt16);
        auto topk_idx = slice_buffer(buffer, workspace.input.topk_idx.offset, {num_tokens, config.num_topk}, torch::kInt64);
        auto topk_weights = slice_buffer(buffer, workspace.input.topk_weights.offset, {num_tokens, config.num_topk}, torch::kFloat32);

        auto shared_l1_acts = (is_l1_fp4 and config.num_shared_experts > 0) ?
            slice_buffer(buffer, workspace.shared_l1_acts.data.offset, {num_tokens, hidden}, torch::kFloat8_e4m3fn) : x;
        auto shared_l1_acts_sf = config.num_shared_experts > 0 ?
            (is_l1_fp4 ? slice_buffer(buffer, workspace.shared_l1_acts.sf.offset, {num_tokens, config.num_input_sf_pairs}, torch::kInt16) : x_sf) :
            torch::Tensor();
        auto shared_l2_acts = config.num_shared_experts > 0 ? slice_buffer(buffer, workspace.shared_l2_acts.data.offset,
            {num_tokens, shared_intermediate_hidden}, torch::kFloat8_e4m3fn) : torch::Tensor();
        // Linear2 SFs are physical storage: [M-block, K-pair, M] with fixed BLOCK_M
        auto shared_l2_acts_sf = config.num_shared_experts > 0 ? slice_buffer(buffer, workspace.shared_l2_acts.sf.offset,
            {config.num_padded_shared_rows * (shared_intermediate_hidden / MX_SF_DIVISOR)}, torch::kInt16) : torch::Tensor();
        auto l1_acts = slice_buffer(buffer, workspace.routed.l1_acts.data.offset,
            {num_ring_tokens, static_cast<int64_t>(config.get_l1_row_bytes())},
            is_l1_fp4 ? torch::kInt8 : torch::kFloat8_e4m3fn);
        auto l1_acts_sf = slice_buffer(buffer, workspace.routed.l1_acts.sf.offset, {num_ring_tokens, config.num_input_sf_pairs}, torch::kInt16);
        auto l2_acts = slice_buffer(buffer, workspace.routed.l2_acts.data.offset,
            {num_ring_tokens, static_cast<int64_t>(config.get_l2_row_bytes())},
            is_l2_fp4 ? torch::kInt8 : torch::kFloat8_e4m3fn);
        auto l2_acts_sf = slice_buffer(buffer, workspace.routed.l2_acts.sf.offset,
            {num_ring_tokens * (intermediate_hidden / MX_SF_DIVISOR)}, torch::kInt16);
        auto expert_recv_count = slice_buffer(buffer, workspace.expert_recv_stats.offset,
            {config.num_ranks, config.num_experts / config.num_ranks}, torch::kInt32);
        return std::make_tuple(x, x_sf, topk_idx, topk_weights,
                               shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                               l1_acts, l1_acts_sf, l2_acts, l2_acts_sf, expert_recv_count);
    };
    return std::make_tuple(workspace.num_aligned_bytes, std::function(slice_input_buffers));
}

static layout::LinearWeights check_weights(const std::tuple<torch::Tensor, torch::Tensor>& weights_tuple, uint32_t num_n_blocks,
                                           uint32_t num_k, uint32_t num_experts_per_rank = 0) {
    const auto& [weights, weights_sf] = weights_tuple;
    const bool is_shared = num_experts_per_rank == 0;
    DJ_HOST_ASSERT(weights.scalar_type() == (is_shared ? torch::kFloat8_e4m3fn : torch::kInt8) and weights.is_contiguous());
    DJ_HOST_ASSERT(weights_sf.scalar_type() == torch::kInt16 and weights_sf.is_contiguous());
    DJ_HOST_ASSERT(weights.device().type() == c10::DeviceType::PrivateUse1 and
                   weights_sf.device().type() == c10::DeviceType::PrivateUse1);
    // Shared weights omit the expert dimension and store unpacked FP8 data
    const int64_t weight_shape[]{num_experts_per_rank, num_n_blocks, layout::BLOCK_N, num_k / (is_shared ? 1 : 2)};
    const int64_t sf_shape[]{num_experts_per_rank, num_n_blocks, num_k / MX_SF_DIVISOR, layout::BLOCK_N};
    DJ_HOST_ASSERT(weights.sizes() == torch::IntArrayRef(weight_shape + is_shared, 4 - is_shared));
    DJ_HOST_ASSERT(weights_sf.sizes() == torch::IntArrayRef(sf_shape + is_shared, 4 - is_shared));
    return {static_cast<const uint8_t*>(weights.data_ptr()), static_cast<const int16_t*>(weights_sf.data_ptr())};
}

static void fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l2_weights_tuple_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    SymmBuffer& handle,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const int& hidden, const int& intermediate_hidden, const int& num_shared_experts,
    const std::tuple<int, int, int>& recipe,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math,
    const std::optional<torch::Tensor>& rms_weight,
    const std::optional<float>& rms_eps,
    const std::optional<bool>& low_latency,
    bool use_urma_combine = false,
    const std::string& mma_type = "fp8xfp4"
) {
    // Config checks
    const auto [rm, rn, rk] = recipe;
    DJ_HOST_ASSERT(rm == 1 and rn == 1 and rk == 32);
    DJ_HOST_ASSERT(activation == "swiglu" and fast_math);
    const auto parsed_mma_type = parse_mma_type(mma_type);
    DJ_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_experts > 0 and num_topk > 0);
    DJ_HOST_ASSERT(hidden > 0 and intermediate_hidden > 0 and num_shared_experts >= 0);
    const auto num_ranks = static_cast<uint32_t>(sym_buffer_ptrs.size());
    const uint32_t num_ai_cores = static_cast<uint32_t>(runtime->get_num_sms());
    const uint32_t num_vec_cores = static_cast<uint32_t>(runtime->get_num_vec_cores());
    DJ_HOST_ASSERT(is_valid_950_core_topology(num_ai_cores, num_vec_cores),
                   "MegaMoE requires aligned Ascend 950 AIC/AIV topology (AIV == 2 * AIC), got {} AIC and {} AIV",
                   num_ai_cores, num_vec_cores);
    // Use the registered layout dimensions, then validate tensors against them
    const auto workspace = handle.get_workspace(get_workspace(num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                                                              hidden, intermediate_hidden, num_shared_experts,
                                                              num_ai_cores, num_vec_cores, parsed_mma_type).config);
    const auto& sym_buffer = handle.buffer;
    DJ_HOST_ASSERT(y.dim() == 2 and y.size(0) <= num_max_tokens_per_rank and y.size(1) == hidden);
    DJ_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == (num_shared_experts > 0) and
                   shared_l2_weights_tuple_opt.has_value() == (num_shared_experts > 0));
    const auto num_tokens = static_cast<uint32_t>(y.size(0));

    // Registered allocations must remain valid until completion
    DJ_HOST_ASSERT(rank_idx >= 0 and static_cast<uint32_t>(rank_idx) < num_ranks);
    DJ_HOST_ASSERT(sym_buffer.dim() == 1 and sym_buffer.scalar_type() == torch::kInt8 and sym_buffer.is_contiguous());
    DJ_HOST_ASSERT(sym_buffer.nbytes() >= workspace.num_aligned_bytes);
    DJ_HOST_ASSERT(sym_buffer.device() == y.device());
    DJ_HOST_ASSERT(sym_buffer_ptrs == handle.buffer_ptrs and
                   sym_buffer_ptrs[rank_idx] == reinterpret_cast<int64_t>(sym_buffer.data_ptr()));
    DJ_HOST_ASSERT((y.scalar_type() == torch::kBFloat16 or y.scalar_type() == torch::kFloat32) and y.is_contiguous());
    DJ_HOST_ASSERT(y.device().type() == c10::DeviceType::PrivateUse1);

    if (rms_weight.has_value()) {
        DJ_HOST_ASSERT(rms_weight->dim() == 1 and rms_weight->size(0) == hidden);
        DJ_HOST_ASSERT(rms_weight->scalar_type() == y.scalar_type() and rms_weight->is_contiguous());
        DJ_HOST_ASSERT(rms_weight->device() == y.device());
        DJ_HOST_ASSERT(rms_eps.has_value() and std::isfinite(rms_eps.value()) and rms_eps.value() > 0);
    }

    // Check stats counter
    const uint32_t num_experts_per_rank = num_experts / num_ranks;
    if (cumulative_local_expert_recv_stats.has_value()) {
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt32);
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->device() == y.device());
    }

    // Check transformed weights and scales
    const auto l1 = check_weights(l1_weights_tuple, intermediate_hidden / (layout::BLOCK_N / 2), hidden, num_experts_per_rank);
    const auto l2 = check_weights(l2_weights_tuple, hidden / layout::BLOCK_N, intermediate_hidden, num_experts_per_rank);
    layout::LinearWeights shared_l1{}, shared_l2{};
    if (num_shared_experts > 0) {
        shared_l1 = check_weights(shared_l1_weights_tuple_opt.value(),
                                  workspace.config.shared_intermediate_hidden / (layout::BLOCK_N / 2), hidden);
        shared_l2 = check_weights(shared_l2_weights_tuple_opt.value(),
                                  hidden / layout::BLOCK_N, workspace.config.shared_intermediate_hidden);
    }
    // NOTES: All weights/SFs must be on the current device, like y and sym_buffer
    const auto activation_clamp = activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DJ_HOST_ASSERT(activation_clamp >= 0);
    void* urma_channels = nullptr;
    if (use_urma_combine and num_ranks > 1) {
        urma_channels = handle.urma_device_channels();
        DJ_HOST_ASSERT(urma_channels != nullptr,
                       "use_urma_combine=True requires collective sym_buffer.init_urma() before forward/capture");
        DJ_HOST_ASSERT(handle.urma_num_jetties() >= workspace.config.num_ai_cores,
                       "URMA jetty count {} < MegaMoE num_ai_cores {}",
                       handle.urma_num_jetties(), workspace.config.num_ai_cores);
    }
    launch_mega_moe({
        .workspace = workspace,
        .sym_buffer = {sym_buffer_ptrs[rank_idx], static_cast<uint32_t>(rank_idx), handle.buffer_offsets.data_ptr<int64_t>(), urma_channels},
        .y = y,
        .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats.has_value() ?
            cumulative_local_expert_recv_stats->data_ptr<int32_t>() : nullptr,
        .weights = {l1, l2, shared_l1, shared_l2},
        .num_tokens = num_tokens,
        .activation_clamp = static_cast<float>(c10::BFloat16(activation_clamp)),
        .rms_weight = rms_weight.has_value() ? rms_weight->data_ptr() : nullptr,
        .rms_eps = rms_eps.value_or(0.0f),
        .low_latency = low_latency,
    });
}

// Compile-only AOT specialization entry point for MegaMoE (never loads or launches).
static void compile_mega_moe_for_topology(
    uint32_t num_ranks, uint32_t num_experts, uint32_t num_max_tokens_per_rank, uint32_t num_topk,
    uint32_t hidden, uint32_t intermediate_hidden, uint32_t num_shared_experts,
    uint32_t num_ai_cores, bool low_latency, bool is_fp32_output, bool has_rms_norm,
    const std::string& mma_type = "fp8xfp4", bool use_urma_combine = false,
    uint32_t num_max_progress_blocks = 0) {
    DJ_HOST_ASSERT(runtime->get_dry_run(),
                   "compile_mega_moe_for_topology requires dry-run mode and cannot launch");
    const auto parsed_mma_type = parse_mma_type(mma_type);
    const auto base_workspace = get_workspace(num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                                              hidden, intermediate_hidden, num_shared_experts,
                                              num_ai_cores, kNumSubAIVsPerAIC * num_ai_cores, parsed_mma_type);
    const auto& config = base_workspace.config;
    const layout::Workspace workspace{config, num_max_progress_blocks};
    DJ_HOST_ASSERT(workspace.num_max_progress_blocks >= config.get_num_max_progress_blocks(),
                   "num_max_progress_blocks ({}) is smaller than required ({})",
                   num_max_progress_blocks, config.get_num_max_progress_blocks());
    const auto code = std::format(R"(
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, static_cast<deep_gemm::mega_moe::layout::MMAType>({})>);
}}

)",
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        low_latency, workspace.num_max_progress_blocks,
        is_fp32_output ? "float" : "bfloat16_t",
        has_rms_norm, config.num_ai_cores,
        use_urma_combine and config.num_ranks > 1,
        static_cast<uint32_t>(config.mma_type));
    jit->compile_without_load("mega_moe", code);
}

static void register_apis(py::module_& m) {
    m.attr("_mega_moe_block_n") = layout::BLOCK_N;
    m.attr("_mega_moe_compile_supports_urma") = true;
    m.attr("_mega_moe_compile_supports_progress_blocks") = true;
    py::class_<SymmBuffer>(m, "SymmBuffer")
        .def(py::init<uint32_t, uint32_t, const std::string&, int64_t>(),
             py::arg("rank_idx"), py::arg("num_ranks"), py::arg("hccl_group_name"), py::arg("num_bytes"))
        .def_readonly("buffer", &SymmBuffer::buffer)
        .def_readonly("buffer_ptrs", &SymmBuffer::buffer_ptrs)
        .def_readonly("num_ai_cores", &SymmBuffer::num_ai_cores)
        .def_property_readonly("num_max_progress_blocks", &SymmBuffer::get_num_max_progress_blocks)
        .def("init_urma", &SymmBuffer::init_urma)
        .def("release_urma", &SymmBuffer::release_urma)
        .def("has_urma", [](const SymmBuffer& s) { return s.urma_device_channels() != nullptr; });
    m.def("get_symm_buffer_size_for_mega_moe", &get_symm_buffer_size_for_mega_moe,
          py::arg("num_ranks"), py::arg("num_experts"), py::arg("num_max_tokens_per_rank"), py::arg("num_topk"),
          py::arg("hidden"), py::arg("intermediate_hidden"), py::arg("mma_type"), py::arg("activation"),
          py::arg("num_shared_experts") = 0);
    m.def("compile_mega_moe_for_topology", &compile_mega_moe_for_topology,
          py::arg("num_ranks"), py::arg("num_experts"), py::arg("num_max_tokens_per_rank"), py::arg("num_topk"),
          py::arg("hidden"), py::arg("intermediate_hidden"), py::arg("num_shared_experts"),
          py::arg("num_ai_cores"), py::arg("low_latency") = false,
          py::arg("is_fp32_output") = false, py::arg("has_rms_norm") = false,
          py::arg("mma_type") = "fp8xfp4", py::arg("use_urma_combine") = false,
          py::arg("num_max_progress_blocks") = 0);
    m.def("fp8_fp4_mega_moe", &fp8_fp4_mega_moe,
          py::arg("y"), py::arg("l1_weights_tuple"), py::arg("l2_weights_tuple"),
          py::arg("shared_l1_weights_tuple_opt"), py::arg("shared_l2_weights_tuple_opt"),
          py::arg("cumulative_local_expert_recv_stats"), py::arg("sym_buffer"),
          py::arg("sym_buffer_ptrs"), py::arg("rank_idx"), py::arg("num_max_tokens_per_rank"),
          py::arg("num_experts"), py::arg("num_topk"), py::arg("hidden"),
          py::arg("intermediate_hidden"), py::arg("num_shared_experts"), py::arg("recipe"),
          py::arg("activation"), py::arg("activation_clamp_opt"), py::arg("fast_math"),
          py::arg("rms_weight") = py::none(), py::arg("rms_eps") = py::none(), py::arg("low_latency") = py::none(),
          py::arg("use_urma_combine") = false, py::arg("mma_type") = "fp8xfp4");
}

} // namespace deep_gemm::mega_moe
