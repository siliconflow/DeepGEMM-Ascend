#pragma once

#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <array>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>

#include <deep_gemm/common.hpp>
#include <deep_jit/backend/ascend/backend.hpp>
#include <deep_jit/utils/exception.hpp>

#include "../utils/format.hpp"

namespace deep_gemm {

// Per-kernel advisory file lock avoiding N-rank duplicate bisheng stampedes on cold cache misses.
class ScopedCompileLock {
    int fd_ = -1;

public:
    ScopedCompileLock() = default;

    explicit ScopedCompileLock(const std::filesystem::path& lock_path) {
        std::error_code ec;
        std::filesystem::create_directories(lock_path.parent_path(), ec);
        fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
        if (fd_ >= 0) {
            while (::flock(fd_, LOCK_EX) != 0 and errno == EINTR) {
            }
        }
    }

    ScopedCompileLock(const ScopedCompileLock&) = delete;
    ScopedCompileLock& operator=(const ScopedCompileLock&) = delete;

    ScopedCompileLock(ScopedCompileLock&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}

    ScopedCompileLock& operator=(ScopedCompileLock&& other) noexcept {
        if (this != &other) {
            release();
            fd_ = std::exchange(other.fd_, -1);
        }
        return *this;
    }

    void release() noexcept {
        if (fd_ >= 0) {
            ::flock(fd_, LOCK_UN);
            ::close(fd_);
            fd_ = -1;
        }
    }

    ~ScopedCompileLock() { release(); }
};

struct LockedAscend : deep_jit::Ascend {
    using deep_jit::Ascend::Ascend;
};

} // namespace deep_gemm

namespace deep_jit {

template <>
class Runtime<deep_gemm::LockedAscend> : public Runtime<Ascend> {
    using Base = Runtime<Ascend>;
    mutable std::mutex mutex_;
    mutable std::string active_cache_env_;
    mutable std::shared_ptr<DiskCache> override_disk_cache_;

    const DiskCache& current_disk_cache_locked() const {
        const auto cur_env = env.get<std::string>("JIT_CACHE_DIR").value_or("");
        if (cur_env != active_cache_env_) {
            active_cache_env_ = cur_env;
            override_disk_cache_ = std::make_shared<DiskCache>(DiskCache::from_env(env));
        }
        return override_disk_cache_ != nullptr ? *override_disk_cache_ : disk_cache;
    }

    static bool probe_committed(const DiskCache& cache,
                                const std::string& name,
                                const std::string& key,
                                std::filesystem::path& hit_path) {
        const auto entry_name = std::format("{}.{}", name, key);
        for (const auto& dir : cache.paths) {
            const auto candidate = dir / "cache" / entry_name;
            if (std::filesystem::exists(candidate / kCommitFileName)) {
                try_update_mtime(candidate / kCommitFileName);
                hit_path = candidate;
                return true;
            }
        }
        return false;
    }

    std::filesystem::path compile_to_disk(const std::string& name,
                                          const std::string& source,
                                          const std::string& key,
                                          const CompilerOptions& options) const {
        std::shared_ptr<DiskCache> cache_holder;
        const DiskCache* cache_ptr = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            cache_ptr = &current_disk_cache_locked();
            cache_holder = override_disk_cache_;
        }

        std::filesystem::path hit_path;
        if (probe_committed(*cache_ptr, name, key, hit_path))
            return hit_path;

        const auto lock_path = cache_ptr->paths[0] / "locks" / std::format("{}.{}.lock", name, key);
        deep_gemm::ScopedCompileLock compile_lock;
        {
            [[maybe_unused]] GilScopedRelease gil_release;
            compile_lock = deep_gemm::ScopedCompileLock(lock_path);
        }

        auto entry = cache_ptr->entry(name, key);
        if (entry.hit)
            return entry.path;

        backend.compile(source, entry.path, env, config, options);

        [[maybe_unused]] GilScopedRelease gil_release;
        return entry.commit();
    }

public:
    explicit Runtime(Config cfg)
        : Base(std::move(cfg)),
          active_cache_env_(env.get<std::string>("JIT_CACHE_DIR").value_or("")) {}

    std::shared_ptr<Kernel> compile(const std::string& name,
                                    const std::string& source,
                                    const CompilerOptions& override_options = {}) {
        const auto options = default_compiler_options.override_with(override_options);
        std::string key;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            key = cache_key(source, options);
            if (const auto it = mem_cache.cache.find(key); it != mem_cache.cache.end())
                return it->second;
        }
        const auto compiled_dir = compile_to_disk(name, source, key, options);
        auto loaded = Ascend::load(compiled_dir, env);
        std::lock_guard<std::mutex> lock(mutex_);
        auto [it, _] = mem_cache.cache.emplace(key, std::move(loaded));
        return it->second;
    }

    std::filesystem::path compile_without_load(const std::string& name,
                                               const std::string& source,
                                               const CompilerOptions& override_options = {}) {
        const auto options = default_compiler_options.override_with(override_options);
        std::string key;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            key = cache_key(source, options);
        }
        return compile_to_disk(name, source, key, options);
    }
};

} // namespace deep_jit

namespace deep_gemm {

using AscendJIT = deep_jit::Runtime<LockedAscend>;

inline deep_jit::LazyInit<AscendJIT> jit(nullptr);

class Runtime {
    int num_sms = 0;
    int compile_only_num_sms = 0;
    int arch = 0;
    bool dry_run = false;
    bool deterministic_algorithms = false;

public:
    int get_npu_arch() const {
        return arch == 0 ? jit->device.get_npu_arch() : arch;
    }

    void set_npu_arch(const int& new_arch) {
        arch = new_arch;
        jit->default_compiler_options.arch = get_npu_arch();
    }

    int get_device_num_sms() const {
        const int cube_cores = jit->device.get_num_cube_cores();
        return cube_cores > 0 ? cube_cores : jit->device.get_num_sms();
    }

    int get_num_sms() const {
        if (compile_only_num_sms > 0)
            return compile_only_num_sms;
        return num_sms == 0 ? get_device_num_sms() : num_sms;
    }

    int get_num_vec_cores() const {
        if (compile_only_num_sms > 0)
            return compile_only_num_sms * static_cast<int>(kNumSubAIVsPerAIC);
        const int device_aic = get_device_num_sms();
        const int device_aiv = jit->device.get_num_vec_cores();
        DJ_HOST_ASSERT(device_aic > 0 and device_aiv == device_aic * static_cast<int>(kNumSubAIVsPerAIC),
                       "Device AIC/AIV mismatch: got {} Cube cores and {} Vector cores", device_aic, device_aiv);
        return num_sms == 0 ? device_aiv : num_sms * static_cast<int>(kNumSubAIVsPerAIC);
    }

    std::pair<int, int> get_core_topology() const {
        return {get_num_sms(), get_num_vec_cores()};
    }

    void set_num_sms(const int& n) {
        DJ_HOST_ASSERT(compile_only_num_sms == 0,
                       "Disable compile-only topology specialization before calling set_num_sms");
        DJ_HOST_ASSERT(n > 0 and n <= get_device_num_sms());
        num_sms = n;
    }

    // Narrowly scoped AOT compile-only topology override (cannot load or launch kernels).
    void set_compile_only_num_sms(const int& n) {
        if (n == 0) {
            compile_only_num_sms = 0;
            return;
        }
        DJ_HOST_ASSERT(dry_run, "Compile-only topology specialization requires dry-run mode");
        DJ_HOST_ASSERT(n > 0 and is_valid_950_ai_cores(static_cast<uint32_t>(n)),
                       "Compile-only specialization requires an even AIC count in [2, {}], got {}",
                       kMaxSupportedAICores, n);
        compile_only_num_sms = n;
    }

    int get_compile_only_num_sms() const {
        return compile_only_num_sms;
    }

    bool is_compile_only() const {
        return compile_only_num_sms > 0;
    }

    void set_dry_run(const bool value) {
        if (not value)
            DJ_HOST_ASSERT(compile_only_num_sms == 0,
                           "Reset compile_only_num_sms to 0 before disabling dry-run mode");
        dry_run = value;
    }

    bool get_dry_run() const {
        return dry_run;
    }

    void use_deterministic_algorithms(const bool enabled) {
        deterministic_algorithms = enabled;
    }

    bool get_deterministic_algorithms() const {
        return deterministic_algorithms;
    }

    static constexpr int kMkAlignment = 256;

    static int get_mk_alignment_for_contiguous_layout() {
        return kMkAlignment;
    }

    static void set_mk_alignment_for_contiguous_layout(const int& mk_alignment) {
        if (mk_alignment != kMkAlignment)
            DJ_PANIC("mk_alignment is fixed at {} currently, but attempted to set it to {}", kMkAlignment, mk_alignment);
        DJ_HOST_ASSERT(mk_alignment % 64 == 0);
    }

    static int get_theoretical_mk_alignment_for_contiguous_layout() {
        return kMkAlignment;
    }
};

inline auto runtime = deep_jit::LazyInit<Runtime>([] { return std::make_shared<Runtime>(); });

inline void init_jit(const std::string& version, const std::string& library_root_path) {
    const auto library_root = std::filesystem::absolute(library_root_path).lexically_normal();
    const auto include_dir = library_root / "include";
    const deep_jit::Config config(library_root, "DG", version, {include_dir}, {"deep_gemm/"});

    jit = deep_jit::LazyInit<AscendJIT>([config] {
        auto jit_runtime = std::make_shared<AscendJIT>(config);
        jit_runtime->default_compiler_options.extra_bisheng_flags.emplace_back(
            "--cce-disable-vf-stack-reserved-ubuf");
        jit_runtime->default_compiler_options.extra_bisheng_flags.emplace_back("-std=c++20");
        if (deep_jit::get_env<bool>("DG_JIT_WITH_LINEINFO"))
            jit_runtime->default_compiler_options.debug_info = true;
        return jit_runtime;
    });
}

aclrtStream get_current_npu_stream();

template <typename T = void, typename TensorLike>
inline T* raw_data_ptr(const TensorLike& tensor) {
    return tensor.is_meta() ? nullptr : static_cast<T*>(tensor.data_ptr());
}

// Replicate compact kernel arguments across kNumArgCopies x kArgCopyStrideBytes slices to avoid 96-core cold-L2 contention.
template <typename KernelPtr, typename Args>
inline void launch_replicated(const KernelPtr& kernel,
                              const deep_jit::ascend::LaunchOptions& options, const Args& args) {
    DJ_HOST_ASSERT(not runtime->is_compile_only(),
                   "Cannot launch a kernel under compile-only topology specialization");
    static_assert(std::is_trivially_copyable_v<Args> and sizeof(Args) <= kArgCopyStrideBytes and
                  alignof(Args) <= kArgCopyStrideBytes);
    struct alignas(kArgCopyStrideBytes) Slot { uint8_t bytes[kArgCopyStrideBytes]; };
    Slot slot{};
    std::memcpy(slot.bytes, &args, sizeof(args));
    std::array<Slot, kNumArgCopies> replicated;
    replicated.fill(slot);
    jit->launch(kernel, options, replicated);
}

} // namespace deep_gemm
