#pragma once

#include "aegis/backends/i_backend.hpp"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace aegis::backends {

/**
 * @brief Zero-allocation C++ ONNX Runtime perception backend.
 *
 * Supports:
 *  - CPU Execution Provider (deterministic baseline on macOS ARM64 & Linux x86_64)
 *  - CoreML Execution Provider (Apple Silicon Neural Engine / Metal GPU acceleration)
 *  - CUDA Execution Provider (Linux baseline comparison against TensorRT)
 *
 * Optimization & profiling features:
 *  - Pre-bound `Ort::IoBinding` for zero-overhead tensor dispatch on the hot path
 *  - Fixed-capacity rolling latency percentile window (p50/p95/p99) with zero heap allocs
 *  - Structured ORT Chrome-trace profiler report summarizing per-operator hotspots & EP offload %
 *  - Optional serialized optimized-graph output (`SetOptimizedModelFilePath`)
 */
class OrtBackend final : public IPerceptionBackend {
public:
    enum class ExecutionProvider {
        kCpu,
        kCoreML,
        kCuda
    };

    enum class CoreMLComputeUnits {
        kAll,
        kCpuAndNeuralEngine,
        kCpuAndGpu,
        kCpuOnly
    };

    struct Options {
        ExecutionProvider provider{ExecutionProvider::kCpu};
        int input_width{320};
        int input_height{320};
        int intra_op_threads{2};
        int inter_op_threads{1};
        int warmup_runs{10};
        bool coreml_mlprogram{false};
        bool coreml_static_shapes{true};
        bool coreml_low_precision_gpu{true};
        CoreMLComputeUnits coreml_compute_units{CoreMLComputeUnits::kAll};
        bool enable_io_binding{true};
        bool enable_mem_pattern{true};
        bool enable_cpu_mem_arena{true};
        bool allow_spinning{true};
        bool enable_profiling{false};
        std::string profile_prefix{"aegis_ort_profile"};
        std::string optimized_model_path{};
    };

    struct LatencyPercentiles {
        std::size_t sample_count{0};
        double min_us{0.0};
        double mean_us{0.0};
        double p50_us{0.0};
        double p95_us{0.0};
        double p99_us{0.0};
        double max_us{0.0};
    };

    struct Stats {
        static constexpr std::size_t kLatencyWindowSize = 512;

        std::uint64_t inference_count{0};
        double sum_preprocess_us{0.0};
        double sum_inference_us{0.0};
        double sum_decode_us{0.0};
        double min_inference_us{0.0};
        double max_inference_us{0.0};

        std::size_t window_count{0};
        std::size_t window_cursor{0};
        std::array<double, kLatencyWindowSize> preprocess_window_us{};
        std::array<double, kLatencyWindowSize> inference_window_us{};
        std::array<double, kLatencyWindowSize> decode_window_us{};
        std::array<double, kLatencyWindowSize> total_window_us{};

        void record_sample(double pre_us, double inf_us, double dec_us) noexcept;

        [[nodiscard]] double mean_preprocess_us() const noexcept {
            return inference_count ? (sum_preprocess_us / static_cast<double>(inference_count)) : 0.0;
        }
        [[nodiscard]] double mean_inference_us() const noexcept {
            return inference_count ? (sum_inference_us / static_cast<double>(inference_count)) : 0.0;
        }
        [[nodiscard]] double mean_decode_us() const noexcept {
            return inference_count ? (sum_decode_us / static_cast<double>(inference_count)) : 0.0;
        }
        [[nodiscard]] double mean_total_us() const noexcept {
            return inference_count
                       ? ((sum_preprocess_us + sum_inference_us + sum_decode_us) /
                          static_cast<double>(inference_count))
                       : 0.0;
        }

        [[nodiscard]] LatencyPercentiles inference_percentiles() const noexcept;
        [[nodiscard]] LatencyPercentiles preprocess_percentiles() const noexcept;
        [[nodiscard]] LatencyPercentiles decode_percentiles() const noexcept;
        [[nodiscard]] LatencyPercentiles total_percentiles() const noexcept;
    };

    struct OperatorProfile {
        std::string op_name;
        std::string provider;
        std::uint64_t calls{0};
        double total_us{0.0};
        double max_us{0.0};

        [[nodiscard]] double mean_us() const noexcept {
            return calls ? (total_us / static_cast<double>(calls)) : 0.0;
        }
    };

    struct ProviderProfile {
        std::string provider;
        std::uint64_t node_calls{0};
        double total_us{0.0};
        double max_us{0.0};
    };

    struct ProfileReport {
        std::string profile_json_path;
        std::uint64_t session_runs{0};
        double total_session_us{0.0};
        double total_node_us{0.0};
        double ep_offload_us{0.0};
        double cpu_fallback_us{0.0};
        double session_overhead_us{0.0};
        double ep_offload_pct{0.0};
        std::vector<ProviderProfile> providers;
        std::vector<OperatorProfile> operators;

        [[nodiscard]] std::string format_summary(std::size_t top_n = 8) const;
    };

    explicit OrtBackend(const std::string& onnx_path, const Options& options);

    OrtBackend(const std::string& onnx_path,
               ExecutionProvider provider = ExecutionProvider::kCpu,
               int input_width = 320,
               int input_height = 320,
               int intra_op_threads = 2);

    OrtBackend(const OrtBackend&) = delete;
    OrtBackend& operator=(const OrtBackend&) = delete;

    [[nodiscard]] std::string name() const override { return backend_name_; }

    [[nodiscard]] core::Detection2D infer(
        const uint8_t* rgb_hwc,
        int src_width,
        int src_height,
        BackendTimingsUs& out_timings) override;

    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = Stats{}; }
    [[nodiscard]] bool is_exact_2x_preprocess() const noexcept {
        return preprocess_plan_.is_exact_2x_box();
    }
    [[nodiscard]] bool is_identity_preprocess() const noexcept {
        return preprocess_plan_.is_identity_copy();
    }
    [[nodiscard]] bool is_unscaled_preprocess() const noexcept {
        return preprocess_plan_.is_unscaled_copy();
    }
    [[nodiscard]] bool io_binding_active() const noexcept {
        return io_binding_active_;
    }

    /**
     * @brief Flush ORT Chrome-trace profiling output if `enable_profiling` was enabled.
     * @return Path to generated profile JSON file, or empty string if profiling is disabled.
     */
    [[nodiscard]] std::string end_profiling();

    /**
     * @brief Flush ORT Chrome-trace profiling output and parse per-operator hotspots & EP offload.
     */
    [[nodiscard]] ProfileReport end_profiling_report();

private:
    int input_w_;
    int input_h_;
    int grid_w_{20};
    int grid_h_{20};
    bool profiling_enabled_{false};
    bool io_binding_active_{false};
    std::string backend_name_;

    Ort::Env env_;
    Ort::SessionOptions session_opts_;
    Ort::RunOptions run_options_{nullptr};
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo mem_info_;

    std::string input_name_;
    std::string output_name_;
    std::array<const char*, 1> input_names_{};
    std::array<const char*, 1> output_names_{};

    // Pre-allocated input/output tensor buffers, IoBinding & LUT plan — zero heap allocations during infer()
    CpuPreprocessPlan preprocess_plan_{};
    std::vector<float> input_nchw_buffer_;
    std::vector<float> output_nchw_buffer_;
    Ort::Value input_tensor_{nullptr};
    Ort::Value output_tensor_{nullptr};
    Ort::IoBinding io_binding_{nullptr};
    Stats stats_{};
};

}  // namespace aegis::backends
