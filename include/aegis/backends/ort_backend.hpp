#pragma once

#include "aegis/backends/i_backend.hpp"

#include <onnxruntime_cxx_api.h>

#include <array>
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
 */
class OrtBackend final : public IPerceptionBackend {
public:
    enum class ExecutionProvider {
        kCpu,
        kCoreML,
        kCuda
    };

    struct Options {
        ExecutionProvider provider{ExecutionProvider::kCpu};
        int input_width{320};
        int input_height{320};
        int intra_op_threads{2};
        int warmup_runs{10};
        bool coreml_mlprogram{false};
        bool coreml_static_shapes{true};
        bool coreml_low_precision_gpu{true};
        bool enable_profiling{false};
        std::string profile_prefix{"aegis_ort_profile"};
    };

    struct Stats {
        std::uint64_t inference_count{0};
        double sum_preprocess_us{0.0};
        double sum_inference_us{0.0};
        double sum_decode_us{0.0};
        double min_inference_us{0.0};
        double max_inference_us{0.0};

        [[nodiscard]] double mean_preprocess_us() const noexcept {
            return inference_count ? (sum_preprocess_us / static_cast<double>(inference_count)) : 0.0;
        }
        [[nodiscard]] double mean_inference_us() const noexcept {
            return inference_count ? (sum_inference_us / static_cast<double>(inference_count)) : 0.0;
        }
        [[nodiscard]] double mean_decode_us() const noexcept {
            return inference_count ? (sum_decode_us / static_cast<double>(inference_count)) : 0.0;
        }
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

    /**
     * @brief Flush ORT Chrome-trace profiling output if `enable_profiling` was enabled.
     * @return Path to generated profile JSON file, or empty string if profiling is disabled.
     */
    [[nodiscard]] std::string end_profiling();

private:
    int input_w_;
    int input_h_;
    int grid_w_{20};
    int grid_h_{20};
    bool profiling_enabled_{false};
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

    // Pre-allocated input/output tensor buffers & LUT plan — zero heap allocations during infer()
    CpuPreprocessPlan preprocess_plan_{};
    std::vector<float> input_nchw_buffer_;
    std::vector<float> output_nchw_buffer_;
    Ort::Value input_tensor_{nullptr};
    Ort::Value output_tensor_{nullptr};
    Stats stats_{};
};

}  // namespace aegis::backends
