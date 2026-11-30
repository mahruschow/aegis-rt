#include "aegis/backends/ort_backend.hpp"
#include "aegis/core/telemetry.hpp"

#include <stdexcept>
#include <unordered_map>

namespace aegis::backends {

OrtBackend::OrtBackend(const std::string& onnx_path,
                       ExecutionProvider provider,
                       int input_width,
                       int input_height,
                       int intra_op_threads)
    : OrtBackend(onnx_path,
                 Options{
                     provider,
                     input_width,
                     input_height,
                     intra_op_threads,
                     10,
                     false,
                     true,
                     true,
                     false,
                     "aegis_ort_profile"}) {}

OrtBackend::OrtBackend(const std::string& onnx_path, const Options& options)
    : input_w_(options.input_width),
      input_h_(options.input_height),
      profiling_enabled_(options.enable_profiling),
      env_(ORT_LOGGING_LEVEL_WARNING, "aegis_ort"),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {

    session_opts_.SetIntraOpNumThreads(options.intra_op_threads);
    session_opts_.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    session_opts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_opts_.EnableMemPattern();
    session_opts_.EnableCpuMemArena();
    session_opts_.AddConfigEntry("session.set_denormal_as_zero", "1");
    session_opts_.AddConfigEntry("session.intra_op.allow_spinning", "1");

    if (profiling_enabled_) {
        session_opts_.EnableProfiling(options.profile_prefix.c_str());
    }

    backend_name_ = "ORT-CPU-FP32";
    if (options.provider == ExecutionProvider::kCoreML) {
#if defined(__APPLE__)
        try {
            std::unordered_map<std::string, std::string> coreml_opts;
            coreml_opts["MLComputeUnits"] = "ALL";
            coreml_opts["ModelFormat"] = options.coreml_mlprogram ? "MLProgram" : "NeuralNetwork";
            coreml_opts["RequireStaticInputShapes"] = options.coreml_static_shapes ? "1" : "0";
            coreml_opts["AllowLowPrecisionAccumulationOnGPU"] =
                options.coreml_low_precision_gpu ? "1" : "0";
            coreml_opts["SpecializationStrategy"] = "FastPrediction";
            session_opts_.AppendExecutionProvider("CoreML", coreml_opts);
            backend_name_ = options.coreml_mlprogram ? "ORT-CoreML-MLProgram" : "ORT-CoreML-ANE";
        } catch (const Ort::Exception&) {
            backend_name_ = "ORT-CPU-FP32 (CoreML fallback)";
        }
#endif
    } else if (options.provider == ExecutionProvider::kCuda) {
#if defined(AEGIS_ENABLE_CUDA)
        try {
            OrtCUDAProviderOptions cuda_opts{};
            cuda_opts.device_id = 0;
            session_opts_.AppendExecutionProvider_CUDA(cuda_opts);
            backend_name_ = "ORT-CUDA-FP32";
        } catch (const Ort::Exception&) {
            backend_name_ = "ORT-CPU-FP32 (CUDA fallback)";
        }
#else
        backend_name_ = "ORT-CPU-FP32 (CUDA disabled at compile time)";
#endif
    }

    session_ = std::make_unique<Ort::Session>(env_, onnx_path.c_str(), session_opts_);

    Ort::AllocatorWithDefaultOptions allocator;
    auto in_name_alloc = session_->GetInputNameAllocated(0, allocator);
    auto out_name_alloc = session_->GetOutputNameAllocated(0, allocator);
    input_name_ = in_name_alloc.get();
    output_name_ = out_name_alloc.get();
    input_names_[0] = input_name_.c_str();
    output_names_[0] = output_name_.c_str();

    // Query output grid shape [1, 5, GridH, GridW]
    auto out_shape = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    int out_channels = 5;
    if (out_shape.size() == 4 && out_shape[2] > 0 && out_shape[3] > 0) {
        if (out_shape[1] > 0) {
            out_channels = static_cast<int>(out_shape[1]);
        }
        grid_h_ = static_cast<int>(out_shape[2]);
        grid_w_ = static_cast<int>(out_shape[3]);
    } else {
        grid_h_ = input_h_ / 16;
        grid_w_ = input_w_ / 16;
    }

    // Precompute separable letterbox/bilinear LUT for standard camera geometry (zero alloc in infer())
    preprocess_plan_.configure(core::kCameraWidth, core::kCameraHeight, input_w_, input_h_);

    // Pre-allocate contiguous NCHW input & output float buffers and bind persistent Ort::Value wrappers
    input_nchw_buffer_.resize(static_cast<std::size_t>(3) * input_h_ * input_w_, 0.0f);
    const std::array<int64_t, 4> in_shape{1, 3, input_h_, input_w_};
    input_tensor_ = Ort::Value::CreateTensor<float>(
        mem_info_,
        input_nchw_buffer_.data(),
        input_nchw_buffer_.size(),
        in_shape.data(),
        in_shape.size());

    output_nchw_buffer_.resize(static_cast<std::size_t>(out_channels) * grid_h_ * grid_w_, 0.0f);
    const std::array<int64_t, 4> out_tensor_shape{1, out_channels, grid_h_, grid_w_};
    output_tensor_ = Ort::Value::CreateTensor<float>(
        mem_info_,
        output_nchw_buffer_.data(),
        output_nchw_buffer_.size(),
        out_tensor_shape.data(),
        out_tensor_shape.size());

    // Warm up execution provider (triggers CoreML / XNNPACK / CUDA kernel compilation)
    for (int i = 0; i < options.warmup_runs; ++i) {
        session_->Run(
            run_options_,
            input_names_.data(), &input_tensor_, 1,
            output_names_.data(), &output_tensor_, 1);
    }
}

core::Detection2D OrtBackend::infer(
    const uint8_t* rgb_hwc,
    int src_width,
    int src_height,
    BackendTimingsUs& out_timings) {

    if (preprocess_plan_.meta().src_w != src_width ||
        preprocess_plan_.meta().src_h != src_height) {
        preprocess_plan_.configure(src_width, src_height, input_w_, input_h_);
    }
    const LetterboxMeta& meta = preprocess_plan_.meta();

    const uint64_t t0 = core::now_ns();
    {
        AEGIS_NVTX_RANGE("CPU_Preprocess_Letterbox");
        preprocess_plan_.execute(rgb_hwc, input_nchw_buffer_.data());
    }
    const uint64_t t1 = core::now_ns();

    {
        AEGIS_NVTX_RANGE("ORT_Session_Run");
        session_->Run(
            run_options_,
            input_names_.data(),
            &input_tensor_,
            1,
            output_names_.data(),
            &output_tensor_,
            1);
    }
    const uint64_t t2 = core::now_ns();

    const core::Detection2D det = decode_anchor_free_grid(
        output_nchw_buffer_.data(), grid_h_, grid_w_, meta);
    const uint64_t t3 = core::now_ns();

    out_timings.preprocess_us = static_cast<double>(t1 - t0) * 1e-3;
    out_timings.inference_us  = static_cast<double>(t2 - t1) * 1e-3;
    out_timings.decode_us     = static_cast<double>(t3 - t2) * 1e-3;

    if (stats_.inference_count == 0) {
        stats_.min_inference_us = out_timings.inference_us;
        stats_.max_inference_us = out_timings.inference_us;
    } else {
        if (out_timings.inference_us < stats_.min_inference_us) {
            stats_.min_inference_us = out_timings.inference_us;
        }
        if (out_timings.inference_us > stats_.max_inference_us) {
            stats_.max_inference_us = out_timings.inference_us;
        }
    }
    ++stats_.inference_count;
    stats_.sum_preprocess_us += out_timings.preprocess_us;
    stats_.sum_inference_us  += out_timings.inference_us;
    stats_.sum_decode_us     += out_timings.decode_us;

    return det;
}

std::string OrtBackend::end_profiling() {
    if (!profiling_enabled_ || !session_) {
        return {};
    }
    Ort::AllocatorWithDefaultOptions allocator;
    auto profile_file = session_->EndProfilingAllocated(allocator);
    profiling_enabled_ = false;
    return profile_file ? std::string(profile_file.get()) : std::string{};
}

}  // namespace aegis::backends
