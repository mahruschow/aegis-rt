#include "aegis/backends/ort_backend.hpp"
#include "aegis/core/telemetry.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace aegis::backends {

namespace {

OrtBackend::Options make_default_options(OrtBackend::ExecutionProvider provider,
                                         int input_width,
                                         int input_height,
                                         int intra_op_threads) {
    OrtBackend::Options opts{};
    opts.provider = provider;
    opts.input_width = input_width;
    opts.input_height = input_height;
    opts.intra_op_threads = intra_op_threads;
    return opts;
}

[[nodiscard]] const char* coreml_compute_units_str(OrtBackend::CoreMLComputeUnits units) noexcept {
    switch (units) {
        case OrtBackend::CoreMLComputeUnits::kAll: return "ALL";
        case OrtBackend::CoreMLComputeUnits::kCpuAndNeuralEngine: return "CPU_AND_NE";
        case OrtBackend::CoreMLComputeUnits::kCpuAndGpu: return "CPU_AND_GPU";
        case OrtBackend::CoreMLComputeUnits::kCpuOnly: return "CPU_ONLY";
    }
    return "ALL";
}

[[nodiscard]] OrtBackend::LatencyPercentiles compute_window_percentiles(
    const std::array<double, OrtBackend::Stats::kLatencyWindowSize>& ring,
    std::size_t count) noexcept {

    OrtBackend::LatencyPercentiles out{};
    if (count == 0) {
        return out;
    }

    std::array<double, OrtBackend::Stats::kLatencyWindowSize> sorted{};
    std::copy_n(ring.begin(), count, sorted.begin());
    std::sort(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(count));

    double sum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        sum += sorted[i];
    }

    auto pct = [&](double q) noexcept -> double {
        const double idx = q * static_cast<double>(count - 1);
        const auto lo = static_cast<std::size_t>(std::floor(idx));
        const auto hi = static_cast<std::size_t>(std::ceil(idx));
        const double frac = idx - static_cast<double>(lo);
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    };

    out.sample_count = count;
    out.min_us = sorted[0];
    out.max_us = sorted[count - 1];
    out.mean_us = sum / static_cast<double>(count);
    out.p50_us = pct(0.50);
    out.p95_us = pct(0.95);
    out.p99_us = pct(0.99);
    return out;
}

void skip_ws(std::string_view s, std::size_t& pos) noexcept {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) {
        ++pos;
    }
}

bool parse_json_string(std::string_view s, std::size_t& pos, std::string& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') {
        return false;
    }
    ++pos;
    out.clear();
    while (pos < s.size()) {
        const char ch = s[pos++];
        if (ch == '"') {
            return true;
        }
        if (ch == '\\' && pos < s.size()) {
            const char esc = s[pos++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: out.push_back(esc); break;
            }
        } else {
            out.push_back(ch);
        }
    }
    return false;
}

std::string_view capture_balanced(std::string_view s, std::size_t& pos, char open_ch, char close_ch) noexcept {
    const std::size_t start = pos;
    int depth = 0;
    bool in_str = false;
    bool escaped = false;
    while (pos < s.size()) {
        const char ch = s[pos++];
        if (in_str) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_str = false;
            }
            continue;
        }
        if (ch == '"') {
            in_str = true;
        } else if (ch == open_ch) {
            ++depth;
        } else if (ch == close_ch) {
            --depth;
            if (depth == 0) {
                return s.substr(start, pos - start);
            }
        }
    }
    return {};
}

struct ParsedTraceEvent {
    std::string cat;
    std::string name;
    std::string op_name;
    std::string provider;
    double dur_us{0.0};
};

void parse_args_object(std::string_view args_obj, std::string& out_op_name, std::string& out_provider) {
    if (args_obj.size() < 2 || args_obj.front() != '{') {
        return;
    }
    std::size_t pos = 1;
    std::string key;
    std::string val;
    while (pos < args_obj.size()) {
        skip_ws(args_obj, pos);
        if (pos >= args_obj.size() || args_obj[pos] == '}') {
            break;
        }
        if (args_obj[pos] == ',') {
            ++pos;
            continue;
        }
        if (!parse_json_string(args_obj, pos, key)) {
            break;
        }
        skip_ws(args_obj, pos);
        if (pos >= args_obj.size() || args_obj[pos] != ':') {
            break;
        }
        ++pos;
        skip_ws(args_obj, pos);
        if (pos >= args_obj.size()) {
            break;
        }
        if (args_obj[pos] == '"') {
            if (!parse_json_string(args_obj, pos, val)) {
                break;
            }
            if (key == "op_name") {
                out_op_name = val;
            } else if (key == "provider") {
                out_provider = val;
            }
        } else if (args_obj[pos] == '{') {
            (void)capture_balanced(args_obj, pos, '{', '}');
        } else if (args_obj[pos] == '[') {
            (void)capture_balanced(args_obj, pos, '[', ']');
        } else {
            while (pos < args_obj.size() && args_obj[pos] != ',' && args_obj[pos] != '}') {
                ++pos;
            }
        }
    }
}

bool parse_trace_event(std::string_view obj, ParsedTraceEvent& out) {
    if (obj.size() < 2 || obj.front() != '{') {
        return false;
    }
    out = ParsedTraceEvent{};
    std::size_t pos = 1;
    std::string key;
    std::string val;
    while (pos < obj.size()) {
        skip_ws(obj, pos);
        if (pos >= obj.size() || obj[pos] == '}') {
            break;
        }
        if (obj[pos] == ',') {
            ++pos;
            continue;
        }
        if (!parse_json_string(obj, pos, key)) {
            break;
        }
        skip_ws(obj, pos);
        if (pos >= obj.size() || obj[pos] != ':') {
            break;
        }
        ++pos;
        skip_ws(obj, pos);
        if (pos >= obj.size()) {
            break;
        }
        if (obj[pos] == '"') {
            if (!parse_json_string(obj, pos, val)) {
                break;
            }
            if (key == "cat") {
                out.cat = val;
            } else if (key == "name") {
                out.name = val;
            }
        } else if (obj[pos] == '{') {
            const std::string_view sub = capture_balanced(obj, pos, '{', '}');
            if (key == "args") {
                parse_args_object(sub, out.op_name, out.provider);
            }
        } else if (obj[pos] == '[') {
            (void)capture_balanced(obj, pos, '[', ']');
        } else {
            const std::size_t num_start = pos;
            while (pos < obj.size() && obj[pos] != ',' && obj[pos] != '}' &&
                   !std::isspace(static_cast<unsigned char>(obj[pos]))) {
                ++pos;
            }
            if (key == "dur" && pos > num_start) {
                const std::string token(obj.substr(num_start, pos - num_start));
                out.dur_us = std::strtod(token.c_str(), nullptr);
            }
        }
    }
    return !out.cat.empty() || !out.name.empty();
}

}  // namespace

void OrtBackend::Stats::record_sample(double pre_us, double inf_us, double dec_us) noexcept {
    if (inference_count == 0) {
        min_inference_us = inf_us;
        max_inference_us = inf_us;
    } else {
        if (inf_us < min_inference_us) {
            min_inference_us = inf_us;
        }
        if (inf_us > max_inference_us) {
            max_inference_us = inf_us;
        }
    }
    ++inference_count;
    sum_preprocess_us += pre_us;
    sum_inference_us += inf_us;
    sum_decode_us += dec_us;

    preprocess_window_us[window_cursor] = pre_us;
    inference_window_us[window_cursor] = inf_us;
    decode_window_us[window_cursor] = dec_us;
    total_window_us[window_cursor] = pre_us + inf_us + dec_us;
    window_cursor = (window_cursor + 1) % kLatencyWindowSize;
    if (window_count < kLatencyWindowSize) {
        ++window_count;
    }
}

OrtBackend::LatencyPercentiles OrtBackend::Stats::inference_percentiles() const noexcept {
    return compute_window_percentiles(inference_window_us, window_count);
}

OrtBackend::LatencyPercentiles OrtBackend::Stats::preprocess_percentiles() const noexcept {
    return compute_window_percentiles(preprocess_window_us, window_count);
}

OrtBackend::LatencyPercentiles OrtBackend::Stats::decode_percentiles() const noexcept {
    return compute_window_percentiles(decode_window_us, window_count);
}

OrtBackend::LatencyPercentiles OrtBackend::Stats::total_percentiles() const noexcept {
    return compute_window_percentiles(total_window_us, window_count);
}

std::string OrtBackend::ProfileReport::format_summary(std::size_t top_n) const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "[ORT Profile] runs=" << session_runs
        << ", session_total=" << total_session_us << " us"
        << ", node_total=" << total_node_us << " us"
        << ", overhead=" << session_overhead_us << " us"
        << ", EP_offload=" << ep_offload_pct << "%\n";
    for (const auto& pv : providers) {
        const double share = (total_node_us > 0.0) ? (100.0 * pv.total_us / total_node_us) : 0.0;
        oss << "  Provider [" << pv.provider << "]"
            << " calls=" << pv.node_calls
            << " total=" << pv.total_us << " us (" << share << "%)"
            << " max=" << pv.max_us << " us\n";
    }
    const std::size_t limit = std::min(top_n, operators.size());
    for (std::size_t i = 0; i < limit; ++i) {
        const auto& op = operators[i];
        const double share = (total_node_us > 0.0) ? (100.0 * op.total_us / total_node_us) : 0.0;
        oss << "  #" << (i + 1) << " " << op.op_name << " [" << op.provider << "]"
            << " calls=" << op.calls
            << " total=" << op.total_us << " us (" << share << "%)"
            << " mean=" << op.mean_us() << " us"
            << " max=" << op.max_us << " us\n";
    }
    return oss.str();
}

OrtBackend::OrtBackend(const std::string& onnx_path,
                       ExecutionProvider provider,
                       int input_width,
                       int input_height,
                       int intra_op_threads)
    : OrtBackend(onnx_path, make_default_options(provider, input_width, input_height, intra_op_threads)) {}

OrtBackend::OrtBackend(const std::string& onnx_path, const Options& options)
    : input_w_(options.input_width),
      input_h_(options.input_height),
      profiling_enabled_(options.enable_profiling),
      env_(ORT_LOGGING_LEVEL_WARNING, "aegis_ort"),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {

    session_opts_.SetIntraOpNumThreads(options.intra_op_threads);
    session_opts_.SetInterOpNumThreads(options.inter_op_threads);
    session_opts_.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    session_opts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (options.enable_mem_pattern) {
        session_opts_.EnableMemPattern();
    } else {
        session_opts_.DisableMemPattern();
    }
    if (options.enable_cpu_mem_arena) {
        session_opts_.EnableCpuMemArena();
    } else {
        session_opts_.DisableCpuMemArena();
    }
    session_opts_.AddConfigEntry("session.set_denormal_as_zero", "1");
    session_opts_.AddConfigEntry("session.intra_op.allow_spinning", options.allow_spinning ? "1" : "0");

    if (!options.optimized_model_path.empty()) {
        const std::filesystem::path opt_path(options.optimized_model_path);
        if (!opt_path.parent_path().empty()) {
            std::filesystem::create_directories(opt_path.parent_path());
        }
        session_opts_.SetOptimizedModelFilePath(options.optimized_model_path.c_str());
    }

    if (profiling_enabled_) {
        session_opts_.EnableProfiling(options.profile_prefix.c_str());
    }

    backend_name_ = "ORT-CPU-FP32";
    if (options.provider == ExecutionProvider::kCoreML) {
#if defined(__APPLE__)
        try {
            std::unordered_map<std::string, std::string> coreml_opts;
            coreml_opts["MLComputeUnits"] = coreml_compute_units_str(options.coreml_compute_units);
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

    if (options.enable_io_binding) {
        try {
            io_binding_ = Ort::IoBinding(*session_);
            io_binding_.BindInput(input_name_.c_str(), input_tensor_);
            io_binding_.BindOutput(output_name_.c_str(), output_tensor_);
            io_binding_active_ = true;
        } catch (const Ort::Exception&) {
            io_binding_ = Ort::IoBinding(nullptr);
            io_binding_active_ = false;
        }
    }

    // Warm up execution provider (triggers CoreML / XNNPACK / CUDA kernel compilation)
    for (int i = 0; i < options.warmup_runs; ++i) {
        if (io_binding_active_) {
            session_->Run(run_options_, io_binding_);
        } else {
            session_->Run(
                run_options_,
                input_names_.data(), &input_tensor_, 1,
                output_names_.data(), &output_tensor_, 1);
        }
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
        if (io_binding_active_) {
            session_->Run(run_options_, io_binding_);
        } else {
            session_->Run(
                run_options_,
                input_names_.data(),
                &input_tensor_,
                1,
                output_names_.data(),
                &output_tensor_,
                1);
        }
    }
    const uint64_t t2 = core::now_ns();

    const core::Detection2D det = decode_anchor_free_grid(
        output_nchw_buffer_.data(), grid_h_, grid_w_, meta);
    const uint64_t t3 = core::now_ns();

    out_timings.preprocess_us = static_cast<double>(t1 - t0) * 1e-3;
    out_timings.inference_us  = static_cast<double>(t2 - t1) * 1e-3;
    out_timings.decode_us     = static_cast<double>(t3 - t2) * 1e-3;

    stats_.record_sample(out_timings.preprocess_us, out_timings.inference_us, out_timings.decode_us);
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

OrtBackend::ProfileReport OrtBackend::end_profiling_report() {
    ProfileReport report{};
    report.profile_json_path = end_profiling();
    if (report.profile_json_path.empty()) {
        return report;
    }

    std::ifstream in(report.profile_json_path, std::ios::binary);
    if (!in.is_open()) {
        return report;
    }

    const std::string json_text(
        (std::istreambuf_iterator<char>(in)),
        std::istreambuf_iterator<char>());
    const std::string_view sv(json_text);

    std::unordered_map<std::string, OperatorProfile> op_map;
    std::unordered_map<std::string, ProviderProfile> prov_map;

    std::size_t pos = 0;
    skip_ws(sv, pos);
    // Support both top-level array `[...]` and wrapper object `{"traceEvents": [...]}`
    if (pos < sv.size() && sv[pos] == '{') {
        const std::size_t key_pos = sv.find("\"traceEvents\"", pos);
        if (key_pos != std::string_view::npos) {
            const std::size_t arr_pos = sv.find('[', key_pos);
            if (arr_pos != std::string_view::npos) {
                pos = arr_pos;
            }
        }
    }

    while (pos < sv.size()) {
        const std::size_t open = sv.find('{', pos);
        if (open == std::string_view::npos) {
            break;
        }
        pos = open;
        const std::string_view event_obj = capture_balanced(sv, pos, '{', '}');
        if (event_obj.empty()) {
            break;
        }

        ParsedTraceEvent ev{};
        if (!parse_trace_event(event_obj, ev)) {
            continue;
        }

        if (ev.cat == "Session" && ev.name == "model_run") {
            ++report.session_runs;
            report.total_session_us += ev.dur_us;
        } else if (ev.cat == "Node") {
            const std::string op = ev.op_name.empty() ? ev.name : ev.op_name;
            const std::string prov = ev.provider.empty() ? std::string("Unknown") : ev.provider;
            const std::string key = op + '\0' + prov;
            auto& entry = op_map[key];
            if (entry.calls == 0) {
                entry.op_name = op;
                entry.provider = prov;
            }
            ++entry.calls;
            entry.total_us += ev.dur_us;
            entry.max_us = std::max(entry.max_us, ev.dur_us);

            auto& p_entry = prov_map[prov];
            if (p_entry.node_calls == 0) {
                p_entry.provider = prov;
            }
            ++p_entry.node_calls;
            p_entry.total_us += ev.dur_us;
            p_entry.max_us = std::max(p_entry.max_us, ev.dur_us);

            report.total_node_us += ev.dur_us;
            if (!ev.provider.empty() && ev.provider.find("CPU") == std::string::npos) {
                report.ep_offload_us += ev.dur_us;
            } else {
                report.cpu_fallback_us += ev.dur_us;
            }
        }
    }

    report.session_overhead_us = std::max(0.0, report.total_session_us - report.total_node_us);
    if (report.total_node_us > 0.0) {
        report.ep_offload_pct = 100.0 * report.ep_offload_us / report.total_node_us;
    }

    report.providers.reserve(prov_map.size());
    for (auto& kv : prov_map) {
        report.providers.push_back(std::move(kv.second));
    }
    std::sort(report.providers.begin(), report.providers.end(),
              [](const ProviderProfile& a, const ProviderProfile& b) {
                  if (a.total_us != b.total_us) {
                      return a.total_us > b.total_us;
                  }
                  return a.provider < b.provider;
              });

    report.operators.reserve(op_map.size());
    for (auto& kv : op_map) {
        report.operators.push_back(std::move(kv.second));
    }
    std::sort(report.operators.begin(), report.operators.end(),
              [](const OperatorProfile& a, const OperatorProfile& b) {
                  if (a.total_us != b.total_us) {
                      return a.total_us > b.total_us;
                  }
                  return a.op_name < b.op_name;
              });
    return report;
}

}  // namespace aegis::backends
