#include "aegis/backends/ort_backend.hpp"
#include "aegis/core/frame_types.hpp"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

std::string resolve_onnx_path() {
#if defined(AEGIS_DEFAULT_ONNX_PATH)
    if (std::filesystem::exists(AEGIS_DEFAULT_ONNX_PATH)) {
        return AEGIS_DEFAULT_ONNX_PATH;
    }
#endif
    const std::string rel = "assets/models/aegis_detector.onnx";
    if (std::filesystem::exists(rel)) {
        return rel;
    }
    return {};
}

void verify_backend(aegis::backends::OrtBackend& backend, const std::string& label) {
    using namespace aegis;
    std::mt19937 rng(2026);
    std::uniform_int_distribution<int> pix_dist(0, 255);

    std::vector<uint8_t> frame_640(core::kRgbFrameBytes);
    for (auto& b : frame_640) {
        b = static_cast<uint8_t>(pix_dist(rng));
    }

    backend.reset_stats();
    assert(backend.stats().inference_count == 0);
    assert(backend.stats().inference_percentiles().sample_count == 0);
    assert(backend.is_exact_2x_preprocess());
    assert(!backend.is_identity_preprocess());
    assert(!backend.is_unscaled_preprocess());
    assert(backend.io_binding_active());

    backends::BackendTimingsUs t0{};
    const auto det0 = backend.infer(frame_640.data(), core::kCameraWidth, core::kCameraHeight, t0);
    assert(std::isfinite(t0.preprocess_us) && t0.preprocess_us >= 0.0);
    assert(std::isfinite(t0.inference_us) && t0.inference_us > 0.0);
    assert(std::isfinite(t0.decode_us) && t0.decode_us >= 0.0);

    // Repeat inference on identical frame: pre-bound input/output tensors must produce identical output
    constexpr int kBenchRuns = 20;
    for (int i = 0; i < kBenchRuns; ++i) {
        backends::BackendTimingsUs t{};
        const auto det_i = backend.infer(frame_640.data(), core::kCameraWidth, core::kCameraHeight, t);
        assert(det_i.valid == det0.valid);
        assert(std::abs(det_i.confidence - det0.confidence) < 1e-5f);
        assert(std::abs(det_i.cx_px - det0.cx_px) < 1e-4f);
        assert(std::abs(det_i.cy_px - det0.cy_px) < 1e-4f);
    }

    // Exercise dynamic resolution change:
    // 320x320 (exact identity) -> 320x240 (unscaled letterbox) -> 400x300 (general bilinear) -> 640x480 (2x box)
    std::vector<uint8_t> frame_id(320 * 320 * 3, 140);
    backends::BackendTimingsUs t_id{};
    (void)backend.infer(frame_id.data(), 320, 320, t_id);
    assert(backend.is_identity_preprocess());
    assert(backend.is_unscaled_preprocess());
    assert(!backend.is_exact_2x_preprocess());

    std::vector<uint8_t> frame_320(320 * 240 * 3, 180);
    backends::BackendTimingsUs t_small{};
    (void)backend.infer(frame_320.data(), 320, 240, t_small);
    assert(!backend.is_exact_2x_preprocess());
    assert(!backend.is_identity_preprocess());
    assert(backend.is_unscaled_preprocess());

    std::vector<uint8_t> frame_400(400 * 300 * 3, 160);
    backends::BackendTimingsUs t_bil{};
    (void)backend.infer(frame_400.data(), 400, 300, t_bil);
    assert(!backend.is_exact_2x_preprocess());
    assert(!backend.is_identity_preprocess());
    assert(!backend.is_unscaled_preprocess());

    backends::BackendTimingsUs t_restored{};
    const auto det_restored = backend.infer(frame_640.data(), core::kCameraWidth, core::kCameraHeight, t_restored);
    assert(backend.is_exact_2x_preprocess());
    assert(!backend.is_identity_preprocess());
    assert(!backend.is_unscaled_preprocess());
    assert(det_restored.valid == det0.valid);
    assert(std::abs(det_restored.confidence - det0.confidence) < 1e-5f);

    const auto& st = backend.stats();
    assert(st.inference_count == static_cast<std::uint64_t>(1 + kBenchRuns + 4));
    assert(st.min_inference_us > 0.0);
    assert(st.min_inference_us <= st.mean_inference_us());
    assert(st.mean_inference_us() <= st.max_inference_us);
    assert(st.mean_preprocess_us() > 0.0);
    assert(st.mean_decode_us() >= 0.0);
    assert(st.mean_total_us() >= st.mean_inference_us());

    const auto inf_pct = st.inference_percentiles();
    const auto pre_pct = st.preprocess_percentiles();
    const auto dec_pct = st.decode_percentiles();
    const auto tot_pct = st.total_percentiles();
    assert(inf_pct.sample_count == st.inference_count);
    assert(inf_pct.min_us <= inf_pct.p50_us && inf_pct.p50_us <= inf_pct.p95_us);
    assert(inf_pct.p95_us <= inf_pct.p99_us && inf_pct.p99_us <= inf_pct.max_us);
    assert(pre_pct.sample_count == st.inference_count);
    assert(pre_pct.min_us <= pre_pct.p50_us && pre_pct.p50_us <= pre_pct.max_us);
    assert(dec_pct.sample_count == st.inference_count);
    assert(dec_pct.min_us <= dec_pct.p50_us && dec_pct.p50_us <= dec_pct.max_us);
    assert(tot_pct.sample_count == st.inference_count);
    assert(tot_pct.min_us <= tot_pct.p50_us && tot_pct.p50_us <= tot_pct.p99_us);
    assert(tot_pct.p99_us <= tot_pct.max_us);
    assert(tot_pct.mean_us >= inf_pct.mean_us);

    std::cout << "[PASS] test_ort_backend (" << label << "): pre_p50="
              << pre_pct.p50_us << " us, inf_p50="
              << inf_pct.p50_us << " us, dec_p50="
              << dec_pct.p50_us << " us, tot_p99="
              << tot_pct.p99_us << " us.\n";
}

void verify_stats_ring_wraparound() {
    aegis::backends::OrtBackend::Stats st{};
    assert(st.inference_percentiles().sample_count == 0);
    assert(st.preprocess_percentiles().sample_count == 0);

    // Fill window with 512 high-latency warmup outliers [1000..1511] us
    constexpr std::size_t kWin = aegis::backends::OrtBackend::Stats::kLatencyWindowSize;
    for (std::size_t i = 0; i < kWin; ++i) {
        st.record_sample(500.0 + static_cast<double>(i),
                         1000.0 + static_cast<double>(i),
                         5.0);
    }
    const auto warm_pct = st.inference_percentiles();
    assert(warm_pct.sample_count == kWin);
    assert(std::abs(warm_pct.min_us - 1000.0) < 1e-9);
    assert(std::abs(warm_pct.max_us - 1511.0) < 1e-9);

    // Overwrite entire ring buffer with 512 steady-state samples [10..521] us
    for (std::size_t i = 0; i < kWin; ++i) {
        st.record_sample(1.0 + static_cast<double>(i),
                         10.0 + static_cast<double>(i),
                         2.0);
    }
    assert(st.inference_count == 2 * kWin);
    const auto steady_inf = st.inference_percentiles();
    const auto steady_pre = st.preprocess_percentiles();
    const auto steady_dec = st.decode_percentiles();
    const auto steady_tot = st.total_percentiles();
    assert(steady_inf.sample_count == kWin);
    assert(std::abs(steady_inf.min_us - 10.0) < 1e-9);
    assert(std::abs(steady_inf.max_us - 521.0) < 1e-9);
    assert(std::abs(steady_inf.mean_us - 265.5) < 1e-9);
    assert(std::abs(steady_inf.p50_us - 265.5) < 1e-9);
    assert(std::abs(steady_pre.min_us - 1.0) < 1e-9);
    assert(std::abs(steady_pre.max_us - 512.0) < 1e-9);
    assert(std::abs(steady_dec.min_us - 2.0) < 1e-9);
    assert(std::abs(steady_dec.max_us - 2.0) < 1e-9);
    assert(std::abs(steady_tot.min_us - 13.0) < 1e-9);
    assert(std::abs(steady_tot.max_us - 1035.0) < 1e-9);
    assert(std::abs(steady_tot.p50_us - 524.0) < 1e-9);
    assert(steady_inf.min_us <= steady_inf.p50_us && steady_inf.p50_us <= steady_inf.p95_us);
    assert(steady_inf.p95_us <= steady_inf.p99_us && steady_inf.p99_us <= steady_inf.max_us);

    std::cout << "[PASS] test_ort_backend (stats_ring_wraparound): "
              << "512-sample eviction & exact percentiles verified.\n";
}

}  // namespace

int main() {
    verify_stats_ring_wraparound();

    const std::string onnx_path = resolve_onnx_path();
    if (onnx_path.empty()) {
        std::cout << "[SKIP] test_ort_backend: aegis_detector.onnx not present on disk.\n";
        return 0;
    }

    aegis::backends::OrtBackend cpu_backend(
        onnx_path, aegis::backends::OrtBackend::ExecutionProvider::kCpu);
    verify_backend(cpu_backend, cpu_backend.name());

#if defined(__APPLE__)
    aegis::backends::OrtBackend coreml_backend(
        onnx_path, aegis::backends::OrtBackend::ExecutionProvider::kCoreML);
    verify_backend(coreml_backend, coreml_backend.name());

    aegis::backends::OrtBackend::Options ane_opts{};
    ane_opts.provider = aegis::backends::OrtBackend::ExecutionProvider::kCoreML;
    ane_opts.coreml_compute_units = aegis::backends::OrtBackend::CoreMLComputeUnits::kAll;
    ane_opts.warmup_runs = 2;
    ane_opts.enable_profiling = true;
    ane_opts.profile_prefix = (std::filesystem::temp_directory_path() / "aegis_ort_ane_prof").string();
    aegis::backends::OrtBackend ane_backend(onnx_path, ane_opts);
    std::vector<uint8_t> ane_frame(aegis::core::kRgbFrameBytes, 96);
    aegis::backends::BackendTimingsUs ane_t{};
    (void)ane_backend.infer(ane_frame.data(), aegis::core::kCameraWidth, aegis::core::kCameraHeight, ane_t);
    const auto ane_report = ane_backend.end_profiling_report();
    assert(!ane_report.profile_json_path.empty());
    assert(ane_report.session_runs == 3);
    assert(ane_report.total_session_us > 0.0);
    assert(ane_report.ep_offload_us > 0.0);
    assert(ane_report.session_overhead_us >= 0.0);
    assert(ane_report.ep_offload_pct > 99.0 && ane_report.ep_offload_pct <= 100.0);
    assert(!ane_report.providers.empty());
    std::filesystem::remove(ane_report.profile_json_path);
    std::cout << ane_report.format_summary(4);
#endif

    // Verify IoBinding vs standard Run output parity & optimized-model export
    {
        const auto opt_onnx = std::filesystem::temp_directory_path() / "aegis_ort_optimized_test.onnx";
        aegis::backends::OrtBackend::Options no_iob_opts{};
        no_iob_opts.provider = aegis::backends::OrtBackend::ExecutionProvider::kCpu;
        no_iob_opts.warmup_runs = 2;
        no_iob_opts.enable_io_binding = false;
        no_iob_opts.optimized_model_path = opt_onnx.string();
        aegis::backends::OrtBackend std_backend(onnx_path, no_iob_opts);
        assert(!std_backend.io_binding_active());
        assert(std::filesystem::exists(opt_onnx));
        assert(std::filesystem::file_size(opt_onnx) > 0);
        std::filesystem::remove(opt_onnx);

        std::vector<uint8_t> parity_frame(aegis::core::kRgbFrameBytes, 111);
        aegis::backends::BackendTimingsUs t_a{}, t_b{};
        const auto det_iob = cpu_backend.infer(parity_frame.data(), aegis::core::kCameraWidth, aegis::core::kCameraHeight, t_a);
        const auto det_std = std_backend.infer(parity_frame.data(), aegis::core::kCameraWidth, aegis::core::kCameraHeight, t_b);
        assert(det_iob.valid == det_std.valid);
        assert(std::abs(det_iob.confidence - det_std.confidence) < 1e-5f);
        assert(std::abs(det_iob.cx_px - det_std.cx_px) < 1e-4f);
        assert(std::abs(det_iob.cy_px - det_std.cy_px) < 1e-4f);
    }

    aegis::backends::OrtBackend::Options prof_opts{};
    prof_opts.provider = aegis::backends::OrtBackend::ExecutionProvider::kCpu;
    prof_opts.warmup_runs = 2;
    prof_opts.enable_profiling = true;
    prof_opts.profile_prefix = (std::filesystem::temp_directory_path() / "aegis_ort_test_prof").string();
    aegis::backends::OrtBackend profiled_backend(onnx_path, prof_opts);
    std::vector<uint8_t> prof_frame(aegis::core::kRgbFrameBytes, 64);
    aegis::backends::BackendTimingsUs prof_t{};
    (void)profiled_backend.infer(prof_frame.data(), aegis::core::kCameraWidth, aegis::core::kCameraHeight, prof_t);
    const auto prof_report = profiled_backend.end_profiling_report();
    assert(!prof_report.profile_json_path.empty());
    assert(std::filesystem::exists(prof_report.profile_json_path));
    assert(std::filesystem::file_size(prof_report.profile_json_path) > 0);
    assert(prof_report.session_runs == 3);
    assert(prof_report.total_session_us > 0.0);
    assert(prof_report.total_node_us > 0.0);
    assert(prof_report.ep_offload_us == 0.0);
    assert(std::abs(prof_report.cpu_fallback_us - prof_report.total_node_us) < 1e-6);
    assert(prof_report.session_overhead_us >= 0.0);
    assert(prof_report.ep_offload_pct == 0.0);
    assert(prof_report.providers.size() == 1);
    assert(prof_report.providers[0].provider == "CPUExecutionProvider");
    assert(!prof_report.operators.empty());
    for (std::size_t i = 1; i < prof_report.operators.size(); ++i) {
        assert(prof_report.operators[i - 1].total_us >= prof_report.operators[i].total_us);
    }
    const std::string summary = prof_report.format_summary(5);
    assert(!summary.empty());
    std::cout << summary;
    std::filesystem::remove(prof_report.profile_json_path);
    assert(profiled_backend.end_profiling().empty());

    return 0;
}
