#include "aegis/backends/i_backend.hpp"
#include "aegis/core/frame_types.hpp"
#include "aegis/core/telemetry.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {
float logit(float p) {
    return std::log(p / (1.0f - p));
}
}  // namespace

int main() {
    using namespace aegis;

    // 1. Verify aspect-preserving letterbox geometry (640x480 -> 320x320)
    const auto meta = backends::compute_letterbox_meta(640, 480, 320, 320);
    assert(std::abs(meta.scale - 0.5f) < 1e-6f);
    assert(meta.resized_w == 320);
    assert(meta.resized_h == 240);
    assert(meta.pad_x == 0);
    assert(meta.pad_y == 40);

    // 2. Verify NCHW planar layout, [0, 1] normalization, and 114/255 letterbox border padding
    std::vector<uint8_t> rgb(640 * 480 * 3, 0);
    for (int i = 0; i < 640 * 480; ++i) {
        rgb[i * 3 + 0] = 255;  // Pure R
        rgb[i * 3 + 1] = 128;  // Mid G
        rgb[i * 3 + 2] = 0;    // Zero B
    }
    std::vector<float> nchw(3 * 320 * 320, -1.0f);
    backends::cpu_preprocess_letterbox_nchw(rgb.data(), meta, nchw.data());

    constexpr int kPlane = 320 * 320;
    constexpr float kPadExpected = 114.0f / 255.0f;
    // Top letterbox pad row (y = 10) must equal 114/255 across all 3 channels
    assert(std::abs(nchw[0 * kPlane + 10 * 320 + 160] - kPadExpected) < 1e-5f);
    assert(std::abs(nchw[1 * kPlane + 10 * 320 + 160] - kPadExpected) < 1e-5f);
    assert(std::abs(nchw[2 * kPlane + 10 * 320 + 160] - kPadExpected) < 1e-5f);

    // Active interior pixel (y = 160, x = 160) must reflect normalized RGB = (1.0, 128/255, 0.0)
    assert(std::abs(nchw[0 * kPlane + 160 * 320 + 160] - 1.0f) < 1e-5f);
    assert(std::abs(nchw[1 * kPlane + 160 * 320 + 160] - (128.0f / 255.0f)) < 1e-5f);
    assert(std::abs(nchw[2 * kPlane + 160 * 320 + 160] - 0.0f) < 1e-5f);

    // 3. Verify round-trip anchor-free grid encode -> inverse-letterbox decode (<1e-3 px error)
    constexpr float kTrueCx = 412.5f;
    constexpr float kTrueCy = 188.0f;
    constexpr float kTrueW  = 72.0f;
    constexpr float kTrueH  = 72.0f;

    const float model_cx = kTrueCx * meta.scale + static_cast<float>(meta.pad_x);
    const float model_cy = kTrueCy * meta.scale + static_cast<float>(meta.pad_y);
    const float stride = 16.0f;  // 320 / 20
    const int gx = static_cast<int>(std::floor(model_cx / stride));
    const int gy = static_cast<int>(std::floor(model_cy / stride));
    const float dx = (model_cx / stride) - static_cast<float>(gx);
    const float dy = (model_cy / stride) - static_cast<float>(gy);

    constexpr int kCells = 20 * 20;
    std::vector<float> grid_out(5 * kCells, -10.0f);  // Low background logits
    const int cell = gy * 20 + gx;
    grid_out[0 * kCells + cell] = logit(0.96f);
    grid_out[1 * kCells + cell] = logit(dx);
    grid_out[2 * kCells + cell] = logit(dy);
    grid_out[3 * kCells + cell] = logit((kTrueW * meta.scale) / 320.0f);
    grid_out[4 * kCells + cell] = logit((kTrueH * meta.scale) / 320.0f);

    const auto det = backends::decode_anchor_free_grid(grid_out.data(), 20, 20, meta);
    assert(det.valid);
    assert(std::abs(det.confidence - 0.96f) < 1e-4f);
    assert(std::abs(det.cx_px - kTrueCx) < 1e-3f);
    assert(std::abs(det.cy_px - kTrueCy) < 1e-3f);
    assert(std::abs(det.width_px - kTrueW) < 1e-2f);
    assert(std::abs(det.height_px - kTrueH) < 1e-2f);

    // 4. Verify decode_anchor_free_grid edge cases: null/invalid guards, NaN immunity, and tie-breaking across non-4x grid (19x19)
    {
        const auto bad = backends::decode_anchor_free_grid(nullptr, 20, 20, meta);
        assert(!bad.valid);
        const auto bad_grid = backends::decode_anchor_free_grid(grid_out.data(), 0, 20, meta);
        assert(!bad_grid.valid);

        constexpr int kGrid19 = 19;
        constexpr int kCells19 = kGrid19 * kGrid19;  // 361 = 90*4 + 1 (exercises NEON + scalar tail)
        std::vector<float> grid19(5 * kCells19, -10.0f);
        // Place NaN at cell 12 and equal max logits at cell 360 (tail) and cell 7 (earlier)
        grid19[0 * kCells19 + 12] = std::numeric_limits<float>::quiet_NaN();
        grid19[0 * kCells19 + 7] = logit(0.88f);
        grid19[0 * kCells19 + 360] = logit(0.88f);  // Exact tie in tail must NOT override earlier cell 7
        grid19[1 * kCells19 + 7] = 0.0f;
        grid19[2 * kCells19 + 7] = 0.0f;
        grid19[3 * kCells19 + 7] = logit(0.25f);
        grid19[4 * kCells19 + 7] = logit(0.25f);

        const auto det_tie = backends::decode_anchor_free_grid(grid19.data(), kGrid19, kGrid19, meta);
        assert(det_tie.valid);
        const float stride19 = 320.0f / 19.0f;
        const float exp_cx = ((7.0f + 0.5f) * stride19 - static_cast<float>(meta.pad_x)) / meta.scale;
        assert(std::abs(det_tie.cx_px - exp_cx) < 1e-4f);

        // Non-finite box regression channels on winning cell must fail safely
        grid19[1 * kCells19 + 7] = std::numeric_limits<float>::quiet_NaN();
        const auto det_nan_box = backends::decode_anchor_free_grid(grid19.data(), kGrid19, kGrid19, meta);
        assert(!det_nan_box.valid);

        grid19[1 * kCells19 + 7] = 0.0f;
        grid19[3 * kCells19 + 7] = std::numeric_limits<float>::infinity();
        const auto det_inf_w = backends::decode_anchor_free_grid(grid19.data(), kGrid19, kGrid19, meta);
        assert(!det_inf_w.valid);
    }

    // 5. Verify Quat 90-deg yaw rotation (+X body -> +Y world)
    const double half_pi4 = 3.14159265358979323846 / 4.0;
    const core::Quat q_yaw90{std::cos(half_pi4), 0.0, 0.0, std::sin(half_pi4)};
    const core::Vec3 rotated = q_yaw90.rotate_body_to_world({1.0, 0.0, 0.0});
    assert(std::abs(rotated.x) < 1e-9);
    assert(std::abs(rotated.y - 1.0) < 1e-9);

    // 5. Verify CpuPreprocessPlan matches golden cpu_preprocess_letterbox_nchw (<1e-5) across aspect ratios
    std::mt19937 rng(1337);
    std::uniform_int_distribution<int> pix_dist(0, 255);
    struct Case { int sw, sh, dw, dh; bool expect_2x_box; bool expect_identity; bool expect_unscaled; };
    const Case cases[] = {
        {640, 480, 320, 320, true, false, false},    // Landscape 4:3 -> exact 2:1 box downsample
        {480, 640, 320, 320, true, false, false},    // Portrait 3:4 -> exact 2:1 box downsample with pillarbox
        {480, 640, 300, 300, false, false, false},   // Portrait 3:4 -> non-2x general bilinear with pillarbox
        {1280, 720, 416, 416, false, false, false},  // Non-integer 16:9 downsample (general bilinear)
        {320, 320, 320, 320, false, true, true},     // 1:1 identity geometry -> NEON planar copy fast path
        {320, 240, 320, 320, false, false, true},    // Unscaled 1:1 landscape letterbox -> NEON planar copy fast path
        {240, 320, 320, 320, false, false, true},    // Unscaled 1:1 portrait pillarbox -> NEON planar copy fast path
        {642, 480, 321, 321, true, false, false},    // Odd width -> exercises 2x box NEON + scalar tail
        {333, 251, 223, 223, false, false, false},   // Prime dimensions -> exercises general NEON + scalar tail
    };

    float worst_diff = 0.0f;
    for (const auto& c : cases) {
        std::vector<uint8_t> img(static_cast<std::size_t>(c.sw) * c.sh * 3);
        for (auto& b : img) {
            b = static_cast<uint8_t>(pix_dist(rng));
        }
        const auto m = backends::compute_letterbox_meta(c.sw, c.sh, c.dw, c.dh);
        const std::size_t out_floats = static_cast<std::size_t>(3) * c.dw * c.dh;
        std::vector<float> ref_buf(out_floats, -1.0f);
        std::vector<float> plan_buf(out_floats, -2.0f);

        backends::cpu_preprocess_letterbox_nchw(img.data(), m, ref_buf.data());
        backends::CpuPreprocessPlan plan(c.sw, c.sh, c.dw, c.dh);
        assert(plan.is_exact_2x_box() == c.expect_2x_box);
        assert(plan.is_identity_copy() == c.expect_identity);
        assert(plan.is_unscaled_copy() == c.expect_unscaled);
        plan.execute(img.data(), plan_buf.data());

        for (std::size_t i = 0; i < out_floats; ++i) {
            const float d = std::abs(ref_buf[i] - plan_buf[i]);
            worst_diff = std::max(worst_diff, d);
            assert(d < 1e-5f);
        }
    }

    // 6. Microbenchmark CpuPreprocessPlan vs scalar reference on 640x480 -> 320x320
    {
        std::vector<uint8_t> bench_rgb(640 * 480 * 3, 127);
        std::vector<float> bench_out(3 * 320 * 320, 0.0f);
        const auto bench_meta = backends::compute_letterbox_meta(640, 480, 320, 320);
        backends::CpuPreprocessPlan bench_plan(640, 480, 320, 320);

        constexpr int kIters = 100;
        const uint64_t t_ref0 = core::now_ns();
        for (int i = 0; i < kIters; ++i) {
            backends::cpu_preprocess_letterbox_nchw(bench_rgb.data(), bench_meta, bench_out.data());
        }
        const uint64_t t_ref1 = core::now_ns();

        const uint64_t t_lut0 = core::now_ns();
        for (int i = 0; i < kIters; ++i) {
            bench_plan.execute(bench_rgb.data(), bench_out.data());
        }
        const uint64_t t_lut1 = core::now_ns();

        const double ref_us = static_cast<double>(t_ref1 - t_ref0) / (1000.0 * kIters);
        const double lut_us = static_cast<double>(t_lut1 - t_lut0) / (1000.0 * kIters);

        // Microbenchmark 1:1 identity NEON planar copy fast-path (320x320 -> 320x320)
        std::vector<uint8_t> id_rgb(320 * 320 * 3, 211);
        backends::CpuPreprocessPlan id_plan(320, 320, 320, 320);
        const uint64_t t_id0 = core::now_ns();
        for (int i = 0; i < kIters; ++i) {
            id_plan.execute(id_rgb.data(), bench_out.data());
        }
        const uint64_t t_id1 = core::now_ns();
        const double id_us = static_cast<double>(t_id1 - t_id0) / (1000.0 * kIters);

        // Microbenchmark unscaled 320x240 -> 320x320 letterbox NEON fast-path
        std::vector<uint8_t> uns_rgb(320 * 240 * 3, 190);
        backends::CpuPreprocessPlan uns_plan(320, 240, 320, 320);
        const uint64_t t_uns0 = core::now_ns();
        for (int i = 0; i < kIters; ++i) {
            uns_plan.execute(uns_rgb.data(), bench_out.data());
        }
        const uint64_t t_uns1 = core::now_ns();
        const double uns_us = static_cast<double>(t_uns1 - t_uns0) / (1000.0 * kIters);

        // Microbenchmark general bilinear 1280x720 -> 416x416 (delta-form NEON LUT)
        std::vector<uint8_t> hd_rgb(1280 * 720 * 3, 145);
        std::vector<float> hd_out(3 * 416 * 416, 0.0f);
        backends::CpuPreprocessPlan hd_plan(1280, 720, 416, 416);
        const uint64_t t_hd0 = core::now_ns();
        for (int i = 0; i < kIters; ++i) {
            hd_plan.execute(hd_rgb.data(), hd_out.data());
        }
        const uint64_t t_hd1 = core::now_ns();
        const double hd_us = static_cast<double>(t_hd1 - t_hd0) / (1000.0 * kIters);

        std::cout << "[PASS] test_letterbox_decode: NCHW pad/norm verified, bbox err="
                  << std::hypot(det.cx_px - kTrueCx, det.cy_px - kTrueCy)
                  << " px, LUT max_diff=" << worst_diff
                  << ", ref=" << ref_us << " us vs 2x=" << lut_us
                  << " us, id_1x=" << id_us << " us, unscaled_lb=" << uns_us
                  << " us, bil_720p=" << hd_us << " us.\n";
    }
    return 0;
}
