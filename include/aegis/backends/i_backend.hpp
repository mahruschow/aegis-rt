#pragma once

#include "aegis/core/frame_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace aegis::backends {

struct LetterboxMeta {
    int src_w{640};
    int src_h{480};
    int dst_w{320};
    int dst_h{320};
    float scale{0.5f};
    int pad_x{0};
    int pad_y{40};
    int resized_w{320};
    int resized_h{240};
};

[[nodiscard]] inline LetterboxMeta compute_letterbox_meta(int src_w, int src_h, int dst_w, int dst_h) noexcept {
    LetterboxMeta m{};
    m.src_w = src_w;
    m.src_h = src_h;
    m.dst_w = dst_w;
    m.dst_h = dst_h;
    const float scale_w = static_cast<float>(dst_w) / static_cast<float>(src_w);
    const float scale_h = static_cast<float>(dst_h) / static_cast<float>(src_h);
    m.scale = std::min(scale_w, scale_h);
    m.resized_w = static_cast<int>(std::round(static_cast<float>(src_w) * m.scale));
    m.resized_h = static_cast<int>(std::round(static_cast<float>(src_h) * m.scale));
    m.pad_x = (dst_w - m.resized_w) / 2;
    m.pad_y = (dst_h - m.resized_h) / 2;
    return m;
}

/**
 * @brief Precomputed separable bilinear + letterbox plan for zero-allocation CPU preprocessing.
 *
 * Hoists all floating-point coordinate mapping, clamping, and floor operations out of the
 * per-pixel loop into Structure-of-Arrays (SoA) 1D lookup tables, folds `1/255` scaling into
 * vertical weights, uses `std::fill_n` for SIMD-vectorizable letterbox border fills, and
 * dispatches to ARM NEON vector intrinsics:
 *  - 16-pixel `vld3q_u8` unscaled planar fast path for 1:1 identity and `scale == 1.0` letterbox
 *  - 8-pixel `vld3q_u8` + `vpaddlq_u8` 2x2 box-downsample fast path for exact 2:1 reductions
 *  - Delta-form NEON bilinear interpolation (`a + wx1 * (b - a)`) for arbitrary aspect ratios
 */
class CpuPreprocessPlan {
public:
    CpuPreprocessPlan() = default;

    CpuPreprocessPlan(int src_w, int src_h, int dst_w, int dst_h) {
        configure(src_w, src_h, dst_w, dst_h);
    }

    void configure(int src_w, int src_h, int dst_w, int dst_h) {
        if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
            return;
        }
        if (configured_ && meta_.src_w == src_w && meta_.src_h == src_h &&
            meta_.dst_w == dst_w && meta_.dst_h == dst_h) {
            return;
        }

        meta_ = compute_letterbox_meta(src_w, src_h, dst_w, dst_h);
        dx_begin_ = std::max(0, meta_.pad_x);
        dx_end_   = std::min(meta_.dst_w, meta_.pad_x + meta_.resized_w);
        dy_begin_ = std::max(0, meta_.pad_y);
        dy_end_   = std::min(meta_.dst_h, meta_.pad_y + meta_.resized_h);

        constexpr float kInv255 = 1.0f / 255.0f;
        const std::size_t row_stride = static_cast<std::size_t>(src_w) * 3;

        const auto rw = static_cast<std::size_t>(meta_.resized_w);
        x_off0_.resize(rw);
        x_off1_.resize(rw);
        x_wx1_.resize(rw);
        for (int inner_x = 0; inner_x < meta_.resized_w; ++inner_x) {
            const float src_xf = std::clamp(
                (static_cast<float>(inner_x) + 0.5f) / meta_.scale - 0.5f,
                0.0f, static_cast<float>(src_w - 1));
            const int x0 = static_cast<int>(std::floor(src_xf));
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float wx1 = src_xf - static_cast<float>(x0);
            const auto idx = static_cast<std::size_t>(inner_x);
            x_off0_[idx] = static_cast<uint32_t>(x0) * 3u;
            x_off1_[idx] = static_cast<uint32_t>(x1) * 3u;
            x_wx1_[idx]  = wx1;
        }

        y_lut_.resize(static_cast<std::size_t>(meta_.resized_h));
        for (int inner_y = 0; inner_y < meta_.resized_h; ++inner_y) {
            const float src_yf = std::clamp(
                (static_cast<float>(inner_y) + 0.5f) / meta_.scale - 0.5f,
                0.0f, static_cast<float>(src_h - 1));
            const int y0 = static_cast<int>(std::floor(src_yf));
            const int y1 = std::min(y0 + 1, src_h - 1);
            const float wy1 = src_yf - static_cast<float>(y0);
            const float wy0 = 1.0f - wy1;
            y_lut_[static_cast<std::size_t>(inner_y)] = VerticalSample{
                static_cast<std::size_t>(y0) * row_stride,
                static_cast<std::size_t>(y1) * row_stride,
                wy0 * kInv255,
                wy1 * kInv255
            };
        }

        is_identity_copy_ = detect_identity_copy();
        is_unscaled_letterbox_ = !is_identity_copy_ && detect_unscaled_letterbox();
        is_exact_2x_box_ = !is_identity_copy_ && !is_unscaled_letterbox_ &&
                           detect_exact_2x_box(row_stride, kInv255);
        configured_ = true;
    }

    [[nodiscard]] const LetterboxMeta& meta() const noexcept { return meta_; }
    [[nodiscard]] bool is_configured() const noexcept { return configured_; }
    [[nodiscard]] bool is_exact_2x_box() const noexcept { return is_exact_2x_box_; }
    [[nodiscard]] bool is_identity_copy() const noexcept { return is_identity_copy_; }
    [[nodiscard]] bool is_unscaled_copy() const noexcept {
        return is_identity_copy_ || is_unscaled_letterbox_;
    }

    void execute(const uint8_t* src_rgb_hwc, float* dst_nchw) const noexcept {
        if (!configured_) {
            return;
        }
        constexpr float kPadVal = 114.0f / 255.0f;
        const int dst_w = meta_.dst_w;
        const int dst_h = meta_.dst_h;
        const std::size_t plane_area = static_cast<std::size_t>(dst_w) * dst_h;

        float* ch_r = dst_nchw;
        float* ch_g = dst_nchw + plane_area;
        float* ch_b = dst_nchw + 2 * plane_area;

        const std::size_t top_pixels = static_cast<std::size_t>(dy_begin_) * dst_w;
        if (top_pixels > 0) {
            std::fill_n(ch_r, top_pixels, kPadVal);
            std::fill_n(ch_g, top_pixels, kPadVal);
            std::fill_n(ch_b, top_pixels, kPadVal);
        }

        const std::size_t bot_offset = static_cast<std::size_t>(dy_end_) * dst_w;
        const std::size_t bot_pixels = static_cast<std::size_t>(dst_h - dy_end_) * dst_w;
        if (bot_pixels > 0) {
            std::fill_n(ch_r + bot_offset, bot_pixels, kPadVal);
            std::fill_n(ch_g + bot_offset, bot_pixels, kPadVal);
            std::fill_n(ch_b + bot_offset, bot_pixels, kPadVal);
        }

        const int left_pad = dx_begin_;
        const int right_pad = dst_w - dx_end_;
        const int active_w = dx_end_ - dx_begin_;
        const std::size_t x_lut_off = static_cast<std::size_t>(dx_begin_ - meta_.pad_x);
        const uint32_t* off0_ptr = x_off0_.data() + x_lut_off;
        const uint32_t* off1_ptr = x_off1_.data() + x_lut_off;
        const float* wx1_ptr = x_wx1_.data() + x_lut_off;

        for (int dy = dy_begin_; dy < dy_end_; ++dy) {
            const std::size_t row_off = static_cast<std::size_t>(dy) * dst_w;
            if (left_pad > 0) {
                std::fill_n(ch_r + row_off, left_pad, kPadVal);
                std::fill_n(ch_g + row_off, left_pad, kPadVal);
                std::fill_n(ch_b + row_off, left_pad, kPadVal);
            }
            if (right_pad > 0) {
                std::fill_n(ch_r + row_off + dx_end_, right_pad, kPadVal);
                std::fill_n(ch_g + row_off + dx_end_, right_pad, kPadVal);
                std::fill_n(ch_b + row_off + dx_end_, right_pad, kPadVal);
            }

            const VerticalSample ys = y_lut_[static_cast<std::size_t>(dy - meta_.pad_y)];
            const uint8_t* row0 = src_rgb_hwc + ys.row0_off;
            const uint8_t* row1 = src_rgb_hwc + ys.row1_off;
            const float wy0 = ys.wy0_norm;
            const float wy1 = ys.wy1_norm;

            float* dst_r = ch_r + row_off + dx_begin_;
            float* dst_g = ch_g + row_off + dx_begin_;
            float* dst_b = ch_b + row_off + dx_begin_;

            if (is_identity_copy_ || is_unscaled_letterbox_) {
                execute_row_identity(row0, active_w, dst_r, dst_g, dst_b);
            } else if (is_exact_2x_box_) {
                execute_row_2x_box(row0, row1, active_w, dst_r, dst_g, dst_b);
            } else {
                execute_row_bilinear(
                    row0, row1, wy0, wy1, off0_ptr, off1_ptr, wx1_ptr,
                    active_w, dst_r, dst_g, dst_b);
            }
        }
    }

private:
    struct VerticalSample {
        std::size_t row0_off;
        std::size_t row1_off;
        float wy0_norm;
        float wy1_norm;
    };

    [[nodiscard]] bool detect_identity_copy() const noexcept {
        return dx_begin_ == 0 && dx_end_ == meta_.dst_w &&
               dy_begin_ == 0 && dy_end_ == meta_.dst_h &&
               meta_.src_w == meta_.dst_w && meta_.src_h == meta_.dst_h &&
               meta_.pad_x == 0 && meta_.pad_y == 0 &&
               std::abs(meta_.scale - 1.0f) < 1e-6f;
    }

    [[nodiscard]] bool detect_unscaled_letterbox() const noexcept {
        const int active_w = dx_end_ - dx_begin_;
        const int active_h = dy_end_ - dy_begin_;
        return active_w > 0 && active_h > 0 &&
               dx_begin_ == meta_.pad_x && dy_begin_ == meta_.pad_y &&
               active_w == meta_.src_w && active_h == meta_.src_h &&
               std::abs(meta_.scale - 1.0f) < 1e-6f;
    }

    static void execute_row_identity(
        const uint8_t* row,
        int active_w,
        float* dst_r,
        float* dst_g,
        float* dst_b) noexcept {

        constexpr float kInv255 = 1.0f / 255.0f;
        int i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t v_inv255 = vdupq_n_f32(kInv255);
        auto store_channel = [&](uint8x16_t ch_u8, float* dst) noexcept {
            const uint16x8_t lo16 = vmovl_u8(vget_low_u8(ch_u8));
            const uint16x8_t hi16 = vmovl_u8(vget_high_u8(ch_u8));
            vst1q_f32(dst + i + 0,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), v_inv255));
            vst1q_f32(dst + i + 4,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), v_inv255));
            vst1q_f32(dst + i + 8,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), v_inv255));
            vst1q_f32(dst + i + 12, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), v_inv255));
        };
        for (; i + 16 <= active_w; i += 16) {
            const uint8x16x3_t rgb = vld3q_u8(row + static_cast<std::size_t>(i) * 3u);
            store_channel(rgb.val[0], dst_r);
            store_channel(rgb.val[1], dst_g);
            store_channel(rgb.val[2], dst_b);
        }
#endif
        for (; i < active_w; ++i) {
            const uint8_t* p = row + static_cast<std::size_t>(i) * 3u;
            dst_r[i] = static_cast<float>(p[0]) * kInv255;
            dst_g[i] = static_cast<float>(p[1]) * kInv255;
            dst_b[i] = static_cast<float>(p[2]) * kInv255;
        }
    }

    [[nodiscard]] bool detect_exact_2x_box(std::size_t row_stride, float inv_255) const noexcept {
        const int active_w = dx_end_ - dx_begin_;
        const int active_h = dy_end_ - dy_begin_;
        if (active_w <= 0 || active_h <= 0 ||
            dx_begin_ != meta_.pad_x || dy_begin_ != meta_.pad_y ||
            meta_.src_w < active_w * 2 || meta_.src_h < active_h * 2) {
            return false;
        }
        for (int i = 0; i < active_w; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            if (x_off0_[idx] != static_cast<uint32_t>(i * 2) * 3u ||
                x_off1_[idx] != static_cast<uint32_t>(i * 2 + 1) * 3u ||
                std::abs(x_wx1_[idx] - 0.5f) > 1e-6f) {
                return false;
            }
        }
        const float half_norm = 0.5f * inv_255;
        for (int j = 0; j < active_h; ++j) {
            const auto& ys = y_lut_[static_cast<std::size_t>(j)];
            if (ys.row0_off != static_cast<std::size_t>(j * 2) * row_stride ||
                ys.row1_off != static_cast<std::size_t>(j * 2 + 1) * row_stride ||
                std::abs(ys.wy0_norm - half_norm) > 1e-8f ||
                std::abs(ys.wy1_norm - half_norm) > 1e-8f) {
                return false;
            }
        }
        return true;
    }

    static void execute_row_2x_box(
        const uint8_t* row0,
        const uint8_t* row1,
        int active_w,
        float* dst_r,
        float* dst_g,
        float* dst_b) noexcept {

        constexpr float kQuarterInv255 = 0.25f / 255.0f;
        int i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t v_scale = vdupq_n_f32(kQuarterInv255);
        for (; i + 8 <= active_w; i += 8) {
            const uint8_t* s0 = row0 + static_cast<std::size_t>(i) * 6u;
            const uint8_t* s1 = row1 + static_cast<std::size_t>(i) * 6u;
            const uint8x16x3_t rgb0 = vld3q_u8(s0);
            const uint8x16x3_t rgb1 = vld3q_u8(s1);

            const uint16x8_t r_h0 = vpaddlq_u8(rgb0.val[0]);
            const uint16x8_t r_h1 = vpaddlq_u8(rgb1.val[0]);
            const uint16x8_t g_h0 = vpaddlq_u8(rgb0.val[1]);
            const uint16x8_t g_h1 = vpaddlq_u8(rgb1.val[1]);
            const uint16x8_t b_h0 = vpaddlq_u8(rgb0.val[2]);
            const uint16x8_t b_h1 = vpaddlq_u8(rgb1.val[2]);

            const uint32x4_t r_lo = vaddl_u16(vget_low_u16(r_h0), vget_low_u16(r_h1));
            const uint32x4_t r_hi = vaddl_u16(vget_high_u16(r_h0), vget_high_u16(r_h1));
            const uint32x4_t g_lo = vaddl_u16(vget_low_u16(g_h0), vget_low_u16(g_h1));
            const uint32x4_t g_hi = vaddl_u16(vget_high_u16(g_h0), vget_high_u16(g_h1));
            const uint32x4_t b_lo = vaddl_u16(vget_low_u16(b_h0), vget_low_u16(b_h1));
            const uint32x4_t b_hi = vaddl_u16(vget_high_u16(b_h0), vget_high_u16(b_h1));

            vst1q_f32(dst_r + i,     vmulq_f32(vcvtq_f32_u32(r_lo), v_scale));
            vst1q_f32(dst_r + i + 4, vmulq_f32(vcvtq_f32_u32(r_hi), v_scale));
            vst1q_f32(dst_g + i,     vmulq_f32(vcvtq_f32_u32(g_lo), v_scale));
            vst1q_f32(dst_g + i + 4, vmulq_f32(vcvtq_f32_u32(g_hi), v_scale));
            vst1q_f32(dst_b + i,     vmulq_f32(vcvtq_f32_u32(b_lo), v_scale));
            vst1q_f32(dst_b + i + 4, vmulq_f32(vcvtq_f32_u32(b_hi), v_scale));
        }
#endif
        for (; i < active_w; ++i) {
            const uint8_t* s0 = row0 + static_cast<std::size_t>(i) * 6u;
            const uint8_t* s1 = row1 + static_cast<std::size_t>(i) * 6u;
            const int sum_r = static_cast<int>(s0[0]) + s0[3] + s1[0] + s1[3];
            const int sum_g = static_cast<int>(s0[1]) + s0[4] + s1[1] + s1[4];
            const int sum_b = static_cast<int>(s0[2]) + s0[5] + s1[2] + s1[5];
            dst_r[i] = static_cast<float>(sum_r) * kQuarterInv255;
            dst_g[i] = static_cast<float>(sum_g) * kQuarterInv255;
            dst_b[i] = static_cast<float>(sum_b) * kQuarterInv255;
        }
    }

    static void execute_row_bilinear(
        const uint8_t* row0,
        const uint8_t* row1,
        float wy0,
        float wy1,
        const uint32_t* off0_ptr,
        const uint32_t* off1_ptr,
        const float* wx1_ptr,
        int active_w,
        float* dst_r,
        float* dst_g,
        float* dst_b) noexcept {

        int i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t v_wy0 = vdupq_n_f32(wy0);
        const float32x4_t v_wy1 = vdupq_n_f32(wy1);
        for (; i + 4 <= active_w; i += 4) {
            const uint8_t* p00_0 = row0 + off0_ptr[i + 0];
            const uint8_t* p00_1 = row0 + off0_ptr[i + 1];
            const uint8_t* p00_2 = row0 + off0_ptr[i + 2];
            const uint8_t* p00_3 = row0 + off0_ptr[i + 3];

            const uint8_t* p01_0 = row0 + off1_ptr[i + 0];
            const uint8_t* p01_1 = row0 + off1_ptr[i + 1];
            const uint8_t* p01_2 = row0 + off1_ptr[i + 2];
            const uint8_t* p01_3 = row0 + off1_ptr[i + 3];

            const uint8_t* p10_0 = row1 + off0_ptr[i + 0];
            const uint8_t* p10_1 = row1 + off0_ptr[i + 1];
            const uint8_t* p10_2 = row1 + off0_ptr[i + 2];
            const uint8_t* p10_3 = row1 + off0_ptr[i + 3];

            const uint8_t* p11_0 = row1 + off1_ptr[i + 0];
            const uint8_t* p11_1 = row1 + off1_ptr[i + 1];
            const uint8_t* p11_2 = row1 + off1_ptr[i + 2];
            const uint8_t* p11_3 = row1 + off1_ptr[i + 3];

            const int32x4_t s00_r = {p00_0[0], p00_1[0], p00_2[0], p00_3[0]};
            const int32x4_t s01_r = {p01_0[0], p01_1[0], p01_2[0], p01_3[0]};
            const int32x4_t s10_r = {p10_0[0], p10_1[0], p10_2[0], p10_3[0]};
            const int32x4_t s11_r = {p11_0[0], p11_1[0], p11_2[0], p11_3[0]};

            const int32x4_t s00_g = {p00_0[1], p00_1[1], p00_2[1], p00_3[1]};
            const int32x4_t s01_g = {p01_0[1], p01_1[1], p01_2[1], p01_3[1]};
            const int32x4_t s10_g = {p10_0[1], p10_1[1], p10_2[1], p10_3[1]};
            const int32x4_t s11_g = {p11_0[1], p11_1[1], p11_2[1], p11_3[1]};

            const int32x4_t s00_b = {p00_0[2], p00_1[2], p00_2[2], p00_3[2]};
            const int32x4_t s01_b = {p01_0[2], p01_1[2], p01_2[2], p01_3[2]};
            const int32x4_t s10_b = {p10_0[2], p10_1[2], p10_2[2], p10_3[2]};
            const int32x4_t s11_b = {p11_0[2], p11_1[2], p11_2[2], p11_3[2]};

            const float32x4_t wx1 = vld1q_f32(wx1_ptr + i);

            const float32x4_t h0_r = vfmaq_f32(vcvtq_f32_s32(s00_r), wx1, vcvtq_f32_s32(vsubq_s32(s01_r, s00_r)));
            const float32x4_t h1_r = vfmaq_f32(vcvtq_f32_s32(s10_r), wx1, vcvtq_f32_s32(vsubq_s32(s11_r, s10_r)));
            const float32x4_t h0_g = vfmaq_f32(vcvtq_f32_s32(s00_g), wx1, vcvtq_f32_s32(vsubq_s32(s01_g, s00_g)));
            const float32x4_t h1_g = vfmaq_f32(vcvtq_f32_s32(s10_g), wx1, vcvtq_f32_s32(vsubq_s32(s11_g, s10_g)));
            const float32x4_t h0_b = vfmaq_f32(vcvtq_f32_s32(s00_b), wx1, vcvtq_f32_s32(vsubq_s32(s01_b, s00_b)));
            const float32x4_t h1_b = vfmaq_f32(vcvtq_f32_s32(s10_b), wx1, vcvtq_f32_s32(vsubq_s32(s11_b, s10_b)));

            vst1q_f32(dst_r + i, vfmaq_f32(vmulq_f32(v_wy0, h0_r), v_wy1, h1_r));
            vst1q_f32(dst_g + i, vfmaq_f32(vmulq_f32(v_wy0, h0_g), v_wy1, h1_g));
            vst1q_f32(dst_b + i, vfmaq_f32(vmulq_f32(v_wy0, h0_b), v_wy1, h1_b));
        }
#endif
        for (; i < active_w; ++i) {
            const uint32_t off0 = off0_ptr[i];
            const uint32_t off1 = off1_ptr[i];
            const float wx1 = wx1_ptr[i];
            const uint8_t* p00 = row0 + off0;
            const uint8_t* p01 = row0 + off1;
            const uint8_t* p10 = row1 + off0;
            const uint8_t* p11 = row1 + off1;

            const float h0_r = static_cast<float>(p00[0]) + wx1 * static_cast<float>(static_cast<int>(p01[0]) - static_cast<int>(p00[0]));
            const float h1_r = static_cast<float>(p10[0]) + wx1 * static_cast<float>(static_cast<int>(p11[0]) - static_cast<int>(p10[0]));
            const float h0_g = static_cast<float>(p00[1]) + wx1 * static_cast<float>(static_cast<int>(p01[1]) - static_cast<int>(p00[1]));
            const float h1_g = static_cast<float>(p10[1]) + wx1 * static_cast<float>(static_cast<int>(p11[1]) - static_cast<int>(p10[1]));
            const float h0_b = static_cast<float>(p00[2]) + wx1 * static_cast<float>(static_cast<int>(p01[2]) - static_cast<int>(p00[2]));
            const float h1_b = static_cast<float>(p10[2]) + wx1 * static_cast<float>(static_cast<int>(p11[2]) - static_cast<int>(p10[2]));

            dst_r[i] = wy0 * h0_r + wy1 * h1_r;
            dst_g[i] = wy0 * h0_g + wy1 * h1_g;
            dst_b[i] = wy0 * h0_b + wy1 * h1_b;
        }
    }

    LetterboxMeta meta_{};
    int dx_begin_{0};
    int dx_end_{0};
    int dy_begin_{0};
    int dy_end_{0};
    bool configured_{false};
    bool is_identity_copy_{false};
    bool is_unscaled_letterbox_{false};
    bool is_exact_2x_box_{false};
    std::vector<uint32_t> x_off0_{};
    std::vector<uint32_t> x_off1_{};
    std::vector<float> x_wx1_{};
    std::vector<VerticalSample> y_lut_{};
};

/**
 * @brief Golden CPU reference implementation of fused letterbox + bilinear resize +
 *        [0, 1] normalization + HWC -> NCHW transpose.
 *
 * Used by OrtBackend on CPU/CoreML AND as the numerical ground truth in test_cuda_preprocess.cu
 * to verify <1e-5 parity of our custom CUDA kernel.
 */
inline void cpu_preprocess_letterbox_nchw(
    const uint8_t* src_rgb_hwc,
    const LetterboxMeta& meta,
    float* dst_nchw) noexcept {

    const int plane_Area = meta.dst_w * meta.dst_h;
    constexpr float kInv255 = 1.0f / 255.0f;
    constexpr float kPadVal = 114.0f / 255.0f;

    float* ch_r = dst_nchw;
    float* ch_g = dst_nchw + plane_Area;
    float* ch_b = dst_nchw + 2 * plane_Area;

    for (int dy = 0; dy < meta.dst_h; ++dy) {
        const int row_offset = dy * meta.dst_w;
        const int inner_y = dy - meta.pad_y;

        if (inner_y < 0 || inner_y >= meta.resized_h) {
            for (int dx = 0; dx < meta.dst_w; ++dx) {
                const int out_idx = row_offset + dx;
                ch_r[out_idx] = kPadVal;
                ch_g[out_idx] = kPadVal;
                ch_b[out_idx] = kPadVal;
            }
            continue;
        }

        // Pixel-center aligned inverse bilinear mapping
        const float src_yf = std::clamp(
            (static_cast<float>(inner_y) + 0.5f) / meta.scale - 0.5f,
            0.0f, static_cast<float>(meta.src_h - 1));
        const int y0 = static_cast<int>(std::floor(src_yf));
        const int y1 = std::min(y0 + 1, meta.src_h - 1);
        const float wy1 = src_yf - static_cast<float>(y0);
        const float wy0 = 1.0f - wy1;

        for (int dx = 0; dx < meta.dst_w; ++dx) {
            const int out_idx = row_offset + dx;
            const int inner_x = dx - meta.pad_x;

            if (inner_x < 0 || inner_x >= meta.resized_w) {
                ch_r[out_idx] = kPadVal;
                ch_g[out_idx] = kPadVal;
                ch_b[out_idx] = kPadVal;
                continue;
            }

            const float src_xf = std::clamp(
                (static_cast<float>(inner_x) + 0.5f) / meta.scale - 0.5f,
                0.0f, static_cast<float>(meta.src_w - 1));
            const int x0 = static_cast<int>(std::floor(src_xf));
            const int x1 = std::min(x0 + 1, meta.src_w - 1);
            const float wx1 = src_xf - static_cast<float>(x0);
            const float wx0 = 1.0f - wx1;

            const uint8_t* p00 = src_rgb_hwc + (y0 * meta.src_w + x0) * 3;
            const uint8_t* p01 = src_rgb_hwc + (y0 * meta.src_w + x1) * 3;
            const uint8_t* p10 = src_rgb_hwc + (y1 * meta.src_w + x0) * 3;
            const uint8_t* p11 = src_rgb_hwc + (y1 * meta.src_w + x1) * 3;

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;

            ch_r[out_idx] = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * kInv255;
            ch_g[out_idx] = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * kInv255;
            ch_b[out_idx] = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * kInv255;
        }
    }
}

/**
 * @brief Decode single-stage anchor-free detection grid [1, 5, GridH, GridW]
 *        Channels: [0]=logit_conf, [1]=dx_cell, [2]=dy_cell, [3]=w_norm, [4]=h_norm
 *        Maps model-space coordinates back through inverse letterbox transform to camera pixels.
 */
[[nodiscard]] inline core::Detection2D decode_anchor_free_grid(
    const float* output_tensor,
    int grid_h,
    int grid_w,
    const LetterboxMeta& meta,
    float conf_threshold = 0.40f) noexcept {

    core::Detection2D det{};
    if (!output_tensor || grid_h <= 0 || grid_w <= 0 || meta.scale <= 0.0f ||
        meta.src_w <= 0 || meta.src_h <= 0 || meta.dst_w <= 0 || meta.dst_h <= 0) {
        return det;
    }

    const int cells = grid_h * grid_w;
    const float* ch_logit = output_tensor;
    const float* ch_dx    = output_tensor + cells;
    const float* ch_dy    = output_tensor + 2 * cells;
    const float* ch_w     = output_tensor + 3 * cells;
    const float* ch_h     = output_tensor + 4 * cells;

    int best_idx = -1;
    float best_logit = -1e9f;
    int i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    if (cells >= 4) {
        static constexpr uint32_t kInitIdx[4] = {0u, 1u, 2u, 3u};
        const uint32x4_t v_step = vdupq_n_u32(4u);
        uint32x4_t v_cur_idx = vld1q_u32(kInitIdx);
        float32x4_t v_best_val = vdupq_n_f32(-1e9f);
        uint32x4_t v_best_idx = vdupq_n_u32(0xffffffffu);
        for (; i + 4 <= cells; i += 4) {
            const float32x4_t vals = vld1q_f32(ch_logit + i);
            const uint32x4_t gt_mask = vcgtq_f32(vals, v_best_val);
            v_best_val = vbslq_f32(gt_mask, vals, v_best_val);
            v_best_idx = vbslq_u32(gt_mask, v_cur_idx, v_best_idx);
            v_cur_idx = vaddq_u32(v_cur_idx, v_step);
        }
        alignas(16) float lane_vals[4]{};
        alignas(16) uint32_t lane_idxs[4]{};
        vst1q_f32(lane_vals, v_best_val);
        vst1q_u32(lane_idxs, v_best_idx);
        for (int lane = 0; lane < 4; ++lane) {
            if (lane_idxs[lane] != 0xffffffffu) {
                const int idx_i = static_cast<int>(lane_idxs[lane]);
                if (lane_vals[lane] > best_logit ||
                    (lane_vals[lane] == best_logit && (best_idx < 0 || idx_i < best_idx))) {
                    best_logit = lane_vals[lane];
                    best_idx = idx_i;
                }
            }
        }
    }
#endif
    for (; i < cells; ++i) {
        if (ch_logit[i] > best_logit) {
            best_logit = ch_logit[i];
            best_idx = i;
        }
    }

    if (best_idx < 0 || !std::isfinite(best_logit)) {
        return det;
    }

    const float conf = 1.0f / (1.0f + std::exp(-best_logit));
    if (conf < conf_threshold) {
        return det;
    }

    const float raw_dx = ch_dx[best_idx];
    const float raw_dy = ch_dy[best_idx];
    const float raw_w  = ch_w[best_idx];
    const float raw_h  = ch_h[best_idx];
    if (!std::isfinite(raw_dx) || !std::isfinite(raw_dy) ||
        !std::isfinite(raw_w) || !std::isfinite(raw_h)) {
        return det;
    }

    const int gy = best_idx / grid_w;
    const int gx = best_idx % grid_w;
    const float stride_x = static_cast<float>(meta.dst_w) / static_cast<float>(grid_w);
    const float stride_y = static_cast<float>(meta.dst_h) / static_cast<float>(grid_h);

    const float sigmoid_dx = 1.0f / (1.0f + std::exp(-raw_dx));
    const float sigmoid_dy = 1.0f / (1.0f + std::exp(-raw_dy));
    const float sigmoid_w  = 1.0f / (1.0f + std::exp(-raw_w));
    const float sigmoid_h  = 1.0f / (1.0f + std::exp(-raw_h));

    const float model_cx = (static_cast<float>(gx) + sigmoid_dx) * stride_x;
    const float model_cy = (static_cast<float>(gy) + sigmoid_dy) * stride_y;
    const float model_w  = sigmoid_w * static_cast<float>(meta.dst_w);
    const float model_h  = sigmoid_h * static_cast<float>(meta.dst_h);

    // Undo letterbox padding & scaling back to original camera frame
    det.cx_px = std::clamp((model_cx - static_cast<float>(meta.pad_x)) / meta.scale,
                           0.0f, static_cast<float>(meta.src_w - 1));
    det.cy_px = std::clamp((model_cy - static_cast<float>(meta.pad_y)) / meta.scale,
                           0.0f, static_cast<float>(meta.src_h - 1));
    det.width_px  = model_w / meta.scale;
    det.height_px = model_h / meta.scale;
    det.confidence = conf;
    det.class_id = 0;
    det.valid = true;
    return det;
}

struct BackendTimingsUs {
    double preprocess_us{0.0};
    double inference_us{0.0};
    double decode_us{0.0};
};

class IPerceptionBackend {
public:
    virtual ~IPerceptionBackend() = default;

    [[nodiscard]] virtual std::string name() const = 0;

    [[nodiscard]] virtual core::Detection2D infer(
        const uint8_t* rgb_hwc,
        int src_width,
        int src_height,
        BackendTimingsUs& out_timings) = 0;
};

}  // namespace aegis::backends
