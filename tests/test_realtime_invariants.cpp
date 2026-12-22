#include "aegis/backends/i_backend.hpp"
#include "aegis/control/controller.hpp"
#include "aegis/control/disturbance_observer.hpp"
#include "aegis/control/kalman_tracker.hpp"
#include "aegis/control/rover_controller.hpp"
#include "aegis/core/frame_types.hpp"
#include "aegis/core/spsc_queue.hpp"
#include "aegis/core/telemetry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <random>
#include <thread>
#include <vector>

#define AEGIS_REQUIRE(cond)                                                     \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__               \
                      << " assertion failed: " #cond "\n";                      \
            std::abort();                                                       \
        }                                                                       \
    } while (false)

namespace {

thread_local bool g_track_allocations = false;
thread_local std::size_t g_allocation_count = 0;
thread_local std::size_t g_allocation_bytes = 0;

void record_allocation(std::size_t size) noexcept {
    if (g_track_allocations) {
        ++g_allocation_count;
        g_allocation_bytes += size;
    }
}

void* alloc_unaligned(std::size_t size) {
    record_allocation(size);
    void* ptr = std::malloc(size == 0 ? 1 : size);
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void* alloc_aligned(std::size_t size, std::align_val_t align) {
    record_allocation(size);
    const std::size_t alignment = std::max(static_cast<std::size_t>(align), sizeof(void*));
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, size == 0 ? alignment : size) != 0 || !ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

class AllocationGuard {
public:
    AllocationGuard() noexcept
        : prev_track_(g_track_allocations),
          prev_count_(g_allocation_count),
          prev_bytes_(g_allocation_bytes) {
        g_allocation_count = 0;
        g_allocation_bytes = 0;
        g_track_allocations = true;
    }

    ~AllocationGuard() noexcept {
        g_track_allocations = prev_track_;
        g_allocation_count = prev_count_;
        g_allocation_bytes = prev_bytes_;
    }

    AllocationGuard(const AllocationGuard&) = delete;
    AllocationGuard& operator=(const AllocationGuard&) = delete;

    [[nodiscard]] std::size_t count() const noexcept { return g_allocation_count; }
    [[nodiscard]] std::size_t bytes() const noexcept { return g_allocation_bytes; }

private:
    bool prev_track_;
    std::size_t prev_count_;
    std::size_t prev_bytes_;
};

}  // namespace

void* operator new(std::size_t size) {
    return alloc_unaligned(size);
}

void* operator new[](std::size_t size) {
    return alloc_unaligned(size);
}

void* operator new(std::size_t size, std::align_val_t align) {
    return alloc_aligned(size, align);
}

void* operator new[](std::size_t size, std::align_val_t align) {
    return alloc_aligned(size, align);
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete[](void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

void operator delete[](void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::align_val_t) noexcept {
    std::free(ptr);
}

void operator delete[](void* ptr, std::align_val_t) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept {
    std::free(ptr);
}

void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept {
    std::free(ptr);
}

namespace {

using namespace aegis;

core::Quat quat_from_euler_zyx(double roll, double pitch, double yaw) noexcept {
    const double cr = std::cos(roll * 0.5);
    const double sr = std::sin(roll * 0.5);
    const double cp = std::cos(pitch * 0.5);
    const double sp = std::sin(pitch * 0.5);
    const double cy = std::cos(yaw * 0.5);
    const double sy = std::sin(yaw * 0.5);

    return {
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    };
}

float logit(float p) noexcept {
    return std::log(p / (1.0f - p));
}

void test_zero_heap_allocations_in_flight_loop() {
    // Pre-allocate all real-time buffers and plans outside the AllocationGuard
    core::SpscQueue<core::FrameDescriptor, 16> frame_queue;
    control::KalmanTracker3D kf;
    control::DisturbanceObserver3D dob;
    control::QuadrotorController drone_ctrl;
    control::AckermannRoverController rover_ctrl;
    core::TelemetryRecorder recorder(256, 16666.7);

    backends::CpuPreprocessPlan plan_2x(640, 480, 320, 320);
    backends::CpuPreprocessPlan plan_id(320, 320, 320, 320);
    backends::CpuPreprocessPlan plan_gen(1280, 720, 416, 416);
    AEGIS_REQUIRE(plan_2x.is_exact_2x_box());
    AEGIS_REQUIRE(plan_id.is_identity_copy());
    std::vector<uint8_t> rgb_640(640 * 480 * 3, 120);
    std::vector<uint8_t> rgb_320(320 * 320 * 3, 108);
    std::vector<uint8_t> rgb_720(1280 * 720 * 3, 95);
    std::vector<float> nchw_320(3 * 320 * 320, 0.0f);
    std::vector<float> nchw_416(3 * 416 * 416, 0.0f);
    std::vector<float> det_grid(5 * 20 * 20, -8.0f);
    det_grid[0 * 400 + 210] = logit(0.92f);

    const std::array<control::ObstacleCylinder, 3> obstacles{{
        {1.15, 0.10, 0.35},  // Inside dynamic braking horizon for velocity-aware braking + vortex
        {3.5, -1.0, 0.40},
        {5.0, 1.2, 0.30},
    }};

    core::DroneState drone{};
    drone.pos = {0.1, -0.05, 1.55};
    drone.vel = {2.4, 0.3, -0.05};
    drone.omega_body = {0.45, -0.35, 1.10};  // Non-zero rates to exercise Coriolis decoupling
    drone.quat = quat_from_euler_zyx(0.06, -0.09, 0.35);

    uint64_t ts_ns = 1'000'000'000ULL;
    kf.reset({3.2, 0.4, 1.3}, ts_ns);
    dob.reset(drone.vel);

    volatile double sink = 0.0;

    {
        AllocationGuard guard;

        for (int i = 0; i < 200; ++i) {
            ts_ns += 5'000'000ULL;

            core::FrameDescriptor desc{};
            desc.sequence_id = static_cast<uint64_t>(i);
            desc.capture_timestamp_ns = ts_ns - 4'000'000ULL;
            desc.drone_state = drone;
            desc.gt_target_pos_world = {3.2, 0.4 + 0.01 * (i & 31), 1.3};

            AEGIS_REQUIRE(frame_queue.try_push(desc));
            core::FrameDescriptor popped{};
            AEGIS_REQUIRE(frame_queue.try_pop(popped));

            plan_2x.execute(rgb_640.data(), nchw_320.data());
            if ((i & 7) == 0) {
                plan_id.execute(rgb_320.data(), nchw_320.data());
                plan_gen.execute(rgb_720.data(), nchw_416.data());
            }
            const auto det = backends::decode_anchor_free_grid(
                det_grid.data(), 20, 20, plan_2x.meta());

            kf.predict(0.005);
            kf.update_with_sensor_model(
                {3.2 + 0.002 * (i & 15), 0.4 + 0.01 * (i & 31), 1.3},
                popped.drone_state.pos,
                det.valid ? static_cast<double>(det.confidence) : 0.9,
                popped.capture_timestamp_ns,
                ts_ns);

            auto est = kf.estimate_at(ts_ns + 5'000'000ULL);
            est.vel_world = {0.5, 2.2, 0.1};  // Agile target velocity for LOS yaw-rate FF
            const auto dist_ff = dob.estimate(popped.drone_state);

            double clr_d = 0.0;
            double clr_r = 0.0;
            const auto d_cmd = drone_ctrl.compute_command(
                popped.drone_state, est, obstacles.data(), obstacles.size(), dist_ff, clr_d);
            dob.advance(popped.drone_state, d_cmd, 0.005);
            const auto r_cmd = rover_ctrl.compute_command(
                popped.drone_state, est, obstacles.data(), obstacles.size(), clr_r);

            core::FrameTelemetrySample sample{};
            sample.sequence_id = popped.sequence_id;
            sample.total_e2e_us = 3200.0;
            sample.target_detected = det.valid;
            recorder.record(sample);

            sink += d_cmd.motor_thrusts_n[0] + r_cmd.motor_thrusts_n[0] + nchw_320[0];
        }

        // Verify non-finite emergency safety fallback is also strictly zero-allocation
        core::DroneState bad_drone = drone;
        bad_drone.pos.x = std::numeric_limits<double>::quiet_NaN();
        double bad_clr = 0.0;
        const auto safe_cmd = drone_ctrl.compute_command(
            bad_drone, kf.estimate(), obstacles.data(), obstacles.size(), bad_clr);
        AEGIS_REQUIRE(std::isfinite(safe_cmd.motor_thrusts_n[0]));

        AEGIS_REQUIRE(guard.count() == 0);
        AEGIS_REQUIRE(guard.bytes() == 0);
    }

    AEGIS_REQUIRE(std::isfinite(sink));
    AEGIS_REQUIRE(recorder.samples().size() == 200);
}

void test_disturbance_observer_frequency_and_edge_cases() {
    // 1. First-order LPF frequency response parity at cutoff frequency omega = k_d:
    //    Analytical magnitude |H(j*k_d)| = 1 / sqrt(2) ~= 0.70710678
    {
        control::DisturbanceObserver3D::Config cfg{};
        cfg.mass_kg = 1.05;
        cfg.gravity = 9.81;
        cfg.observer_gain_rad_s = 4.0;
        cfg.max_accel_xy_mps2 = 10.0;
        cfg.max_accel_z_mps2 = 10.0;
        control::DisturbanceObserver3D dob(cfg);

        core::DroneState state{};
        state.quat = {1.0, 0.0, 0.0, 0.0};
        core::RotorCommand hover_cmd{};
        const double mg = cfg.mass_kg * cfg.gravity;
        hover_cmd.collective_thrust_n = mg;
        hover_cmd.motor_thrusts_n = {0.25 * mg, 0.25 * mg, 0.25 * mg, 0.25 * mg};

        const double omega = cfg.observer_gain_rad_s;
        constexpr double kAmp = 2.0;  // m/s^2 lateral gust amplitude
        constexpr double dt = 0.005;  // 200 Hz
        dob.reset(state.vel);

        double peak_est_ss = 0.0;
        for (int step = 0; step < 1200; ++step) {  // 6.0 s
            const double t = static_cast<double>(step) * dt;
            const double a_gust_x = kAmp * std::sin(omega * t);
            state.vel.x += a_gust_x * dt;
            dob.advance(state, hover_cmd, dt);
            if (step >= 800) {  // Steady-state last 2 seconds
                peak_est_ss = std::max(peak_est_ss, std::abs(dob.last_estimate().x));
            }
        }
        const double expected_amp = kAmp / std::sqrt(2.0);
        AEGIS_REQUIRE(std::abs(peak_est_ss - expected_amp) < 0.06);
    }

    // 2. Banked attitude thrust projection & 3D gust estimation while tilted
    {
        control::DisturbanceObserver3D::Config cfg{};
        cfg.mass_kg = 1.05;
        cfg.gravity = 9.81;
        cfg.observer_gain_rad_s = 5.0;
        control::DisturbanceObserver3D dob(cfg);

        const core::Quat q_banked = quat_from_euler_zyx(0.38, -0.24, 0.72);
        const core::Vec3 b3 = q_banked.rotate_body_to_world({0.0, 0.0, 1.0});
        const double thrust_n = 14.2;
        const core::Vec3 a_model = b3 * (thrust_n / cfg.mass_kg) - core::Vec3{0.0, 0.0, cfg.gravity};
        const core::Vec3 a_true_gust{-1.4, 0.9, 0.6};

        core::DroneState state{};
        state.quat = q_banked;
        core::RotorCommand cmd{};
        cmd.collective_thrust_n = thrust_n;
        cmd.motor_thrusts_n = {0.25 * thrust_n, 0.25 * thrust_n, 0.25 * thrust_n, 0.25 * thrust_n};

        dob.reset(state.vel);
        constexpr double dt = 0.005;
        for (int step = 0; step < 600; ++step) {
            state.vel += (a_model + a_true_gust) * dt;
            dob.advance(state, cmd, dt);
        }
        const core::Vec3 est = dob.last_estimate();
        AEGIS_REQUIRE((est - a_true_gust).norm() < 0.05);
    }

    // 3. Post-desaturation motor thrust consistency:
    //    DOB must use sum(motor_thrusts_n), NOT collective_thrust_n, during saturation
    {
        control::DisturbanceObserver3D::Config cfg{};
        cfg.mass_kg = 1.05;
        cfg.gravity = 9.81;
        cfg.observer_gain_rad_s = 4.0;
        control::DisturbanceObserver3D dob(cfg);

        core::DroneState state{};
        state.quat = {1.0, 0.0, 0.0, 0.0};
        core::RotorCommand sat_cmd{};
        sat_cmd.collective_thrust_n = 42.0;  // Pre-desaturation command
        sat_cmd.motor_thrusts_n = {7.5, 7.5, 7.5, 7.5};  // Realized saturated total = 30.0 N
        const double realized_az = 30.0 / cfg.mass_kg - cfg.gravity;

        dob.reset(state.vel);
        constexpr double dt = 0.005;
        for (int step = 0; step < 200; ++step) {
            state.vel.z += realized_az * dt;
            dob.advance(state, sat_cmd, dt);
        }
        AEGIS_REQUIRE(dob.last_estimate().norm() < 0.03);
    }

    // 4. Invalid / non-finite / degenerate quaternion guards in DisturbanceObserver3D
    {
        control::DisturbanceObserver3D dob;
        core::DroneState state{};
        state.vel = {0.5, -0.3, 0.1};
        state.quat = {0.0, 0.0, 0.0, 0.0};  // Degenerate zero quaternion falls back to +Z
        core::RotorCommand cmd{};
        const double mg = 1.05 * 9.81;
        cmd.motor_thrusts_n = {0.25 * mg, 0.25 * mg, 0.25 * mg, 0.25 * mg};

        dob.reset(state.vel);
        dob.advance(state, cmd, 0.005);
        AEGIS_REQUIRE(std::isfinite(dob.last_estimate().x));
        AEGIS_REQUIRE(std::isfinite(dob.last_estimate().y));
        AEGIS_REQUIRE(std::isfinite(dob.last_estimate().z));

        const core::Vec3 before_bad = dob.last_estimate();
        dob.advance(state, cmd, 0.0);    // Non-positive dt
        dob.advance(state, cmd, -0.01);  // Negative dt
        state.vel.x = std::numeric_limits<double>::quiet_NaN();
        dob.advance(state, cmd, 0.005);  // Non-finite velocity
        const core::Vec3 est_after_nan = dob.estimate(state);
        AEGIS_REQUIRE(std::isfinite(est_after_nan.x));
        AEGIS_REQUIRE((dob.last_estimate() - before_bad).norm() < 1e-12);
    }
}

void test_decode_and_pinhole_projection_parity() {
    // 1. Confidence thresholding and boundary clamping in decode_anchor_free_grid
    const auto meta = backends::compute_letterbox_meta(1280, 720, 416, 416);
    constexpr int kGridH = 26;
    constexpr int kGridW = 26;
    constexpr int kCells = kGridH * kGridW;

    std::vector<float> grid(5 * kCells, -12.0f);
    // Confidence 0.39 < default 0.40 threshold -> invalid
    grid[0 * kCells + 0] = logit(0.39f);
    const auto low_det = backends::decode_anchor_free_grid(grid.data(), kGridH, kGridW, meta);
    AEGIS_REQUIRE(!low_det.valid);

    // Top-left cell encoding a point inside top letterbox margin -> clamped to y >= 0
    grid[0 * kCells + 0] = logit(0.85f);
    grid[1 * kCells + 0] = logit(0.5f);
    grid[2 * kCells + 0] = logit(0.5f);
    grid[3 * kCells + 0] = logit(0.10f);
    grid[4 * kCells + 0] = logit(0.10f);
    const auto top_det = backends::decode_anchor_free_grid(grid.data(), kGridH, kGridW, meta);
    AEGIS_REQUIRE(top_det.valid);
    AEGIS_REQUIRE(top_det.cy_px >= 0.0f && top_det.cy_px <= 1e-6f);

    // Round-trip interior target across non-square 1280x720 -> 416x416 geometry
    std::fill(grid.begin(), grid.end(), -12.0f);
    constexpr float kTrueCx = 913.25f;
    constexpr float kTrueCy = 507.75f;
    constexpr float kTrueW = 96.0f;
    constexpr float kTrueH = 84.0f;
    const float model_cx = kTrueCx * meta.scale + static_cast<float>(meta.pad_x);
    const float model_cy = kTrueCy * meta.scale + static_cast<float>(meta.pad_y);
    const float stride_x = static_cast<float>(meta.dst_w) / static_cast<float>(kGridW);
    const float stride_y = static_cast<float>(meta.dst_h) / static_cast<float>(kGridH);
    const int gx = static_cast<int>(std::floor(model_cx / stride_x));
    const int gy = static_cast<int>(std::floor(model_cy / stride_y));
    const int cell = gy * kGridW + gx;
    grid[0 * kCells + cell] = logit(0.94f);
    grid[1 * kCells + cell] = logit(model_cx / stride_x - static_cast<float>(gx));
    grid[2 * kCells + cell] = logit(model_cy / stride_y - static_cast<float>(gy));
    grid[3 * kCells + cell] = logit((kTrueW * meta.scale) / static_cast<float>(meta.dst_w));
    grid[4 * kCells + cell] = logit((kTrueH * meta.scale) / static_cast<float>(meta.dst_h));

    const auto det = backends::decode_anchor_free_grid(grid.data(), kGridH, kGridW, meta);
    AEGIS_REQUIRE(det.valid);
    AEGIS_REQUIRE(std::abs(det.cx_px - kTrueCx) < 1e-3f);
    AEGIS_REQUIRE(std::abs(det.cy_px - kTrueCy) < 1e-3f);
    AEGIS_REQUIRE(std::abs(det.width_px - kTrueW) < 1e-2f);
    AEGIS_REQUIRE(std::abs(det.height_px - kTrueH) < 1e-2f);

    // 2. CameraIntrinsics forward/inverse pinhole projection parity (MuJoCo +X right, +Y up, -Z forward)
    const core::CameraIntrinsics intr{};
    const core::Vec3 cam_pos{0.4, -0.8, 1.65};
    const core::Quat cam_quat = quat_from_euler_zyx(0.08, -0.18, 0.62);
    const core::Vec3 p_cam_true{0.55, -0.32, -3.40};
    const core::Vec3 p_world_true = cam_pos + cam_quat.rotate_body_to_world(p_cam_true);

    const double z_opt = -p_cam_true.z;
    const double u_px = intr.cx + intr.fx * (p_cam_true.x / z_opt);
    const double v_px = intr.cy - intr.fy * (p_cam_true.y / z_opt);

    const core::Vec3 p_cam_rec{
        (u_px - intr.cx) * z_opt / intr.fx,
        (intr.cy - v_px) * z_opt / intr.fy,
        -z_opt};
    const core::Vec3 p_world_rec = cam_pos + cam_quat.rotate_body_to_world(p_cam_rec);
    AEGIS_REQUIRE((p_world_rec - p_world_true).norm() < 1e-12);
}

void test_frame_descriptor_spsc_concurrency_and_latency() {
    core::SpscQueue<core::FrameDescriptor, 256> queue;
    constexpr uint64_t kMessages = 200'000;

    std::thread producer([&]() {
        for (uint64_t i = 1; i <= kMessages; ++i) {
            core::FrameDescriptor d{};
            d.slot_index = static_cast<uint32_t>(i & 7U);
            d.sequence_id = i;
            d.capture_timestamp_ns = i * 1'000'000ULL;
            d.drone_state.pos = {0.01 * static_cast<double>(i), -0.5, 1.55};
            d.gt_target_pos_world = {2.5, 0.25 * static_cast<double>(i & 15U), 1.3};
            while (!queue.try_push(d)) {
            }
        }
    });

    uint64_t expected = 1;
    std::thread consumer([&]() {
        core::FrameDescriptor d{};
        while (expected <= kMessages) {
            if (queue.try_pop(d)) {
                AEGIS_REQUIRE(d.sequence_id == expected);
                AEGIS_REQUIRE(d.slot_index == static_cast<uint32_t>(expected & 7U));
                AEGIS_REQUIRE(d.capture_timestamp_ns == expected * 1'000'000ULL);
                AEGIS_REQUIRE(std::abs(d.drone_state.pos.x - 0.01 * static_cast<double>(expected)) < 1e-12);
                ++expected;
            }
        }
    });

    producer.join();
    consumer.join();
    AEGIS_REQUIRE(queue.empty());

    // Percentile latency microbenchmark for control & preprocessing hot paths
    control::KalmanTracker3D kf;
    control::DisturbanceObserver3D dob;
    control::QuadrotorController drone_ctrl;
    control::AckermannRoverController rover_ctrl;
    const std::array<control::ObstacleCylinder, 3> obstacles{{
        {1.8, 0.5, 0.35},
        {3.5, -1.0, 0.40},
        {5.0, 1.2, 0.30},
    }};
    core::DroneState drone{};
    drone.pos = {0.2, -0.3, 1.48};
    drone.vel = {1.1, 0.3, -0.05};
    drone.quat = quat_from_euler_zyx(0.05, -0.08, 0.25);

    uint64_t ts = 1'000'000'000ULL;
    kf.reset({3.5, 0.4, 1.2}, ts);
    dob.reset(drone.vel);

    constexpr int kControlBatches = 1000;
    constexpr int kInnerLoops = 20;
    std::vector<double> ctl_us_samples;
    ctl_us_samples.reserve(kControlBatches);
    volatile double sink = 0.0;

    for (int b = 0; b < kControlBatches; ++b) {
        const uint64_t t0 = core::now_ns();
        for (int k = 0; k < kInnerLoops; ++k) {
            ts += 5'000'000ULL;
            kf.predict(0.005);
            kf.update_with_latency_compensation({3.5, 0.4, 1.2}, 0.94, ts - 4'000'000ULL, ts);
            const auto est = kf.estimate();
            double clr_d = 0.0;
            double clr_r = 0.0;
            const auto dist_ff = dob.estimate(drone);
            const auto d_cmd = drone_ctrl.compute_command(
                drone, est, obstacles.data(), obstacles.size(), dist_ff, clr_d);
            dob.advance(drone, d_cmd, 0.005);
            const auto r_cmd = rover_ctrl.compute_command(
                drone, est, obstacles.data(), obstacles.size(), clr_r);
            sink += d_cmd.motor_thrusts_n[0] + r_cmd.motor_thrusts_n[0];
        }
        const uint64_t t1 = core::now_ns();
        ctl_us_samples.push_back(
            static_cast<double>(t1 - t0) / (1000.0 * static_cast<double>(kInnerLoops)));
    }
    const auto ctl_stats = core::TelemetryRecorder::compute_stats(std::move(ctl_us_samples));
    AEGIS_REQUIRE(std::isfinite(sink));
    AEGIS_REQUIRE(ctl_stats.p99 < 25.0);

    backends::CpuPreprocessPlan plan(640, 480, 320, 320);
    std::vector<uint8_t> rgb(640 * 480 * 3, 137);
    std::vector<float> nchw(3 * 320 * 320, 0.0f);
    std::vector<float> grid(5 * 400, -10.0f);
    grid[215] = logit(0.95f);

    constexpr int kPreSamples = 250;
    std::vector<double> pre_us_samples;
    pre_us_samples.reserve(kPreSamples);
    for (int i = 0; i < kPreSamples; ++i) {
        const uint64_t t0 = core::now_ns();
        plan.execute(rgb.data(), nchw.data());
        const auto det = backends::decode_anchor_free_grid(grid.data(), 20, 20, plan.meta());
        const uint64_t t1 = core::now_ns();
        AEGIS_REQUIRE(det.valid);
        pre_us_samples.push_back(static_cast<double>(t1 - t0) * 1e-3);
    }
    const auto pre_stats = core::TelemetryRecorder::compute_stats(std::move(pre_us_samples));
    AEGIS_REQUIRE(pre_stats.p99 < 500.0);

    std::cout << "[PASS] test_realtime_invariants: 0 heap allocs verified across 200 flight ticks; "
                 "ctrl p50/p99=" << ctl_stats.p50 << "/" << ctl_stats.p99 << " us, "
                 "pre+decode p50/p99=" << pre_stats.p50 << "/" << pre_stats.p99 << " us.\n";
}

}  // namespace

int main() {
    test_zero_heap_allocations_in_flight_loop();
    test_disturbance_observer_frequency_and_edge_cases();
    test_decode_and_pinhole_projection_parity();
    test_frame_descriptor_spsc_concurrency_and_latency();
    return 0;
}
