#include "aegis/backends/i_backend.hpp"
#include "aegis/control/controller.hpp"
#include "aegis/control/disturbance_observer.hpp"
#include "aegis/control/kalman_tracker.hpp"
#include "aegis/control/rover_controller.hpp"
#include "aegis/core/frame_types.hpp"
#include "aegis/core/telemetry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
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

core::Quat normalize_quat(const core::Quat& q) noexcept {
    const double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if (n < 1e-12) {
        return {1.0, 0.0, 0.0, 0.0};
    }
    return {q.w / n, q.x / n, q.y / n, q.z / n};
}

void step_quadrotor_6dof(core::DroneState& sim,
                         const core::RotorCommand& u,
                         const control::QuadrotorController::Config& cfg,
                         const core::Vec3& ext_force_world_n,
                         double dt) noexcept {
    const double thrust = u.motor_thrusts_n[0] + u.motor_thrusts_n[1] +
                          u.motor_thrusts_n[2] + u.motor_thrusts_n[3];
    const double mx = cfg.arm_length_m * (-u.motor_thrusts_n[0] + u.motor_thrusts_n[1] +
                                          u.motor_thrusts_n[2] - u.motor_thrusts_n[3]);
    const double my = cfg.arm_length_m * (-u.motor_thrusts_n[0] - u.motor_thrusts_n[1] +
                                          u.motor_thrusts_n[2] + u.motor_thrusts_n[3]);
    const double mz = cfg.yaw_torque_coeff * (u.motor_thrusts_n[0] - u.motor_thrusts_n[1] +
                                              u.motor_thrusts_n[2] - u.motor_thrusts_n[3]);

    const core::Vec3 thrust_world = sim.quat.rotate_body_to_world({0.0, 0.0, thrust});
    sim.vel += core::Vec3{
                   (thrust_world.x + ext_force_world_n.x) / cfg.mass_kg,
                   (thrust_world.y + ext_force_world_n.y) / cfg.mass_kg,
                   (thrust_world.z + ext_force_world_n.z) / cfg.mass_kg - cfg.gravity} *
               dt;
    sim.pos += sim.vel * dt;

    const core::Vec3& I = cfg.inertia_diag_kgm2;
    const core::Vec3 Iw{I.x * sim.omega_body.x, I.y * sim.omega_body.y, I.z * sim.omega_body.z};
    const core::Vec3 coriolis = sim.omega_body.cross(Iw);
    sim.omega_body.x += ((mx - coriolis.x) / I.x) * dt;
    sim.omega_body.y += ((my - coriolis.y) / I.y) * dt;
    sim.omega_body.z += ((mz - coriolis.z) / I.z) * dt;

    const core::Quat& q = sim.quat;
    const core::Vec3& w = sim.omega_body;
    sim.quat = normalize_quat({
        q.w + 0.5 * (-q.x * w.x - q.y * w.y - q.z * w.z) * dt,
        q.x + 0.5 * ( q.w * w.x + q.y * w.z - q.z * w.y) * dt,
        q.y + 0.5 * ( q.w * w.y - q.x * w.z + q.z * w.x) * dt,
        q.z + 0.5 * ( q.w * w.z + q.x * w.y - q.y * w.x) * dt});
}

/**
 * @brief Verify anisotropic RGB-D Mahalanobis gating and boundary conditions in KalmanTracker3D.
 */
void test_anisotropic_outlier_gating_and_config_bounds() {
    // 1. Directional Mahalanobis discrimination at 10 m range along +X optical axis:
    //    sigma_parallel ~= 1.2 m (radial depth noise), sigma_perp ~= 0.04 m (bearing noise).
    //    An equal +0.70 m innovation must be ACCEPTED radially, but REJECTED transversely.
    {
        control::KalmanTracker3D::Config cfg{};
        cfg.process_noise_pos = 0.002;
        cfg.process_noise_vel = 0.02;
        cfg.measurement_noise_pos = 0.0025;
        cfg.angular_noise_rad = 0.004;
        cfg.range_noise_coeff = 0.012;
        cfg.innovation_gate_m = 3.5;
        cfg.mahalanobis_gate_chi2 = 16.27;
        cfg.maneuver_nis_threshold = 0.0;

        control::KalmanTracker3D kf_radial(cfg);
        control::KalmanTracker3D kf_lateral(cfg);
        const core::Vec3 cam_pos{0.0, 0.0, 1.5};
        const core::Vec3 target_pos{10.0, 0.0, 1.5};
        uint64_t ts = 1'000'000'000ULL;
        constexpr double dt = 1.0 / 60.0;

        kf_radial.reset(target_pos, ts);
        kf_lateral.reset(target_pos, ts);
        for (int i = 0; i < 90; ++i) {
            ts += static_cast<uint64_t>(std::llround(dt * 1e9));
            kf_radial.predict(dt);
            kf_lateral.predict(dt);
            AEGIS_REQUIRE(kf_radial.update_with_sensor_model(target_pos, cam_pos, 0.95, ts, ts));
            AEGIS_REQUIRE(kf_lateral.update_with_sensor_model(target_pos, cam_pos, 0.95, ts, ts));
        }

        ts += static_cast<uint64_t>(std::llround(dt * 1e9));
        kf_radial.predict(dt);
        kf_lateral.predict(dt);

        const bool radial_ok = kf_radial.update_with_sensor_model(
            {10.70, 0.0, 1.5}, cam_pos, 0.95, ts, ts);
        const bool lateral_ok = kf_lateral.update_with_sensor_model(
            {10.0, 0.70, 1.5}, cam_pos, 0.95, ts, ts);

        AEGIS_REQUIRE(radial_ok);
        AEGIS_REQUIRE(!lateral_ok);
        AEGIS_REQUIRE(kf_radial.last_nis() < 4.0);
        AEGIS_REQUIRE(kf_lateral.last_nis() > cfg.mahalanobis_gate_chi2);
    }

    // 2. Degenerate camera positions (coincident, NaN/Inf, >50m range clamp) fall back cleanly
    {
        control::KalmanTracker3D kf;
        uint64_t ts = 5'000'000'000ULL;
        kf.reset({2.0, -1.0, 1.5}, ts);
        kf.predict(0.016);

        // Coincident camera position (range == 0) -> isotropic fallback
        AEGIS_REQUIRE(kf.update_with_sensor_model(
            {2.02, -0.98, 1.5}, {2.0, -1.0, 1.5}, 0.90, ts + 16'000'000ULL, ts + 16'000'000ULL));
        AEGIS_REQUIRE(std::isfinite(kf.position_covariance_trace()));

        // Non-finite camera position -> isotropic fallback
        kf.predict(0.016);
        AEGIS_REQUIRE(kf.update_with_sensor_model(
            {2.03, -0.97, 1.5},
            {std::numeric_limits<double>::quiet_NaN(), 0.0, std::numeric_limits<double>::infinity()},
            0.90, ts + 32'000'000ULL, ts + 32'000'000ULL));
        AEGIS_REQUIRE(std::isfinite(kf.last_nis()));

        // Extreme range (>50m) clamps range_eff to 50m and keeps S invertible
        kf.predict(0.016);
        AEGIS_REQUIRE(kf.update_with_sensor_model(
            {2.04, -0.96, 1.5}, {-120.0, 0.0, 1.5}, 0.90, ts + 48'000'000ULL, ts + 48'000'000ULL));
        AEGIS_REQUIRE(std::isfinite(kf.position_covariance_trace()));
    }

    // 3. Re-acquisition disabled (limit == 0) & estimate_at() boundary flags
    {
        control::KalmanTracker3D::Config cfg{};
        cfg.reacquire_rejection_limit = 0;
        cfg.max_extrapolation_s = 0.0;
        cfg.stale_timeout_s = 0.0;
        cfg.coast_confidence_tau_s = 0.50;

        control::KalmanTracker3D kf(cfg);
        uint64_t ts = 2'000'000'000ULL;
        kf.reset({1.0, 0.0, 1.5}, ts);
        for (int i = 0; i < 20; ++i) {
            ts += 16'666'667ULL;
            kf.predict(1.0 / 60.0);
            AEGIS_REQUIRE(kf.update_with_latency_compensation(
                {1.0 + 0.02 * (i + 1), 0.0, 1.5}, 0.95, ts, ts));
        }

        // 12 consecutive jumps must all be rejected when reacquire_rejection_limit == 0
        for (int i = 0; i < 12; ++i) {
            ts += 16'666'667ULL;
            kf.predict(1.0 / 60.0);
            AEGIS_REQUIRE(!kf.update_with_latency_compensation({25.0, 0.0, 1.5}, 0.99, ts, ts));
        }
        AEGIS_REQUIRE(kf.reacquisitions() == 0);
        AEGIS_REQUIRE(kf.consecutive_rejections() == 12);

        const auto base = kf.estimate();
        // Past/equal query timestamp must return exact current estimate without backward coasting
        const auto past_est = kf.estimate_at(base.timestamp_ns - 50'000'000ULL);
        AEGIS_REQUIRE((past_est.pos_world - base.pos_world).norm() < 1e-12);
        AEGIS_REQUIRE(std::abs(past_est.confidence - base.confidence) < 1e-12);

        // With max_extrapolation_s == 0 and stale_timeout_s == 0, position holds while confidence decays
        const auto future_est = kf.estimate_at(base.timestamp_ns + 2'000'000'000ULL);
        AEGIS_REQUIRE(future_est.valid);
        AEGIS_REQUIRE((future_est.pos_world - base.pos_world).norm() < 1e-12);
        AEGIS_REQUIRE(std::abs(future_est.confidence - base.confidence * std::exp(-4.0)) < 1e-9);
    }

    std::cout << "[PASS] anisotropic_outlier_gating_and_config_bounds: "
                 "radial/transverse NIS separation & boundary flags verified.\n";
}

/**
 * @brief Verify extreme actuator desaturation, NaN disturbance sanitation, coincident obstacles,
 *        and exact Ackermann cotangent geometry across QuadrotorController & AckermannRoverController.
 */
void test_control_allocation_and_geometric_invariants() {
    // 1. Quadrotor extreme saturation (rp_swing > half_span) + partial NaN disturbance vector
    {
        control::QuadrotorController::Config cfg{};
        control::QuadrotorController ctrl(cfg);

        core::DroneState extreme{};
        extreme.pos = {0.0, 0.0, 0.1};
        extreme.vel = {-2.0, 3.0, -1.5};
        // Large roll + pitch + yaw attitude error with fast opposing rates -> saturates rp_swing
        extreme.quat = quat_from_euler_zyx(0.85, -0.75, 1.40);
        extreme.omega_body = {-4.5, 4.2, -3.5};

        core::TargetEstimate3D target{};
        target.pos_world = {4.0, 2.0, 1.8};
        target.vel_world = {1.0, -0.5, 0.2};
        target.valid = true;

        // Coincident obstacle at (0, 0) tests center_dist == 0 clamping without NaN
        const control::ObstacleCylinder obs{0.0, 0.0, 0.35};
        double clr = 0.0;
        const auto cmd = ctrl.compute_command(
            extreme, target, &obs, 1,
            {std::numeric_limits<double>::quiet_NaN(), 1.5, 0.0}, clr);

        AEGIS_REQUIRE(std::abs(clr - 0.05) < 1e-9);
        for (double f : cmd.motor_thrusts_n) {
            AEGIS_REQUIRE(std::isfinite(f));
            AEGIS_REQUIRE(f >= cfg.min_motor_thrust_n - 1e-9 && f <= cfg.max_motor_thrust_n + 1e-9);
        }

        const double realized_tau_x = cfg.arm_length_m * (
            -cmd.motor_thrusts_n[0] + cmd.motor_thrusts_n[1] +
             cmd.motor_thrusts_n[2] - cmd.motor_thrusts_n[3]);
        const double realized_tau_y = cfg.arm_length_m * (
            -cmd.motor_thrusts_n[0] - cmd.motor_thrusts_n[1] +
             cmd.motor_thrusts_n[2] + cmd.motor_thrusts_n[3]);
        const double realized_tau_z = cfg.yaw_torque_coeff * (
            cmd.motor_thrusts_n[0] - cmd.motor_thrusts_n[1] +
            cmd.motor_thrusts_n[2] - cmd.motor_thrusts_n[3]);

        // Even under extreme saturation, realized roll/pitch preserve sign & ratio, yaw never exceeds cmd
        AEGIS_REQUIRE(realized_tau_x * cmd.body_moment_nm.x > 0.0);
        AEGIS_REQUIRE(realized_tau_y * cmd.body_moment_nm.y > 0.0);
        AEGIS_REQUIRE(std::abs(realized_tau_z) <= std::abs(cmd.body_moment_nm.z) + 1e-9);

        // Partial NaN on X must still allow valid Y disturbance feedforward to actuate
        core::DroneState hover{};
        hover.pos = {0.0, 0.0, 1.55};
        hover.quat = {1.0, 0.0, 0.0, 0.0};
        core::TargetEstimate3D hover_tgt{};
        hover_tgt.pos_world = {2.6, 0.0, 1.30};
        hover_tgt.valid = true;
        const auto cmd_zero = ctrl.compute_command(hover, hover_tgt, nullptr, 0, {0.0, 0.0, 0.0}, clr);
        const auto cmd_partial_nan = ctrl.compute_command(
            hover, hover_tgt, nullptr, 0,
            {std::numeric_limits<double>::quiet_NaN(), 2.0, std::numeric_limits<double>::infinity()}, clr);
        // Compensating +Y disturbance requires leaning -Y -> positive roll torque difference or thrust shift
        AEGIS_REQUIRE(std::abs(cmd_partial_nan.body_moment_nm.x - cmd_zero.body_moment_nm.x) > 0.25);
        AEGIS_REQUIRE(std::abs(cmd_partial_nan.collective_thrust_n - cmd_zero.collective_thrust_n) < 1e-6);
    }

    // 2. Exact Ackermann cotangent geometry: cot(steer_fr) - cot(steer_fl) == track_width / wheelbase
    {
        control::AckermannRoverController::Config rcfg{};
        control::AckermannRoverController rctrl(rcfg);

        core::DroneState rover{};
        rover.pos = {0.0, 0.0, 0.14};
        rover.quat = {1.0, 0.0, 0.0, 0.0};

        const double expected_cot_diff = rcfg.track_width_m / rcfg.wheelbase_m;
        for (double ty : {0.9, -0.9}) {
            core::TargetEstimate3D tgt{};
            tgt.pos_world = {4.0, ty, 0.32};
            tgt.valid = true;
            double clr = 0.0;
            const auto rcmd = rctrl.compute_command(rover, tgt, nullptr, 0, clr);
            const double fl = rcmd.motor_thrusts_n[0];
            const double fr = rcmd.motor_thrusts_n[1];
            AEGIS_REQUIRE(std::abs(fl) < rcfg.max_steer_rad - 1e-3);
            AEGIS_REQUIRE(std::abs(fr) < rcfg.max_steer_rad - 1e-3);

            const double cot_diff = (1.0 / std::tan(fr)) - (1.0 / std::tan(fl));
            AEGIS_REQUIRE(std::abs(cot_diff - expected_cot_diff) < 1e-11);

            // Differential rear torque vectoring assists the turn direction
            if (ty > 0.0) {
                AEGIS_REQUIRE(rcmd.motor_thrusts_n[3] > rcmd.motor_thrusts_n[2]);
            } else {
                AEGIS_REQUIRE(rcmd.motor_thrusts_n[2] > rcmd.motor_thrusts_n[3]);
            }
        }

        // Coincident obstacle on rover safely clamps clearance at 0.05 without NaN
        const control::ObstacleCylinder rover_obs{0.0, 0.0, 0.30};
        core::TargetEstimate3D fwd_tgt{};
        fwd_tgt.pos_world = {4.0, 0.0, 0.32};
        fwd_tgt.valid = true;
        double r_clr = 0.0;
        const auto rcmd_obs = rctrl.compute_command(rover, fwd_tgt, &rover_obs, 1, r_clr);
        AEGIS_REQUIRE(std::abs(r_clr - 0.05) < 1e-9);
        for (double v : rcmd_obs.motor_thrusts_n) {
            AEGIS_REQUIRE(std::isfinite(v));
        }
    }

    std::cout << "[PASS] control_allocation_and_geometric_invariants: "
                 "extreme desaturation, NaN sanitization, and Ackermann cotangent identity verified.\n";
}

/**
 * @brief End-to-end closed-loop perception (anisotropic RGB-D + 33 ms pipeline lag +
 *        dropout coasting + outlier spikes) -> KalmanTracker3D -> DOB -> SE(3) quadrotor pursuit.
 */
void test_end_to_end_perception_control_closed_loop() {
    control::QuadrotorController::Config ctrl_cfg{};
    control::QuadrotorController ctrl(ctrl_cfg);

    control::DisturbanceObserver3D::Config dob_cfg{};
    control::DisturbanceObserver3D dob(dob_cfg);

    control::KalmanTracker3D::Config kf_cfg{};
    kf_cfg.angular_noise_rad = 0.004;
    kf_cfg.range_noise_coeff = 0.012;
    kf_cfg.max_extrapolation_s = 0.25;
    control::KalmanTracker3D kf(kf_cfg);

    const std::array<control::ObstacleCylinder, 2> obstacles{{
        {2.0, 0.45, 0.32},
        {4.4, -0.55, 0.32},
    }};

    core::DroneState drone{};
    drone.pos = {-0.2, 0.0, 1.55};
    drone.quat = {1.0, 0.0, 0.0, 0.0};

    constexpr double kDt = 0.005;       // 200 Hz inner control loop
    constexpr int kVisionEvery = 3;     // ~66.7 Hz perception cadence
    constexpr int kDelaySteps = 7;      // 35 ms camera + inference pipeline latency
    constexpr int kTotalSteps = 1800;   // 9.0 s simulated flight
    constexpr double kOmega = 0.55;

    auto target_pos_at = [&](double t) -> core::Vec3 {
        return {
            2.8 + 1.65 * std::sin(kOmega * t),
            1.10 * std::sin(2.0 * kOmega * t),
            1.15 + 0.25 * std::sin(1.5 * kOmega * t)};
    };

    std::vector<core::Vec3> target_hist(static_cast<std::size_t>(kTotalSteps), core::Vec3{});
    std::vector<core::Vec3> cam_hist(static_cast<std::size_t>(kTotalSteps), core::Vec3{});

    std::mt19937 rng(20261223);
    std::normal_distribution<double> unit_normal(0.0, 1.0);

    uint64_t ts_ns = 10'000'000'000ULL;
    const core::Vec3 p0 = target_pos_at(0.0);
    kf.reset(p0, ts_ns);
    dob.reset(drone.vel);

    // Sustained lateral wind gust (-1.8 N X, +1.4 N Y)
    const core::Vec3 wind_force{-1.8, 1.4, 0.0};

    double sq_est_err = 0.0;
    double sq_standoff_err = 0.0;
    int eval_samples = 0;
    double min_true_clearance = 99.0;
    int spike_injections = 0;

    for (int step = 0; step < kTotalSteps; ++step) {
        const double t = static_cast<double>(step) * kDt;
        const core::Vec3 true_tgt = target_pos_at(t);
        const core::Vec3 cam_pos = drone.pos + drone.quat.rotate_body_to_world({0.10, 0.0, 0.0});
        target_hist[static_cast<std::size_t>(step)] = true_tgt;
        cam_hist[static_cast<std::size_t>(step)] = cam_pos;

        ts_ns += static_cast<uint64_t>(std::llround(kDt * 1e9));
        kf.predict(kDt);

        // Simulate 66.7 Hz perception updates with:
        //  - 35 ms pipeline delay
        //  - Occlusion dropout during steps [720, 765) (0.225 s)
        //  - Two single-frame detector false-positive glitches (+6.5 m) at steps 540 & 1140
        const bool in_occlusion = (step >= 720 && step < 765);
        if (step >= kDelaySteps && (step % kVisionEvery == 0) && !in_occlusion) {
            const int cap_idx = step - kDelaySteps;
            const uint64_t cap_ns = ts_ns - static_cast<uint64_t>(kDelaySteps) * 5'000'000ULL;
            const core::Vec3 cap_tgt = target_hist[static_cast<std::size_t>(cap_idx)];
            const core::Vec3 cap_cam = cam_hist[static_cast<std::size_t>(cap_idx)];

            core::Vec3 meas = cap_tgt;
            if (step == 540 || step == 1140) {
                meas.x += 6.5;
                meas.y -= 4.0;
                ++spike_injections;
            } else {
                const core::Vec3 ray = cap_tgt - cap_cam;
                const double d = std::max(0.5, ray.norm());
                const core::Vec3 u = ray / d;
                core::Vec3 t1{-u.y, u.x, 0.0};
                t1 = t1 / std::max(1e-6, t1.norm());
                const core::Vec3 t2 = u.cross(t1);
                const double sig_perp = std::sqrt(0.02 * 0.02 + (kf_cfg.angular_noise_rad * d) * (kf_cfg.angular_noise_rad * d));
                const double sig_para = std::sqrt(0.02 * 0.02 + (kf_cfg.range_noise_coeff * d * d) * (kf_cfg.range_noise_coeff * d * d));
                meas = cap_tgt +
                       u * (sig_para * unit_normal(rng)) +
                       t1 * (sig_perp * unit_normal(rng)) +
                       t2 * (sig_perp * unit_normal(rng));
            }
            (void)kf.update_with_sensor_model(meas, cap_cam, 0.92, cap_ns, ts_ns);
        }

        const auto est = kf.estimate_at(ts_ns);
        AEGIS_REQUIRE(est.valid);

        const core::Vec3 dist_ff = dob.estimate(drone);
        double est_clr = 0.0;
        const auto cmd = ctrl.compute_command(
            drone, est, obstacles.data(), obstacles.size(), dist_ff, est_clr);
        dob.advance(drone, cmd, kDt);
        step_quadrotor_6dof(drone, cmd, ctrl_cfg, wind_force, kDt);

        for (const auto& obs : obstacles) {
            const double clr = std::hypot(drone.pos.x - obs.x, drone.pos.y - obs.y) - obs.radius;
            min_true_clearance = std::min(min_true_clearance, clr);
        }

        if (step >= 900) {  // Steady-state evaluation window [4.5s, 9.0s)
            const double est_err = (est.pos_world - true_tgt).norm();
            const double standoff_err = (true_tgt - drone.pos).norm_xy() - ctrl_cfg.standoff_distance_m;
            sq_est_err += est_err * est_err;
            sq_standoff_err += standoff_err * standoff_err;
            ++eval_samples;
        }
    }

    const double est_rmse = std::sqrt(sq_est_err / static_cast<double>(eval_samples));
    const double standoff_rmse = std::sqrt(sq_standoff_err / static_cast<double>(eval_samples));

    if (est_rmse >= 0.12 || standoff_rmse >= 0.25 || min_true_clearance <= 0.20) {
        std::cerr << "Closed-loop RGB-D pursuit metrics: est_rmse=" << est_rmse
                  << " standoff_rmse=" << standoff_rmse
                  << " min_clr=" << min_true_clearance
                  << " rejected=" << kf.rejected_outliers() << "\n";
    }
    AEGIS_REQUIRE(spike_injections == 2);
    AEGIS_REQUIRE(kf.rejected_outliers() >= 2);
    AEGIS_REQUIRE(kf.reacquisitions() == 0);
    AEGIS_REQUIRE(est_rmse < 0.12);
    AEGIS_REQUIRE(standoff_rmse < 0.25);
    AEGIS_REQUIRE(min_true_clearance > 0.20);

    std::cout << "[PASS] end_to_end_perception_control_closed_loop: est_rmse=" << est_rmse
              << " m, standoff_rmse=" << standoff_rmse
              << " m, min_clr=" << min_true_clearance
              << " m, outliers_rejected=" << kf.rejected_outliers() << ".\n";
}

template <typename Fn>
core::PercentileStats benchmark_us(int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn(i);
    }
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const uint64_t t0 = core::now_ns();
        fn(i);
        const uint64_t t1 = core::now_ns();
        samples.push_back(static_cast<double>(t1 - t0) * 1e-3);
    }
    return core::TelemetryRecorder::compute_stats(std::move(samples));
}

/**
 * @brief Microbenchmark newly added anisotropic KF sensor update, coast extrapolation,
 *        and NEON unscaled-letterbox / 720p delta-form bilinear preprocess paths.
 */
void benchmark_new_perception_and_estimation_paths() {
    control::KalmanTracker3D kf;
    uint64_t ts_ns = 1'000'000'000ULL;
    const core::Vec3 cam_pos{0.0, 0.0, 1.55};
    kf.reset({6.2, -1.4, 1.35}, ts_ns);

    backends::CpuPreprocessPlan plan_unscaled(320, 240, 320, 320);
    backends::CpuPreprocessPlan plan_720p(1280, 720, 416, 416);
    AEGIS_REQUIRE(plan_unscaled.is_unscaled_copy());
    AEGIS_REQUIRE(!plan_unscaled.is_identity_copy());

    std::vector<uint8_t> rgb_320x240(320 * 240 * 3, 175);
    std::vector<uint8_t> rgb_720p(1280 * 720 * 3, 128);
    std::vector<float> out_320(3 * 320 * 320, 0.0f);
    std::vector<float> out_416(3 * 416 * 416, 0.0f);

    volatile double sink = 0.0;
    constexpr int kWarmup = 400;
    constexpr int kKfIters = 5000;
    constexpr int kImgIters = 400;

    const auto kf_sensor_stats = benchmark_us(kWarmup, kKfIters, [&](int i) {
        ts_ns += 5'000'000ULL;
        kf.predict(0.005);
        const double d = 0.002 * static_cast<double>(i & 15);
        (void)kf.update_with_sensor_model(
            {6.2 + d, -1.4 + d, 1.35}, cam_pos, 0.94, ts_ns - 16'000'000ULL, ts_ns);
        sink += kf.estimate_at(ts_ns + 5'000'000ULL).pos_world.x;
    });

    const auto unscaled_stats = benchmark_us(50, kImgIters, [&](int) {
        plan_unscaled.execute(rgb_320x240.data(), out_320.data());
        sink += static_cast<double>(out_320[0]);
    });

    const auto bilinear_720p_stats = benchmark_us(50, kImgIters, [&](int) {
        plan_720p.execute(rgb_720p.data(), out_416.data());
        sink += static_cast<double>(out_416[0]);
    });

    auto report_budget = [](const char* label, const core::PercentileStats& s, double max_p99_us) {
        AEGIS_REQUIRE(s.min <= s.p50 && s.p50 <= s.p95 && s.p95 <= s.p99 && s.p99 <= s.max);
        AEGIS_REQUIRE(s.p99 < max_p99_us);
        std::cout << "  " << std::left << std::setw(30) << label
                  << std::right << std::fixed << std::setprecision(3)
                  << " p50=" << std::setw(8) << s.p50 << " us"
                  << " | p95=" << std::setw(8) << s.p95 << " us"
                  << " | p99=" << std::setw(8) << s.p99 << " us\n";
    };

    std::cout << "[BENCH] Anisotropic KF & NEON Preprocess Microbenchmarks:\n";
    report_budget("KF sensor_model+estimate_at", kf_sensor_stats, 50.0);
    report_budget("Preprocess unscaled 320x240", unscaled_stats, 400.0);
    report_budget("Preprocess bilinear 720p->416", bilinear_720p_stats, 1500.0);
    (void)sink;
}

}  // namespace

int main() {
    test_anisotropic_outlier_gating_and_config_bounds();
    test_control_allocation_and_geometric_invariants();
    test_end_to_end_perception_control_closed_loop();
    benchmark_new_perception_and_estimation_paths();
    std::cout << "[PASS] test_perception_control_loop: all closed-loop, geometric, and microbenchmark checks passed.\n";
    return 0;
}
