#include "aegis/control/controller.hpp"
#include "aegis/control/kalman_tracker.hpp"
#include "aegis/control/rover_controller.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

int main() {
    using namespace aegis;

    // 1. Verify KalmanTracker3D converges on constant-velocity target & rejects outliers
    control::KalmanTracker3D kf;
    const core::Vec3 true_vel{1.2, -0.8, 0.1};
    core::Vec3 true_pos{3.0, 1.0, 1.2};
    uint64_t ts_ns = 1'000'000'000ULL;

    kf.reset(true_pos, ts_ns);
    constexpr double dt = 1.0 / 60.0;

    for (int step = 0; step < 90; ++step) {
        true_pos += true_vel * dt;
        ts_ns += static_cast<uint64_t>(dt * 1e9);
        kf.predict(dt);
        const bool accepted = kf.update_with_latency_compensation(
            true_pos, 0.95, ts_ns - 8'000'000ULL, ts_ns);
        assert(accepted);
    }

    const auto est = kf.estimate();
    assert(est.valid);
    const double pos_err = (est.pos_world - true_pos).norm();
    const double vel_err = (est.vel_world - true_vel).norm();
    assert(pos_err < 0.05);
    assert(vel_err < 0.15);

    // Outlier injection (+10m jump) must be gated/rejected
    const bool outlier_accepted = kf.update_with_latency_compensation(
        {true_pos.x + 10.0, true_pos.y, true_pos.z}, 0.99, ts_ns, ts_ns);
    assert(!outlier_accepted);
    assert(kf.accepted_updates() == 90);
    assert(kf.rejected_outliers() == 1);
    assert(kf.adaptive_q_scale() < 1.05);

    // Sub-Euclidean (1.5m) glitch at steady state must still be caught by Mahalanobis chi2 gate
    const bool mahalanobis_outlier = kf.update_with_latency_compensation(
        {true_pos.x + 1.5, true_pos.y, true_pos.z}, 0.99, ts_ns, ts_ns);
    assert(!mahalanobis_outlier);
    assert(kf.rejected_outliers() == 2);

    // 1b. Verify occlusion coasting expands covariance & permits valid re-acquisition
    const double pre_coast_trace = kf.position_covariance_trace();
    for (int step = 0; step < 36; ++step) {  // 0.6s occlusion coast
        true_pos += true_vel * dt;
        ts_ns += static_cast<uint64_t>(dt * 1e9);
        kf.predict(dt);
    }
    assert(kf.position_covariance_trace() > pre_coast_trace * 3.0);
    // Target drifted 1.1m during occlusion: Mahalanobis accepts it because P grew
    const bool reacq_accepted = kf.update_with_latency_compensation(
        {true_pos.x + 1.1, true_pos.y, true_pos.z}, 0.90, ts_ns, ts_ns);
    assert(reacq_accepted);

    // 1c. Verify NIS-driven adaptive Q scaling spikes on sudden maneuver and decays afterward
    control::KalmanTracker3D::Config adapt_cfg{};
    adapt_cfg.process_noise_vel = 0.15;      // Tight CV tuning during cruise
    adapt_cfg.measurement_noise_pos = 0.01;  // 10 cm RGB-D std dev
    control::KalmanTracker3D kf_adapt(adapt_cfg);
    core::Vec3 p_m{0.0, 0.0, 1.0};
    core::Vec3 v_m{1.0, 0.0, 0.0};
    uint64_t t_m = 2'000'000'000ULL;
    kf_adapt.reset(p_m, t_m);
    for (int i = 0; i < 60; ++i) {
        p_m += v_m * dt;
        t_m += static_cast<uint64_t>(dt * 1e9);
        kf_adapt.predict(dt);
        assert(kf_adapt.update_with_latency_compensation(p_m, 0.95, t_m, t_m));
    }
    // Sudden lateral jink (step velocity change in Y) triggers maneuver NIS threshold (> 4.5)
    bool saw_q_boost = false;
    v_m = {1.0, 6.0, 0.0};
    for (int i = 0; i < 20; ++i) {
        p_m += v_m * dt;
        t_m += static_cast<uint64_t>(dt * 1e9);
        kf_adapt.predict(dt);
        kf_adapt.update_with_latency_compensation(p_m, 0.95, t_m, t_m);
        if (kf_adapt.adaptive_q_scale() > 1.2) {
            saw_q_boost = true;
        }
    }
    assert(saw_q_boost);
    const double peak_q_scale = kf_adapt.adaptive_q_scale();
    for (int i = 0; i < 40; ++i) {
        p_m += v_m * dt;
        t_m += static_cast<uint64_t>(dt * 1e9);
        kf_adapt.predict(dt);
        kf_adapt.update_with_latency_compensation(p_m, 0.95, t_m, t_m);
    }
    assert(kf_adapt.adaptive_q_scale() < peak_q_scale);

    // 1d. Non-finite measurement guards, consecutive-rejection re-acquisition, and estimate_at()
    {
        control::KalmanTracker3D kf_guard;
        kf_guard.reset({std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0}, 100ULL);
        assert(!kf_guard.initialized());

        uint64_t tg = 1'000'000'000ULL;
        kf_guard.reset({1.0, 2.0, 1.5}, tg);
        const uint64_t prev_rej = kf_guard.rejected_outliers();
        for (int k = 0; k < 8; ++k) {
            tg += 16'666'667ULL;
            kf_guard.predict(1.0 / 60.0);
            const bool nan_ok = kf_guard.update_with_sensor_model(
                {std::numeric_limits<double>::quiet_NaN(), 2.0, 1.5},
                {0.0, 0.0, 1.5}, 0.95, tg, tg);
            assert(!nan_ok);
        }
        assert(kf_guard.rejected_outliers() == prev_rej + 8);
        assert(kf_guard.consecutive_rejections() == 0);
        assert(kf_guard.reacquisitions() == 0);
        assert(std::isfinite(kf_guard.estimate().pos_world.x));

        // Converge on slow motion, then jump +7m (outside 3.5m gate) to test re-acquisition
        core::Vec3 p_jump{1.0, 2.0, 1.5};
        const core::Vec3 v_jump{0.6, -0.4, 0.0};
        for (int k = 0; k < 30; ++k) {
            p_jump += v_jump * dt;
            tg += 16'666'667ULL;
            kf_guard.predict(dt);
            assert(kf_guard.update_with_latency_compensation(p_jump, 0.95, tg, tg));
        }

        const core::Vec3 post_occl_pos{p_jump.x + 7.0, p_jump.y - 3.0, 1.5};
        for (uint32_t k = 1; k <= 4; ++k) {
            tg += 16'666'667ULL;
            kf_guard.predict(dt);
            assert(!kf_guard.update_with_latency_compensation(post_occl_pos, 0.90, tg, tg));
            assert(kf_guard.consecutive_rejections() == k);
        }
        assert(kf_guard.reacquisitions() == 0);

        // Low-confidence detection (< 0.50) must NOT trigger re-acquisition even on 5th rejection
        tg += 16'666'667ULL;
        kf_guard.predict(dt);
        assert(!kf_guard.update_with_latency_compensation(post_occl_pos, 0.30, tg, tg));
        assert(kf_guard.consecutive_rejections() == 5);
        assert(kf_guard.reacquisitions() == 0);

        // High-confidence detection triggers clean re-acquisition + max adaptive Q boost
        tg += 16'666'667ULL;
        kf_guard.predict(dt);
        assert(kf_guard.update_with_latency_compensation(post_occl_pos, 0.88, tg, tg));
        assert(kf_guard.reacquisitions() == 1);
        assert(kf_guard.consecutive_rejections() == 0);
        assert((kf_guard.estimate().pos_world - post_occl_pos).norm() < 1e-9);
        assert(kf_guard.adaptive_q_scale() >= 7.9);

        // Verify estimate_at() forward extrapolation, coast clamp, and stale timeout
        core::Vec3 p_coast{2.0, -1.0, 1.5};
        const core::Vec3 v_coast{2.0, 0.0, 0.0};
        uint64_t tc = 5'000'000'000ULL;
        kf_guard.reset(p_coast, tc);
        for (int k = 0; k < 60; ++k) {
            p_coast += v_coast * dt;
            tc += 16'666'667ULL;
            kf_guard.predict(dt);
            assert(kf_guard.update_with_latency_compensation(p_coast, 0.95, tc, tc));
        }
        const auto est_now = kf_guard.estimate();
        const auto est_100ms = kf_guard.estimate_at(est_now.timestamp_ns + 100'000'000ULL);
        const auto est_500ms = kf_guard.estimate_at(est_now.timestamp_ns + 500'000'000ULL);
        const auto est_stale = kf_guard.estimate_at(est_now.timestamp_ns + 1'200'000'000ULL);
        assert(est_100ms.valid);
        assert(std::abs(est_100ms.pos_world.x - (est_now.pos_world.x + est_now.vel_world.x * 0.10)) < 1e-9);
        assert(est_100ms.confidence < est_now.confidence && est_100ms.confidence > 0.5);
        // 500 ms query clamps extrapolation at max_extrapolation_s = 0.25 s
        assert(est_500ms.valid);
        assert(std::abs(est_500ms.pos_world.x - (est_now.pos_world.x + est_now.vel_world.x * 0.25)) < 1e-9);
        // > 1.0 s stale timeout marks target invalid
        assert(!est_stale.valid);
        assert(est_stale.confidence == 0.0);
    }

    // 2. Verify QuadrotorController produces hover equilibrium & symmetric rotor thrusts
    control::QuadrotorController ctrl;
    core::DroneState hover_drone{};
    hover_drone.pos = {0.0, 0.0, 1.55};
    hover_drone.quat = {1.0, 0.0, 0.0, 0.0};

    core::TargetEstimate3D stationary_target{};
    stationary_target.pos_world = {2.6, 0.0, 1.30};  // Exactly at standoff (2.6m) & desired_z = 1.30 + 0.25 = 1.55m
    stationary_target.valid = true;

    double clearance = 0.0;
    const auto cmd = ctrl.compute_command(hover_drone, stationary_target, nullptr, 0, clearance);
    const double expected_hover_thrust = 1.05 * 9.81;  // m * g
    assert(std::abs(cmd.collective_thrust_n - expected_hover_thrust) < 0.15);
    for (double f : cmd.motor_thrusts_n) {
        assert(std::abs(f - 0.25 * expected_hover_thrust) < 0.05);
    }

    // 2b. Verify tangential vortex term breaks collinear obstacle saddle point
    const control::ObstacleCylinder collinear_obs{1.0, 0.0, 0.32};
    core::TargetEstimate3D ahead_target{};
    ahead_target.pos_world = {4.0, 0.0, 1.30};
    ahead_target.valid = true;
    double obs_clearance = 0.0;
    const auto vortex_cmd = ctrl.compute_command(hover_drone, ahead_target, &collinear_obs, 1, obs_clearance);
    assert(obs_clearance < 1.0);
    // Lateral vortex force creates non-zero roll moment around body +X
    assert(std::abs(vortex_cmd.body_moment_nm.x) > 0.05);

    // 2c. Verify priority-preserving rotor desaturation keeps all motors in bounds and preserves roll/pitch
    core::DroneState sat_drone{};
    sat_drone.pos = {0.0, 0.0, 0.50};  // Large positive Z error -> high collective thrust
    // ~90 deg yaw error + ~20 deg roll error
    sat_drone.quat = {std::cos(0.785), std::sin(0.15), 0.0, std::sin(0.785)};
    const auto sat_cmd = ctrl.compute_command(sat_drone, ahead_target, nullptr, 0, obs_clearance);
    for (double f : sat_cmd.motor_thrusts_n) {
        assert(f >= 0.2 - 1e-9 && f <= 7.5 + 1e-9);
    }
    const double realized_tau_x = 0.15 * (
        -sat_cmd.motor_thrusts_n[0] + sat_cmd.motor_thrusts_n[1] +
         sat_cmd.motor_thrusts_n[2] - sat_cmd.motor_thrusts_n[3]);
    const double realized_tau_y = 0.15 * (
        -sat_cmd.motor_thrusts_n[0] - sat_cmd.motor_thrusts_n[1] +
         sat_cmd.motor_thrusts_n[2] + sat_cmd.motor_thrusts_n[3]);
    assert(std::abs(realized_tau_x - sat_cmd.body_moment_nm.x) < 1e-6);
    assert(std::abs(realized_tau_y - sat_cmd.body_moment_nm.y) < 1e-6);

    // 3. Verify AckermannRoverController inner/outer steering geometry (left turn: |steer_fl| > |steer_fr|)
    control::AckermannRoverController rover_ctrl;
    core::DroneState rover_st{};
    rover_st.pos = {0.0, 0.0, 0.14};
    rover_st.quat = {1.0, 0.0, 0.0, 0.0};
    core::TargetEstimate3D left_target{};
    left_target.pos_world = {3.0, 1.5, 0.32};
    left_target.valid = true;

    double rover_clearance = 0.0;
    const auto rcmd = rover_ctrl.compute_command(rover_st, left_target, nullptr, 0, rover_clearance);
    assert(rcmd.motor_thrusts_n[0] > 0.0);  // Steer left (+Z)
    assert(rcmd.motor_thrusts_n[1] > 0.0);
    assert(rcmd.motor_thrusts_n[0] > rcmd.motor_thrusts_n[1]);  // Inner (FL) turns sharper than outer (FR)!
    assert(rcmd.motor_thrusts_n[2] > 0.0 && rcmd.motor_thrusts_n[3] > 0.0);  // Forward drive torque

    std::cout << "[PASS] test_kalman_control: KF vel_err=" << vel_err
              << " m/s, SE(3) thrust=" << cmd.collective_thrust_n
              << " N, Ackermann inner/outer=(" << rcmd.motor_thrusts_n[0] << ", " << rcmd.motor_thrusts_n[1] << ") rad.\n";
    return 0;
}
