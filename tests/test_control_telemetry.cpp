#include "aegis/control/controller.hpp"
#include "aegis/control/disturbance_observer.hpp"
#include "aegis/control/kalman_tracker.hpp"
#include "aegis/control/rover_controller.hpp"
#include "aegis/core/frame_types.hpp"
#include "aegis/core/telemetry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <utility>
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

constexpr double kPi = 3.14159265358979323846;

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

void test_so3_math_and_gimbal_lock() {
    struct EulerCase {
        double roll;
        double pitch;
        double yaw;
    };
    const std::array<EulerCase, 4> cases{{
        {0.0, 0.0, 0.0},
        {0.31, -0.24, 1.15},
        {-0.48, 0.42, -2.10},
        {0.15, 0.0, 3.05},
    }};

    const core::Vec3 test_vec{1.2, -0.7, 0.5};
    for (const auto& c : cases) {
        const core::Quat q = quat_from_euler_zyx(c.roll, c.pitch, c.yaw);
        const core::Vec3 euler = q.to_euler_zyx();
        AEGIS_REQUIRE(std::abs(euler.x - c.roll) < 1e-12);
        AEGIS_REQUIRE(std::abs(euler.y - c.pitch) < 1e-12);
        AEGIS_REQUIRE(std::abs(euler.z - c.yaw) < 1e-12);

        // Compare Quat::rotate_body_to_world against explicit Rz(yaw) * Ry(pitch) * Rx(roll)
        const core::Vec3 rotated = q.rotate_body_to_world(test_vec);
        AEGIS_REQUIRE(std::abs(rotated.norm() - test_vec.norm()) < 1e-12);

        const double cr = std::cos(c.roll), sr = std::sin(c.roll);
        const double cp = std::cos(c.pitch), sp = std::sin(c.pitch);
        const double cy = std::cos(c.yaw), sy = std::sin(c.yaw);

        const core::Vec3 rx{
            test_vec.x,
            cr * test_vec.y - sr * test_vec.z,
            sr * test_vec.y + cr * test_vec.z};
        const core::Vec3 ry{
            cp * rx.x + sp * rx.z,
            rx.y,
            -sp * rx.x + cp * rx.z};
        const core::Vec3 rz{
            cy * ry.x - sy * ry.y,
            sy * ry.x + cy * ry.y,
            ry.z};

        AEGIS_REQUIRE((rotated - rz).norm() < 1e-12);
    }

    // Gimbal lock boundaries (+90 deg and -90 deg pitch) must remain finite
    for (double sign : {1.0, -1.0}) {
        const core::Quat q_gimbal = quat_from_euler_zyx(0.2, sign * (kPi * 0.5), -0.4);
        const core::Vec3 euler = q_gimbal.to_euler_zyx();
        AEGIS_REQUIRE(std::isfinite(euler.x) && std::isfinite(euler.y) && std::isfinite(euler.z));
        AEGIS_REQUIRE(std::abs(euler.y - sign * (kPi * 0.5)) < 1e-6);
    }
}

void test_telemetry_recorder_and_csv() {
    const auto empty_stats = core::TelemetryRecorder::compute_stats({});
    AEGIS_REQUIRE(empty_stats.mean == 0.0 && empty_stats.p99 == 0.0);

    std::vector<double> vals{100.0, 20.0, 80.0, 40.0, 60.0, 10.0, 90.0, 30.0, 70.0, 50.0};
    const auto stats = core::TelemetryRecorder::compute_stats(vals);
    AEGIS_REQUIRE(std::abs(stats.min - 10.0) < 1e-12);
    AEGIS_REQUIRE(std::abs(stats.max - 100.0) < 1e-12);
    AEGIS_REQUIRE(std::abs(stats.mean - 55.0) < 1e-12);
    AEGIS_REQUIRE(std::abs(stats.p50 - 55.0) < 1e-12);
    AEGIS_REQUIRE(std::abs(stats.p95 - 95.5) < 1e-12);
    AEGIS_REQUIRE(std::abs(stats.p99 - 99.1) < 1e-12);
    AEGIS_REQUIRE(std::abs(stats.p99_9 - 99.91) < 1e-12);
    AEGIS_REQUIRE(std::abs(stats.std_dev - std::sqrt(825.0)) < 1e-9);

    core::TelemetryRecorder recorder(3, 16666.7);
    core::FrameTelemetrySample s0{};
    s0.sequence_id = 1;
    s0.total_e2e_us = 4200.0;
    s0.target_detected = true;

    core::FrameTelemetrySample s1{};
    s1.sequence_id = 2;
    s1.total_e2e_us = 17500.0;  // Exceeds 16.667 ms deadline
    s1.target_detected = true;

    core::FrameTelemetrySample s2{};
    s2.sequence_id = 3;
    s2.total_e2e_us = 5100.0;
    s2.target_detected = false;

    core::FrameTelemetrySample s3{};
    s3.sequence_id = 4;
    s3.total_e2e_us = 3000.0;

    recorder.record(s0);
    recorder.record(s1);
    recorder.record(s2);
    recorder.record(s3);  // Beyond capacity=3, must be ignored without reallocating

    AEGIS_REQUIRE(recorder.samples().size() == 3);
    AEGIS_REQUIRE(!recorder.samples()[0].deadline_missed);
    AEGIS_REQUIRE(recorder.samples()[1].deadline_missed);
    AEGIS_REQUIRE(!recorder.samples()[2].deadline_missed);

    const std::filesystem::path csv_path =
        std::filesystem::temp_directory_path() / "aegis_rt_telemetry_unit_test.csv";
    AEGIS_REQUIRE(recorder.export_csv(csv_path.string()));

    std::ifstream in(csv_path);
    AEGIS_REQUIRE(in.is_open());
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        lines.push_back(line);
    }
    in.close();
    std::filesystem::remove(csv_path);

    AEGIS_REQUIRE(lines.size() == 4);
    AEGIS_REQUIRE(lines[0].find("sequence_id,sim_time_s") == 0);
    AEGIS_REQUIRE(lines[2].find("2,") == 0);
}

void test_kalman_latency_and_long_horizon_stability() {
    control::KalmanTracker3D kf_uninit;
    AEGIS_REQUIRE(!kf_uninit.initialized());
    AEGIS_REQUIRE(!kf_uninit.estimate().valid);
    kf_uninit.predict(0.016);  // No-op before initialization
    AEGIS_REQUIRE(!kf_uninit.initialized());

    // Latency compensation accuracy check on fast-moving target with 40 ms perception lag
    control::KalmanTracker3D kf_comp;
    control::KalmanTracker3D kf_naive;
    const core::Vec3 vel{2.5, -1.5, 0.4};
    core::Vec3 pos{0.0, 0.0, 1.5};
    uint64_t now_ns = 10'000'000'000ULL;
    constexpr uint64_t kDelayNs = 40'000'000ULL;  // 40 ms
    constexpr double dt = 1.0 / 60.0;

    kf_comp.reset(pos, now_ns);
    kf_naive.reset(pos, now_ns);

    for (int i = 0; i < 120; ++i) {
        pos += vel * dt;
        now_ns += static_cast<uint64_t>(dt * 1e9);
        const core::Vec3 delayed_pos = pos - vel * (static_cast<double>(kDelayNs) * 1e-9);

        kf_comp.predict(dt);
        kf_naive.predict(dt);

        AEGIS_REQUIRE(kf_comp.update_with_latency_compensation(
            delayed_pos, 0.95, now_ns - kDelayNs, now_ns));
        AEGIS_REQUIRE(kf_naive.update_with_latency_compensation(
            delayed_pos, 0.95, now_ns, now_ns));
    }

    const double comp_err = (kf_comp.estimate().pos_world - pos).norm();
    const double naive_err = (kf_naive.estimate().pos_world - pos).norm();
    AEGIS_REQUIRE(comp_err < 0.03);
    AEGIS_REQUIRE(naive_err > 0.08);
    AEGIS_REQUIRE(comp_err < naive_err * 0.35);

    // Confidence scaling check: low confidence (0.2 -> 25x variance) yields smaller state shift
    control::KalmanTracker3D kf_hi;
    control::KalmanTracker3D kf_lo;
    kf_hi.reset({0.0, 0.0, 1.0}, 1'000'000'000ULL);
    kf_lo.reset({0.0, 0.0, 1.0}, 1'000'000'000ULL);
    kf_hi.predict(0.02);
    kf_lo.predict(0.02);
    AEGIS_REQUIRE(kf_hi.update_with_latency_compensation(
        {0.5, 0.0, 1.0}, 1.0, 1'020'000'000ULL, 1'020'000'000ULL));
    AEGIS_REQUIRE(kf_lo.update_with_latency_compensation(
        {0.5, 0.0, 1.0}, 0.2, 1'020'000'000ULL, 1'020'000'000ULL));
    AEGIS_REQUIRE(kf_hi.estimate().pos_world.x > kf_lo.estimate().pos_world.x * 2.0);

    // Long-horizon 10,000-step Joseph-form covariance stability with noisy observations
    control::KalmanTracker3D kf_long;
    std::mt19937 rng(9001);
    std::normal_distribution<double> noise(0.0, 0.05);
    core::Vec3 p_long{1.0, -2.0, 1.2};
    const core::Vec3 v_long{0.8, 0.6, -0.05};
    uint64_t t_long = 5'000'000'000ULL;
    kf_long.reset(p_long, t_long);

    for (int step = 0; step < 10'000; ++step) {
        p_long += v_long * dt;
        t_long += static_cast<uint64_t>(dt * 1e9);
        kf_long.predict(dt);
        const core::Vec3 meas{
            p_long.x + noise(rng),
            p_long.y + noise(rng),
            p_long.z + noise(rng)};
        kf_long.update_with_latency_compensation(meas, 0.92, t_long - 5'000'000ULL, t_long);
    }

    const double pos_tr = kf_long.position_covariance_trace();
    const double vel_tr = kf_long.velocity_covariance_trace();
    AEGIS_REQUIRE(std::isfinite(pos_tr) && pos_tr > 0.0 && pos_tr < 0.25);
    AEGIS_REQUIRE(std::isfinite(vel_tr) && vel_tr > 0.0 && vel_tr < 5.0);
    AEGIS_REQUIRE((kf_long.estimate().pos_world - p_long).norm() < 0.15);
    AEGIS_REQUIRE((kf_long.estimate().vel_world - v_long).norm() < 0.35);
}

void test_quadrotor_invariants_and_closed_loop() {
    control::QuadrotorController::Config cfg{};
    control::QuadrotorController ctrl(cfg);

    // 1. Invalid target fallback holds current XY and commands safe hover thrust
    core::DroneState drone{};
    drone.pos = {1.5, -2.0, cfg.cruise_altitude_m};
    drone.quat = {1.0, 0.0, 0.0, 0.0};
    core::TargetEstimate3D invalid_target{};
    invalid_target.valid = false;
    double clearance = 0.0;
    const auto idle_cmd = ctrl.compute_command(drone, invalid_target, nullptr, 0, clearance);
    AEGIS_REQUIRE(std::abs(clearance - 99.0) < 1e-9);
    AEGIS_REQUIRE(std::abs(idle_cmd.collective_thrust_n - cfg.mass_kg * cfg.gravity) < 1e-3);

    // 2. Exact X-frame mixer algebraic verification in unsaturated regime
    core::TargetEstimate3D mild_target{};
    mild_target.pos_world = {4.18, -1.97, 1.32};
    mild_target.vel_world = {0.05, 0.02, 0.0};
    mild_target.valid = true;

    const std::array<control::ObstacleCylinder, 2> obs_pair{{
        {2.6, -1.1, 0.30},
        {8.0, 8.0, 0.40},
    }};
    const auto mix_cmd = ctrl.compute_command(drone, mild_target, obs_pair.data(), obs_pair.size(), clearance);
    const double expected_clearance = std::hypot(1.5 - 2.6, -2.0 - (-1.1)) - 0.30;
    AEGIS_REQUIRE(std::abs(clearance - expected_clearance) < 1e-9);

    for (double f : mix_cmd.motor_thrusts_n) {
        AEGIS_REQUIRE(f > cfg.min_motor_thrust_n + 0.05 && f < cfg.max_motor_thrust_n - 0.05);
    }
    const auto& m = mix_cmd.motor_thrusts_n;
    const double sum_f = m[0] + m[1] + m[2] + m[3];
    const double tau_x = cfg.arm_length_m * (-m[0] + m[1] + m[2] - m[3]);
    const double tau_y = cfg.arm_length_m * (-m[0] - m[1] + m[2] + m[3]);
    const double tau_z = cfg.yaw_torque_coeff * (m[0] - m[1] + m[2] - m[3]);
    AEGIS_REQUIRE(std::abs(sum_f - mix_cmd.collective_thrust_n) < 1e-9);
    AEGIS_REQUIRE(std::abs(tau_x - mix_cmd.body_moment_nm.x) < 1e-9);
    AEGIS_REQUIRE(std::abs(tau_y - mix_cmd.body_moment_nm.y) < 1e-9);
    AEGIS_REQUIRE(std::abs(tau_z - mix_cmd.body_moment_nm.z) < 1e-9);

    // 3. Adversarial upside-down + coincident-obstacle finiteness & actuator bounds
    core::DroneState adv_drone{};
    adv_drone.pos = {2.3, -1.7, 1.2};
    adv_drone.vel = {15.0, -12.0, 6.0};
    adv_drone.quat = {0.0, 1.0, 0.0, 0.0};  // 180 deg inverted
    adv_drone.omega_body = {3.0, -4.0, 2.0};
    const auto adv_cmd = ctrl.compute_command(adv_drone, mild_target, obs_pair.data(), obs_pair.size(), clearance);
    AEGIS_REQUIRE(std::isfinite(adv_cmd.collective_thrust_n) && adv_cmd.collective_thrust_n >= 0.0);
    for (double f : adv_cmd.motor_thrusts_n) {
        AEGIS_REQUIRE(std::isfinite(f));
        AEGIS_REQUIRE(f >= cfg.min_motor_thrust_n - 1e-9 && f <= cfg.max_motor_thrust_n + 1e-9);
    }

    // 4. Closed-loop 6-DOF rigid-body pursuit simulation around an obstacle (inertia matching pursuit_arena.xml)
    auto run_quad_pursuit = [&](bool enable_avoidance) {
        core::DroneState sim{};
        sim.pos = {-0.2, 0.0, 1.55};
        sim.quat = {1.0, 0.0, 0.0, 0.0};

        const control::ObstacleCylinder pillar{1.8, 0.55, 0.32};
        core::TargetEstimate3D sim_target{};
        sim_target.pos_world = {2.4, 0.0, 1.30};
        sim_target.vel_world = {0.9, 0.35, 0.0};
        sim_target.valid = true;

        constexpr double dt = 0.005;  // 200 Hz inner loop
        constexpr double kIx = 0.0095, kIy = 0.0095, kIz = 0.0175;
        double min_true_clearance = 99.0;

        for (int step = 0; step < 1200; ++step) {  // 6.0 seconds
            sim_target.pos_world += sim_target.vel_world * dt;
            double clr = 0.0;
            const auto u = ctrl.compute_command(
                sim, sim_target, enable_avoidance ? &pillar : nullptr, enable_avoidance ? 1 : 0, clr);
            const double true_clr = std::hypot(sim.pos.x - pillar.x, sim.pos.y - pillar.y) - pillar.radius;
            min_true_clearance = std::min(min_true_clearance, true_clr);

            const double thrust = u.motor_thrusts_n[0] + u.motor_thrusts_n[1] +
                                  u.motor_thrusts_n[2] + u.motor_thrusts_n[3];
            const double mx = cfg.arm_length_m * (-u.motor_thrusts_n[0] + u.motor_thrusts_n[1] +
                                                   u.motor_thrusts_n[2] - u.motor_thrusts_n[3]);
            const double my = cfg.arm_length_m * (-u.motor_thrusts_n[0] - u.motor_thrusts_n[1] +
                                                   u.motor_thrusts_n[2] + u.motor_thrusts_n[3]);
            const double mz = cfg.yaw_torque_coeff * (u.motor_thrusts_n[0] - u.motor_thrusts_n[1] +
                                                      u.motor_thrusts_n[2] - u.motor_thrusts_n[3]);

            const core::Vec3 thrust_world = sim.quat.rotate_body_to_world({0.0, 0.0, thrust});
            const core::Vec3 accel{
                thrust_world.x / cfg.mass_kg,
                thrust_world.y / cfg.mass_kg,
                thrust_world.z / cfg.mass_kg - cfg.gravity};
            sim.vel += accel * dt;
            sim.pos += sim.vel * dt;

            const core::Vec3 Iw{kIx * sim.omega_body.x, kIy * sim.omega_body.y, kIz * sim.omega_body.z};
            const core::Vec3 coriolis = sim.omega_body.cross(Iw);
            sim.omega_body.x += ((mx - coriolis.x) / kIx) * dt;
            sim.omega_body.y += ((my - coriolis.y) / kIy) * dt;
            sim.omega_body.z += ((mz - coriolis.z) / kIz) * dt;

            const core::Quat& q = sim.quat;
            const core::Vec3& w = sim.omega_body;
            const core::Quat q_dot{
                0.5 * (-q.x * w.x - q.y * w.y - q.z * w.z),
                0.5 * ( q.w * w.x + q.y * w.z - q.z * w.y),
                0.5 * ( q.w * w.y - q.x * w.z + q.z * w.x),
                0.5 * ( q.w * w.z + q.x * w.y - q.y * w.x)};
            sim.quat = normalize_quat({
                q.w + q_dot.w * dt,
                q.x + q_dot.x * dt,
                q.y + q_dot.y * dt,
                q.z + q_dot.z * dt});
        }

        const double final_horiz_dist = (sim_target.pos_world - sim.pos).norm_xy();
        return std::array<double, 3>{min_true_clearance, final_horiz_dist, sim.pos.z - (sim_target.pos_world.z + 0.25)};
    };

    const auto no_avoid = run_quad_pursuit(false);
    const auto with_avoid = run_quad_pursuit(true);
    if (with_avoid[0] <= 0.25) {
        std::cerr << "Closed-loop quadrotor no_avoid_clr=" << no_avoid[0]
                  << " with_avoid_clr=" << with_avoid[0]
                  << " final_dist=" << with_avoid[1] << " z_err=" << with_avoid[2] << "\n";
    }
    AEGIS_REQUIRE(no_avoid[0] < 0.15);          // Unassisted path penetrates or grazes the pillar
    AEGIS_REQUIRE(with_avoid[0] > 0.25);        // Potential-field + vortex keeps safe clearance
    AEGIS_REQUIRE(with_avoid[0] > no_avoid[0] + 0.20);
    AEGIS_REQUIRE(std::abs(with_avoid[1] - cfg.standoff_distance_m) < 0.35);
    AEGIS_REQUIRE(std::abs(with_avoid[2]) < 0.20);
}

void test_rover_symmetry_and_closed_loop() {
    control::AckermannRoverController::Config cfg{};
    control::AckermannRoverController rover_ctrl(cfg);

    core::DroneState rover{};
    rover.pos = {0.0, 0.0, 0.14};
    rover.quat = {1.0, 0.0, 0.0, 0.0};

    // Invalid target returns zero command
    core::TargetEstimate3D invalid{};
    double clr = 0.0;
    const auto zero_cmd = rover_ctrl.compute_command(rover, invalid, nullptr, 0, clr);
    AEGIS_REQUIRE(std::abs(clr - 99.0) < 1e-9);
    for (double val : zero_cmd.motor_thrusts_n) {
        AEGIS_REQUIRE(val == 0.0);
    }

    // Right-turn symmetry: outer FL has smaller magnitude than inner FR, and torque_rl > torque_rr
    core::TargetEstimate3D right_target{};
    right_target.pos_world = {3.0, -1.5, 0.32};
    right_target.valid = true;
    const auto right_cmd = rover_ctrl.compute_command(rover, right_target, nullptr, 0, clr);
    AEGIS_REQUIRE(right_cmd.motor_thrusts_n[0] < 0.0 && right_cmd.motor_thrusts_n[1] < 0.0);
    AEGIS_REQUIRE(std::abs(right_cmd.motor_thrusts_n[1]) > std::abs(right_cmd.motor_thrusts_n[0]));
    AEGIS_REQUIRE(right_cmd.motor_thrusts_n[2] > right_cmd.motor_thrusts_n[3]);

    // Target directly behind rover triggers full lock pivot and forward creep
    core::TargetEstimate3D rear_target{};
    rear_target.pos_world = {-2.2, 0.4, 0.32};
    rear_target.valid = true;
    const auto rear_cmd = rover_ctrl.compute_command(rover, rear_target, nullptr, 0, clr);
    AEGIS_REQUIRE(rear_cmd.motor_thrusts_n[0] > 0.55);
    AEGIS_REQUIRE(rear_cmd.motor_thrusts_n[2] > 0.0 && rear_cmd.motor_thrusts_n[3] > 0.0);

    // Closed-loop kinematic bicycle pursuit around an obstacle
    auto run_rover_pursuit = [&](bool enable_avoidance) {
        core::DroneState r_sim{};
        r_sim.pos = {0.0, 0.0, 0.14};
        double yaw = 0.0;
        double speed = 0.0;
        const control::ObstacleCylinder boulder{2.0, 0.25, 0.30};
        core::TargetEstimate3D r_target{};
        r_target.pos_world = {5.5, 0.0, 0.32};
        r_target.valid = true;

        constexpr double dt = 0.01;  // 100 Hz
        double min_rover_clr = 99.0;
        for (int step = 0; step < 600; ++step) {
            r_sim.quat = quat_from_euler_zyx(0.0, 0.0, yaw);
            r_sim.vel = {speed * std::cos(yaw), speed * std::sin(yaw), 0.0};
            double step_clr = 0.0;
            const auto u = rover_ctrl.compute_command(
                r_sim, r_target, enable_avoidance ? &boulder : nullptr, enable_avoidance ? 1 : 0, step_clr);
            const double true_clr =
                std::hypot(r_sim.pos.x - boulder.x, r_sim.pos.y - boulder.y) - boulder.radius - 0.16;
            min_rover_clr = std::min(min_rover_clr, true_clr);

            const double steer_mid = 0.5 * (u.motor_thrusts_n[0] + u.motor_thrusts_n[1]);
            const double avg_torque = 0.5 * (u.motor_thrusts_n[2] + u.motor_thrusts_n[3]);
            const double accel = (avg_torque / cfg.wheel_radius_m) * 0.08 - 0.8 * speed;
            speed = std::clamp(speed + accel * dt, -1.5, cfg.max_speed_mps);
            const double yaw_rate = (speed / cfg.wheelbase_m) * std::tan(steer_mid);
            yaw += yaw_rate * dt;
            r_sim.pos.x += speed * std::cos(yaw) * dt;
            r_sim.pos.y += speed * std::sin(yaw) * dt;
        }
        const double rover_dist = (r_target.pos_world - r_sim.pos).norm_xy();
        return std::array<double, 2>{min_rover_clr, rover_dist};
    };

    const auto rover_no_avoid = run_rover_pursuit(false);
    const auto rover_with_avoid = run_rover_pursuit(true);
    if (rover_with_avoid[0] <= 0.08) {
        std::cerr << "Closed-loop rover no_avoid_clr=" << rover_no_avoid[0]
                  << " with_avoid_clr=" << rover_with_avoid[0]
                  << " final_dist=" << rover_with_avoid[1] << "\n";
    }
    AEGIS_REQUIRE(rover_no_avoid[0] < 0.0);     // Unassisted straight pursuit collides with boulder
    AEGIS_REQUIRE(rover_with_avoid[0] > 0.08);  // Potential-field repulsion steers rover safely clear
    AEGIS_REQUIRE(rover_with_avoid[0] > rover_no_avoid[0] + 0.25);
    AEGIS_REQUIRE(std::abs(rover_with_avoid[1] - cfg.standoff_distance_m) < 0.35);
}

void test_rover_predictive_pursuit_vortex_and_cornering() {
    control::AckermannRoverController::Config cfg{};
    control::AckermannRoverController rover_ctrl(cfg);

    // 1. Non-finite state or target velocity safely zeroes actuator outputs
    {
        core::DroneState bad_rover{};
        bad_rover.pos = {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.14};
        bad_rover.quat = {1.0, 0.0, 0.0, 0.0};
        core::TargetEstimate3D target{};
        target.pos_world = {3.0, 0.0, 0.32};
        target.valid = true;
        double clr = 0.0;
        const auto bad_cmd = rover_ctrl.compute_command(bad_rover, target, nullptr, 0, clr);
        AEGIS_REQUIRE(std::abs(clr - 99.0) < 1e-9);
        for (double v : bad_cmd.motor_thrusts_n) {
            AEGIS_REQUIRE(v == 0.0);
        }
    }

    // 2. Centripetal cornering speed limit brakes when high speed meets tight turning curvature
    {
        core::DroneState fast_rover{};
        fast_rover.pos = {0.0, 0.0, 0.14};
        fast_rover.vel = {2.2, 0.0, 0.0};
        fast_rover.quat = {1.0, 0.0, 0.0, 0.0};

        core::TargetEstimate3D sharp_left_target{};
        sharp_left_target.pos_world = {-0.2, 3.7, 0.32};  // Tight turn at dist=3.705 m (> standoff)
        sharp_left_target.valid = true;

        control::AckermannRoverController::Config no_lat_cfg = cfg;
        no_lat_cfg.max_lateral_accel_mps2 = 0.0;
        control::AckermannRoverController no_lat_ctrl(no_lat_cfg);

        double clr = 0.0;
        const auto uncap_cmd = no_lat_ctrl.compute_command(fast_rover, sharp_left_target, nullptr, 0, clr);
        const auto corner_cmd = rover_ctrl.compute_command(fast_rover, sharp_left_target, nullptr, 0, clr);
        AEGIS_REQUIRE(corner_cmd.motor_thrusts_n[0] > 0.55);
        // Without centripetal limit, desired_speed (~2.60 m/s) > 2.2 m/s -> positive drive torque
        AEGIS_REQUIRE(uncap_cmd.motor_thrusts_n[2] > 0.0 && uncap_cmd.motor_thrusts_n[3] > 0.0);
        // With centripetal limit (~1.19 m/s at full lock) < 2.2 m/s -> negative braking torque
        AEGIS_REQUIRE(corner_cmd.motor_thrusts_n[2] < 0.0 && corner_cmd.motor_thrusts_n[3] < 0.0);
    }

    // 3. Collinear obstacle saddle-point escape: obstacle dead ahead along (0,0) -> (5.5,0)
    {
        control::AckermannRoverController::Config no_vortex_cfg = cfg;
        no_vortex_cfg.obstacle_vortex_ratio = 0.0;
        control::AckermannRoverController no_vortex_ctrl(no_vortex_cfg);

        core::DroneState r0{};
        r0.pos = {0.0, 0.0, 0.14};
        r0.quat = {1.0, 0.0, 0.0, 0.0};
        const control::ObstacleCylinder ahead_obs{1.2, 0.0, 0.30};
        core::TargetEstimate3D ahead_tgt{};
        ahead_tgt.pos_world = {4.5, 0.0, 0.32};
        ahead_tgt.valid = true;

        double clr0 = 0.0;
        const auto flat_cmd = no_vortex_ctrl.compute_command(r0, ahead_tgt, &ahead_obs, 1, clr0);
        const auto vortex_cmd = rover_ctrl.compute_command(r0, ahead_tgt, &ahead_obs, 1, clr0);
        AEGIS_REQUIRE(clr0 < 0.8);
        AEGIS_REQUIRE(std::abs(flat_cmd.motor_thrusts_n[0]) < 1e-9);   // Stuck on collinear axis
        AEGIS_REQUIRE(std::abs(vortex_cmd.motor_thrusts_n[0]) > 0.10);  // Vortex immediately steers clear
    }

    auto run_collinear_obstacle = [&](double vortex_ratio) {
        control::AckermannRoverController::Config c = cfg;
        c.obstacle_vortex_ratio = vortex_ratio;
        control::AckermannRoverController ctrl(c);

        core::DroneState r_sim{};
        r_sim.pos = {0.0, 0.0, 0.14};
        double yaw = 0.0;
        double speed = 0.0;
        const control::ObstacleCylinder dead_ahead{2.0, 0.0, 0.30};
        core::TargetEstimate3D r_target{};
        r_target.pos_world = {5.5, 0.0, 0.32};
        r_target.valid = true;

        constexpr double dt = 0.01;
        double min_clr = 99.0;
        double lat_offset_early = 0.0;
        for (int step = 0; step < 650; ++step) {
            r_sim.quat = quat_from_euler_zyx(0.0, 0.0, yaw);
            r_sim.vel = {speed * std::cos(yaw), speed * std::sin(yaw), 0.0};
            double step_clr = 0.0;
            const auto u = ctrl.compute_command(r_sim, r_target, &dead_ahead, 1, step_clr);
            const double true_clr =
                std::hypot(r_sim.pos.x - dead_ahead.x, r_sim.pos.y - dead_ahead.y) - dead_ahead.radius - 0.16;
            min_clr = std::min(min_clr, true_clr);
            if (r_sim.pos.x < 0.95) {
                lat_offset_early = std::max(lat_offset_early, std::abs(r_sim.pos.y));
            }

            const double steer_mid = 0.5 * (u.motor_thrusts_n[0] + u.motor_thrusts_n[1]);
            const double avg_torque = 0.5 * (u.motor_thrusts_n[2] + u.motor_thrusts_n[3]);
            const double accel = (avg_torque / cfg.wheel_radius_m) * 0.08 - 0.8 * speed;
            speed = std::clamp(speed + accel * dt, -1.5, cfg.max_speed_mps);
            yaw += (speed / cfg.wheelbase_m) * std::tan(steer_mid) * dt;
            r_sim.pos.x += speed * std::cos(yaw) * dt;
            r_sim.pos.y += speed * std::sin(yaw) * dt;
        }
        return std::array<double, 3>{min_clr, (r_target.pos_world - r_sim.pos).norm_xy(), lat_offset_early};
    };

    const auto no_vortex = run_collinear_obstacle(0.0);
    const auto with_vortex = run_collinear_obstacle(cfg.obstacle_vortex_ratio);
    if (no_vortex[2] >= 1e-6 || with_vortex[0] <= 0.08 || with_vortex[2] <= 0.01 ||
        std::abs(with_vortex[1] - cfg.standoff_distance_m) >= 0.35) {
        std::cerr << "Collinear rover no_vortex=(clr=" << no_vortex[0] << ", lat_early=" << no_vortex[2]
                  << ") with_vortex=(clr=" << with_vortex[0] << ", dist=" << with_vortex[1]
                  << ", lat_early=" << with_vortex[2] << ")\n";
    }
    AEGIS_REQUIRE(no_vortex[2] < 1e-6);      // Without vortex, stays locked at y=0 prior to x=0.95m
    AEGIS_REQUIRE(with_vortex[2] > 0.01);    // Tangential vortex breaks symmetry early before x=0.95m
    AEGIS_REQUIRE(with_vortex[0] > 0.08);    // Clears collinear obstacle with safety margin
    AEGIS_REQUIRE(std::abs(with_vortex[1] - cfg.standoff_distance_m) < 0.35);

    // 4. Predictive velocity-lead + LOS feedforward on MuJoCo S-curve slalom target
    auto run_slalom_pursuit = [&](bool enable_predictive) {
        control::AckermannRoverController::Config c = cfg;
        if (!enable_predictive) {
            c.vel_ff_gain = 0.0;
            c.max_lead_time_s = 0.0;
        }
        control::AckermannRoverController ctrl(c);

        core::DroneState r_sim{};
        r_sim.pos = {0.0, 0.0, 0.14};
        double yaw = 0.0;
        double speed = 0.0;

        constexpr double dt = 0.01;
        double sq_standoff_err = 0.0;
        int ss_count = 0;

        for (int step = 0; step < 800; ++step) {
            const double t = static_cast<double>(step) * dt;
            core::TargetEstimate3D tgt{};
            tgt.pos_world = {2.5 + 1.15 * t, 0.85 * std::sin(0.75 * t), 0.32};
            tgt.vel_world = {1.15, 0.85 * 0.75 * std::cos(0.75 * t), 0.0};
            tgt.valid = true;

            r_sim.quat = quat_from_euler_zyx(0.0, 0.0, yaw);
            r_sim.vel = {speed * std::cos(yaw), speed * std::sin(yaw), 0.0};
            double step_clr = 0.0;
            const auto u = ctrl.compute_command(r_sim, tgt, nullptr, 0, step_clr);

            if (step >= 350) {  // Steady-state tracking window (3.5s - 8.0s)
                const double standoff_err = (tgt.pos_world - r_sim.pos).norm_xy() - cfg.standoff_distance_m;
                sq_standoff_err += standoff_err * standoff_err;
                ++ss_count;
            }

            const double steer_mid = 0.5 * (u.motor_thrusts_n[0] + u.motor_thrusts_n[1]);
            const double avg_torque = 0.5 * (u.motor_thrusts_n[2] + u.motor_thrusts_n[3]);
            const double accel = (avg_torque / cfg.wheel_radius_m) * 0.08 - 0.8 * speed;
            speed = std::clamp(speed + accel * dt, -1.5, cfg.max_speed_mps);
            yaw += (speed / cfg.wheelbase_m) * std::tan(steer_mid) * dt;
            r_sim.pos.x += speed * std::cos(yaw) * dt;
            r_sim.pos.y += speed * std::sin(yaw) * dt;
        }
        return std::sqrt(sq_standoff_err / static_cast<double>(ss_count));
    };

    const double baseline_rmse = run_slalom_pursuit(false);
    const double predictive_rmse = run_slalom_pursuit(true);
    if (predictive_rmse >= 0.20 || predictive_rmse >= baseline_rmse * 0.35) {
        std::cerr << "Slalom standoff RMSE baseline=" << baseline_rmse
                  << " predictive=" << predictive_rmse << "\n";
    }
    AEGIS_REQUIRE(baseline_rmse > 0.45);
    AEGIS_REQUIRE(predictive_rmse < 0.20);
    AEGIS_REQUIRE(predictive_rmse < baseline_rmse * 0.35);
}

void test_disturbance_observer_and_wind_rejection() {
    control::QuadrotorController::Config ctrl_cfg{};
    control::QuadrotorController ctrl(ctrl_cfg);
    control::DisturbanceObserver3D::Config dob_cfg{};
    control::DisturbanceObserver3D dob(dob_cfg);

    // 1. Uninitialized observer returns zero and non-finite inputs to controller stay finite
    core::DroneState hover{};
    hover.pos = {0.0, 0.0, 1.55};
    hover.quat = {1.0, 0.0, 0.0, 0.0};
    AEGIS_REQUIRE(!dob.initialized());
    const core::Vec3 init_est = dob.estimate(hover);
    AEGIS_REQUIRE(init_est.norm() == 0.0);

    core::TargetEstimate3D target{};
    target.pos_world = {2.6, 0.0, 1.30};
    target.valid = true;
    double clr = 0.0;
    const auto nan_cmd = ctrl.compute_command(
        hover, target, nullptr, 0,
        {std::numeric_limits<double>::quiet_NaN(), 0.0, std::numeric_limits<double>::infinity()},
        clr);
    for (double f : nan_cmd.motor_thrusts_n) {
        AEGIS_REQUIRE(std::isfinite(f));
        AEGIS_REQUIRE(f >= ctrl_cfg.min_motor_thrust_n - 1e-9 && f <= ctrl_cfg.max_motor_thrust_n + 1e-9);
    }

    // 2. Nominal hover produces zero estimated disturbance
    for (int i = 0; i < 100; ++i) {
        const auto est = dob.estimate(hover);
        const auto cmd = ctrl.compute_command(hover, target, nullptr, 0, est, clr);
        dob.advance(hover, cmd, 0.005);
    }
    AEGIS_REQUIRE(dob.initialized());
    AEGIS_REQUIRE(dob.last_estimate().norm() < 1e-3);

    // 3. Anti-windup saturation bounds & reset()
    core::DroneState windup_state = hover;
    const core::RotorCommand zero_thrust_cmd{};
    for (int i = 0; i < 400; ++i) {
        windup_state.vel.x += 0.25;
        windup_state.vel.y -= 0.20;
        windup_state.vel.z += 0.15;
        dob.advance(windup_state, zero_thrust_cmd, 0.005);
    }
    const core::Vec3 sat_est = dob.estimate(windup_state);
    AEGIS_REQUIRE(std::abs(sat_est.x) <= dob_cfg.max_accel_xy_mps2 + 1e-9);
    AEGIS_REQUIRE(std::abs(sat_est.y) <= dob_cfg.max_accel_xy_mps2 + 1e-9);
    AEGIS_REQUIRE(std::abs(sat_est.z) <= dob_cfg.max_accel_z_mps2 + 1e-9);

    dob.reset();
    AEGIS_REQUIRE(!dob.initialized());
    AEGIS_REQUIRE(dob.last_estimate().norm() == 0.0);

    // 4. Closed-loop 6-DOF hover under sustained 3D wind gust +20% payload mass mismatch
    auto run_disturbed_hover = [&](bool enable_dob) {
        control::DisturbanceObserver3D obs_local(dob_cfg);
        core::DroneState sim{};
        sim.pos = {0.0, 0.0, 1.55};
        sim.quat = {1.0, 0.0, 0.0, 0.0};

        constexpr double dt = 0.005;  // 200 Hz
        constexpr double kTrueMassKg = 1.26;  // +20% payload mass over nominal 1.05 kg
        constexpr double kIx = 0.0095, kIy = 0.0095, kIz = 0.0175;
        const core::Vec3 wind_force_n{-2.8, 2.2, 0.0};

        core::Vec3 final_dist_est{};
        for (int step = 0; step < 1200; ++step) {  // 6.0 seconds
            const core::Vec3 dist_ff = enable_dob ? obs_local.estimate(sim) : core::Vec3{};
            double step_clr = 0.0;
            const auto u = ctrl.compute_command(sim, target, nullptr, 0, dist_ff, step_clr);
            if (enable_dob) {
                obs_local.advance(sim, u, dt);
                final_dist_est = obs_local.last_estimate();
            }

            const double thrust = u.motor_thrusts_n[0] + u.motor_thrusts_n[1] +
                                  u.motor_thrusts_n[2] + u.motor_thrusts_n[3];
            const double mx = ctrl_cfg.arm_length_m * (-u.motor_thrusts_n[0] + u.motor_thrusts_n[1] +
                                                        u.motor_thrusts_n[2] - u.motor_thrusts_n[3]);
            const double my = ctrl_cfg.arm_length_m * (-u.motor_thrusts_n[0] - u.motor_thrusts_n[1] +
                                                        u.motor_thrusts_n[2] + u.motor_thrusts_n[3]);
            const double mz = ctrl_cfg.yaw_torque_coeff * (u.motor_thrusts_n[0] - u.motor_thrusts_n[1] +
                                                           u.motor_thrusts_n[2] - u.motor_thrusts_n[3]);

            const core::Vec3 thrust_world = sim.quat.rotate_body_to_world({0.0, 0.0, thrust});
            const core::Vec3 accel{
                (thrust_world.x + wind_force_n.x) / kTrueMassKg,
                (thrust_world.y + wind_force_n.y) / kTrueMassKg,
                (thrust_world.z + wind_force_n.z) / kTrueMassKg - ctrl_cfg.gravity};
            sim.vel += accel * dt;
            sim.pos += sim.vel * dt;

            const core::Vec3 Iw{kIx * sim.omega_body.x, kIy * sim.omega_body.y, kIz * sim.omega_body.z};
            const core::Vec3 coriolis = sim.omega_body.cross(Iw);
            sim.omega_body.x += ((mx - coriolis.x) / kIx) * dt;
            sim.omega_body.y += ((my - coriolis.y) / kIy) * dt;
            sim.omega_body.z += ((mz - coriolis.z) / kIz) * dt;

            const core::Quat& q = sim.quat;
            const core::Vec3& w = sim.omega_body;
            const core::Quat q_dot{
                0.5 * (-q.x * w.x - q.y * w.y - q.z * w.z),
                0.5 * ( q.w * w.x + q.y * w.z - q.z * w.y),
                0.5 * ( q.w * w.y - q.x * w.z + q.z * w.x),
                0.5 * ( q.w * w.z + q.x * w.y - q.y * w.x)};
            sim.quat = normalize_quat({
                q.w + q_dot.w * dt,
                q.x + q_dot.x * dt,
                q.y + q_dot.y * dt,
                q.z + q_dot.z * dt});
        }

        const double standoff_err = std::abs((target.pos_world - sim.pos).norm_xy() - ctrl_cfg.standoff_distance_m);
        const double z_err = std::abs(sim.pos.z - 1.55);
        const double controlled_err = std::hypot(standoff_err, z_err);
        return std::pair<double, core::Vec3>{controlled_err, final_dist_est};
    };

    const auto [err_no_dob, est_zero] = run_disturbed_hover(false);
    const auto [err_with_dob, est_dob] = run_disturbed_hover(true);
    (void)est_zero;

    if (err_with_dob >= 0.03) {
        std::cerr << "Disturbed hover err_no_dob=" << err_no_dob
                  << " err_with_dob=" << err_with_dob
                  << " est=(" << est_dob.x << ", " << est_dob.y << ", " << est_dob.z << ")\n";
    }
    AEGIS_REQUIRE(err_no_dob > 0.25);
    AEGIS_REQUIRE(err_with_dob < 0.03);
    AEGIS_REQUIRE(err_with_dob < err_no_dob * 0.10);
    // Observer learns both lateral wind acceleration (-2.8/1.05, +2.2/1.05 in nominal-mass units)
    // and vertical gravity-mismatch acceleration (-(0.21/1.05)*g)
    AEGIS_REQUIRE(std::abs(est_dob.x - (-2.6667)) < 0.15);
    AEGIS_REQUIRE(std::abs(est_dob.y - ( 2.0952)) < 0.15);
    AEGIS_REQUIRE(std::abs(est_dob.z - (-1.9620)) < 0.10);
}

void step_quadrotor_6dof(core::DroneState& sim,
                         const core::RotorCommand& u,
                         const control::QuadrotorController::Config& cfg,
                         double dt) noexcept {
    constexpr double kIx = 0.0095, kIy = 0.0095, kIz = 0.0175;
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
                   thrust_world.x / cfg.mass_kg,
                   thrust_world.y / cfg.mass_kg,
                   thrust_world.z / cfg.mass_kg - cfg.gravity} *
               dt;
    sim.pos += sim.vel * dt;

    const core::Vec3 Iw{kIx * sim.omega_body.x, kIy * sim.omega_body.y, kIz * sim.omega_body.z};
    const core::Vec3 coriolis = sim.omega_body.cross(Iw);
    sim.omega_body.x += ((mx - coriolis.x) / kIx) * dt;
    sim.omega_body.y += ((my - coriolis.y) / kIy) * dt;
    sim.omega_body.z += ((mz - coriolis.z) / kIz) * dt;

    const core::Quat& q = sim.quat;
    const core::Vec3& w = sim.omega_body;
    sim.quat = normalize_quat({
        q.w + 0.5 * (-q.x * w.x - q.y * w.y - q.z * w.z) * dt,
        q.x + 0.5 * ( q.w * w.x + q.y * w.z - q.z * w.y) * dt,
        q.y + 0.5 * ( q.w * w.y - q.x * w.z + q.z * w.x) * dt,
        q.z + 0.5 * ( q.w * w.z + q.x * w.y - q.y * w.x) * dt});
}

void test_quadrotor_yaw_ff_velocity_lead_and_obstacle_braking() {
    control::QuadrotorController::Config cfg{};
    control::QuadrotorController ctrl(cfg);

    // 1. Non-finite drone state and non-finite target fields safely return bounded hover thrust
    {
        core::DroneState bad_drone{};
        bad_drone.pos = {std::numeric_limits<double>::quiet_NaN(), 0.0, 1.55};
        bad_drone.quat = {1.0, 0.0, 0.0, 0.0};
        core::TargetEstimate3D target{};
        target.pos_world = {2.6, 0.0, 1.30};
        target.valid = true;

        double clr = 0.0;
        const auto cmd_bad_drone = ctrl.compute_command(bad_drone, target, nullptr, 0, clr);
        AEGIS_REQUIRE(std::abs(clr - 99.0) < 1e-9);
        AEGIS_REQUIRE(std::abs(cmd_bad_drone.collective_thrust_n - cfg.mass_kg * cfg.gravity) < 1e-9);
        for (double f : cmd_bad_drone.motor_thrusts_n) {
            AEGIS_REQUIRE(std::isfinite(f));
            AEGIS_REQUIRE(f >= cfg.min_motor_thrust_n - 1e-9 && f <= cfg.max_motor_thrust_n + 1e-9);
        }

        core::DroneState ok_drone{};
        ok_drone.pos = {0.0, 0.0, cfg.cruise_altitude_m};
        ok_drone.quat = {1.0, 0.0, 0.0, 0.0};
        core::TargetEstimate3D bad_target = target;
        bad_target.vel_world.y = std::numeric_limits<double>::infinity();
        const auto cmd_bad_target = ctrl.compute_command(ok_drone, bad_target, nullptr, 0, clr);
        AEGIS_REQUIRE(std::abs(cmd_bad_target.collective_thrust_n - cfg.mass_kg * cfg.gravity) < 1e-3);
        for (double f : cmd_bad_target.motor_thrusts_n) {
            AEGIS_REQUIRE(std::isfinite(f));
        }
    }

    // 2. Analytical LOS yaw-rate feedforward & Coriolis decoupling torque
    {
        control::QuadrotorController::Config no_yaw_ff_cfg = cfg;
        no_yaw_ff_cfg.max_yaw_rate_rad_s = 0.0;
        control::QuadrotorController no_yaw_ff_ctrl(no_yaw_ff_cfg);

        core::DroneState drone{};
        drone.pos = {0.0, 0.0, 1.55};
        drone.quat = {1.0, 0.0, 0.0, 0.0};
        core::TargetEstimate3D lateral_target{};
        lateral_target.pos_world = {2.6, 0.0, 1.30};
        lateral_target.vel_world = {0.0, 2.6, 0.0};  // ~1.0 rad/s CCW bearing rate
        lateral_target.valid = true;

        double clr = 0.0;
        const auto cmd_no_ff = no_yaw_ff_ctrl.compute_command(drone, lateral_target, nullptr, 0, clr);
        const auto cmd_with_ff = ctrl.compute_command(drone, lateral_target, nullptr, 0, clr);
        AEGIS_REQUIRE(cmd_with_ff.body_moment_nm.z > cmd_no_ff.body_moment_nm.z + 0.30);

        // Gyroscopic Coriolis decoupling omega x (J * omega)
        control::QuadrotorController::Config no_coriolis_cfg = cfg;
        no_coriolis_cfg.inertia_diag_kgm2 = {0.0, 0.0, 0.0};
        control::QuadrotorController no_coriolis_ctrl(no_coriolis_cfg);

        core::DroneState spin_drone = drone;
        spin_drone.omega_body = {2.0, -1.5, 1.2};
        core::TargetEstimate3D static_target{};
        static_target.pos_world = {2.6, 0.0, 1.30};
        static_target.valid = true;
        const auto cmd_cor = ctrl.compute_command(spin_drone, static_target, nullptr, 0, clr);
        const auto cmd_nocor = no_coriolis_ctrl.compute_command(spin_drone, static_target, nullptr, 0, clr);

        const core::Vec3 Iw{
            cfg.inertia_diag_kgm2.x * spin_drone.omega_body.x,
            cfg.inertia_diag_kgm2.y * spin_drone.omega_body.y,
            cfg.inertia_diag_kgm2.z * spin_drone.omega_body.z};
        const core::Vec3 expected_coriolis = spin_drone.omega_body.cross(Iw);
        const core::Vec3 delta_tau = cmd_cor.body_moment_nm - cmd_nocor.body_moment_nm;
        AEGIS_REQUIRE((delta_tau - expected_coriolis).norm() < 1e-9);
    }

    // 3. Closed-loop 6-DOF pursuit of agile figure-8 Lissajous target (matches pursuit_arena.xml)
    auto run_lissajous = [&](bool enable_upgrades) {
        control::QuadrotorController::Config c = cfg;
        if (!enable_upgrades) {
            c.vel_ff_gain_xy = 0.90;
            c.vel_ff_gain_z = 0.80;
            c.max_yaw_rate_rad_s = 0.0;
            c.inertia_diag_kgm2 = {0.0, 0.0, 0.0};
        }
        control::QuadrotorController local_ctrl(c);

        core::DroneState sim{};
        sim.pos = {-0.2, 0.0, 1.55};
        sim.quat = {1.0, 0.0, 0.0, 0.0};

        constexpr double dt = 0.005;  // 200 Hz
        constexpr double kOmega = 0.75;

        double sq_standoff_err = 0.0;
        double sq_yaw_err = 0.0;
        int ss_count = 0;

        for (int step = 0; step < 1600; ++step) {  // 8.0 seconds
            const double t = static_cast<double>(step) * dt;
            core::TargetEstimate3D tgt{};
            tgt.pos_world = {
                2.8 + 1.65 * std::sin(kOmega * t),
                1.10 * std::sin(2.0 * kOmega * t),
                1.15 + 0.25 * std::sin(1.5 * kOmega * t)};
            tgt.vel_world = {
                1.65 * kOmega * std::cos(kOmega * t),
                1.10 * 2.0 * kOmega * std::cos(2.0 * kOmega * t),
                0.25 * 1.5 * kOmega * std::cos(1.5 * kOmega * t)};
            tgt.valid = true;

            double clr = 0.0;
            const auto u = local_ctrl.compute_command(sim, tgt, nullptr, 0, clr);

            if (step >= 800) {  // Steady-state window [4.0s, 8.0s)
                const double dist_xy = (tgt.pos_world - sim.pos).norm_xy();
                const double standoff_err = dist_xy - cfg.standoff_distance_m;
                const double los_yaw = std::atan2(tgt.pos_world.y - sim.pos.y, tgt.pos_world.x - sim.pos.x);
                const double drone_yaw = sim.quat.to_euler_zyx().z;
                double yaw_err = std::fmod(drone_yaw - los_yaw + kPi, 2.0 * kPi);
                if (yaw_err < 0.0) yaw_err += 2.0 * kPi;
                yaw_err -= kPi;

                sq_standoff_err += standoff_err * standoff_err;
                sq_yaw_err += yaw_err * yaw_err;
                ++ss_count;
            }

            step_quadrotor_6dof(sim, u, cfg, dt);
        }

        return std::pair<double, double>{
            std::sqrt(sq_standoff_err / static_cast<double>(ss_count)),
            std::sqrt(sq_yaw_err / static_cast<double>(ss_count))};
    };

    const auto [base_standoff_rmse, base_yaw_rmse] = run_lissajous(false);
    const auto [upg_standoff_rmse, upg_yaw_rmse] = run_lissajous(true);
    if (upg_yaw_rmse >= base_yaw_rmse * 0.60 || upg_standoff_rmse >= 0.15) {
        std::cerr << "Lissajous RMSE baseline=(standoff=" << base_standoff_rmse
                  << ", yaw=" << base_yaw_rmse << ") upgraded=(standoff="
                  << upg_standoff_rmse << ", yaw=" << upg_yaw_rmse << ")\n";
    }
    AEGIS_REQUIRE(upg_yaw_rmse < base_yaw_rmse * 0.60);
    AEGIS_REQUIRE(upg_standoff_rmse <= base_standoff_rmse + 0.01);
    AEGIS_REQUIRE(upg_standoff_rmse < 0.15);
    AEGIS_REQUIRE(upg_yaw_rmse < 0.04);

    // 4. Velocity-aware radial obstacle braking keeps higher clearance on high-speed pillar approach
    auto run_fast_approach = [&](double obs_vel_gain) {
        control::QuadrotorController::Config c = cfg;
        c.obstacle_vel_gain = obs_vel_gain;
        control::QuadrotorController local_ctrl(c);

        core::DroneState sim{};
        sim.pos = {-0.2, 0.0, 1.55};
        sim.vel = {2.5, 0.0, 0.0};
        sim.quat = {1.0, 0.0, 0.0, 0.0};
        const control::ObstacleCylinder pillar{2.0, 0.15, 0.32};
        core::TargetEstimate3D tgt{};
        tgt.pos_world = {4.8, 0.0, 1.30};
        tgt.valid = true;

        constexpr double dt = 0.005;
        double min_clr = 99.0;
        for (int step = 0; step < 700; ++step) {
            double clr = 0.0;
            const auto u = local_ctrl.compute_command(sim, tgt, &pillar, 1, clr);
            min_clr = std::min(min_clr, std::hypot(sim.pos.x - pillar.x, sim.pos.y - pillar.y) - pillar.radius);
            step_quadrotor_6dof(sim, u, cfg, dt);
        }
        return min_clr;
    };

    const double clr_static_only = run_fast_approach(0.0);
    const double clr_vel_brake = run_fast_approach(cfg.obstacle_vel_gain);
    if (clr_vel_brake <= 0.25 || clr_vel_brake <= clr_static_only + 0.03) {
        std::cerr << "Fast pillar approach clr_static=" << clr_static_only
                  << " clr_vel_brake=" << clr_vel_brake << "\n";
    }
    AEGIS_REQUIRE(clr_vel_brake > 0.25);
    AEGIS_REQUIRE(clr_vel_brake > clr_static_only + 0.03);
}

void benchmark_realtime_control_pipeline() {
    control::KalmanTracker3D kf;
    control::QuadrotorController drone_ctrl;
    control::DisturbanceObserver3D dob;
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

    constexpr int kIterations = 50'000;
    volatile double sink = 0.0;

    const uint64_t t0 = core::now_ns();
    for (int i = 0; i < kIterations; ++i) {
        ts += 16'666'667ULL;
        const double offset = 0.001 * static_cast<double>(i & 63);
        kf.predict(1.0 / 60.0);
        kf.update_with_latency_compensation(
            {3.5 + offset, 0.4 - offset, 1.2}, 0.94, ts - 8'000'000ULL, ts);
        const auto est = kf.estimate();
        double clr_d = 0.0;
        double clr_r = 0.0;
        const auto dist_ff = dob.estimate(drone);
        const auto d_cmd = drone_ctrl.compute_command(
            drone, est, obstacles.data(), obstacles.size(), dist_ff, clr_d);
        dob.advance(drone, d_cmd, 0.005);
        const auto r_cmd = rover_ctrl.compute_command(drone, est, obstacles.data(), obstacles.size(), clr_r);
        sink += d_cmd.motor_thrusts_n[0] + r_cmd.motor_thrusts_n[0] + clr_d + clr_r;
    }
    const uint64_t t1 = core::now_ns();

    const double ns_per_iter = static_cast<double>(t1 - t0) / static_cast<double>(kIterations);
    AEGIS_REQUIRE(std::isfinite(sink));
    AEGIS_REQUIRE(ns_per_iter < 50'000.0);  // Well under 50 us per combined KF+SE(3)+Ackermann step

    std::cout << "[PASS] test_control_telemetry: SO(3), Telemetry CSV/percentiles, 10k-step KF, "
                 "6-DOF/Ackermann closed-loop verified ("
              << ns_per_iter << " ns/iter combined KF+SE(3)+Ackermann).\n";
}

}  // namespace

int main() {
    test_so3_math_and_gimbal_lock();
    test_telemetry_recorder_and_csv();
    test_kalman_latency_and_long_horizon_stability();
    test_quadrotor_invariants_and_closed_loop();
    test_rover_symmetry_and_closed_loop();
    test_rover_predictive_pursuit_vortex_and_cornering();
    test_disturbance_observer_and_wind_rejection();
    test_quadrotor_yaw_ff_velocity_lead_and_obstacle_braking();
    benchmark_realtime_control_pipeline();
    return 0;
}
