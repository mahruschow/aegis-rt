#include "aegis/control/rover_controller.hpp"

#include <algorithm>
#include <cmath>

namespace aegis::control {

namespace {
[[nodiscard]] bool is_finite_vec3(const core::Vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] bool is_finite_quat(const core::Quat& q) noexcept {
    return std::isfinite(q.w) && std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z);
}
}  // namespace

core::RotorCommand AckermannRoverController::compute_command(
    const core::DroneState& rover,
    const core::TargetEstimate3D& target,
    const ObstacleCylinder* obstacles,
    std::size_t num_obstacles,
    double& out_min_obstacle_clearance_m) const noexcept {

    out_min_obstacle_clearance_m = 99.0;
    core::RotorCommand cmd{};
    if (!target.valid || !is_finite_vec3(rover.pos) || !is_finite_vec3(rover.vel) ||
        !is_finite_quat(rover.quat) || !is_finite_vec3(target.pos_world) ||
        !is_finite_vec3(target.vel_world)) {
        return cmd;
    }

    // 1. Line-of-sight vector and velocity-lead pursuit point in world XY
    const core::Vec3 raw_goal{
        target.pos_world.x - rover.pos.x,
        target.pos_world.y - rover.pos.y,
        0.0};
    const double target_dist = raw_goal.norm_xy();

    const double yaw = rover.quat.to_euler_zyx().z;
    const double cy = std::cos(yaw);
    const double sy = std::sin(yaw);

    const core::Vec3 los_unit = (target_dist > 1e-3)
                                    ? (raw_goal / target_dist)
                                    : core::Vec3{cy, sy, 0.0};

    const double lead_time_s =
        (cfg_.max_lead_time_s > 0.0)
            ? std::clamp(target_dist / std::max(cfg_.max_speed_mps, 0.5), 0.0, cfg_.max_lead_time_s)
            : 0.0;
    core::Vec3 lead_offset{target.vel_world.x * lead_time_s, target.vel_world.y * lead_time_s, 0.0};
    const double lead_norm = lead_offset.norm_xy();
    const double max_lead_offset = std::max(0.5, 2.0 * cfg_.standoff_distance_m);
    if (lead_norm > max_lead_offset) {
        lead_offset = lead_offset * (max_lead_offset / lead_norm);
    }

    const core::Vec3 goal_vec = raw_goal + lead_offset;
    const double goal_dist = goal_vec.norm_xy();
    const bool has_goal_dir = (goal_dist > 1e-3);
    const core::Vec3 goal_dir_xy = has_goal_dir ? (goal_vec / goal_dist) : los_unit;

    // 2. Potential-field obstacle repulsion + tangential vortex curl for saddle escape
    core::Vec3 repulse{0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < num_obstacles; ++i) {
        const double dx = rover.pos.x - obstacles[i].x;
        const double dy = rover.pos.y - obstacles[i].y;
        const double center_d = std::sqrt(dx * dx + dy * dy);
        const double surf_d = std::max(0.05, center_d - obstacles[i].radius - 0.16);
        out_min_obstacle_clearance_m = std::min(out_min_obstacle_clearance_m, surf_d);

        if (surf_d < cfg_.obstacle_influence_m && center_d > 1e-4) {
            const double inv_d = 1.0 / surf_d;
            const double inv_d0 = 1.0 / cfg_.obstacle_influence_m;
            const double w = std::min(3.5, cfg_.obstacle_repulse_gain * (inv_d - inv_d0) * inv_d);
            const double rx_hat = dx / center_d;
            const double ry_hat = dy / center_d;
            repulse.x += w * rx_hat;
            repulse.y += w * ry_hat;

            if (has_goal_dir && cfg_.obstacle_vortex_ratio > 0.0) {
                const double approach_dot = rx_hat * goal_dir_xy.x + ry_hat * goal_dir_xy.y;
                if (approach_dot < 0.0) {
                    const double g_perp_x = -goal_dir_xy.y;
                    const double g_perp_y = goal_dir_xy.x;
                    const double lateral_dot = rx_hat * g_perp_x + ry_hat * g_perp_y;
                    double sign = 1.0;
                    if (std::abs(lateral_dot) > 1e-6) {
                        sign = (lateral_dot >= 0.0) ? 1.0 : -1.0;
                    } else {
                        // Exact collinear alignment: break symmetry using rover heading cross-product
                        const double heading_cross = cy * goal_dir_xy.y - sy * goal_dir_xy.x;
                        sign = (heading_cross >= 0.0) ? 1.0 : -1.0;
                    }
                    const double vortex_mag = cfg_.obstacle_vortex_ratio * w * (-approach_dot);
                    repulse.x += vortex_mag * sign * g_perp_x;
                    repulse.y += vortex_mag * sign * g_perp_y;
                }
            }
        }
    }

    const double attractive_horizon = std::min(goal_dist, 2.5);
    const core::Vec3 steered_goal_world = goal_dir_xy * attractive_horizon + repulse;

    // 3. Transform steered lookahead vector into rover horizontal body frame (+X forward, +Y left)
    const double x_body =  cy * steered_goal_world.x + sy * steered_goal_world.y;
    const double y_body = -sy * steered_goal_world.x + cy * steered_goal_world.y;

    // 4. Geometric Pure-Pursuit curvature & exact inner/outer Ackermann steering angles
    //    Compute curvature from unit steered direction + bounded lookahead distance so large
    //    obstacle repulsion never inflates L_d^2 and dilutes steering authority.
    const double steered_norm = std::hypot(x_body, y_body);
    const double ld = std::clamp(goal_dist, cfg_.min_lookahead_m, 2.8);
    double curvature = 0.0;
    if (steered_norm > 1e-6) {
        const double cos_alpha = x_body / steered_norm;
        const double sin_alpha = y_body / steered_norm;
        curvature = (2.0 * sin_alpha) / ld;
        if (cos_alpha < -0.05) {
            // Target/steered direction is behind rover: command full lock to pivot into view
            curvature = (sin_alpha >= 0.0) ? 2.5 : -2.5;
        }
    }

    const double center_delta = std::clamp(
        std::atan(curvature * cfg_.wheelbase_m), -cfg_.max_steer_rad, cfg_.max_steer_rad);

    double steer_fl = center_delta;
    double steer_fr = center_delta;
    const double tan_d = std::tan(center_delta);
    if (std::abs(tan_d) > 1e-5) {
        // Exact Ackermann turning center geometry (inner wheel turns sharper than outer wheel)
        steer_fl = std::atan((cfg_.wheelbase_m * tan_d) /
                             (cfg_.wheelbase_m - 0.5 * cfg_.track_width_m * tan_d));
        steer_fr = std::atan((cfg_.wheelbase_m * tan_d) /
                             (cfg_.wheelbase_m + 0.5 * cfg_.track_width_m * tan_d));
    }
    steer_fl = std::clamp(steer_fl, -cfg_.max_steer_rad, cfg_.max_steer_rad);
    steer_fr = std::clamp(steer_fr, -cfg_.max_steer_rad, cfg_.max_steer_rad);

    // 5. Longitudinal standoff speed with LOS velocity feedforward, centripetal cornering limit,
    //    and rear-wheel differential torque vectoring
    const double fwd_speed = cy * rover.vel.x + sy * rover.vel.y;
    const double dist_err = target_dist - cfg_.standoff_distance_m;
    const double target_los_speed =
        target.vel_world.x * los_unit.x + target.vel_world.y * los_unit.y;
    double desired_speed = std::clamp(
        cfg_.kp_dist * dist_err + cfg_.vel_ff_gain * target_los_speed,
        -1.2,
        cfg_.max_speed_mps);

    // Cornering speed modulation: cosine attenuation + lateral centripetal acceleration bound
    desired_speed *= std::max(0.45, std::cos(center_delta));
    const double realized_curvature = std::abs(tan_d) / std::max(cfg_.wheelbase_m, 1e-3);
    if (desired_speed > 0.0 && cfg_.max_lateral_accel_mps2 > 0.0 && realized_curvature > 1e-4) {
        const double corner_cap = std::max(0.45, std::sqrt(cfg_.max_lateral_accel_mps2 / realized_curvature));
        desired_speed = std::min(desired_speed, corner_cap);
    }

    if (x_body < 0.0 && std::abs(dist_err) < 0.8) {
        // Keep creeping forward while turning around toward a target behind us
        desired_speed = 0.9;
    }

    const double drive_torque = std::clamp(
        cfg_.kp_speed * (desired_speed - fwd_speed),
        -cfg_.max_wheel_torque_nm,
        cfg_.max_wheel_torque_nm);

    // Electronic rear torque vectoring assist proportional to steering angle
    const double diff_bias = 0.20 * drive_torque * (center_delta / cfg_.max_steer_rad);
    const double torque_rl = std::clamp(drive_torque - diff_bias, -cfg_.max_wheel_torque_nm, cfg_.max_wheel_torque_nm);
    const double torque_rr = std::clamp(drive_torque + diff_bias, -cfg_.max_wheel_torque_nm, cfg_.max_wheel_torque_nm);

    cmd.motor_thrusts_n = {steer_fl, steer_fr, torque_rl, torque_rr};
    return cmd;
}

}  // namespace aegis::control
