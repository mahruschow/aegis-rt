#pragma once

#include "aegis/control/controller.hpp"
#include "aegis/core/frame_types.hpp"

#include <cstddef>

namespace aegis::control {

/**
 * @brief Geometric Ackermann Pure-Pursuit + Vortex Potential-Field Obstacle Avoidance UGV Controller.
 *
 * Computes velocity-lead pure-pursuit curvature toward the estimated target, applies radial
 * repulsion plus tangential vortex curl from cylindrical obstacles to escape collinear saddle
 * points, resolves exact inner/outer Ackermann steering angles, and regulates longitudinal
 * standoff distance via line-of-sight velocity feedforward, centripetal cornering speed bounds,
 * and rear-wheel differential torque vectoring.
 *
 * Output mapping into `core::RotorCommand::motor_thrusts_n`:
 *   [0] = steer_fl_rad, [1] = steer_fr_rad, [2] = torque_rl_nm, [3] = torque_rr_nm
 */
class AckermannRoverController {
public:
    struct Config {
        double wheelbase_m{0.36};
        double track_width_m{0.30};
        double wheel_radius_m{0.09};

        double standoff_distance_m{2.20};
        double min_lookahead_m{0.95};
        double max_steer_rad{0.62};  // ~35.5 deg
        double max_speed_mps{3.2};

        double kp_dist{2.2};
        double kp_speed{4.0};
        double vel_ff_gain{0.90};            // Target line-of-sight velocity feedforward gain
        double max_lead_time_s{0.35};        // Predictive target lead horizon [s]
        double max_lateral_accel_mps2{2.8};  // Centripetal cornering speed ceiling [m/s^2]
        double max_wheel_torque_nm{4.5};

        double obstacle_influence_m{1.25};
        double obstacle_repulse_gain{1.8};
        double obstacle_vortex_ratio{0.65};  // Tangential curl ratio to break collinear saddles
    };

    AckermannRoverController() : AckermannRoverController(Config{}) {}
    explicit AckermannRoverController(const Config& cfg) noexcept : cfg_(cfg) {}

    [[nodiscard]] core::RotorCommand compute_command(
        const core::DroneState& rover,
        const core::TargetEstimate3D& target,
        const ObstacleCylinder* obstacles,
        std::size_t num_obstacles,
        double& out_min_obstacle_clearance_m) const noexcept;

private:
    Config cfg_;
};

}  // namespace aegis::control
