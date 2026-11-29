#include "aegis/control/disturbance_observer.hpp"

#include <algorithm>
#include <cmath>

namespace aegis::control {

void DisturbanceObserver3D::reset() noexcept {
    initialized_ = false;
    z_ = {};
    last_estimate_ = {};
}

void DisturbanceObserver3D::reset(const core::Vec3& initial_vel_world) noexcept {
    z_ = initial_vel_world * (-cfg_.observer_gain_rad_s);
    last_estimate_ = {};
    initialized_ = true;
}

core::Vec3 DisturbanceObserver3D::clamp_accel(const core::Vec3& a) const noexcept {
    return {
        std::clamp(a.x, -cfg_.max_accel_xy_mps2, cfg_.max_accel_xy_mps2),
        std::clamp(a.y, -cfg_.max_accel_xy_mps2, cfg_.max_accel_xy_mps2),
        std::clamp(a.z, -cfg_.max_accel_z_mps2, cfg_.max_accel_z_mps2)};
}

core::Vec3 DisturbanceObserver3D::estimate(const core::DroneState& state) const noexcept {
    if (!initialized_) {
        return {};
    }
    const core::Vec3 raw = z_ + state.vel * cfg_.observer_gain_rad_s;
    if (!std::isfinite(raw.x) || !std::isfinite(raw.y) || !std::isfinite(raw.z)) {
        return last_estimate_;
    }
    return clamp_accel(raw);
}

void DisturbanceObserver3D::advance(const core::DroneState& state,
                                    const core::RotorCommand& realized_cmd,
                                    double dt_s) noexcept {
    if (dt_s <= 0.0 || cfg_.mass_kg <= 1e-6 || cfg_.observer_gain_rad_s <= 0.0) {
        return;
    }
    if (!std::isfinite(state.vel.x) || !std::isfinite(state.vel.y) || !std::isfinite(state.vel.z)) {
        return;
    }

    if (!initialized_) {
        reset(state.vel);
    }

    const core::Vec3 est = estimate(state);
    last_estimate_ = est;

    // Re-anchor auxiliary state to the clamped estimate for saturation-consistent anti-windup.
    const core::Vec3 z_anchored = est - state.vel * cfg_.observer_gain_rad_s;

    const double realized_thrust_n =
        realized_cmd.motor_thrusts_n[0] + realized_cmd.motor_thrusts_n[1] +
        realized_cmd.motor_thrusts_n[2] + realized_cmd.motor_thrusts_n[3];

    core::Vec3 b3_world = state.quat.rotate_body_to_world({0.0, 0.0, 1.0});
    const double b3_norm = b3_world.norm();
    if (b3_norm > 1e-9) {
        b3_world = b3_world / b3_norm;
    } else {
        b3_world = {0.0, 0.0, 1.0};
    }

    const core::Vec3 a_model =
        b3_world * (realized_thrust_n / cfg_.mass_kg) - core::Vec3{0.0, 0.0, cfg_.gravity};

    const double dt_clamped = std::clamp(dt_s, 1e-5, 0.1);
    const double alpha = std::clamp(cfg_.observer_gain_rad_s * dt_clamped, 0.0, 0.5);
    z_ = z_anchored - (a_model + est) * alpha;
}

}  // namespace aegis::control
