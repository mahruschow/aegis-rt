#pragma once

#include "aegis/core/frame_types.hpp"

namespace aegis::control {

/**
 * @brief Momentum-Based 3D External Disturbance & Mass-Mismatch Observer (DOB).
 *
 * Estimates unmodeled world-frame translational acceleration a_ext [m/s^2] arising from
 * wind gusts, aerodynamic drag, or payload mass mismatch using the first-order invariant
 * manifold:
 *   a_hat = clamp(z + k_d * v, -a_max, a_max)
 *   z_dot = -k_d * (a_model(q, T_realized) + a_hat)
 * where a_model = (T_realized / m) * R(q) * e_z - g * e_z.
 *
 * Avoids numerical velocity differentiation, cancels commanded thrust and gravity algebraically,
 * uses post-desaturation motor thrusts for saturation-consistent anti-windup, and performs
 * zero heap allocations in the real-time 200 Hz flight loop.
 */
class DisturbanceObserver3D {
public:
    struct Config {
        double mass_kg{1.05};
        double gravity{9.81};
        double observer_gain_rad_s{3.5};  // Cutoff bandwidth [rad/s] (tau ~ 0.29 s)
        double max_accel_xy_mps2{6.0};    // Anti-windup saturation ceiling in X/Y [m/s^2]
        double max_accel_z_mps2{5.0};     // Anti-windup saturation ceiling in Z [m/s^2]
    };

    DisturbanceObserver3D() : DisturbanceObserver3D(Config{}) {}
    explicit DisturbanceObserver3D(const Config& cfg) noexcept : cfg_(cfg) {}

    void reset() noexcept;
    void reset(const core::Vec3& initial_vel_world) noexcept;

    /**
     * @brief Compute zero-delay disturbance acceleration estimate [m/s^2] at the current state.
     */
    [[nodiscard]] core::Vec3 estimate(const core::DroneState& state) const noexcept;

    /**
     * @brief Advance internal observer state z across dt_s using the realized rotor command.
     */
    void advance(const core::DroneState& state,
                 const core::RotorCommand& realized_cmd,
                 double dt_s) noexcept;

    [[nodiscard]] bool initialized() const noexcept { return initialized_; }
    [[nodiscard]] core::Vec3 last_estimate() const noexcept { return last_estimate_; }

private:
    [[nodiscard]] core::Vec3 clamp_accel(const core::Vec3& a) const noexcept;

    Config cfg_;
    bool initialized_{false};
    core::Vec3 z_{};
    core::Vec3 last_estimate_{};
};

}  // namespace aegis::control
