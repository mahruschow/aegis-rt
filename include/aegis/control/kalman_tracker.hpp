#pragma once

#include "aegis/core/frame_types.hpp"

#include <array>
#include <cstdint>

namespace aegis::control {

/**
 * @brief 6-DOF Constant-Velocity 3D Linear Kalman Filter with latency-compensated
 *        measurement Jacobian, anisotropic RGB-D range/bearing noise model, Joseph-form
 *        covariance update, Mahalanobis outlier gating with consecutive-rejection recovery,
 *        and NIS-driven adaptive process noise for agile maneuvering targets.
 *
 * State vector x = [px, py, pz, vx, vy, vz]^T in world coordinates.
 * Designed for zero heap allocation in the real-time flight loop.
 */
class KalmanTracker3D {
public:
    struct Config {
        double process_noise_pos{0.02};        // m^2 / s
        double process_noise_vel{1.50};        // (m/s)^2 / s (agile evasive target)
        double measurement_noise_pos{0.04};    // m^2 (base camera + depth back-projection noise)
        double angular_noise_rad{0.004};       // Transverse bearing std dev [rad] (~2.2 px at 554 fx)
        double range_noise_coeff{0.012};       // Quadratic radial depth std dev coeff [m^-1] (sigma_r = c * d^2)
        double innovation_gate_m{3.5};         // Hard Euclidean jump ceiling [m] (<= 0 disables)
        double mahalanobis_gate_chi2{16.27};   // 3-DOF chi-squared 99.9% outlier gate (<= 0 disables)
        double maneuver_nis_threshold{4.50};   // NIS threshold to boost adaptive Q on maneuvers
        double adaptive_q_max_scale{8.0};      // Max velocity Q multiplier during target maneuvers
        double adaptive_q_decay{0.88};         // Exponential decay per nominal update toward 1.0
        std::uint32_t reacquire_rejection_limit{5};  // Consecutive rejections before target re-acquisition (0 disables)
        double reacquire_min_confidence{0.50}; // Minimum detector confidence to trigger re-acquisition
        double max_extrapolation_s{0.25};      // Max forward coast horizon for estimate_at() [s]
        double coast_confidence_tau_s{0.50};   // Exponential confidence decay constant while coasting [s]
        double stale_timeout_s{1.00};          // Mark estimate invalid after timeout [s] (<= 0 disables)
    };

    KalmanTracker3D() : KalmanTracker3D(Config{}) {}
    explicit KalmanTracker3D(const Config& cfg) noexcept;

    void reset(const core::Vec3& initial_pos, uint64_t timestamp_ns) noexcept;

    // Propagate state & covariance forward by dt seconds
    void predict(double dt_s) noexcept;

    // Fuse 3D world-space camera measurement captured at capture_timestamp_ns,
    // accounting for perception delay (current_timestamp_ns - capture_timestamp_ns)
    // in both the innovation and measurement Jacobian H = [I_3, -delay * I_3].
    bool update_with_latency_compensation(const core::Vec3& measured_pos_world,
                                          double confidence,
                                          uint64_t capture_timestamp_ns,
                                          uint64_t current_timestamp_ns) noexcept;

    // Fuse 3D world-space camera measurement with range-dependent anisotropic RGB-D
    // measurement covariance R = sigma_perp^2 (I - u u^T) + sigma_parallel^2 (u u^T),
    // where u is the unit camera-to-target ray and sigma_parallel scales quadratically with range.
    bool update_with_sensor_model(const core::Vec3& measured_pos_world,
                                  const core::Vec3& camera_pos_world,
                                  double confidence,
                                  uint64_t capture_timestamp_ns,
                                  uint64_t current_timestamp_ns) noexcept;

    [[nodiscard]] core::TargetEstimate3D estimate() const noexcept;
    [[nodiscard]] core::TargetEstimate3D estimate_at(uint64_t query_timestamp_ns) const noexcept;
    [[nodiscard]] bool initialized() const noexcept { return initialized_; }
    [[nodiscard]] double last_nis() const noexcept { return last_nis_; }
    [[nodiscard]] double adaptive_q_scale() const noexcept { return adaptive_q_scale_; }
    [[nodiscard]] double position_covariance_trace() const noexcept;
    [[nodiscard]] double velocity_covariance_trace() const noexcept;
    [[nodiscard]] uint64_t accepted_updates() const noexcept { return accepted_updates_; }
    [[nodiscard]] uint64_t rejected_outliers() const noexcept { return rejected_outliers_; }
    [[nodiscard]] uint32_t consecutive_rejections() const noexcept { return consecutive_rejections_; }
    [[nodiscard]] uint64_t reacquisitions() const noexcept { return reacquisitions_; }

private:
    using Mat6 = std::array<double, 36>;

    bool update_impl(const core::Vec3& measured_pos_world,
                     const core::Vec3* camera_pos_world,
                     double confidence,
                     uint64_t capture_timestamp_ns,
                     uint64_t current_timestamp_ns) noexcept;

    Config cfg_;
    bool initialized_{false};
    uint64_t last_timestamp_ns_{0};
    double last_confidence_{0.0};
    double last_nis_{0.0};
    double adaptive_q_scale_{1.0};
    uint64_t accepted_updates_{0};
    uint64_t rejected_outliers_{0};
    uint32_t consecutive_rejections_{0};
    uint64_t reacquisitions_{0};
    std::array<double, 6> x_{};  // [px, py, pz, vx, vy, vz]
    Mat6 P_{};                   // 6x6 error covariance matrix
};

}  // namespace aegis::control
