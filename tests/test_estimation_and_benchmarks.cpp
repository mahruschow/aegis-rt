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
#include <random>
#include <string>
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

// Independent textbook 6x6 dense matrix reference for KalmanTracker3D numerical parity.
struct ReferenceKalman6D {
    control::KalmanTracker3D::Config cfg{};
    std::array<double, 6> x{};
    std::array<std::array<double, 6>, 6> P{};
    double adaptive_q_scale{1.0};
    double last_nis{0.0};

    void reset(const core::Vec3& p) noexcept {
        x = {p.x, p.y, p.z, 0.0, 0.0, 0.0};
        for (auto& row : P) {
            row.fill(0.0);
        }
        for (int i = 0; i < 3; ++i) {
            P[i][i] = 0.25;
            P[i + 3][i + 3] = 2.0;
        }
        adaptive_q_scale = 1.0;
        last_nis = 0.0;
    }

    void predict(double dt_s) noexcept {
        if (dt_s <= 0.0) {
            return;
        }
        dt_s = std::clamp(dt_s, 1e-5, 0.25);

        std::array<std::array<double, 6>, 6> F{};
        for (int i = 0; i < 6; ++i) {
            F[i][i] = 1.0;
        }
        for (int i = 0; i < 3; ++i) {
            F[i][i + 3] = dt_s;
        }

        std::array<double, 6> x_next{};
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                x_next[r] += F[r][c] * x[c];
            }
        }
        x = x_next;

        std::array<std::array<double, 6>, 6> FP{};
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                for (int k = 0; k < 6; ++k) {
                    FP[r][c] += F[r][k] * P[k][c];
                }
            }
        }

        std::array<std::array<double, 6>, 6> P_next{};
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                for (int k = 0; k < 6; ++k) {
                    P_next[r][c] += FP[r][k] * F[c][k];
                }
            }
        }

        for (int i = 0; i < 3; ++i) {
            P_next[i][i] += cfg.process_noise_pos * dt_s;
            P_next[i + 3][i + 3] += cfg.process_noise_vel * adaptive_q_scale * dt_s;
        }
        P = P_next;
    }

    bool update(const core::Vec3& z, double confidence, double delay_s,
                const core::Vec3* cam_pos = nullptr) noexcept {
        delay_s = std::clamp(delay_s, 0.0, 0.10);

        // Explicit 3x6 measurement Jacobian H = [I_3, -delay_s * I_3]
        std::array<std::array<double, 6>, 3> H{};
        for (int i = 0; i < 3; ++i) {
            H[i][i] = 1.0;
            H[i][i + 3] = -delay_s;
        }

        std::array<double, 3> z_arr{z.x, z.y, z.z};
        std::array<double, 3> y{};
        for (int r = 0; r < 3; ++r) {
            double hx = 0.0;
            for (int c = 0; c < 6; ++c) {
                hx += H[r][c] * x[c];
            }
            y[r] = z_arr[r] - hx;
        }

        const double y_norm = std::sqrt(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]);
        if (cfg.innovation_gate_m > 0.0 && y_norm > cfg.innovation_gate_m) {
            return false;
        }

        const double conf = std::clamp(confidence, 0.2, 1.0);
        const double r_base = std::max(1e-6, cfg.measurement_noise_pos) / (conf * conf);
        std::array<std::array<double, 3>, 3> R{};
        for (int i = 0; i < 3; ++i) {
            R[i][i] = r_base;
        }
        if (cam_pos != nullptr) {
            const core::Vec3 expected{
                x[0] - x[3] * delay_s,
                x[1] - x[4] * delay_s,
                x[2] - x[5] * delay_s};
            const core::Vec3 ray = expected - *cam_pos;
            const double d = ray.norm();
            if (d > 1e-3) {
                const double d_eff = std::min(d, 50.0);
                const double sp = cfg.angular_noise_rad * d_eff;
                const double sr = cfg.range_noise_coeff * d_eff * d_eff;
                const double vp = r_base + sp * sp;
                const double vr = r_base + sr * sr;
                const double delta = vr - vp;
                const std::array<double, 3> u{ray.x / d, ray.y / d, ray.z / d};
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        R[r][c] = ((r == c) ? vp : 0.0) + delta * u[r] * u[c];
                    }
                }
            }
        }

        // P_HT = P * H^T (6x3)
        std::array<std::array<double, 3>, 6> P_HT{};
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 3; ++c) {
                for (int k = 0; k < 6; ++k) {
                    P_HT[r][c] += P[r][k] * H[c][k];
                }
            }
        }

        // S = H * P_HT + R (3x3)
        std::array<std::array<double, 3>, 3> S{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                for (int k = 0; k < 6; ++k) {
                    S[r][c] += H[r][k] * P_HT[k][c];
                }
                S[r][c] += R[r][c];
            }
        }

        // Gauss-Jordan 3x3 inversion for independent numerical verification
        std::array<std::array<double, 6>, 3> aug{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                aug[r][c] = S[r][c];
                aug[r][c + 3] = (r == c) ? 1.0 : 0.0;
            }
        }
        for (int col = 0; col < 3; ++col) {
            int piv = col;
            for (int r = col + 1; r < 3; ++r) {
                if (std::abs(aug[r][col]) > std::abs(aug[piv][col])) {
                    piv = r;
                }
            }
            if (std::abs(aug[piv][col]) < 1e-12) {
                return false;
            }
            std::swap(aug[col], aug[piv]);
            const double inv_p = 1.0 / aug[col][col];
            for (int c = 0; c < 6; ++c) {
                aug[col][c] *= inv_p;
            }
            for (int r = 0; r < 3; ++r) {
                if (r == col) {
                    continue;
                }
                const double factor = aug[r][col];
                for (int c = 0; c < 6; ++c) {
                    aug[r][c] -= factor * aug[col][c];
                }
            }
        }
        std::array<std::array<double, 3>, 3> S_inv{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                S_inv[r][c] = aug[r][c + 3];
            }
        }

        double nis = 0.0;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                nis += y[r] * S_inv[r][c] * y[c];
            }
        }
        last_nis = nis;
        if (cfg.mahalanobis_gate_chi2 > 0.0 && nis > cfg.mahalanobis_gate_chi2) {
            return false;
        }

        if (cfg.maneuver_nis_threshold > 0.0 && nis > cfg.maneuver_nis_threshold) {
            const double target_scale = std::clamp(nis / cfg.maneuver_nis_threshold, 1.0, cfg.adaptive_q_max_scale);
            adaptive_q_scale = std::max(adaptive_q_scale, target_scale);
        } else {
            adaptive_q_scale = 1.0 + cfg.adaptive_q_decay * (adaptive_q_scale - 1.0);
        }

        // K = P_HT * S_inv (6x3)
        std::array<std::array<double, 3>, 6> K{};
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 3; ++c) {
                for (int k = 0; k < 3; ++k) {
                    K[r][c] += P_HT[r][k] * S_inv[k][c];
                }
            }
        }

        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 3; ++c) {
                x[r] += K[r][c] * y[c];
            }
        }

        // Joseph form: P = (I - KH) P (I - KH)^T + K R K^T
        std::array<std::array<double, 6>, 6> I_KH{};
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                double kh = 0.0;
                for (int k = 0; k < 3; ++k) {
                    kh += K[r][k] * H[k][c];
                }
                I_KH[r][c] = ((r == c) ? 1.0 : 0.0) - kh;
            }
        }
        std::array<std::array<double, 6>, 6> tmp{};
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                for (int k = 0; k < 6; ++k) {
                    tmp[r][c] += I_KH[r][k] * P[k][c];
                }
            }
        }
        std::array<std::array<double, 6>, 6> P_new{};
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                double val = 0.0;
                for (int k = 0; k < 6; ++k) {
                    val += tmp[r][k] * I_KH[c][k];
                }
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        val += K[r][i] * R[i][j] * K[c][j];
                    }
                }
                P_new[r][c] = val;
            }
        }
        P = P_new;
        return true;
    }

    [[nodiscard]] double pos_trace() const noexcept { return P[0][0] + P[1][1] + P[2][2]; }
    [[nodiscard]] double vel_trace() const noexcept { return P[3][3] + P[4][4] + P[5][5]; }
};

void test_kalman_analytical_matrix_parity() {
    control::KalmanTracker3D::Config cfg{};
    cfg.process_noise_pos = 0.03;
    cfg.process_noise_vel = 1.25;
    cfg.measurement_noise_pos = 0.04;
    cfg.maneuver_nis_threshold = 4.5;

    control::KalmanTracker3D kf(cfg);
    ReferenceKalman6D ref{};
    ref.cfg = cfg;

    const core::Vec3 p0{1.5, -0.7, 1.2};
    uint64_t now_ns = 10'000'000'000ULL;
    kf.reset(p0, now_ns);
    ref.reset(p0);

    // Exercise varying delays (including >100ms clamp), confidences (including <0.2 and >1.0 clamps), and maneuvers
    const std::array<double, 6> delays_ms{0.0, 5.0, 16.67, 33.3, 50.0, 140.0};
    const std::array<double, 5> confs{0.05, 0.2, 0.55, 0.92, 1.5};

    std::mt19937 rng(4242);
    std::normal_distribution<double> noise(0.0, 0.08);

    core::Vec3 true_pos = p0;
    core::Vec3 true_vel{1.4, -0.9, 0.25};
    constexpr double dt = 1.0 / 60.0;

    double max_state_err = 0.0;
    double max_trace_err = 0.0;
    double max_nis_err = 0.0;

    for (int step = 0; step < 80; ++step) {
        if (step == 35) {
            // Mid-run maneuver to exercise adaptive Q boost + decay parity
            true_vel = {-0.6, 2.2, -0.15};
        }
        true_pos += true_vel * dt;
        now_ns += static_cast<uint64_t>(std::llround(dt * 1e9));

        const double delay_s = delays_ms[static_cast<std::size_t>(step) % delays_ms.size()] * 1e-3;
        const double conf = confs[static_cast<std::size_t>(step) % confs.size()];
        const uint64_t cap_ns = now_ns - static_cast<uint64_t>(std::llround(delay_s * 1e9));

        // Measurement captured at (now - clamped/true delay)
        const core::Vec3 meas{
            true_pos.x - true_vel.x * std::min(delay_s, 0.10) + noise(rng),
            true_pos.y - true_vel.y * std::min(delay_s, 0.10) + noise(rng),
            true_pos.z - true_vel.z * std::min(delay_s, 0.10) + noise(rng),
        };

        kf.predict(dt);
        ref.predict(dt);

        const bool ok_kf = kf.update_with_latency_compensation(meas, conf, cap_ns, now_ns);
        const bool ok_ref = ref.update(meas, conf, delay_s);
        AEGIS_REQUIRE(ok_kf == ok_ref);

        const auto est = kf.estimate();
        max_state_err = std::max(max_state_err, std::abs(est.pos_world.x - ref.x[0]));
        max_state_err = std::max(max_state_err, std::abs(est.pos_world.y - ref.x[1]));
        max_state_err = std::max(max_state_err, std::abs(est.pos_world.z - ref.x[2]));
        max_state_err = std::max(max_state_err, std::abs(est.vel_world.x - ref.x[3]));
        max_state_err = std::max(max_state_err, std::abs(est.vel_world.y - ref.x[4]));
        max_state_err = std::max(max_state_err, std::abs(est.vel_world.z - ref.x[5]));

        max_trace_err = std::max(max_trace_err, std::abs(kf.position_covariance_trace() - ref.pos_trace()));
        max_trace_err = std::max(max_trace_err, std::abs(kf.velocity_covariance_trace() - ref.vel_trace()));
        max_nis_err = std::max(max_nis_err, std::abs(kf.last_nis() - ref.last_nis));

        AEGIS_REQUIRE(std::abs(kf.adaptive_q_scale() - ref.adaptive_q_scale) < 1e-11);
    }

    AEGIS_REQUIRE(max_state_err < 1e-11);
    AEGIS_REQUIRE(max_trace_err < 1e-11);
    AEGIS_REQUIRE(max_nis_err < 1e-10);

    std::cout << "[PASS] kalman_analytical_matrix_parity: max_state_err=" << max_state_err
              << ", max_trace_err=" << max_trace_err
              << ", max_nis_err=" << max_nis_err << ".\n";

    // Also verify full 3x3 anisotropic RGB-D covariance parity across oblique camera-to-target rays
    {
        control::KalmanTracker3D kf_aniso(cfg);
        ReferenceKalman6D ref_aniso{};
        ref_aniso.cfg = cfg;
        const core::Vec3 p_start{6.5, -2.5, 1.4};
        uint64_t ts_a = 20'000'000'000ULL;
        kf_aniso.reset(p_start, ts_a);
        ref_aniso.reset(p_start);

        core::Vec3 tp = p_start;
        const core::Vec3 tv{0.8, 1.1, -0.1};
        for (int step = 0; step < 50; ++step) {
            tp += tv * dt;
            ts_a += static_cast<uint64_t>(std::llround(dt * 1e9));
            const core::Vec3 cam_pos{0.3 * std::sin(0.1 * step), -0.4 * std::cos(0.1 * step), 1.55};
            const double delay_s = delays_ms[static_cast<std::size_t>(step) % delays_ms.size()] * 1e-3;
            const double conf = confs[static_cast<std::size_t>(step) % confs.size()];
            const uint64_t cap_ns = ts_a - static_cast<uint64_t>(std::llround(delay_s * 1e9));
            const core::Vec3 meas{
                tp.x - tv.x * std::min(delay_s, 0.10) + noise(rng),
                tp.y - tv.y * std::min(delay_s, 0.10) + noise(rng),
                tp.z - tv.z * std::min(delay_s, 0.10) + noise(rng)};

            kf_aniso.predict(dt);
            ref_aniso.predict(dt);
            AEGIS_REQUIRE(kf_aniso.update_with_sensor_model(meas, cam_pos, conf, cap_ns, ts_a) ==
                          ref_aniso.update(meas, conf, delay_s, &cam_pos));

            const auto est = kf_aniso.estimate();
            AEGIS_REQUIRE(std::abs(est.pos_world.x - ref_aniso.x[0]) < 1e-11);
            AEGIS_REQUIRE(std::abs(est.pos_world.y - ref_aniso.x[1]) < 1e-11);
            AEGIS_REQUIRE(std::abs(est.pos_world.z - ref_aniso.x[2]) < 1e-11);
            AEGIS_REQUIRE(std::abs(est.vel_world.x - ref_aniso.x[3]) < 1e-11);
            AEGIS_REQUIRE(std::abs(kf_aniso.position_covariance_trace() - ref_aniso.pos_trace()) < 1e-11);
            AEGIS_REQUIRE(std::abs(kf_aniso.last_nis() - ref_aniso.last_nis) < 1e-10);
        }
    }
}

void test_anisotropic_rgbd_sensor_noise_model() {
    // 1. Directional anisotropy check: at 9m range along +X ray, radial X noise >> lateral Y noise,
    //    so equal 0.25m innovation produces much stronger correction in lateral Y than radial X.
    {
        control::KalmanTracker3D::Config cfg{};
        cfg.measurement_noise_pos = 0.005;
        cfg.angular_noise_rad = 0.004;
        cfg.range_noise_coeff = 0.012;
        control::KalmanTracker3D kf(cfg);
        kf.reset({9.0, 0.0, 1.5}, 1'000'000'000ULL);
        kf.predict(1.0 / 60.0);
        AEGIS_REQUIRE(kf.update_with_sensor_model(
            {9.25, 0.25, 1.5}, {0.0, 0.0, 1.5}, 1.0, 1'016'666'667ULL, 1'016'666'667ULL));
        const double dx = kf.estimate().pos_world.x - 9.0;
        const double dy = kf.estimate().pos_world.y - 0.0;
        AEGIS_REQUIRE(dy > dx * 4.0);
    }

    // 2. Monte Carlo tracking at long range (8-11 m) with physical RGB-D ray-aligned noise:
    //    anisotropic sensor model must calibrate NIS near 3.0 and beat isotropic filter RMSE.
    constexpr double dt = 1.0 / 60.0;
    constexpr double kAngSigma = 0.004;
    constexpr double kRangeCoeff = 0.012;
    constexpr double kBaseSigma = 0.03;

    control::KalmanTracker3D::Config cfg_aniso{};
    cfg_aniso.process_noise_pos = 0.004;
    cfg_aniso.process_noise_vel = 0.06;
    cfg_aniso.measurement_noise_pos = kBaseSigma * kBaseSigma;
    cfg_aniso.angular_noise_rad = kAngSigma;
    cfg_aniso.range_noise_coeff = kRangeCoeff;
    cfg_aniso.innovation_gate_m = 0.0;
    cfg_aniso.mahalanobis_gate_chi2 = 25.0;
    cfg_aniso.maneuver_nis_threshold = 0.0;

    control::KalmanTracker3D::Config cfg_iso = cfg_aniso;
    cfg_iso.mahalanobis_gate_chi2 = 0.0;  // Disable gate on isotropic baseline so depth noise isn't dropped
    cfg_iso.innovation_gate_m = 0.0;

    control::KalmanTracker3D kf_aniso(cfg_aniso);
    control::KalmanTracker3D kf_iso(cfg_iso);  // Same base R without ray-range model

    std::mt19937 rng(20261222);
    std::normal_distribution<double> unit_normal(0.0, 1.0);

    const core::Vec3 cam_pos{0.0, 0.0, 1.5};
    core::Vec3 true_pos{8.0, -1.8, 1.5};
    const core::Vec3 true_vel{0.0, 0.45, 0.02};
    uint64_t ts_ns = 2'000'000'000ULL;

    kf_aniso.reset(true_pos, ts_ns);
    kf_iso.reset(true_pos, ts_ns);

    constexpr int kWarmup = 180;
    constexpr int kEval = 360;
    double sq_err_aniso = 0.0;
    double sq_err_iso = 0.0;
    double nis_sum_aniso = 0.0;

    for (int step = 0; step < kWarmup + kEval; ++step) {
        true_pos += true_vel * dt;
        ts_ns += static_cast<uint64_t>(std::llround(dt * 1e9));

        const core::Vec3 ray = true_pos - cam_pos;
        const double d = ray.norm();
        const core::Vec3 u = ray / d;
        core::Vec3 t1{-u.y, u.x, 0.0};
        t1 = t1 / std::max(1e-6, t1.norm());
        const core::Vec3 t2 = u.cross(t1);

        const double sig_perp = std::sqrt(kBaseSigma * kBaseSigma + (kAngSigma * d) * (kAngSigma * d));
        const double sig_para = std::sqrt(kBaseSigma * kBaseSigma + (kRangeCoeff * d * d) * (kRangeCoeff * d * d));
        const core::Vec3 meas =
            true_pos +
            u * (sig_para * unit_normal(rng)) +
            t1 * (sig_perp * unit_normal(rng)) +
            t2 * (sig_perp * unit_normal(rng));

        kf_aniso.predict(dt);
        kf_iso.predict(dt);

        AEGIS_REQUIRE(kf_aniso.update_with_sensor_model(meas, cam_pos, 1.0, ts_ns, ts_ns));
        AEGIS_REQUIRE(kf_iso.update_with_latency_compensation(meas, 1.0, ts_ns, ts_ns));

        if (step >= kWarmup) {
            const double e_a = (kf_aniso.estimate().pos_world - true_pos).norm();
            const double e_i = (kf_iso.estimate().pos_world - true_pos).norm();
            sq_err_aniso += e_a * e_a;
            sq_err_iso += e_i * e_i;
            nis_sum_aniso += kf_aniso.last_nis();
        }
    }

    const double rmse_aniso = std::sqrt(sq_err_aniso / static_cast<double>(kEval));
    const double rmse_iso = std::sqrt(sq_err_iso / static_cast<double>(kEval));
    const double mean_nis = nis_sum_aniso / static_cast<double>(kEval);

    if (!(rmse_aniso < rmse_iso * 0.65) || !(mean_nis > 2.2 && mean_nis < 3.9)) {
        std::cerr << "Aniso Monte Carlo: rmse_iso=" << rmse_iso
                  << " rmse_aniso=" << rmse_aniso << " mean_nis=" << mean_nis << "\n";
    }
    AEGIS_REQUIRE(rmse_aniso < rmse_iso * 0.65);
    AEGIS_REQUIRE(mean_nis > 2.2 && mean_nis < 3.9);

    std::cout << "[PASS] anisotropic_rgbd_sensor_noise_model: rmse_iso=" << rmse_iso
              << " m, rmse_aniso=" << rmse_aniso
              << " m, mean_nis=" << mean_nis << ".\n";
}

void test_monte_carlo_nis_and_latency_compensation() {
    constexpr double dt = 1.0 / 60.0;
    constexpr double delay_s = 0.030;  // 30 ms camera + inference pipeline latency
    constexpr double sigma_meas = 0.16;

    control::KalmanTracker3D::Config cfg{};
    cfg.process_noise_pos = 0.005;
    cfg.process_noise_vel = 0.05;
    cfg.measurement_noise_pos = sigma_meas * sigma_meas;
    cfg.mahalanobis_gate_chi2 = 25.0;  // Wide gate so statistical NIS average isn't truncated
    cfg.maneuver_nis_threshold = 0.0;  // Fixed Q for exact chi-squared consistency test

    control::KalmanTracker3D kf_comp(cfg);
    control::KalmanTracker3D kf_naive(cfg);

    core::Vec3 true_pos{0.0, 0.0, 1.5};
    const core::Vec3 true_vel{3.2, -1.8, 0.3};
    uint64_t now_ns = 5'000'000'000ULL;

    kf_comp.reset(true_pos, now_ns);
    kf_naive.reset(true_pos, now_ns);

    std::mt19937 rng(20261209);
    std::normal_distribution<double> noise(0.0, sigma_meas);

    constexpr int kWarmup = 60;
    constexpr int kEvalSteps = 300;
    double sq_err_raw = 0.0;
    double sq_err_naive = 0.0;
    double sq_err_comp = 0.0;
    double sum_nis = 0.0;
    int nis_samples = 0;

    for (int step = 0; step < kWarmup + kEvalSteps; ++step) {
        true_pos += true_vel * dt;
        now_ns += static_cast<uint64_t>(std::llround(dt * 1e9));
        const uint64_t cap_ns = now_ns - static_cast<uint64_t>(std::llround(delay_s * 1e9));

        const core::Vec3 delayed_meas{
            true_pos.x - true_vel.x * delay_s + noise(rng),
            true_pos.y - true_vel.y * delay_s + noise(rng),
            true_pos.z - true_vel.z * delay_s + noise(rng),
        };

        kf_comp.predict(dt);
        kf_naive.predict(dt);

        AEGIS_REQUIRE(kf_comp.update_with_latency_compensation(delayed_meas, 1.0, cap_ns, now_ns));
        AEGIS_REQUIRE(kf_naive.update_with_latency_compensation(delayed_meas, 1.0, now_ns, now_ns));

        if (step >= kWarmup) {
            const double e_raw = (delayed_meas - true_pos).norm();
            const double e_naive = (kf_naive.estimate().pos_world - true_pos).norm();
            const double e_comp = (kf_comp.estimate().pos_world - true_pos).norm();
            sq_err_raw += e_raw * e_raw;
            sq_err_naive += e_naive * e_naive;
            sq_err_comp += e_comp * e_comp;
            sum_nis += kf_comp.last_nis();
            ++nis_samples;
        }
    }

    const double rmse_raw = std::sqrt(sq_err_raw / static_cast<double>(kEvalSteps));
    const double rmse_naive = std::sqrt(sq_err_naive / static_cast<double>(kEvalSteps));
    const double rmse_comp = std::sqrt(sq_err_comp / static_cast<double>(kEvalSteps));
    const double mean_nis = sum_nis / static_cast<double>(nis_samples);

    // Latency compensation must eliminate the ~11 cm (0.03s * 3.68 m/s) lag bias and beat both raw & naive
    AEGIS_REQUIRE(rmse_comp < rmse_raw * 0.45);
    AEGIS_REQUIRE(rmse_comp < rmse_naive * 0.70);
    // 3-DOF chi-squared expected NIS = 3.0; 99% interval for N=300 is roughly [2.6, 3.4] (allow margin for small Q)
    AEGIS_REQUIRE(mean_nis > 2.2 && mean_nis < 3.9);

    std::cout << "[PASS] monte_carlo_nis_and_latency_compensation: rmse_raw=" << rmse_raw
              << " m, rmse_naive=" << rmse_naive
              << " m, rmse_comp=" << rmse_comp
              << " m, mean_nis=" << mean_nis << " (ideal 3.0).\n";
}

void test_kalman_boundary_and_long_horizon_stability() {
    control::KalmanTracker3D kf;

    // 1. Uninitialized predict is a safe no-op
    AEGIS_REQUIRE(!kf.initialized());
    kf.predict(0.01);
    AEGIS_REQUIRE(!kf.initialized());
    AEGIS_REQUIRE(!kf.estimate().valid);

    // 2. First update auto-initializes state
    AEGIS_REQUIRE(kf.update_with_latency_compensation({2.0, -1.0, 1.5}, 0.85, 1000ULL, 1000ULL));
    AEGIS_REQUIRE(kf.initialized());
    AEGIS_REQUIRE(kf.estimate().valid);
    AEGIS_REQUIRE(std::abs(kf.estimate().pos_world.x - 2.0) < 1e-12);

    // 3. Zero/negative dt_s must not perturb state or covariance
    const auto before_pos = kf.estimate().pos_world;
    const double before_tr = kf.position_covariance_trace();
    kf.predict(0.0);
    kf.predict(-0.05);
    AEGIS_REQUIRE((kf.estimate().pos_world - before_pos).norm() < 1e-12);
    AEGIS_REQUIRE(std::abs(kf.position_covariance_trace() - before_tr) < 1e-12);

    // 4. Inverted timestamps (capture > current) must safely clamp delay to 0 without underflow
    kf.predict(0.01);
    AEGIS_REQUIRE(kf.update_with_latency_compensation({2.01, -1.0, 1.5}, 0.9, 5'000'000ULL, 4'000'000ULL));
    AEGIS_REQUIRE(std::isfinite(kf.estimate().pos_world.x));
    AEGIS_REQUIRE(std::isfinite(kf.last_nis()));

    // 5. Reset restores exact initial covariance traces and counters
    kf.reset({0.0, 0.0, 1.0}, 1'000'000ULL);
    AEGIS_REQUIRE(std::abs(kf.position_covariance_trace() - 0.75) < 1e-12);
    AEGIS_REQUIRE(std::abs(kf.velocity_covariance_trace() - 6.0) < 1e-12);
    AEGIS_REQUIRE(std::abs(kf.adaptive_q_scale() - 1.0) < 1e-12);
    AEGIS_REQUIRE(kf.accepted_updates() == 0);
    AEGIS_REQUIRE(kf.rejected_outliers() == 0);

    // 6. 2,000 consecutive 200 Hz updates preserve positive-definite finite covariance
    uint64_t ts = 1'000'000'000ULL;
    core::Vec3 p{0.0, 0.0, 1.0};
    for (int i = 0; i < 2000; ++i) {
        ts += 5'000'000ULL;
        p.x += 0.005 * 1.5;
        p.y = 0.5 * std::sin(0.01 * static_cast<double>(i));
        kf.predict(0.005);
        AEGIS_REQUIRE(kf.update_with_latency_compensation(p, 0.95, ts - 4'000'000ULL, ts));
        const double tr_p = kf.position_covariance_trace();
        const double tr_v = kf.velocity_covariance_trace();
        AEGIS_REQUIRE(std::isfinite(tr_p) && tr_p > 0.0 && tr_p < 5.0);
        AEGIS_REQUIRE(std::isfinite(tr_v) && tr_v > 0.0 && tr_v < 20.0);
    }

    std::cout << "[PASS] kalman_boundary_and_long_horizon_stability: 2000 high-rate updates verified.\n";
}

template <typename Fn>
core::PercentileStats benchmark_stage_us(int warmup_iters, int bench_iters, Fn&& fn) {
    for (int i = 0; i < warmup_iters; ++i) {
        fn(i);
    }
    std::vector<double> samples_us;
    samples_us.reserve(static_cast<std::size_t>(bench_iters));
    for (int i = 0; i < bench_iters; ++i) {
        const uint64_t t0 = core::now_ns();
        fn(i);
        const uint64_t t1 = core::now_ns();
        samples_us.push_back(static_cast<double>(t1 - t0) * 1e-3);
    }
    return core::TelemetryRecorder::compute_stats(std::move(samples_us));
}

void test_realtime_stage_latency_microbenchmarks() {
    control::KalmanTracker3D kf;
    control::DisturbanceObserver3D dob;
    control::QuadrotorController drone_ctrl;
    control::AckermannRoverController rover_ctrl;

    const std::array<control::ObstacleCylinder, 5> obstacles{{
        {1.8, 0.4, 0.35},
        {3.2, -0.8, 0.40},
        {4.6, 1.1, 0.30},
        {2.5, 1.6, 0.35},
        {5.4, -0.3, 0.38},
    }};

    core::DroneState drone{};
    drone.pos = {0.2, -0.1, 1.55};
    drone.vel = {1.1, 0.3, -0.04};
    drone.quat = {0.996, 0.04, -0.05, 0.06};
    drone.omega_body = {0.02, -0.03, 0.08};

    core::DroneState rover{};
    rover.pos = {0.0, 0.0, 0.14};
    rover.vel = {1.6, 0.1, 0.0};
    rover.quat = {1.0, 0.0, 0.0, 0.0};

    uint64_t ts_ns = 1'000'000'000ULL;
    kf.reset({3.5, 0.6, 1.3}, ts_ns);
    dob.reset(drone.vel);

    core::TargetEstimate3D target{};
    target.pos_world = {3.8, 0.7, 1.3};
    target.vel_world = {1.4, -0.6, 0.05};
    target.confidence = 0.94;
    target.valid = true;

    const auto meta = backends::compute_letterbox_meta(640, 480, 320, 320);
    std::vector<float> det_grid(5 * 20 * 20, -7.5f);
    det_grid[0 * 400 + 185] = 2.5f;

    volatile double sink = 0.0;
    constexpr int kWarmup = 500;
    constexpr int kIters = 5000;

    const auto kf_stats = benchmark_stage_us(kWarmup, kIters, [&](int i) {
        ts_ns += 5'000'000ULL;
        kf.predict(0.005);
        const double dx = 0.002 * static_cast<double>(i & 15);
        (void)kf.update_with_latency_compensation(
            {3.5 + dx, 0.6, 1.3}, 0.94, ts_ns - 4'000'000ULL, ts_ns);
        sink += kf.estimate().pos_world.x;
    });

    core::RotorCommand last_cmd{};
    last_cmd.collective_thrust_n = 1.05 * 9.81;
    const auto dob_stats = benchmark_stage_us(kWarmup, kIters, [&](int) {
        const auto d_hat = dob.estimate(drone);
        dob.advance(drone, last_cmd, 0.005);
        sink += d_hat.x;
    });

    const auto drone_stats = benchmark_stage_us(kWarmup, kIters, [&](int) {
        double clr = 0.0;
        const auto cmd = drone_ctrl.compute_command(
            drone, target, obstacles.data(), obstacles.size(), {0.4, -0.2, 0.1}, clr);
        sink += cmd.motor_thrusts_n[0] + clr;
    });

    const auto rover_stats = benchmark_stage_us(kWarmup, kIters, [&](int) {
        double clr = 0.0;
        const auto cmd = rover_ctrl.compute_command(
            rover, target, obstacles.data(), obstacles.size(), clr);
        sink += cmd.motor_thrusts_n[0] + cmd.motor_thrusts_n[2] + clr;
    });

    const auto decode_stats = benchmark_stage_us(kWarmup, kIters, [&](int) {
        const auto det = backends::decode_anchor_free_grid(det_grid.data(), 20, 20, meta);
        sink += static_cast<double>(det.cx_px);
    });

    auto verify_budget = [](const char* name, const core::PercentileStats& s, double max_p99_us) {
        AEGIS_REQUIRE(s.min <= s.p50 && s.p50 <= s.p95 && s.p95 <= s.p99 && s.p99 <= s.max);
        AEGIS_REQUIRE(s.p99 < max_p99_us);
        std::cout << "  " << std::left << std::setw(26) << name
                  << std::right << std::fixed << std::setprecision(3)
                  << " p50=" << std::setw(7) << s.p50 << " us"
                  << " | p95=" << std::setw(7) << s.p95 << " us"
                  << " | p99=" << std::setw(7) << s.p99 << " us"
                  << " | max=" << std::setw(7) << s.max << " us\n";
    };

    std::cout << "[BENCH] Real-Time Control & Estimation Microbenchmarks (" << kIters << " iters):\n";
    verify_budget("KalmanTracker3D (pred+upd)", kf_stats, 100.0);
    verify_budget("DisturbanceObserver3D", dob_stats, 100.0);
    verify_budget("QuadrotorSE3 (5 obs+DOB)", drone_stats, 100.0);
    verify_budget("AckermannRover (5 obs)", rover_stats, 100.0);
    verify_budget("DecodeAnchorFree (20x20)", decode_stats, 100.0);
    (void)sink;
}

}  // namespace

int main() {
    test_kalman_analytical_matrix_parity();
    test_anisotropic_rgbd_sensor_noise_model();
    test_monte_carlo_nis_and_latency_compensation();
    test_kalman_boundary_and_long_horizon_stability();
    test_realtime_stage_latency_microbenchmarks();
    std::cout << "[PASS] test_estimation_and_benchmarks: all numerical parity, Monte Carlo, and latency checks passed.\n";
    return 0;
}
