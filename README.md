<div align="center">

<img src="docs/media/aegis_hero_banner.png" alt="Aegis-RT Dual-Platform Autonomous Pursuit Banner" width="100%" />

# Aegis-RT: Deterministic Edge Perception & Multi-Vehicle Autonomy Stack

**Zero-Heap-Allocation C++20 Runtime · Lock-Free SPSC · Custom Fused CUDA Kernel · TensorRT (FP16/INT8) · MuJoCo Closed-Loop Sim**

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![CUDA](https://img.shields.io/badge/CUDA-Fused_Kernel-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](src/kernels/preprocess.cu)
[![TensorRT](https://img.shields.io/badge/TensorRT-FP16_%7C_INT8-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](src/backends/trt_backend.cpp)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.0_Physics-38BDF8?style=for-the-badge)](src/sim/mujoco_bridge.cpp)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-Welcome-F59E0B?style=for-the-badge)](CONTRIBUTING.md)

[**Interactive Showcase (`docs/index.html`)**](https://mahruschow.github.io/aegis-rt/) · [**Quick Start**](#-quick-start-5-minutes) · [**Architecture**](#-system-architecture) · [**Benchmarks**](#-measured-telemetry-benchmarks) · [**About the Author**](#-about-the-author--mahrus-chowdhury)

</div>

---

## Welcome! What is Aegis-RT?

Most robotics and computer-vision demos run Python scripts on pre-recorded video clips without worrying about memory allocations, CPU-to-GPU copy overhead, or tail-latency spikes. In real physical machines—autonomous drones, ground rovers, and flight computers—a single latency spike or dropped frame means missing a turn or clipping an obstacle.

**Aegis-RT** is an open, approachable, end-to-end **hard-real-time C++20 autonomy stack** built from scratch to show how modern neural perception connects to deterministic flight and vehicle control:

* **Dual Autonomous Platforms Out of the Box:** Switch between a **6-DOF Quadrotor Drone (`--vehicle drone`)** and a **4-Wheel Ackermann Rover (`--vehicle rover`)** driven by the **exact same neural network (`AegisNanoDetector`)** and **3D Kalman Filter**.
* **Run Anywhere ($0 Local Dev -> Cloud GPU -> Jetson Edge):** Develop and visualize locally on macOS (CPU / Apple Neural Engine CoreML), profile custom CUDA + TensorRT INT8 engines on any Linux GPU via `Dockerfile.cuda`, and deploy with zero-copy Unified Memory on **NVIDIA Jetson Orin Nano**.
* **100% Open & Friendly:** Clean modern C++20, documented equations, automated unit tests, and zero proprietary dependencies. Clone it, break it, swap in your own robot XML, or open an issue!

---

## Live Closed-Loop Autonomy Demos

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/media/drone_pursuit.gif" alt="6-DOF Quadrotor Autonomous Pursuit" width="100%" /><br />
      <strong>6-DOF Quadrotor UAV (<code>--vehicle drone</code>)</strong><br />
      <sub>Geometric <em>SE(3)</em> + LOS yaw-rate FF + Coriolis decoupling + velocity-aware obstacle braking<br /><strong>0.83 ms p50</strong> · <strong>1,161 Hz</strong> · <strong>0.055 m 3D RMSE</strong></sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/media/rover_pursuit.gif" alt="4-Wheel Ackermann Rover Autonomous Pursuit" width="100%" /><br />
      <strong>4-Wheel Ackermann UGV (<code>--vehicle rover</code>)</strong><br />
      <sub>Velocity-lead Pure-Pursuit + vortex avoidance + centripetal cornering &amp; torque vectoring<br /><strong>1.04 ms p50</strong> · <strong>929 Hz</strong> · <strong>0.057 m 3D RMSE</strong></sub>
    </td>
  </tr>
</table>

---

## Measured Telemetry Benchmarks

<p align="center">
  <img src="docs/media/aegis_benchmark_report.png" alt="Aegis-RT Latency Breakdown, Tail CDF, and 3D Tracking Accuracy" width="100%" />
</p>

| Vehicle & Backend | Preprocess (p50 / p99) | Inference (p50 / p99) | Control (p50 / p99) | Total E2E (p50 / p99) | Sustained Rate | 60 Hz Misses (>16.7 ms) | Visual Lock | 3D Tracking RMSE | Min Obstacle Clearance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Quadrotor · GT-Oracle` | — | — | 0.001 / 0.004 ms | 0.001 / 0.004 ms | — | 0 / 450 | 98.0% | **0.049 m** | 0.497 m |
| `Quadrotor · ORT-CPU-FP32` | 0.247 / 0.515 ms | 5.530 / 6.802 ms | 0.001 / 0.005 ms | 5.791 / 7.049 ms | 170.3 Hz | 0 / 600 | **100.0%** | **0.056 m** | 0.488 m |
| `Quadrotor · ORT-CoreML-ANE` | 0.247 / 0.562 ms | **0.578 / 0.914 ms** | 0.001 / 0.004 ms | **0.830 / 1.326 ms** | **1,161.0 Hz** | 0 / 600 | **100.0%** | **0.055 m** | 0.499 m |
| `Ackermann Rover · ORT-CoreML-ANE` | 0.367 / 0.768 ms | **0.651 / 1.051 ms** | 0.002 / 0.019 ms | **1.035 / 1.542 ms** | **929.4 Hz** | 0 / 600 | **100.0%** | **0.057 m** | 0.933 m |

> [!TIP]
> **The Amdahl's Law Discovery Behind `preprocess.cu`:** Accelerating neural inference **9.6x** (`5.530 ms -> 0.578 ms`) causes CPU image preprocessing (`0.247 ms` p50 / `0.562 ms` p99) to jump from **4.3%** of frame latency to **29.8%–42.4%**! That empirical shift is why `src/kernels/preprocess.cu` moves letterboxing, bilinear resize, normalization, and `HWC -> NCHW` transposition onto the GPU using pinned/Unified-Memory DMA.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sim["MuJoCo 200Hz Physics / 60Hz RGB-D"]
        UAV["6-DOF Quadrotor UAV"]
        UGV["4-Wheel Ackermann UGV"]
    end

    subgraph Runtime["C++20 Deterministic Hot Loop (Zero Heap Alloc)"]
        SPSC["128B Cache-Aligned SPSC Queue (~5.6 ns)"]
        subgraph HAL["Pluggable Perception HAL"]
            CUDA["Fused 2D CUDA Kernel (uint8 DMA -> NCHW)"]
            TRT["TensorRT C++ (FP32 / FP16 / INT8 PTQ)"]
            ORT["ONNX Runtime (CoreML ANE / CPU)"]
        end
        KF["Latency-Compensated 3D Kalman Filter"]
        DOB["Momentum 3D Disturbance Observer (200Hz)"]
        CTRL["SE(3) Drone / Ackermann Pure-Pursuit Controller"]
    end

    UAV & UGV --> SPSC
    SPSC --> CUDA --> TRT --> KF
    SPSC --> ORT --> KF
    KF --> CTRL
    DOB --> CTRL
    CTRL --> Sim
    UAV -.->|"Realized Rotor Thrusts + Vel"| DOB
```

---

## Interactive Technical Deep-Dives (Click to Expand)

<details>
<summary><strong>1. Lock-Free SPSC Ring Buffer &amp; Cache-Line Isolation (<code>include/aegis/core/spsc_queue.hpp</code>)</strong></summary>
<br />

Standard `std::mutex` + `std::queue` pipelines suffer from OS scheduler wakeups and dynamic heap allocations. `SpscQueue<T, Capacity>` eliminates both:
* **128-Byte Cache-Line Padding (`alignas(128)`):** Isolates producer `tail_` and consumer `head_` atomics across separate L2 cache lines on both x86_64 and Apple Silicon / ARM64 Orin cores to eliminate false sharing.
* **Shadow Index Caching:** Producer caches `cached_head_` and consumer caches `cached_tail_` locally, preventing cross-core MESI cache invalidations until the ring buffer actually nears full or empty.
* **Measured Throughput:** Verified across 500,000 concurrent cross-thread handoffs in `tests/test_spsc_queue.cpp` at **~5.6 ns per message**.

</details>

<details>
<summary><strong>2. Custom Fused 2D CUDA Kernel, ARM NEON SIMD Preprocessing &amp; Zero-Alloc Backends (<code>src/kernels/preprocess.cu</code>, <code>include/aegis/backends/i_backend.hpp</code>, <code>src/backends/ort_backend.cpp</code>)</strong></summary>
<br />

Instead of running OpenCV `cv::resize` + `cv::cvtColor` + `float32` conversion on the CPU and copying `1.2 MB` of `float32` tensors across PCIe:
1. **4x PCIe Bandwidth Reduction (GPU Path):** Transfers compact raw `uint8_t` camera pixels via pinned DMA host memory (`cudaMallocHost`).
2. **Jetson Orin Unified Memory (`--jetson-zerocopy`):** Uses `cudaHostAllocMapped` so CPU camera capture and GPU CUDA threads address the **exact same physical LPDDR5 memory** with **0 bytes copied**.
3. **Coalesced Planar Writes (`preprocess.cu`):** A single 2D thread block `(16, 16)` computes pixel-center-aligned aspect-preserving letterbox bounds, sub-pixel bilinear interpolation via `__ldg()` read-only cache loads, `[0, 1]` normalization, and coalesced planar `CHW` global writes directly into TensorRT's bound input pointer (`< 1e-5` max diff vs. golden CPU reference).
4. **Separable 1D Bilinear LUT + ARM NEON SIMD (`CpuPreprocessPlan` &amp; `decode_anchor_free_grid`):** On CPU and Apple CoreML/ANE targets, `CpuPreprocessPlan` hoists coordinate mapping into Structure-of-Arrays (SoA) 1D lookup tables, folds `1/255` scaling into vertical weights, and dispatches to ARM NEON intrinsics: a 16-pixel `vld3q_u8` identity-copy fast path (`is_identity_copy()`), an 8-pixel `vld3q_u8` + `vpaddlq_u8` `2x2` box-downsample fast path (`is_exact_2x_box()`, e.g. `640x480 -> 320x240`), a 4-pixel NEON general bilinear path, and a NEON-accelerated grid argmax decoder.
5. **Zero-Alloc ORT `IoBinding`, Rolling Percentiles &amp; Hotspot Profiler (`OrtBackend`):** Pre-binds persistent `Ort::Value` tensors via `Ort::IoBinding` in the constructor, enables denormal-as-zero (`session.set_denormal_as_zero`) and intra-op thread spinning, tracks allocation-free `Stats` with a 512-sample rolling ring buffer for `p50`/`p95`/`p99` preprocess and inference latency, and parses Chrome-trace JSON into per-operator hotspots &amp; EP offload % via `end_profiling_report()`.

</details>

<details>
<summary><strong>3. Latency-Compensated Adaptive Kalman, Momentum 3D Disturbance Observer &amp; Dual Vehicle Controllers (<code>src/control/</code>)</strong></summary>
<br />

* **OpenGL NDC Depth Linearization &amp; Back-Projection (`mujoco_bridge.cpp`):** Linearizes perspective depth $z_{\text{near}} / (1 - z_{\text{ndc}}(1 - z_{\text{near}}/z_{\text{far}}))$ and back-projects the minimum valid depth in a $5\times 5$ patch around the 2D bounding-box centroid through pinhole intrinsics and camera extrinsics into 3D world space.
* **Latency-Compensated Adaptive 3D Kalman Filter (`kalman_tracker.cpp`):**
  * **Exact Delay Jacobian:** Accounts for perception latency $\Delta t = t_{\text{now}} - t_{\text{cap}}$ directly in both the innovation and measurement matrix $H = \begin{bmatrix} I_3 &amp; -\Delta t\, I_3 \end{bmatrix}$ so $\hat{z} = \hat{p}(t_{\text{now}}) - \Delta t\,\hat{v}(t_{\text{now}})$.
  * **Dual Outlier Gating:** Enforces both a hard Euclidean jump ceiling (`3.5 m`) and a 3-DOF Mahalanobis $\chi^2$ statistical gate ($d^2 = y^T S^{-1} y &gt; 16.27$, $99.9\%$ confidence) that naturally widens during occlusion coasting as covariance $P$ grows.
  * **NIS-Driven Adaptive $Q$ &amp; Joseph Update:** Boosts velocity process noise $Q_v$ up to $8\times$ when Normalized Innovation Squared ($\text{NIS}$) exceeds `4.50` during sudden evasive jinks (decaying at `0.88` per nominal update), and updates covariance via the symmetric Joseph form $P = (I - KH)P(I - KH)^T + KRK^T$ with zero heap allocations.
* **Momentum-Based 3D Disturbance &amp; Mass-Mismatch Observer (`disturbance_observer.cpp`):**
  * **First-Order Invariant Manifold:** Estimates unmodeled world-frame acceleration $\hat{a}_{\text{ext}} \in \mathbb{R}^3$ from wind gusts, drag, or payload mass mismatch without noisy velocity differentiation:
    $$\hat{a}_{\text{ext}} = \text{clamp}\!\left(z + k_d\, v,\, -a_{\max},\, a_{\max}\right), \qquad \dot{z} = -k_d \left(\frac{T_{\text{realized}}}{m} R(q)e_z - g\, e_z + \hat{a}_{\text{ext}}\right)$$
    with default bandwidth $k_d = 3.5\text{ rad/s}$ ($\tau \approx 0.29\text{ s}$) and axis ceilings $a_{\max,xy} = 6.0\text{ m/s}^2$, $a_{\max,z} = 5.0\text{ m/s}^2$.
  * **Saturation-Consistent Anti-Windup:** Uses post-desaturation realized rotor thrusts $T_{\text{realized}} = \sum_{i=0}^3 f_i$ and re-anchors the auxiliary state $z_{\text{anchored}} = \hat{a}_{\text{ext}} - k_d v$ at every 200 Hz substep, rejecting sustained 3D wind gusts and `+20%` payload mass mismatches (`&lt; 0.03 m` steady-state hover error) with zero heap allocations.
* **6-DOF Quadrotor (`controller.cpp`):**
  * **Geometric $SO(3)$ Attitude Control, LOS Yaw-Rate FF &amp; Coriolis Decoupling:** Cancels $-\hat{a}_{\text{ext}}$ in the outer-loop acceleration command with configurable target velocity feedforward (`vel_ff_gain_xy = 0.90`, `vel_ff_gain_z = 0.80`), computes attitude error $e_R = \frac{1}{2}(R_d^T R - R^T R_d)^\vee$, tracks analytical line-of-sight yaw-rate feedforward $\dot{\psi}_d = (\Delta x\,\Delta v_y - \Delta y\,\Delta v_x)/(\Delta x^2 + \Delta y^2)$ (clamped to `max_yaw_rate_rad_s = 2.5 rad/s` and mapped into body frame $\Omega_d = R^T[0, 0, \dot{\psi}_d]^T$), and adds gyroscopic Coriolis decoupling $\omega \times J\omega$.
  * **Velocity-Aware Obstacle Braking, Inward Barrier &amp; Vortex Curl:** Extends radial repulsion with a dynamic velocity-dependent braking horizon (`obstacle_vel_gain = 1.4`), an inward velocity-command barrier that suppresses thrust toward nearby pillars, tangential vortex curl (`obstacle_vortex_ratio = 0.55`) to escape collinear saddle minima, and non-finite (`NaN`/`Inf`) state safety fallbacks.
  * **Priority-Preserving Rotor Desaturation:** Scales roll/pitch differential only if exceeding half actuator span, shifts collective thrust within `[0.2, 7.5] N` headroom to preserve roll/pitch authority, and clips yaw differential within remaining motor headroom.
* **4-Wheel Ackermann UGV (`rover_controller.cpp`):**
  * **Velocity-Lead Pure-Pursuit &amp; Vortex Avoidance:** Projects a bounded predictive lead point $\mathbf{p}_{\text{lead}} = \mathbf{p}_t + \tau_{\text{lead}}\mathbf{v}_t$ ($\tau_{\text{lead}} \le 0.35\text{ s}$), blends radial obstacle repulsion with tangential vortex curl (`obstacle_vortex_ratio = 0.65`) and heading-cross symmetry breaking to escape collinear saddles, and computes curvature $\kappa = 2\sin\alpha / L_d$ from the unit steered direction so strong repulsion never dilutes steering authority.
  * **Exact Ackermann Geometry &amp; Centripetal Cornering Limits:** Solves exact inner/outer front wheel angles $\delta_{L,R} = \arctan\!\left(\frac{W \tan\delta}{W \mp \frac{T}{2}\tan\delta}\right)$, regulates standoff with line-of-sight velocity feedforward (`vel_ff_gain = 0.90`), enforces a centripetal cornering ceiling $v_{\text{cap}} = \sqrt{a_{y,\max}/|\kappa|}$ (`max_lateral_accel_mps2 = 2.8`) plus $\cos\delta$ attenuation, and applies rear differential torque vectoring.

</details>

---

## Automated Unit Tests &amp; Numerical Parity (`ctest`)

Every subsystem is covered by standalone C++20/CUDA verification targets wired into `CMakeLists.txt` (compiled cleanly with `-Wall -Wextra -Wpedantic -O3`):

| Test Target | CTest Name | What It Verifies |
| :--- | :--- | :--- |
| `test_spsc_queue` | `SpscQueueLockFreeTest` | Ring wrap-around bounds + 500,000 concurrent cross-thread lock-free handoffs |
| `test_kalman_control` | `KalmanAndSe3ControllerTest` | Latency-compensated KF convergence, Euclidean + Mahalanobis $\chi^2$ outlier gating, occlusion coasting, NIS adaptive $Q$, $SE(3)$ hover, tangential vortex deflection, priority-preserving rotor desaturation, and Ackermann inner/outer steering |
| `test_control_telemetry` | `ControlTelemetryAndClosedLoopTest` | $SO(3)$ axis-angle / gimbal-lock round-trips, `TelemetryRecorder` p50/p99 &amp; CSV export, 10k-step KF stability, 6-DOF closed-loop pursuit with LOS yaw-rate FF / Coriolis decoupling / velocity-aware obstacle braking / non-finite guards, Ackermann velocity-lead / vortex saddle escape / centripetal cornering limits, `DisturbanceObserver3D` wind + `+20%` payload mass rejection, and 50k-iteration pipeline latency benchmark |
| `test_realtime_invariants` | `RealtimeFlightLoopInvariantsTest` | Global `operator new` trap proving zero heap allocations across the full 200 Hz closed-loop flight &amp; rover hot path (including NEON identity/2x2/bilinear preprocess, obstacle braking, LOS yaw-rate FF, Coriolis decoupling, and non-finite safety fallback), `DisturbanceObserver3D` Bode/frequency response &amp; anti-windup saturation consistency, and latency percentile monotonicity |
| `test_estimation_and_benchmarks` | `EstimationNumericalAndMicrobenchTest` | Exact 6x6 matrix parity for latency-compensated Kalman Joseph updates, Monte Carlo NIS $\chi^2$ calibration, `OrtBackend::Stats` 512-sample ring-buffer wraparound &amp; percentiles, and per-stage latency microbenchmarks |
| `test_letterbox_decode` | `LetterboxAndDecodeParityTest` | Aspect-preserving letterbox NCHW layout, NEON vs. scalar anchor-free grid encode/decode round-trip (`< 1e-3 px`), `CpuPreprocessPlan` identity-copy / exact 2x2 NEON box / general LUT parity (`< 1e-5` across aspect ratios), and LUT vs. scalar microbenchmark |
| `test_ort_backend` | `OrtZeroAllocBackendTest` | Pre-bound `Ort::IoBinding` zero-alloc inference determinism, `OrtBackend::Stats` rolling `p50`/`p95`/`p99`, Chrome-trace `ProfileReport` hotspot &amp; EP offload parsing, and dynamic resolution recovery across CPU and Apple CoreML |
| `test_cuda_preprocess` | `CudaPreprocessParityTest` | *(When `AEGIS_ENABLE_CUDA=ON`)* FP32/FP16 CUDA kernel numerical parity (`< 1e-5`) vs. `cpu_preprocess_letterbox_nchw` |

```bash
cmake -S . -B build -G Ninja
cmake --build build -j
ctest --test-dir build --output-on-failure -V
```

---

## Quick Start (5 Minutes)

### macOS (Apple Silicon)
```bash
git clone https://github.com/mahruschow/aegis-rt.git
cd aegis-rt
bash scripts/setup_mac.sh

# Capture training/calibration frames & export AegisNanoDetector (.onnx)
./build/aegis_rt --vehicle drone --backend gt --frames 450 --dump-dataset assets/calib_frames
./.venv/bin/python python/export_model.py --dataset-dir assets/calib_frames --out assets/models/aegis_detector.onnx --epochs 40

# Launch live interactive 3D autonomous pursuit (--vehicle rover or --vehicle drone)
./build/aegis_rt --vehicle rover --backend ort-coreml --frames 1200 --gui
./build/aegis_rt --vehicle drone --backend ort-coreml --frames 1200 --gui

# Profile ORT operator hotspots & EP offload % (prints rolling p50/p95/p99 + Chrome-trace summary)
./build/aegis_rt --vehicle drone --backend ort-coreml --frames 300 --profile
```

### Linux Cloud GPU (CUDA 12 + TensorRT 10 + Nsight Systems)
```bash
# Option A: Reproducible Docker container
docker build -f Dockerfile.cuda -t aegis-rt-cuda .
docker run --gpus all --rm -v $(pwd)/results:/workspace/aegis-rt/results aegis-rt-cuda

# Option B: Direct one-click benchmark & Nsight Systems / Compute profiler
bash scripts/cloud_bench.sh
```

### NVIDIA Jetson Orin Nano (Edge Sim-to-Real)
```bash
bash scripts/jetson_power_bench.sh
```

---

## About the Author — Mahrus Chowdhury

<table>
  <tr>
    <td>
      <h3>Hey, I'm Mahrus! 👋</h3>
      <p>
        I'm a <strong>Computer Engineering</strong> student obsessed with building systems where high-performance software meets physical hardware — <strong>real-time autonomous robotics, embedded &amp; edge AI, GPU/CUDA inference optimization, and hardware-software co-design</strong>.
      </p>
      <p>
        I built <strong>Aegis-RT</strong> because I wanted to go deeper than high-level Python wrappers and understand every layer of an autonomous machine's nervous system: how bytes move across cache lines and PCIe/LPDDR5 buses, how INT8 quantization affects closed-loop control stability, and how a single perception stack can generalize across both ground rovers and aerial drones.
      </p>
      <p>
        <strong>What I'm working on next:</strong> Porting Aegis-RT onto physical <strong>NVIDIA Jetson Orin Nano</strong> hardware with live CSI camera feeds, experimenting with speculative/quantized Vision-Language-Action (VLA) policies, and exploring custom FPGA/ASIC matrix accelerators.
      </p>
      <p>
        <a href="https://github.com/mahruschow"><img src="https://img.shields.io/badge/GitHub-@mahruschow-181717?style=flat-square&logo=github" alt="GitHub" /></a>
        <a href="mailto:mahhchowdhury@gmail.com"><img src="https://img.shields.io/badge/Email-mahhchowdhury%40gmail.com-EA4335?style=flat-square&logo=gmail&logoColor=white" alt="Email" /></a>
        <a href="https://mahruschow.github.io/aegis-rt/"><img src="https://img.shields.io/badge/Interactive_Portfolio_Page-Live_Demo-38BDF8?style=flat-square" alt="Live Page" /></a>
      </p>
    </td>
  </tr>
</table>

<details>
<summary><strong>🛠 My Technical Toolbox &amp; Interests (Click to Expand)</strong></summary>
<br />

* **Systems & Languages:** Modern C++ (`C++17/20`), CUDA C++, Python, C, Embedded Linux, Bash, CMake/Ninja
* **AI Inference & Acceleration:** NVIDIA TensorRT (`FP16` / `INT8` PTQ), ONNX Runtime, Apple CoreML/ANE, PyTorch, Nsight Systems & Compute
* **Robotics & Control:** MuJoCo, State Estimation (Kalman Filtering), Geometric $SE(3)$ UAV Control, Ackermann Kinematics & Pure-Pursuit, Potential-Field Planning
* **Computer Engineering:** Lock-Free Concurrency, Memory Hierarchy & DMA (`cudaMallocHost` / Unified Memory), Digital Logic / Computer Architecture

</details>

---

## Contributing & Community

Have an idea, found a bug, or want to use **Aegis-RT** as a template for your own robotics or CUDA project? **Please do!** Check out [CONTRIBUTING.md](CONTRIBUTING.md) or open an Issue — stars, forks, and discussions are always appreciated. Licensed under the [MIT License](LICENSE).
