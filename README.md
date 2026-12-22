# gpu-hrtf
A GPU-accelerated HRTF/HRIR simulator written in Rust + Vulkan compute shaders. Intended as a high-performance replacement for [Mesh2HRTF](https://www.mesh2hrtf.org) with practical simulation times and low memory usage with optional surface caching for much faster repeated simulation.

Heavily clanker generated code. Accuracy verified with the extended SONICOM databases Mesh2HRTF simulations.

## Performance Benchmarks

Measured with a Radeon 8060S on Linux.

### Full Simulation Benchmarks (on 42w SOC power limit)

| Case | Mesh Size | Frequencies | Eval Points | Runtime | Per-Freq | Peak VRAM | Peak RAM (RSS) |
|---|---|---|---|---|---|---|---|
| SONICOM P0001 (both ears) | 38,978 L / 39,076 R tris | 160 (150-24,000 Hz) | 793 @ 1.5 m | 166.0 s | 1,037 ms | 230.8 MiB | 160.1 MiB |
| CHEDAR 0001 (head + torso, 1 ear) | 110,660 tris | 160 (100-16,000 Hz) | 2,522 @ 1.0 m | 253.7 s | 1,586 ms | 766.7 MiB | 387.1 MiB |

### Comparison vs. Mesh2HRTF

On SONICOM P0001 (~39k triangles/ear, 160 frequencies, both ears), NumCalc uses 9.8 GiB RAM per running instance while gpu-hrtf uses 392 MiB combined VRAM+RAM per instance. Simulation on gpu-hrtf is:

- 320x-640x faster compared to a single instance of NumCalc
- 100x faster compared to 3-4 NumCalc workers fitting on 16-32 GiB RAM
- 20-27x faster compared to 16 NumCalc workers using >80 GiB RAM

### Multi-Distance & Surface-Cache Scaling

Because the BEM surface pressure depends only on the mesh, ear source, and frequency, field evaluation at arbitrary radii is almost free. On the tested SONICOM subject assembly and GMRES solve took 99.3% of runtime while evaluation for 5 distances took 0.7%. Re-evaluating from cached surfaces gives a 75-100x speedup at the cost of storage. 

The cached subject took 96 MiB of space for both ears. Numerical difference compared to a fresh full solve is 0.000001 dB with RMS 0.000035 dB max.

## Accuracy

| Reference | Evaluation Band | ERB-Smoothed SD | Raw SD | Broadband ILD MAE | ITD MAE |
|---|---|---|---|---|---|
| SONICOM P0001 at 1.5 m | 200-16,000 Hz | 0.02 dB (0.01 dB DTF) | 0.03 dB | 0.00 dB | 0.2 µs |
| CHEDAR 0001 1 m | 200-15,000 Hz | 0.19 dB (0.17 dB 200-12k) | 0.47 dB | 0.04 dB | 17.5-18.6 µs (median 10-12 µs) |
