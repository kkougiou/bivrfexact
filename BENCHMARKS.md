# bivrfexact 1.1.0 Benchmarks

Bivariate Random Forest Ensembles of Small Models (ESMs; Breiner et al., 2015, 2018) are fitted with `ranger` (Wright & Ziegler, 2017) or `randomForest` (Liaw & Wiener, 2002), and commonly wrapped inside `biomod2` (Thuiller et al., 2009), `ecospat` (Di Cola et al., 2017), or `flexsdm` (Velazco et al., 2022). When those fitted models are projected across large rasters and multi-scenario climate grids, native tree traversal repeats identical split lookups across millions of cells. `bivrfexact` compiles the already-fitted bivariate forests once and evaluates them deterministically in C++17 with OpenMP, leaving statistical estimation entirely with the upstream packages.

**Benchmark data and scripts**

The local example in `inst/benchmarks/benchmark_bivrfexact.R` exercises selected workloads. The underlying multi-package measurements and peak memory logs are not bundled with this package.

## Measurement Protocol & Numerical Contract

The primary benchmark tables below come from the **locked ESM-verse v2.4.0 equal-work and isolated Peak RSS benchmark suite** (Windows x86-64, C++17 / OpenMP with GCC 14.3.0, portable `-O2 -mfpmath=sse -msse2`, per-table working-buffer cap `imos_mem_mb = 64 MiB`, strict `1T` vs `1T` execution against `ranger` and `randomForest` on identical fitted bivariate forests, weights, predictors, and queries). Supporting historical regime sweeps (`bivrfexact 0.5.3` across `n_train = 240` to `10,000`, plus the `1.0.3` vs `1.0.2` internal Fenwick buffer comparison) are preserved transparently in Parts 2 to 4 so negative single-threaded large-`n_train` regimes remain visible. Model fitting is excluded from both sides on every compiled-prediction row.

Numerical parity distinguishes two separate guarantees:

- **Upstream floating-point parity (`ranger` / `randomForest`):** Across all locked v2.4.0 equal-work benchmarks, `predict_biv_rf()` and `predict_biv_esm()` match upstream `ranger` and `randomForest` to machine precision (`max |diff| <= 9.99e-16` on single-pair IMOS and Fenwick sweeps; `max |diff| <= 1.11e-16` on both 15-pair equal-forest `randomForest` workloads, Pearson `r = 1.000`). Across all nine `bivrfexact` exact-state parity cases spanning predictor scales `0.001`, `1`, and `1e6` (`ranger` probability, `randomForest` probability, and `ranger` regression with categorical features; exact-state checks), `max |diff| = 0.00e+00` with exact `NA` masks and exact `1T == 8T` bit-identity. Probability-leaf compact/tiled/Fenwick IMOS paths use fixed-point scale `2^56`, guaranteeing a **per-leaf quantisation error bound of `<= 2^-57`** plus floating-point conversion and summation rounding. Regression leaves within the guarded dynamic range (`<= 2^40`) retain exact binary mantissas.
- **Internal engine and thread bit-identity (`0.00e+00`):** Across thread counts (`1T == 8T`, `1T == 2T`) and across internal `fenwick_imos` vs `tiled_imos_lut` comparisons on identical inputs, outputs are strictly bit-identical (`max |diff| = 0.00e+00`).

`imos_mem_mb = 64` strictly caps each sequential IMOS lookup table's working buffer (`<= 64.0 MiB` per table), whereas the isolated **Peak RSS** columns in Part 1 measure full R process resident memory (including the R session, fitted forests, input matrices, and output arrays).

## Part 1. Locked v2.4.0 Equal-Work 1T Speedups & Peak RSS

Rows 1, 2 and 4 report 25 native and five peer replicates. Row 3 gives median timings for the 1-km Greece grid. Both routes predict from the same fitted trees on one thread. Model fitting, compilation and warm-up precede prediction timing. The Greece compilation took 0.055 s.

| Workload (Strict 1T vs 1T Equal Work) | Upstream Peer | Native Median | Peer Median | 1T Speedup | Peak RSS (Native / Peer) | Upstream `max abs diff` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Exact 2D IMOS (`n = 240`, 60,000 queries) | `ranger` (1T) | 10.95 ms | 6,044.44 ms | **551.81x** | 444.04 / 663.23 MB (`1.49x`) | `6.66e-16` |
| Fenwick 2D-BIT IMOS (`n = 5,000`, 60,000 queries) | `ranger` (1T) | 88.38 ms | 13,881.14 ms | **157.06x** | 450.54 / 715.77 MB (`1.59x`) | `9.99e-16` |
| Equal-forest RF ESM (Greece 1 km, 15 pairs x 500T x 3 scens, 208,032 cells) | `randomForest` (1T) | 1.52 s | 189.85 s | **124.63x** | - (compile `0.055 s`) | `1.11e-16` |
| Equal-forest RF ESM (15 pairs x 250T, 60,000 queries) | `randomForest` (1T) | 0.15 s | 9.29 s | **62.42x** | 541.12 / 457.86 MB (`0.85x`) | `1.11e-16` |

*Memory and compilation notes:* On single-pair `ranger` probability workloads (`n = 240` and `n = 5,000`), `bivrfexact` lowers full-process Peak RSS by `1.49x` to `1.59x` (incremental RSS delta `+30.71 MB` vs `+250.07 MB` at `n = 240`, and `+37.17 MB` vs `+302.53 MB` at `n = 5,000`). On the 15-pair equal-forest `randomForest` microbenchmark, holding all 15 compiled IMOS tables simultaneously uses higher Peak RSS than streaming `randomForest` (`541.12 MB` vs `457.86 MB`, ratio `0.85x`) while delivering `62.42x` single-threaded speedup (`65.2x` with `0.029 s` compile time in the standalone equal-forest run with `n = 240`, 15 pairs, 250 trees and 60,000 queries, and `124.63x` with `0.055 s` compile time across 208,032 Greece 1-km cells x 3 scenarios). For end-to-end native ESM fitting and non-RF compiled learners in the same v2.4.0 benchmark suite, see [`fastesm` Benchmarks](https://kkougiou.github.io/fastesm/BENCHMARKS.html).

## Part 2. Historical Multi-Scenario ESM Workloads (`bivrfexact 0.5.3`, Cold vs Warm & 8T)

Source: the archived ensemble projection study (archived `bivrfexact 0.5.3` baseline compiled with C++17 / OpenMP, GCC 14.3.0; `n_train = 240`, 15 pairs x 250 trees x 6 scenarios x 10,000 cells). **Cold 1T** recompiles the 15-pair bundle from scratch on every repetition (including compilation overhead); **Warm 1T** and **Warm 8T** reuse the compiled bundle across calls; all speedups are relative to single-threaded upstream `Peer 1T`.

| Workload (15 pairs x 250T x 6 scenarios x 10k cells) | Upstream Peer | Engine Used | Scope | Peer 1T Median | Cold 1T Median | Warm 1T Median | Warm 8T Median | Cold 1T Speedup (vs Peer 1T) | Warm 1T Speedup (vs Peer 1T) | Warm 8T Speedup (vs Peer 1T) | Upstream Parity & Internal Determinism |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 6-scenario `ranger` probability ESM | `ranger` 0.18.0 | `exact_imos_lut` | Equal work | 42.43 s | 0.62 s | 0.56 s | 0.48 s | 68.4x | 75.8x | 88.4x | upstream `4.44e-16`; internal `1T == 8T` (`0.00e+00`) |
| 6-scenario `randomForest` ESM (`nodesize = 10`) | `randomForest` 4.7.1.2 | `exact_imos_lut` | Equal work | 9.42 s | 0.90 s | 0.90 s | 0.81 s | 10.5x | 10.5x | 11.6x | upstream `4.44e-16`; internal `1T == 8T` (`0.00e+00`) |
| 6-scenario `randomForest` deep ESM (`nodesize = 1`) | `randomForest` 4.7.1.2 | `exact_imos_lut` | Equal work | 11.61 s | 2.47 s | 2.41 s | 2.31 s | 4.70x | 4.82x | 5.03x | upstream `4.44e-16`; internal `1T == 8T` (`0.00e+00`) |

## Part 3. Internal Engine Comparison: 2D Fenwick Sweep vs Tiled IMOS (`1.0.3` vs `1.0.2`, Matched 1T)

On large sparse numerical split grids where full 2D tables exceed `imos_mem_mb`, `bivrfexact` dispatches automatically to `fenwick_imos`: a single-pass sweep along compressed $x_1$ bins maintaining a 128-bit Binary Indexed Tree over $x_2$ intervals. All ratios below compare **`bivrfexact 1.0.3` (`fenwick_imos`) against `bivrfexact 1.0.2` (`tiled_imos_lut`) within the same matched C++17 / OpenMP (GCC 14.3.0) session** (`verify_v230_fenwick.R`, `ranger` 0.18.0, 1 thread):

| Large Sparse Numerical Workload (Matched 1T) | Splits (`x1`, `x2`) | `tiled_imos_lut` (`1.0.2`) | `fenwick_imos` (`1.0.3`) | Matched Speedup (1T) | IMOS Working Buffer (`tiled` -> `fenwick`) | Working-Buffer Ratio | Internal Agreement |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Probability forest (250T, 60,000 queries) | 10,213, 9,797 | 1.11 s | 0.03 s | **37.0x** | 65.3 MiB -> 5.5 MiB | **11.9x less** | bitwise `0.00e+00`; `1T == 2T` |
| Regression forest (500T, 208,032 queries) | 22,971, 22,592 | 9.00 s | 0.13 s | **69.2x** | 66.0 MiB -> 15.0 MiB | **4.4x less** | bitwise `0.00e+00`; `1T == 2T` |

Separately, an independent **R 4.5.3** verification run of `bivrfexact 1.0.3` (`fenwick_imos`) recorded `0.04 s` (probability, 60,000 queries) and `0.14 s` (regression, 208,032 queries) with identical IMOS working-buffer footprints (`5.5 MiB` / `15.0 MiB`) and bitwise `0.00e+00` agreement (`1T == 2T` and against the stored reference predictions); no cross-session speedup ratios are formed across separate verification runs.

## Part 4. Training-Size Regime Decomposition & Explicit Negative Regimes (`bivrfexact 0.5.3`; `n_train = 240` to `10,000`)

Source: the archived training-size sweep (archived `bivrfexact 0.5.3` regime sweep compiled with C++17 / OpenMP, GCC 14.3.0, predating the v1.0.3/v2.4.0 `fenwick_imos` sweep). Each primary row evaluates a single warm 250-tree bivariate forest across 60,000 continuous queries (`imos_mem_mb = 64 MiB` per-table cap, medians of 5 replicates after warmup; internal `1T == 8T` bit-identical `0.00e+00` on all 13 rows). Note that `Auto 8T Speedup` compares 8-threaded `bivrfexact` against single-threaded `Peer 1T`, whereas `Auto 1T Speedup` compares equal single-threaded execution (`1T` vs `1T`). The final row explicitly probes a correlated 32-tree regression workload (`20,000` queries, `n_train = 2,000`) where single-threaded `tiled_imos_lut` takes longer than native `randomForest` tree traversal.

| `n_train` | Model (1 pair; 60k queries unless noted) | Splits (`x1`, `x2`) | Engine Used | IMOS Working Buffer | Peer 1T | Compiled Direct 1T | Auto 1T | Auto 8T | Auto 1T Speedup (vs Peer 1T) | Auto 8T Speedup (vs Peer 1T) | Upstream `max abs diff` |
| ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 240 | `ranger` probability (250T) | 844, 866 | `exact_imos_lut` | 16.8 MiB | 2.76 s | 0.81 s | 0.03 s | 0.03 s | **92.0x** | **92.0x** | 8.88e-16 |
| 240 | `randomForest` (`nodesize = 10`, 250T) | 709, 754 | `exact_imos_lut` | 12.3 MiB | 0.61 s | 0.75 s | 0.06 s | 0.06 s | **10.2x** | **10.2x** | 0.00e+00 |
| 240 | `randomForest` (`nodesize = 1`, 250T) | 1,182, 1,261 | `exact_imos_lut` | 34.2 MiB | 0.75 s | 0.93 s | 0.14 s | 0.14 s | **5.36x** | **5.36x** | 0.00e+00 |
| 1,000 | `ranger` probability (250T) | 3,791, 3,940 | `tiled_imos_lut` | 64.0 MiB | 3.50 s | 1.25 s | 1.15 s | 0.20 s | **3.04x** | **17.5x** | 6.66e-16 |
| 1,000 | `randomForest` (`nodesize = 10`, 250T) | 3,245, 3,331 | `tiled_imos_lut` | 64.0 MiB | 0.91 s | 1.19 s | 1.07 s | 0.20 s | *0.85x* | **4.55x** | 0.00e+00 |
| 1,000 | `randomForest` (`nodesize = 1`, 250T) | 5,279, 5,416 | `tiled_imos_lut` | 64.0 MiB | 1.06 s | 1.34 s | 1.60 s | 0.26 s | *0.66x* | **4.08x** | 0.00e+00 |
| 5,000 | `ranger` probability (250T) | 21,858, 22,085 | `tiled_imos_lut` | 63.9 MiB | 5.27 s | 1.86 s | 2.67 s | 0.44 s | **1.97x** | **12.0x** | 5.55e-16 |
| 5,000 | `randomForest` (`nodesize = 10`, 250T) | 18,336, 18,868 | `tiled_imos_lut` | 64.0 MiB | 1.34 s | 1.79 s | 2.58 s | 0.40 s | *0.52x* | **3.35x** | 0.00e+00 |
| 5,000 | `randomForest` (`nodesize = 1`, 250T) | 29,757, 29,910 | `tiled_imos_lut` | 45.3 MiB | 1.53 s | 2.01 s | 4.17 s | 0.59 s | *0.37x* | **2.59x** | 0.00e+00 |
| 10,000 | `ranger` probability (250T) | 45,222, 45,298 | `tiled_imos_lut` | 15.4 MiB | 6.73 s | 2.22 s | 6.33 s | 0.91 s | **1.06x** | **7.40x** | 5.55e-16 |
| 10,000 | `randomForest` (`nodesize = 10`, 250T) | 39,016, 38,958 | `tiled_imos_lut` | 21.6 MiB | 1.65 s | 2.11 s | 4.47 s | 0.54 s | *0.37x* | **3.06x** | 0.00e+00 |
| 10,000 | `randomForest` (`nodesize = 1`, 250T) | 61,808, 61,977 | `tiled_imos_lut` | 10.8 MiB | 1.85 s | 2.46 s | 9.44 s | 1.32 s | *0.20x* | **1.40x** | 0.00e+00 |
| 2,000 | `randomForest` reg (32T, 20k corr. queries) | 6,397, 6,550 | `tiled_imos_lut` | 63.9 MiB | 0.06 s | 0.07 s | 0.13 s | 0.05 s | *0.46x* | **1.20x** | 8.88e-16 |

### Practical Regime Guidance (Including Negative Speed Regimes)

1. **Small-sample ESM calibration tables (`n_train <= 500` total presence + pseudo-absence rows, e.g., 10 to 50 rare-species occurrences paired with 100 to 450 pseudo-absences, multi-scenario projection):** `exact_imos_lut` fits well below the `64 MiB` per-table cap in the example with `n = 240`. This particular fit gave `551.81x` equal-thread (`1T`) speedup against `ranger` (`60,000` queries, `444.04 MB` vs `663.23 MB` Peak RSS). Separate runs gave `62.42x` to `124.63x` on 15-pair equal-forest `randomForest` ESMs (`max |diff| <= 6.66e-16`).
2. **Large sparse numerical batches (`n_train = 5,000`, `>= 32,768` queries):** `fenwick_imos` eliminates cold tiles completely and delivers `157.06x` equal-thread (`1T`) speedup against `ranger` (`450.54 MB` vs `715.77 MB` Peak RSS, `max |diff| = 9.99e-16`), and `37.0x` to `69.2x` speedup over legacy `tiled_imos_lut` while cutting peak IMOS working buffers by `4.4x` to `11.9x` (`0.00e+00` internal bitwise parity).
3. **`ranger` at large `n_train` (`1,000` to `10,000`):** Even under legacy `tiled_imos_lut`, compiled `direct` (`1.25 s` to `2.22 s`) and `auto` 1T (`1.06x` to `3.04x`) already outpace single-threaded `ranger` (`3.50 s` to `6.73 s`), and multi-threaded `auto` 8T reaches `7.40x` to `17.5x` relative to `ranger` 1T.
4. **`randomForest` at large `n_train` (`>= 1,000`) on single-threaded one-shot calls:** Native `stats::predict()` on `randomForest` (e.g., `1.06 s` at `n_train = 1,000, nodesize = 1`) runs faster than both single-threaded `tiled_imos_lut` (`1.60 s`; `0.20x` to `0.85x` at 1T) and single-threaded compiled `direct` (`1.34 s`). On large-`n_train` `randomForest` workloads, either use native `stats::predict()` for single-threaded one-shot scoring or enable OpenMP multi-threading (`n_threads = 8`, reaching `1.20x` to `4.55x` relative to single-threaded `randomForest`).
5. **Memory bound:** `imos_mem_mb` strictly bounds each sequential IMOS working buffer (`<= 64.0 MiB` on every row above), not total R process Peak RSS.

## Running the local benchmark example

```r
source(system.file("benchmarks/benchmark_bivrfexact.R",
                   package = "bivrfexact"))
bench_results  <- run_bivrfexact_benchmark()
regime_results <- run_bivrfexact_regime_benchmark()
```

All statistical estimators belong to their upstream packages (`ranger`, `randomForest`, `biomod2`, `ecospat`, `flexsdm`); anyone using `bivrfexact` in publications should cite those upstream packages alongside the primary methodological papers listed in the [full reference list](REFERENCES.md).
