# bivrfexact <img src="man/figures/logo.png" align="right" height="138" alt="bivrfexact hex logo" />

**Website:** [kkougiou.github.io/bivrfexact](https://kkougiou.github.io/bivrfexact/) · [Get started](https://kkougiou.github.io/bivrfexact/articles/bivrfexact.html) · [Reference](https://kkougiou.github.io/bivrfexact/reference/index.html) · [Benchmarks](https://kkougiou.github.io/bivrfexact/BENCHMARKS.html) · [ESM-verse Hub](https://kkougiou.github.io/esmverse/)

`bivrfexact` compiles fitted two-variable Random Forests into exact C++17 / OpenMP lookup structures for fast multi-scenario raster and table projection, without altering model fitting in upstream packages. It works directly with forests trained in `ranger`, `randomForest`, `flexsdm`, `biomod2`, and `ecospat`, and also computes exact bivariate Shapley values, 1D/2D Accumulated Local Effects (ALE), and response surfaces.

## Key Capabilities

- **Drop-in compilation:** accepts fitted bivariate forests from `ranger` and `randomForest` (`compile_biv_rf()`), weighted ensembles (`as_biv_esm_bundle()`), and saved `biomod2` / `ecospat` ESM archives (`as_biv_esm_bundle_biomod()`).
- **Exact multi-scenario projection:** evaluates numeric tables and `terra::SpatRaster` objects (`predict_biv_rf()`, `predict_biv_esm_raster()`) with floating-point agreement to the original fitted trees.
- **Explainability & archiving:** computes closed-form interventional Shapley values and interactions (`bivrf_shapley()`), weighted ALE (`bivrf_ale()`), response surfaces (`bivrf_response_curve()`), and portable bundle archives (`save_biv_bundle()`).

## Workflow Architecture

<a href="https://kkougiou.github.io/bivrfexact/reference/figures/bivrfexact_architecture.svg" target="_blank" rel="noopener" title="Open full-resolution vector schematic in a new tab">
<img src="man/figures/bivrfexact_architecture.svg" class="esm-hero-diagram" alt="Six-stage workflow architecture of bivrfexact 1.1.0 showing upstream model import, exact 2D split-grid compilation, 2D IMOS and Fenwick sweep lookup, multi-scenario projection, interventional and conditional Shapley plus ALE explainability, and portable bundle archiving" width="100%" />
</a>

## Installation

Install from R-universe (**R >= 4.4.0**; pre-built binaries avoid local compilation):

```r
install.packages("bivrfexact", repos = c(
  "https://kkougiou.r-universe.dev", "https://cloud.r-project.org"
))
```

<details>
<summary>Alternative installation (GitHub source, platform tools, and release archives)</summary>

**GitHub source (once public):**

```r
install.packages("remotes", repos = "https://cloud.r-project.org")
remotes::install_github(
  "kkougiou/bivrfexact@main",
  repos = "https://cloud.r-project.org",
  upgrade = "never"
)
```

**Source-build tools:** Windows requires Rtools matching your R version; macOS requires Xcode Command Line Tools and matching GNU Fortran (`gfortran`); Linux requires R development headers, `make`, a C++17 compiler, and Fortran (plus GDAL, GEOS, PROJ, and UDUNITS libraries for spatial dependencies).

**Archived release tarball (`bivrfexact 1.1.0`):** Download the `R CMD build` source archive from the [GitHub releases](https://github.com/kkougiou/bivrfexact/releases) or Zenodo record, verify its checksum, install CRAN prerequisites first, and install locally:

```r
install.packages("Rcpp", repos = "https://cloud.r-project.org")
install.packages("path/to/bivrfexact_1.1.0.tar.gz", repos = NULL, type = "source")
```

**Experimental functions:** `bivrf_fit_exact()` and `bivrfexact_predict_batch()` are experimental and their interfaces may evolve.

</details>

## Minimal Example

Fit a bivariate probability forest with `ranger`, compile it once, and predict across a 100 x 100 climate grid (requires `ranger`: `install.packages("ranger", repos = "https://cloud.r-project.org")`):

```r
library(bivrfexact)
library(ranger)

set.seed(13)
train <- data.frame(
  temp = runif(200, 8, 22),
  rain = runif(200, 350, 1200)
)
eta <- -0.45 * (train$temp - 14.5) + 0.0045 * (train$rain - 750)
train$present <- factor(rbinom(200, 1L, plogis(eta)), c("0", "1"))

forest <- ranger(
  present ~ temp + rain, data = train,
  probability = TRUE, num.trees = 120,
  num.threads = 1, seed = 13
)
compiled <- compile_biv_rf(forest)

grid <- expand.grid(
  temp = seq(8, 22, length.out = 100),
  rain = seq(350, 1200, length.out = 100)
)
grid$prob <- predict_biv_rf(
  compiled, newdata = grid,
  positive_class = "1", n_threads = 1L
)
range(grid$prob)
```

## Ecosystem & Benchmarks

`bivrfexact` complements and builds directly upon `ranger`, `randomForest`, `flexsdm`, `biomod2`, `ecospat`, and `terra`, and is not intended to replace them. Use `ranger` or `randomForest` directly for multivariate (`p > 2`) forests, survival/quantile models, or out-of-bag training diagnostics, and use `ecospat`, `biomod2`, or `flexsdm` directly whenever their native projection workflows meet your study's needs.

Reproducible runtime, memory, and numerical agreement comparisons (including regimes where native `randomForest` prediction is faster) are documented in [BENCHMARKS.md](BENCHMARKS.md). Full software acknowledgements and methodological citations are listed in [REFERENCES.md](REFERENCES.md) and can be generated directly from fitted objects via `esmverse::esmverse_cite()`.

## Documentation

- [Package website](https://kkougiou.github.io/bivrfexact/) · [Get started](https://kkougiou.github.io/bivrfexact/articles/bivrfexact.html)
- [1. Interoperability with ranger, randomForest, flexsdm, biomod2, ecospat, and disdat](https://kkougiou.github.io/bivrfexact/articles/01-interop-sdm-ecosystems.html)
- [2. Exact Shapley, ALE, response surfaces, and 2D IMOS theory](https://kkougiou.github.io/bivrfexact/articles/02-shapley-ale-and-exactness.html)
- [Function Reference](https://kkougiou.github.io/bivrfexact/reference/index.html) · [Changelog](https://kkougiou.github.io/bivrfexact/news/index.html) · [Benchmarks](https://kkougiou.github.io/bivrfexact/BENCHMARKS.html) · [References](REFERENCES.md)

## Data Attribution & Licence

Example Crete topography loaded via `esmverse::crete_load_env()` uses modified Copernicus data (species occurrences and climate grids in Crete tutorials are simulated teaching datasets; empirical verification in Article 1 uses open records from `disdat`).

produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-90.

GPL-3 covers the package code. The Copernicus licence governs the elevation data and their derivatives. If you grant others the right to distribute the original or modified data or communicate them to the public, you must bind them to Article 6(a)–(d), including the applicable source and liability notices and the prohibition on implying official endorsement.

Licensed under **GNU GPL v3.0 only** (`GPL-3` / SPDX `GPL-3.0-only`). See `inst/COPYRIGHTS` for third-party notices.
