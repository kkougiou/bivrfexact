test_that("REQ-012: conditional Shapley returns paired bandwidth_ratio and log_density that flag extrapolation", {
  skip_if_not_installed("ranger")
  set.seed(4212L)
  n_bg <- 200L
  x1 <- stats::rnorm(n_bg)
  x2 <- 0.85 * x1 + sqrt(1 - 0.85^2) * stats::rnorm(n_bg)
  y <- x1 - 0.5 * x2 + 0.5 * x1 * x2 + stats::rnorm(n_bg, sd = 0.2)
  bg <- data.frame(x1 = x1, x2 = x2)
  fit <- ranger::ranger(y ~ x1 + x2, data = cbind(bg, y = y),
                        num.trees = 30L, num.threads = 1L, seed = 4212L)

  qs <- data.frame(x1 = c(0, 5, 50, 1e6), x2 = c(0, 0, 0, 0))
  sh1 <- bivrf_shapley(fit, bg, newdata = qs, type = "conditional",
                       cond_method = "kde", n_threads = 1L)

  expect_true(all(c("ess", "cond_bandwidth_ratio", "cond_log_density") %in% names(sh1)))
  expect_identical(dim(sh1$cond_bandwidth_ratio), dim(sh1$ess))
  expect_identical(dim(sh1$cond_log_density), dim(sh1$ess))
  expect_identical(colnames(sh1$cond_bandwidth_ratio), colnames(sh1$ess))
  expect_identical(colnames(sh1$cond_log_density), colnames(sh1$ess))

  # Adaptive weight-concentration ESS approaches n_bg in extrapolation, while
  # cond_bandwidth_ratio grows monotonically and cond_log_density drops monotonically.
  expect_gt(sh1$ess[4L, "x1"], 199.0)
  expect_true(all(diff(sh1$cond_bandwidth_ratio[, "x1"]) > 0))
  expect_lt(sh1$cond_bandwidth_ratio[1L, "x1"], 2.0)
  expect_gt(sh1$cond_bandwidth_ratio[3L, "x1"], 50.0)
  expect_gt(sh1$cond_bandwidth_ratio[4L, "x1"], 1e5)

  expect_true(all(diff(sh1$cond_log_density[, "x1"]) < 0))
  expect_gt(sh1$cond_log_density[1L, "x1"], -5.0)
  expect_lt(sh1$cond_log_density[3L, "x1"], -100.0)
  expect_lt(sh1$cond_log_density[4L, "x1"], -1e9)

  # Efficiency unchanged
  expect_lte(max(abs(sh1$baseline + rowSums(sh1$shapley) - sh1$pred)), 1e-12)

  # Categorical present vs absent level diagnostics
  set.seed(4213L)
  d_cat <- data.frame(
    x1 = stats::rnorm(100L),
    cat = factor(sample(c("A", "B"), 100L, replace = TRUE), levels = c("A", "B", "C"))
  )
  d_cat$y <- d_cat$x1 + ifelse(d_cat$cat == "A", 1, -0.5) + stats::rnorm(100L, sd = 0.2)
  fc <- ranger::ranger(y ~ x1 + cat, data = d_cat, num.trees = 25L, num.threads = 1L,
                       respect.unordered.factors = "partition", seed = 4213L)
  q_cat <- data.frame(x1 = c(0, 0), cat = factor(c("A", "C"), levels = c("A", "B", "C")))
  sh_cat <- bivrf_shapley(fc, d_cat[, c("x1", "cat")], newdata = q_cat,
                          type = "conditional", cond_method = "kde", n_threads = 1L)
  expect_identical(unname(sh_cat$cond_bandwidth_ratio[1L, "cat"]), 0.0)
  expect_true(is.infinite(sh_cat$cond_bandwidth_ratio[2L, "cat"]) &&
                sh_cat$cond_bandwidth_ratio[2L, "cat"] > 0)
  expect_equal(unname(sh_cat$cond_log_density[1L, "cat"]),
               log(mean(d_cat$cat == "A")), tolerance = 1e-12)
  expect_true(is.infinite(sh_cat$cond_log_density[2L, "cat"]) &&
                sh_cat$cond_log_density[2L, "cat"] < 0)

  # SpatRaster parity
  if (requireNamespace("terra", quietly = TRUE)) {
    r0 <- terra::rast(nrows = 2L, ncols = 2L, xmin = 0, xmax = 2, ymin = 0, ymax = 2, crs = "EPSG:4326")
    r_q <- c(terra::setValues(r0, qs$x1), terra::setValues(r0, qs$x2))
    names(r_q) <- c("x1", "x2")
    sh_r <- bivrf_shapley(fit, bg, newdata = r_q, type = "conditional",
                          cond_method = "kde", n_threads = 1L)
    expect_equal(unname(terra::values(sh_r$cond_bandwidth_ratio)),
                 unname(sh1$cond_bandwidth_ratio), tolerance = 1e-12)
    expect_equal(unname(terra::values(sh_r$cond_log_density)),
                 unname(sh1$cond_log_density), tolerance = 1e-12)
  }

  # 1T == 2T bit-identity (CRAN-safe)
  sh2 <- bivrf_shapley(fit, bg, newdata = qs, type = "conditional",
                       cond_method = "kde", n_threads = 2L)
  expect_identical(sh1$cond_bandwidth_ratio, sh2$cond_bandwidth_ratio)
  expect_identical(sh1$cond_log_density, sh2$cond_log_density)
})

test_that("REQ-012: conditional support diagnostics are bit-identical across thread limits", {
  workers <- stress_threads(8L)
  skip_if_not_installed("ranger")
  set.seed(4212L)
  n_bg <- 200L
  x1 <- stats::rnorm(n_bg)
  x2 <- 0.85 * x1 + sqrt(1 - 0.85^2) * stats::rnorm(n_bg)
  y <- x1 - 0.5 * x2 + 0.5 * x1 * x2 + stats::rnorm(n_bg, sd = 0.2)
  bg <- data.frame(x1 = x1, x2 = x2)
  fit <- ranger::ranger(y ~ x1 + x2, data = cbind(bg, y = y),
                        num.trees = 30L, num.threads = 1L, seed = 4212L)
  qs <- data.frame(x1 = c(0, 5, 50, 1e6), x2 = c(0, 0, 0, 0))
  sh1 <- bivrf_shapley(fit, bg, newdata = qs, type = "conditional",
                       cond_method = "kde", n_threads = 1L)
  sh_parallel <- bivrf_shapley(fit, bg, newdata = qs, type = "conditional",
                       cond_method = "kde", n_threads = workers)
  expect_identical(sh1$cond_bandwidth_ratio, sh_parallel$cond_bandwidth_ratio)
  expect_identical(sh1$cond_log_density, sh_parallel$cond_log_density)
})
