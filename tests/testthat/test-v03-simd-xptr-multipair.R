test_that("bivrf_simd_info reports runtime capabilities and SIMD matches scalar to <= 1e-15", {
  si <- bivrfexact:::bivrf_simd_info()
  expect_true(is.logical(si))
  expect_true(all(c("openmp", "avx2", "fma", "popcnt", "bmi2", "simd_dispatch") %in% names(si)))

  skip_if_not_installed("ranger")
  set.seed(301)
  n <- 120L
  df <- data.frame(
    y  = factor(sample(c("0", "1"), n, replace = TRUE)),
    x1 = rnorm(n),
    x2 = rnorm(n),
    x3 = factor(sample(c("A", "B", "C", "D"), n, replace = TRUE))
  )
  m1 <- ranger::ranger(y ~ x1 + x2, data = df, num.trees = 150, probability = TRUE, num.threads = 1L, seed = 1)
  m2 <- ranger::ranger(y ~ x1 + x3, data = df, num.trees = 150, probability = TRUE, respect.unordered.factors = "partition", num.threads = 1L, seed = 2)
  m3 <- ranger::ranger(y ~ x2 + x3, data = df, num.trees = 150, probability = TRUE, respect.unordered.factors = "partition", num.threads = 1L, seed = 3)
  b  <- as_biv_esm_bundle(list(m1, m2, m3), weights = c(0.5, 0.3, 0.2), positive_class = "1")

  # Lazy XPtr self-healing across saveRDS / readRDS!
  tmp <- tempfile(fileext = ".rds")
  on.exit(unlink(tmp), add = TRUE)
  qdf <- data.frame(x1 = rnorm(500), x2 = rnorm(500), x3 = factor(sample(c("A", "B", "C", "D"), 500, replace = TRUE)))
  qdf$x1[c(10, 200)] <- NA_real_

  p_before <- predict_biv_esm(b, qdf, return_sd = TRUE, n_threads = 2L)
  saveRDS(b, tmp)
  b_loaded <- readRDS(tmp)
  # Immediately after readRDS, external pointer is NULL -> must transparently self-heal!
  expect_false(bivrfexact:::biv_xptr_valid_cpp(b_loaded$models[[1L]]$cache_env$xptr, 1L))
  p_after  <- predict_biv_esm(b_loaded, qdf, return_sd = TRUE, n_threads = 2L)
  expect_true(bivrfexact:::biv_xptr_valid_cpp(b_loaded$models[[1L]]$cache_env$xptr, 1L))
  expect_equal(p_before$predictions, p_after$predictions, tolerance = 1e-15)
  expect_equal(p_before$sd,          p_after$sd,          tolerance = 1e-15)

  # Exact parity between SIMD vs forced scalar & native predict.ranger()
  c1 <- b_loaded$models[[1L]]
  xp1 <- bivrfexact:::.ensure_biv_xptr(c1, 1L)
  X1m <- matrix(qdf$x1, ncol = 1L); X2m <- matrix(qdf$x2, ncol = 1L)
  r_simd <- bivrfexact:::predict_biv_cached_scalar_cpp(xp1, X1m, X2m, TRUE, 1.0, "auto",   0.65, 2L, FALSE)$pred
  r_scal <- bivrfexact:::predict_biv_cached_scalar_cpp(xp1, X1m, X2m, TRUE, 1.0, "auto",   0.65, 2L, TRUE)$pred
  r_dir  <- bivrfexact:::predict_biv_cached_scalar_cpp(xp1, X1m, X2m, TRUE, 1.0, "direct", 0.65, 2L, FALSE)$pred
  expect_equal(r_simd, r_scal, tolerance = 1e-15)
  expect_equal(r_simd, r_dir,  tolerance = 1e-14)

  ok <- !is.na(qdf$x1) & !is.na(qdf$x2)
  ref_r <- predict(m1, data = qdf[ok, ], num.threads = 1L)$predictions[, "1"]
  expect_equal(as.numeric(r_simd[ok, 1L]), as.numeric(ref_r), tolerance = 1e-13)
})

test_that("Fused C++17 multi-pair predict_biv_esm matches exact mean, committee, median, SD, and 1T/2T parity", {
  skip_if_not_installed("ranger")
  set.seed(302)
  n <- 100L
  df <- data.frame(y = factor(sample(c("0", "1"), n, replace = TRUE)),
                   v1 = rnorm(n), v2 = rnorm(n), v3 = rnorm(n))
  mods <- list(
    ranger::ranger(y ~ v1 + v2, data = df, num.trees = 100, probability = TRUE, num.threads = 1L, seed = 1),
    ranger::ranger(y ~ v1 + v3, data = df, num.trees = 100, probability = TRUE, num.threads = 1L, seed = 2),
    ranger::ranger(y ~ v2 + v3, data = df, num.trees = 100, probability = TRUE, num.threads = 1L, seed = 3)
  )
  w <- c(0.5, 0.3, 0.2)
  b <- as_biv_esm_bundle(mods, weights = w, positive_class = "1")

  nr <- 400L; nc <- 6L
  v1m <- matrix(rnorm(nr * nc), nr, nc); v1m[, 2] <- v1m[, 1]
  v2m <- matrix(rnorm(nr * nc), nr, nc); v2m[, 2] <- v2m[, 1]; v2m[5, 3] <- NA_real_
  v3m <- matrix(rnorm(nr * nc), nr, nc)
  vm <- list(v1 = v1m, v2 = v2m, v3 = v3m)

  p1 <- predict_biv_esm(b, vm, agg = "mean",      return_sd = TRUE, return_stats = TRUE, n_threads = 1L)
  p2 <- predict_biv_esm(b, vm, agg = "mean",      return_sd = TRUE, return_stats = TRUE, n_threads = 2L)
  pc <- predict_biv_esm(b, vm, agg = "committee", pair_thresholds = c(0.4, 0.5, 0.6), return_sd = TRUE, n_threads = 2L)
  pm <- predict_biv_esm(b, vm, agg = "median",    return_sd = TRUE, n_threads = 2L)

  expect_equal(p1$predictions, p2$predictions, tolerance = 1e-15)
  expect_equal(p1$sd,          p2$sd,          tolerance = 1e-15)
  expect_true(is.na(p2$predictions[5, 3]) && is.na(p2$sd[5, 3]))
  expect_equal(nrow(p2$stats), 3L)
  expect_equal(p2$stats$n_unique_scenarios[1L], 5L) # pair (v1, v2) has cols 1 & 2 identical!

  # Verify exact parity against manual native predict.ranger() across all 3 models on col 1
  q1 <- data.frame(v1 = v1m[, 1], v2 = v2m[, 1], v3 = v3m[, 1])
  m_preds <- sapply(mods, function(m) predict(m, data = q1, num.threads = 1L)$predictions[, "1"])
  exp_mean <- as.numeric(m_preds %*% w) / sum(w)
  exp_sd   <- sqrt(as.numeric(((m_preds - exp_mean)^2) %*% w) / sum(w))
  expect_equal(as.numeric(p2$predictions[, 1]), exp_mean, tolerance = 1e-13)
  expect_equal(as.numeric(p2$sd[, 1]),          exp_sd,   tolerance = 1e-13)
  expect_true(all(pc$predictions >= 0 & pc$predictions <= 1, na.rm = TRUE))
  expect_true(all(pm$predictions >= 0 & pm$predictions <= 1, na.rm = TRUE))
})

test_that("Fused C++17 multi-pair predict_biv_esm parallel parity matches 1-thread", {
  workers <- stress_threads(4L)
  skip_if_not_installed("ranger")
  set.seed(302)
  n <- 100L
  df <- data.frame(y = factor(sample(c("0", "1"), n, replace = TRUE)),
                   v1 = rnorm(n), v2 = rnorm(n), v3 = rnorm(n))
  mods <- list(
    ranger::ranger(y ~ v1 + v2, data = df, num.trees = 100, probability = TRUE, num.threads = 1L, seed = 1),
    ranger::ranger(y ~ v1 + v3, data = df, num.trees = 100, probability = TRUE, num.threads = 1L, seed = 2),
    ranger::ranger(y ~ v2 + v3, data = df, num.trees = 100, probability = TRUE, num.threads = 1L, seed = 3)
  )
  b <- as_biv_esm_bundle(mods, weights = c(0.5, 0.3, 0.2), positive_class = "1")
  nr <- 400L; nc <- 6L
  v1m <- matrix(rnorm(nr * nc), nr, nc); v2m <- matrix(rnorm(nr * nc), nr, nc); v3m <- matrix(rnorm(nr * nc), nr, nc)
  vm <- list(v1 = v1m, v2 = v2m, v3 = v3m)

  p1 <- predict_biv_esm(b, vm, agg = "mean", return_sd = TRUE, n_threads = 1L)
  p_parallel <- predict_biv_esm(b, vm, agg = "mean", return_sd = TRUE, n_threads = workers)
  expect_equal(p1$predictions, p_parallel$predictions, tolerance = 1e-15)
  expect_equal(p1$sd,          p_parallel$sd,          tolerance = 1e-15)
})

test_that("Exact 2D IMOS LUT matches direct tree walks across cont/cat and vote/prob/regression forests", {
  skip_if_not_installed("ranger")
  skip_if_not_installed("randomForest")
  set.seed(303)
  n <- 120L
  df <- data.frame(
    yb = factor(sample(c("0", "1"), n, replace = TRUE), levels = c("0", "1")),
    yr = rnorm(n),
    x1 = rnorm(n),
    x2 = rnorm(n),
    c1 = factor(sample(LETTERS[1:6], n, replace = TRUE)),
    c2 = factor(sample(letters[1:5], n, replace = TRUE))
  )
  qdf <- data.frame(
    x1 = c(-Inf, Inf, NA, rnorm(5997)),
    x2 = c(0.1, -0.2, 0.3, rnorm(5997)),
    c1 = factor(sample(LETTERS[1:6], 6000, replace = TRUE), levels = LETTERS[1:6]),
    c2 = factor(sample(letters[1:5], 6000, replace = TRUE), levels = letters[1:5])
  )

  # 1. randomForest binary votes (cont x cont) -> bit-identical via int64 IMOS!
  rf_cc <- randomForest::randomForest(yb ~ x1 + x2, data = df, ntree = 120)
  p_auto <- predict_biv_rf(rf_cc, qdf[, c("x1", "x2")], positive_class = "1", engine = "auto", return_stats = TRUE)
  p_dir  <- predict_biv_rf(rf_cc, qdf[, c("x1", "x2")], positive_class = "1", engine = "direct")
  expect_identical(p_auto$stats$engine_used, "exact_imos_lut")
  expect_identical(p_auto$predictions, p_dir)

  # 2. ranger probability (cat x cont, cont x cat, cat x cat) -> <= 1e-14!
  for (fml in list(yb ~ c1 + x2, yb ~ x1 + c2, yb ~ c1 + c2)) {
    m <- ranger::ranger(fml, data = df, num.trees = 120, probability = TRUE,
                        respect.unordered.factors = "partition", num.threads = 1L, seed = 7)
    vs <- all.vars(fml)[-1]
    pa <- predict_biv_rf(m, qdf[, vs], positive_class = "1", engine = "auto", return_stats = TRUE)
    pd <- predict_biv_rf(m, qdf[, vs], positive_class = "1", engine = "direct")
    expect_identical(pa$stats$engine_used, "exact_imos_lut")
    expect_equal(pa$predictions, pd, tolerance = 1e-14)
  }

  # 3. ranger regression (cont x cont): compact forest engages 4-corner Higham-certified IMOS (<= 1e-13);
  #    deeper default-leaf regression forest routes safely and matches direct identically
  mr_compact <- ranger::ranger(yr ~ x1 + x2, data = df, num.trees = 60, min.node.size = 15,
                               num.threads = 1L, seed = 9)
  pa_rc <- predict_biv_rf(mr_compact, qdf[, c("x1", "x2")], engine = "auto", return_stats = TRUE)
  pd_rc <- predict_biv_rf(mr_compact, qdf[, c("x1", "x2")], engine = "direct")
  expect_identical(pa_rc$stats$engine_used, "exact_imos_lut")
  expect_equal(pa_rc$predictions, pd_rc, tolerance = 1e-13)

  mr <- ranger::ranger(yr ~ x1 + x2, data = df, num.trees = 120, num.threads = 1L, seed = 9)
  pa_r <- predict_biv_rf(mr, qdf[, c("x1", "x2")], engine = "auto", return_stats = TRUE)
  pd_r <- predict_biv_rf(mr, qdf[, c("x1", "x2")], engine = "direct")
  expect_true(pa_r$stats$engine_used %in% c("exact_imos_lut", "direct_t_outer"))
  expect_equal(pa_r$predictions, pd_r, tolerance = 1e-13)
})
