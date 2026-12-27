test_that("bivrfexact v0.2.0 supports exact between-pair SD, committee averaging, weighted median, response curves, and bundle I/O", {
  skip_if_not_installed("ranger")
  set.seed(801)
  n <- 120L
  df <- data.frame(
    x1 = rnorm(n),
    x2 = rnorm(n),
    x3 = rnorm(n),
    cat = factor(sample(c("a", "b", "c"), n, replace = TRUE))
  )
  y <- factor(rbinom(n, 1L, 1 / (1 + exp(-(1.4 * df$x1 - 1.2 * df$x2)))), levels = c(0L, 1L))
  df$y <- y

  pairs <- utils::combn(c("x1", "x2", "x3", "cat"), 2L, simplify = FALSE)
  mods <- lapply(seq_along(pairs), function(i) {
    pv <- pairs[[i]]
    ranger::ranger(dependent.variable.name = "y", data = df[, c(pv, "y")],
                   num.trees = 80L, probability = TRUE,
                   respect.unordered.factors = "partition", num.threads = 1L, seed = 80 + i)
  })
  wts <- c(0.9, 0.4, 0.5, 0.6, 0.3, 0.2)
  bun <- as_biv_esm_bundle(mods, weights = wts, vars = c("x1", "x2", "x3", "cat"), positive_class = "1")

  # Reference per-pair predictions on 50 query points across 3 scenarios
  nq <- 50L
  vmats <- list(
    x1  = cbind(S1 = rnorm(nq), S2 = rnorm(nq) + 1, S3 = rnorm(nq)),
    x2  = cbind(S1 = rnorm(nq), S2 = rnorm(nq),     S3 = rnorm(nq) - 1),
    x3  = cbind(S1 = rnorm(nq), S2 = rnorm(nq),     S3 = rnorm(nq)),
    cat = matrix(sample(c("a", "b", "c"), nq * 3L, replace = TRUE), nrow = nq, ncol = 3L,
                 dimnames = list(NULL, c("S1", "S2", "S3")))
  )
  # Exact reference matrix [nq * 3 x 6]
  pair_mat <- matrix(NA_real_, nrow = nq * 3L, ncol = length(mods))
  for (i in seq_along(mods)) {
    pv <- pairs[[i]]
    pr_i <- predict_biv_rf(bun$models[[i]], vmats[[pv[1L]]], vmats[[pv[2L]]], positive_class = "1")
    pair_mat[, i] <- as.numeric(pr_i)
  }
  w_norm <- wts / sum(wts)
  ref_mean <- matrix(as.numeric(pair_mat %*% w_norm), nrow = nq, ncol = 3L)
  ref_sd   <- matrix(sqrt(rowSums(sweep((pair_mat - as.numeric(ref_mean))^2, 2L, w_norm, "*"))), nrow = nq, ncol = 3L)
  ref_comm <- matrix(as.numeric((pair_mat >= 0.5) %*% w_norm), nrow = nq, ncol = 3L)

  # 1. Exact weighted mean + streaming Welford SD (1T & 2T)
  r_m <- predict_biv_esm(bun, vmats, agg = "mean", return_sd = TRUE, n_threads = 2L)
  expect_lt(max(abs(r_m$predictions - ref_mean)), 1e-13)
  expect_lt(max(abs(r_m$sd - ref_sd)), 1e-13)

  # 2. Exact committee averaging
  r_c <- predict_biv_esm(bun, vmats, agg = "committee", pair_thresholds = 0.5, return_sd = TRUE, n_threads = 2L)
  expect_lt(max(abs(r_c$predictions - ref_comm)), 1e-13)

  # 3. Exact weighted median
  r_med <- predict_biv_esm(bun, vmats, agg = "median", return_sd = TRUE, n_threads = 2L)
  expect_equal(dim(r_med$predictions), c(nq, 3L))
  expect_lt(max(abs(r_med$sd - ref_sd)), 1e-13)
  expect_true(all(r_med$predictions >= apply(pair_mat, 1L, min) - 1e-12))
  expect_true(all(r_med$predictions <= apply(pair_mat, 1L, max) + 1e-12))

  # 4. 1D & 2D exact response curves (median strip and Friedman PDP)
  rc_1d <- bivrf_response_curve(bun, df, vars = c("x1", "cat"), n_grid = 20L, fixed_method = "median")
  expect_true(all(c("x1", "cat") %in% rc_1d$variable))
  expect_true(all(is.finite(rc_1d$pred) & is.finite(rc_1d$sd)))

  rc_pdp <- bivrf_response_curve(bun, df, vars = "x1", n_grid = 15L, fixed_method = "pdp", pdp_sample_n = 30L)
  expect_equal(nrow(rc_pdp), 15L)

  rc_2d <- bivrf_response_curve(bun, df, vars = c("x1", "x2"), type = "2d", n_grid = 10L)
  expect_equal(nrow(rc_2d), 100L)

  # 5. Compact bundle save/read round-trip
  tf <- tempfile(fileext = ".rds")
  on.exit(unlink(tf), add = TRUE)
  save_biv_bundle(bun, tf, metadata = list(taxon = "Test_sp"))
  bun2 <- read_biv_bundle(tf)
  expect_s3_class(bun2, "biv_esm_bundle")
  expect_identical(attr(bun2, "archive_meta")$metadata$taxon, "Test_sp")
  expect_identical(predict_biv_esm(bun2, vmats), predict_biv_esm(bun, vmats))
})
