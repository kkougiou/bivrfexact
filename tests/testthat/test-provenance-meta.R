test_that("esmverse_meta provenance envelope is attached across core bivrfexact outputs", {
  skip_if_not_installed("ranger")
  set.seed(4011L)
  df <- data.frame(
    x1 = rnorm(60),
    x2 = rnorm(60),
    x3 = rnorm(60)
  )
  df$y <- df$x1 * 0.8 - df$x2 * 0.5 + 0.3 * df$x1 * df$x2
  m1 <- ranger::ranger(y ~ x1 + x2, data = df, num.trees = 12L, num.threads = 1L, seed = 4011L)
  m2 <- ranger::ranger(y ~ x1 + x3, data = df, num.trees = 12L, num.threads = 1L, seed = 4012L)
  bun <- as_biv_esm_bundle(list(m1, m2), weights = c(0.6, 0.4))

  req_keys <- c(
    "schema", "package", "pkg_version", "r_version", "platform",
    "engine_used", "split_grid_dims", "n_threads", "seed",
    "imos_mem_mb", "parity_ref", "timestamp_utc"
  )

  check_meta <- function(obj, fn_label) {
    meta <- attr(obj, "esmverse_meta")
    expect_true(is.list(meta), info = fn_label)
    expect_true(all(req_keys %in% names(meta)), info = fn_label)
    expect_identical(meta$schema, "esmverse_meta_v1")
    expect_identical(meta$package, "bivrfexact")
    expect_identical(meta$pkg_version, as.character(utils::packageVersion("bivrfexact")))
    expect_identical(meta$r_version, as.character(getRversion()))
    expect_true(is.character(meta$timestamp_utc) && nzchar(meta$timestamp_utc))
    expect_true(grepl("ranger", meta$parity_ref, fixed = TRUE))
  }

  # Raw numeric prediction return stays clean (no extra attribute breaking vector parity)
  p_vec <- predict_biv_rf(m1, newdata = df[, c("x1", "x2")], return_stats = FALSE)
  expect_null(attr(p_vec, "esmverse_meta"))

  # Structured returns carry full provenance envelope
  p_stats <- predict_biv_rf(m1, newdata = df[, c("x1", "x2")], return_stats = TRUE, imos_mem_mb = 32)
  check_meta(p_stats, "predict_biv_rf")
  expect_identical(attr(p_stats, "esmverse_meta")$imos_mem_mb, 32)
  expect_identical(attr(p_stats, "esmverse_meta")$n_threads, 1L)

  pe_stats <- predict_biv_esm(bun, df[, c("x1", "x2", "x3")], return_stats = TRUE)
  check_meta(pe_stats, "predict_biv_esm")

  sh <- bivrf_shapley(bun, df[, c("x1", "x2", "x3")], background_boot = 4L, seed = 99L)
  check_meta(sh, "bivrf_shapley")
  expect_identical(attr(sh, "esmverse_meta")$seed, 99L)

  al <- bivrf_ale(bun, df[, c("x1", "x2", "x3")], order = 1L, n_bins = 5L)
  check_meta(al, "bivrf_ale")

  rc1 <- bivrf_response_curve(bun, df[, c("x1", "x2", "x3")], vars = "x1", type = "1d", n_grid = 10L)
  check_meta(rc1, "bivrf_response_curve 1d")

  rc2 <- bivrf_response_curve(bun, df[, c("x1", "x2", "x3")], vars = c("x1", "x2"), type = "2d", n_grid = 6L)
  check_meta(rc2, "bivrf_response_curve 2d")

  # Export count remains strictly 11
  expect_identical(length(setdiff(getNamespaceExports("bivrfexact"), c("bivrfexact_predict_batch", "bivrf_fit_exact"))), 11L)
})
