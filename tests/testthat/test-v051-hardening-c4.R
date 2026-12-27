test_that("v0.5.1 C4: ordered factors match native predict across predict_biv_rf, predict_biv_esm, bivrf_shapley, bivrf_response_curve, and audit_biv_rf_splits", {
  skip_if_not_installed("randomForest")
  skip_if_not_installed("ranger")
  set.seed(5101)

  lvls <- c("low", "med", "high")
  n_tr <- 90L
  df_ord <- data.frame(
    x1 = ordered(sample(lvls, n_tr, replace = TRUE), levels = lvls),
    x2 = rnorm(n_tr),
    x3 = rnorm(n_tr)
  )
  df_ord$y <- 2.0 * as.numeric(df_ord$x1) - 1.2 * df_ord$x2 + 0.5 * df_ord$x3 + rnorm(n_tr, 0, 0.25)

  rf_f1 <- randomForest::randomForest(y ~ x1 + x2, data = df_ord, ntree = 30L)
  rf_f2 <- randomForest::randomForest(y ~ x1 + x3, data = df_ord, ntree = 30L)
  rf_d1 <- randomForest::randomForest(x = df_ord[, c("x1", "x2")], y = df_ord$y, ntree = 30L)
  rf_d2 <- randomForest::randomForest(x = df_ord[, c("x1", "x3")], y = df_ord$y, ntree = 30L)
  rg_1  <- ranger::ranger(y ~ x1 + x2, data = df_ord, num.trees = 30L, num.threads = 1L, seed = 1L)
  rg_2  <- ranger::ranger(y ~ x1 + x3, data = df_ord, num.trees = 30L, num.threads = 1L, seed = 2L)

  q_df <- data.frame(
    x1 = ordered(c("low", "high", "med", "high", "low", NA), levels = lvls),
    x2 = c(-1.0, 0.5, 1.2, -0.3, 0.0, 0.4),
    x3 = c(0.2, -0.8, 0.1, 1.5, -0.4, 0.2)
  )
  ok <- stats::complete.cases(q_df)

  # audit_biv_rf_splits with randomForest.formula ordered bounds must not error
  aud <- bivrfexact:::audit_biv_rf_splits(rf_f1, q_df$x1, q_df$x2)
  expect_true(is.data.frame(aud) && nrow(aud) == 1L)

  # Single-model parity across all three backends
  expect_equal(unname(predict_biv_rf(rf_f1, q_df[ok, c("x1", "x2")])),
               unname(as.numeric(stats::predict(rf_f1, q_df[ok, c("x1", "x2")]))), tolerance = 1e-12)
  expect_equal(unname(predict_biv_rf(rf_d1, q_df[ok, c("x1", "x2")])),
               unname(as.numeric(stats::predict(rf_d1, q_df[ok, c("x1", "x2")]))), tolerance = 1e-12)
  expect_equal(unname(predict_biv_rf(rg_1, q_df[ok, c("x1", "x2")])),
               unname(as.numeric(stats::predict(rg_1, data = q_df[ok, c("x1", "x2")], num.threads = 1L)$predictions)),
               tolerance = 1e-12)

  # Homogeneous and mixed heterogeneous ESM bundles
  w <- c(0.6, 0.4)
  bun_f   <- as_biv_esm_bundle(list(rf_f1, rf_f2), weights = w, vars = c("x1", "x2", "x3"))
  bun_d   <- as_biv_esm_bundle(list(rf_d1, rf_d2), weights = w, vars = c("x1", "x2", "x3"))
  bun_rg  <- as_biv_esm_bundle(list(rg_1,  rg_2),  weights = w, vars = c("x1", "x2", "x3"))
  bun_mix <- as_biv_esm_bundle(list(rf_f1, rg_2),  weights = w, vars = c("x1", "x2", "x3"))

  ref_f   <- 0.6 * as.numeric(stats::predict(rf_f1, q_df[ok, ])) + 0.4 * as.numeric(stats::predict(rf_f2, q_df[ok, ]))
  ref_d   <- 0.6 * as.numeric(stats::predict(rf_d1, q_df[ok, c("x1", "x2")])) +
             0.4 * as.numeric(stats::predict(rf_d2, q_df[ok, c("x1", "x3")]))
  ref_rg  <- 0.6 * as.numeric(stats::predict(rg_1, data = q_df[ok, ], num.threads = 1L)$predictions) +
             0.4 * as.numeric(stats::predict(rg_2, data = q_df[ok, ], num.threads = 1L)$predictions)
  ref_mix <- 0.6 * as.numeric(stats::predict(rf_f1, q_df[ok, ])) +
             0.4 * as.numeric(stats::predict(rg_2, data = q_df[ok, ], num.threads = 1L)$predictions)

  bundles <- list(f = bun_f, d = bun_d, rg = bun_rg, mix = bun_mix)
  refs    <- list(f = ref_f, d = ref_d, rg = ref_rg, mix = ref_mix)
  bg_df   <- df_ord[1:45, c("x1", "x2", "x3")]

  for (nm in names(bundles)) {
    bn <- bundles[[nm]]
    rf_exp <- refs[[nm]]

    # 1. predict_biv_esm (data.frame and named list of vectors)
    p_df <- predict_biv_esm(bn, q_df)
    expect_equal(unname(p_df[ok]), unname(rf_exp), tolerance = 1e-12)
    expect_true(is.na(p_df[!ok]))

    p_lst <- predict_biv_esm(bn, as.list(q_df))
    expect_equal(as.numeric(p_lst[ok, 1L]), unname(rf_exp), tolerance = 1e-12)

    # 2. bivrf_shapley
    sh <- bivrf_shapley(bn, background = bg_df, newdata = q_df, return_interactions = TRUE)
    expect_equal(as.numeric(sh$pred[ok]), unname(rf_exp), tolerance = 1e-12)
    expect_true(is.na(sh$pred[!ok]))
    expect_lt(sh$metadata$max_efficiency_err, 1e-11)

    # 3. bivrf_response_curve: 1D strip, 1D PDP, 2D strip, 2D PDP
    rc_1d_med <- bivrf_response_curve(bn, bg_df, vars = c("x1", "x2"), n_grid = 6L, fixed_method = "median")
    expect_equal(rc_1d_med$x_label[rc_1d_med$variable == "x1"], lvls)
    expect_true(all(is.finite(rc_1d_med$pred) & is.finite(rc_1d_med$sd)))

    rc_1d_pdp <- bivrf_response_curve(bn, bg_df, vars = c("x1", "x2"), n_grid = 6L,
                                      fixed_method = "pdp", pdp_sample_n = 15L)
    expect_equal(rc_1d_pdp$x_label[rc_1d_pdp$variable == "x1"], lvls)
    expect_true(all(is.finite(rc_1d_pdp$pred) & is.finite(rc_1d_pdp$sd)))

    rc_2d_med <- bivrf_response_curve(bn, bg_df, vars = c("x1", "x2"), type = "2d",
                                      n_grid = 5L, fixed_method = "median")
    expect_equal(nrow(rc_2d_med), 15L)
    expect_true(all(is.finite(rc_2d_med$pred)))

    rc_2d_pdp <- bivrf_response_curve(bn, bg_df, vars = c("x1", "x2"), type = "2d",
                                      n_grid = 5L, fixed_method = "pdp", pdp_sample_n = 15L)
    expect_equal(nrow(rc_2d_pdp), 15L)
    expect_true(all(is.finite(rc_2d_pdp$pred) & is.finite(rc_2d_pdp$sd)))
  }

  # Subsetted ordered reference missing intermediate level "med" must keep level code 3 for "high"
  bg_sub <- df_ord[df_ord$x1 != "med", c("x1", "x2", "x3"), drop = FALSE]
  rc_sub <- bivrf_response_curve(bun_f, bg_sub, vars = "x1", fixed_method = "median", return_sd = FALSE)
  expect_identical(rc_sub$x_label, c("low", "high"))
  ref_strip <- data.frame(
    x1 = ordered(c("low", "high"), levels = lvls),
    x2 = rep(stats::median(bg_sub$x2), 2L),
    x3 = rep(stats::median(bg_sub$x3), 2L)
  )
  expect_equal(rc_sub$pred, unname(predict_biv_esm(bun_f, ref_strip)), tolerance = 1e-12)
})

test_that("v0.5.1 C4: compile = FALSE and allow_zero = FALSE behave strictly and cleanly", {
  skip_if_not_installed("ranger")
  set.seed(5102)
  df <- data.frame(x1 = rnorm(50), x2 = rnorm(50), x3 = rnorm(50), y = rnorm(50))
  m1 <- ranger::ranger(y ~ x1 + x2, data = df, num.trees = 20L, num.threads = 1L, seed = 1L)
  m2 <- ranger::ranger(y ~ x1 + x3, data = df, num.trees = 20L, num.threads = 1L, seed = 2L)

  # compile = FALSE rejects raw uncompiled models and non-logical values
  expect_error(as_biv_esm_bundle(list(m1, m2), compile = FALSE), "pre-compiled")
  expect_error(as_biv_esm_bundle(list(m1), compile = NA), "single logical")

  # compile = FALSE accepts pre-compiled models and matches compile = TRUE identically
  c1 <- compile_biv_rf(m1)
  c2 <- compile_biv_rf(m2)
  b_true  <- as_biv_esm_bundle(list(m1, m2), weights = c(0.7, 0.3), compile = TRUE)
  b_false <- as_biv_esm_bundle(list(c1, c2), weights = c(0.7, 0.3), compile = FALSE)
  expect_identical(predict_biv_esm(b_false, df[1:10, ]), predict_biv_esm(b_true, df[1:10, ]))

  # .normalize_positive_weights enforces allow_zero = FALSE vs TRUE
  norm_fn <- bivrfexact:::.normalize_positive_weights
  expect_error(norm_fn(c(0, 1), allow_zero = FALSE), "strictly positive")
  expect_error(norm_fn(c(-1, 2), allow_zero = FALSE), "strictly positive")
  expect_equal(norm_fn(c(0, 2), allow_zero = TRUE), c(0, 1))
  expect_error(norm_fn(c(0, 0), allow_zero = TRUE), "strictly positive")
  expect_error(norm_fn(c(-1, 2), allow_zero = TRUE), "non-negative")
})

test_that("v0.5.1 C4: chunk_cells, chunk_rows, max_bg_cells, and filename validation", {
  skip_if_not_installed("ranger")
  skip_if_not_installed("terra")
  set.seed(5103)
  df <- data.frame(x1 = rnorm(40), x2 = rnorm(40), y = rnorm(40))
  m <- ranger::ranger(y ~ x1 + x2, data = df, num.trees = 15L, num.threads = 1L, seed = 1L)
  bun <- as_biv_esm_bundle(list(m), vars = c("x1", "x2"))

  r1 <- terra::rast(nrows = 4, ncols = 5, vals = rnorm(20))
  r2 <- terra::rast(nrows = 4, ncols = 5, vals = rnorm(20))
  rs <- c(r1, r2); names(rs) <- c("x1", "x2")

  for (bad_cc in list(NA_real_, 0, -5, Inf, c(10, 20), "100")) {
    expect_error(predict_biv_esm_raster(bun, rs, chunk_cells = bad_cc), "chunk_cells")
  }
  expect_error(predict_biv_esm_raster(bun, rs, filename = NA_character_), "filename")

  # Huge chunk_cells must not trigger 32-bit integer overflow warning
  expect_no_warning(r_ok <- predict_biv_esm_raster(bun, rs, chunk_cells = 1e12))
  expect_true(inherits(r_ok, "SpatRaster"))

  for (bad_cr in list(NA_real_, 0, -1, Inf)) {
    expect_error(bivrf_shapley(bun, background = df[, c("x1", "x2")], newdata = rs, chunk_rows = bad_cr), "chunk_rows")
    expect_error(bivrf_shapley(bun, background = rs, newdata = rs, max_bg_cells = bad_cr), "max_bg_cells")
  }
  expect_error(bivrf_shapley(bun, background = df[, c("x1", "x2")], newdata = rs, filename = NA_character_), "filename")
})

test_that("v0.5.1 C4: heterogeneous factor-level bivrf_shapley preserves chunk_rows, filename disk streaming, and layer checks", {
  skip_if_not_installed("ranger")
  skip_if_not_installed("terra")
  set.seed(5104)

  df1 <- data.frame(
    cat1 = factor(rep(c("A", "B"), each = 30), levels = c("A", "B")),
    x2   = rep(c(1, 2), times = 30),
    y    = rep(c(10, 20), each = 30)
  )
  df2 <- data.frame(
    cat1 = factor(rep(c("A", "B"), each = 30), levels = c("B", "A")),
    x2   = rep(c(1, 2), times = 30),
    y    = rep(c(10, 20), each = 30)
  )
  m1 <- ranger::ranger(y ~ cat1 + x2, data = df1, num.trees = 20L, mtry = 2L, min.node.size = 1L,
                       respect.unordered.factors = "partition", num.threads = 1L, seed = 1L)
  m2 <- ranger::ranger(y ~ cat1 + x2, data = df2, num.trees = 20L, mtry = 2L, min.node.size = 1L,
                       respect.unordered.factors = "partition", num.threads = 1L, seed = 2L)
  bun <- as_biv_esm_bundle(list(m1, m2), weights = c(0.6, 0.4), vars = c("cat1", "x2"))

  # Categorical SpatRaster with arbitrary IDs (10 = "B" -> 20, 20 = "A" -> 10) and NA cell
  v_cat <- rep(c(10, 20), 50)
  v_cat[7L] <- NA_real_
  r1 <- terra::rast(nrows = 10, ncols = 10, vals = v_cat)
  levels(r1) <- data.frame(id = c(10, 20), lab = c("B", "A"))
  r2 <- terra::rast(nrows = 10, ncols = 10, vals = rep(1.0, 100))
  rs <- c(r1, r2); names(rs) <- c("cat1", "x2")

  # Missing layer in heterogeneous raster newdata must raise clean error
  expect_error(bivrf_shapley(bun, background = df1[, c("cat1", "x2")], newdata = r1), "missing layer")

  # In-memory vs chunked disk-streaming heterogeneous Shapley
  sh_mem <- bivrf_shapley(bun, background = df1[, c("cat1", "x2")], newdata = rs,
                          chunk_rows = 3L, return_interactions = TRUE)
  tf <- tempfile(fileext = ".tif")
  on.exit(unlink(tf), add = TRUE)
  sh_disk <- bivrf_shapley(bun, background = df1[, c("cat1", "x2")], newdata = rs,
                           chunk_rows = 3L, return_interactions = TRUE,
                           filename = tf, overwrite = TRUE)

  expect_true(file.exists(tf))
  expect_identical(sh_disk$metadata$filename, tf)
  expect_equal(sh_disk$metadata$n_valid, 99)
  expect_lt(sh_disk$metadata$max_efficiency_err, 1e-11)

  v_mem_p  <- as.numeric(terra::values(sh_mem$pred, mat = FALSE))
  v_disk_p <- as.numeric(terra::values(sh_disk$pred, mat = FALSE))
  expect_true(is.na(v_mem_p[7L]) && is.na(v_disk_p[7L]))
  expect_equal(v_disk_p, v_mem_p, tolerance = 1e-6)
  expect_equal(v_mem_p[1:4], c(20, 10, 20, 10), tolerance = 1e-12)
  expect_equal(as.numeric(terra::values(sh_disk$shapley, mat = TRUE)),
               as.numeric(terra::values(sh_mem$shapley, mat = TRUE)), tolerance = 1e-6)
  expect_equal(as.numeric(terra::values(sh_disk$interactions, mat = TRUE)),
               as.numeric(terra::values(sh_mem$interactions, mat = TRUE)), tolerance = 1e-6)

  # Post-hoc zeroed weight in heterogeneous bundle must stay finite and match model 2 alone
  bun_zw <- bun
  bun_zw$weights <- c(0, 1)
  q_zw <- df1[c(1L, 2L, 31L, 32L), c("cat1", "x2")]
  expect_equal(unname(predict_biv_esm(bun_zw, q_zw)), c(10, 10, 20, 20), tolerance = 1e-12)
  sh_zw <- bivrf_shapley(bun_zw, background = df1[, c("cat1", "x2")], newdata = q_zw)
  expect_equal(as.numeric(sh_zw$pred), c(10, 10, 20, 20), tolerance = 1e-12)
  rc_zw <- bivrf_response_curve(bun_zw, df1[, c("cat1", "x2")], vars = "cat1",
                                fixed_method = "pdp", pdp_sample_n = 20L)
  expect_equal(rc_zw$pred, c(10, 20), tolerance = 1e-12)
})

test_that("v0.5.1 C4: 1-row, 0-row, and all-NA edge cases stay clean across homogeneous and heterogeneous bundles", {
  skip_if_not_installed("ranger")
  set.seed(5105)

  df1 <- data.frame(
    cat1 = factor(rep(c("A", "B"), each = 25), levels = c("A", "B")),
    x2   = rnorm(50),
    y    = rep(c(5, 15), each = 25) + rnorm(50, 0, 0.1)
  )
  df2 <- data.frame(
    cat1 = factor(rep(c("A", "B"), each = 25), levels = c("B", "A")),
    x2   = df1$x2,
    y    = df1$y
  )
  m1 <- ranger::ranger(y ~ cat1 + x2, data = df1, num.trees = 15L, respect.unordered.factors = "partition",
                       num.threads = 1L, seed = 1L)
  m2 <- ranger::ranger(y ~ cat1 + x2, data = df2, num.trees = 15L, respect.unordered.factors = "partition",
                       num.threads = 1L, seed = 2L)

  bun_hom <- as_biv_esm_bundle(list(m1), vars = c("cat1", "x2"))
  bun_het <- as_biv_esm_bundle(list(m1, m2), weights = c(0.5, 0.5), vars = c("cat1", "x2"))
  bg <- df1[, c("cat1", "x2")]

  q_one <- df1[1L, c("cat1", "x2"), drop = FALSE]
  q_zero <- df1[0L, c("cat1", "x2"), drop = FALSE]
  q_na <- data.frame(cat1 = factor(c(NA, NA), levels = c("A", "B")), x2 = c(NA_real_, NA_real_))

  for (bn in list(bun_hom, bun_het)) {
    # 1-row
    p1 <- predict_biv_esm(bn, q_one)
    expect_length(p1, 1L)
    expect_true(is.finite(p1))
    sh1 <- bivrf_shapley(bn, background = bg, newdata = q_one)
    expect_equal(as.numeric(sh1$pred), unname(p1), tolerance = 1e-12)
    expect_lt(sh1$metadata$max_efficiency_err, 1e-12)

    # 0-row
    p0 <- predict_biv_esm(bn, q_zero)
    expect_length(p0, 0L)
    sh0 <- bivrf_shapley(bn, background = bg, newdata = q_zero)
    expect_equal(nrow(sh0$shapley), 0L)
    expect_true(is.finite(sh0$baseline))
    expect_true(all(is.na(sh0$global_importance$mean_abs_shap) & !is.nan(sh0$global_importance$mean_abs_shap)))

    # All-NA
    pna <- predict_biv_esm(bn, q_na)
    expect_length(pna, 2L)
    expect_true(all(is.na(pna)))
    shna <- bivrf_shapley(bn, background = bg, newdata = q_na)
    expect_true(all(is.na(shna$pred)))
    expect_true(is.finite(shna$baseline))
    expect_identical(shna$metadata$n_valid, 0L)
    expect_true(all(is.na(shna$global_importance$mean_abs_shap) & !is.nan(shna$global_importance$mean_abs_shap)))
  }

  # All-NA SpatRaster (homogeneous & heterogeneous)
  if (requireNamespace("terra", quietly = TRUE)) {
    r1 <- terra::rast(nrows = 4, ncols = 4, vals = rep(NA_real_, 16))
    levels(r1) <- data.frame(id = c(1, 2), lab = c("A", "B"))
    r2 <- terra::rast(nrows = 4, ncols = 4, vals = rep(NA_real_, 16))
    rs_na <- c(r1, r2); names(rs_na) <- c("cat1", "x2")

    for (bn in list(bun_hom, bun_het)) {
      pr_na <- predict_biv_esm_raster(bn, rs_na, chunk_cells = 8L)
      expect_true(all(is.na(terra::values(pr_na, mat = FALSE))))
      sh_rna <- bivrf_shapley(bn, background = bg, newdata = rs_na, chunk_rows = 2L)
      expect_true(all(is.na(terra::values(sh_rna$pred, mat = FALSE))))
      expect_true(is.finite(sh_rna$baseline))
      expect_equal(sh_rna$metadata$n_valid, 0)
    }
  }
})
