test_that("heterogeneous factor levels in bivrf_shapley match predict_biv_esm and reject unseen levels", {
  skip_if_not_installed("ranger")
  set.seed(101)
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
  m1 <- ranger::ranger(y ~ cat1 + x2, data = df1, num.trees = 20, mtry = 2, min.node.size = 1,
                       respect.unordered.factors = "partition", num.threads = 1, seed = 1)
  m2 <- ranger::ranger(y ~ cat1 + x2, data = df2, num.trees = 20, mtry = 2, min.node.size = 1,
                       respect.unordered.factors = "partition", num.threads = 1, seed = 2)
  bun <- as_biv_esm_bundle(list(m1, m2), weights = c(1, 1), vars = c("cat1", "x2"))

  q_df <- data.frame(cat1 = factor(c("A", "B"), levels = c("A", "B")), x2 = c(1, 2))
  p_esm <- predict_biv_esm(bun, q_df)
  sh <- bivrf_shapley(bun, background = df1[, c("cat1", "x2")], newdata = q_df)
  expect_equal(unname(p_esm), c(10, 20), tolerance = 1e-12)
  expect_equal(as.numeric(sh$pred), c(10, 20), tolerance = 1e-12)
  expect_lt(sh$metadata$max_efficiency_err, 1e-12)

  # Unseen level in one model must error cleanly (never OOB garbage)
  q_bad <- data.frame(cat1 = factor(c("A", "D"), levels = c("A", "B", "D")), x2 = c(1, 2))
  expect_error(bivrf_shapley(bun, background = df1[, c("cat1", "x2")], newdata = q_bad), "Unseen factor level")
})

test_that("duplicate cold XPtrs in fused ESM prediction are thread-safe and bit-identical (1T vs 2T)", {
  skip_if_not_installed("ranger")
  set.seed(202)
  n <- 80
  df <- data.frame(x1 = rnorm(n), x2 = rnorm(n))
  df$y <- factor(ifelse(df$x1 + df$x2 > 0, "1", "0"), levels = c("0", "1"))
  m <- ranger::ranger(y ~ x1 + x2, data = df, num.trees = 50, probability = TRUE, num.threads = 1L, seed = 1)
  q <- data.frame(x1 = rnorm(4096), x2 = rnorm(4096))

  comp1 <- compile_biv_rf(m)
  bun1  <- as_biv_esm_bundle(list(comp1, comp1), weights = c(1, 1), vars = c("x1", "x2"))
  p1 <- predict_biv_esm(bun1, q, n_threads = 1L)

  for (rep_i in 1:5) {
    comp_cold <- compile_biv_rf(m)
    bun_cold  <- as_biv_esm_bundle(list(comp_cold, comp_cold), weights = c(1, 1), vars = c("x1", "x2"))
    p2 <- predict_biv_esm(bun_cold, q, n_threads = 2L)
    expect_identical(p1, p2)
  }
})

test_that("duplicate cold XPtrs parallel stress check", {
  workers <- stress_threads(4L)
  skip_if_not_installed("ranger")
  set.seed(202)
  n <- 80
  df <- data.frame(x1 = rnorm(n), x2 = rnorm(n))
  df$y <- factor(ifelse(df$x1 + df$x2 > 0, "1", "0"), levels = c("0", "1"))
  m <- ranger::ranger(y ~ x1 + x2, data = df, num.trees = 50, probability = TRUE, num.threads = 1L, seed = 1)
  q <- data.frame(x1 = rnorm(4096), x2 = rnorm(4096))

  comp1 <- compile_biv_rf(m)
  bun1  <- as_biv_esm_bundle(list(comp1, comp1), weights = c(1, 1), vars = c("x1", "x2"))
  p1 <- predict_biv_esm(bun1, q, n_threads = 1L)
  for (rep_i in 1:5) {
    comp_cold <- compile_biv_rf(m)
    bun_cold  <- as_biv_esm_bundle(list(comp_cold, comp_cold), weights = c(1, 1), vars = c("x1", "x2"))
    p_parallel <- predict_biv_esm(bun_cold, q, n_threads = workers)
    expect_identical(p1, p_parallel)
  }
})

test_that("zero-column scenario matrices return cleanly shaped empty outputs", {
  skip_if_not_installed("ranger")
  set.seed(303)
  df <- data.frame(x1 = rnorm(40), x2 = rnorm(40), y = rnorm(40))
  m <- ranger::ranger(y ~ x1 + x2, data = df, num.trees = 20, num.threads = 1, seed = 1)
  bun <- as_biv_esm_bundle(list(m), vars = c("x1", "x2"))
  zero_env <- list(x1 = matrix(numeric(0), nrow = 3L, ncol = 0L),
                   x2 = matrix(numeric(0), nrow = 3L, ncol = 0L))
  res <- predict_biv_esm(bun, zero_env)
  expect_true(is.matrix(res))
  expect_identical(dim(res), c(3L, 0L))
})

test_that("extreme dynamic-range regression leaves avoid IMOS floating-point cancellation", {
  # Build a synthetic compiled stump: x1 <= 0 -> 1e20, x1 > 0 -> 0.1
  make_stump <- function(lv_left, lv_right) {
    structure(list(
      backend = "synthetic", task = "regression", leaf_mode = 1L,
      var_names = c("x1", "x2"), is_cat = c(FALSE, FALSE), is_ord = c(FALSE, FALSE),
      ncat = c(1L, 1L), xlevels = list(x1 = NULL, x2 = NULL), classes = character(0),
      cutoff = NULL, ntree = 1L,
      tree_offset = c(0L, 3L), node_var = c(0L, -1L, -1L),
      node_left = c(1L, -1L, -1L), node_right = c(2L, 0L, 0L),
      node_split = c(0.0, 0.0, 0.0), leaf_val = c(0.0, lv_left, lv_right),
      leaf_probs = numeric(1), cache_env = new.env(parent = emptyenv())
    ), class = "biv_rf_compiled")
  }
  for (big_v in c(1e12, 1e20)) {
    stump <- make_stump(big_v, 0.1)
    bun <- as_biv_esm_bundle(list(stump), vars = c("x1", "x2"))
    q <- data.frame(x1 = c(-1, 1, rep(1, 1024)), x2 = rep(0, 1026))
    p_esm <- predict_biv_esm(bun, q)
    expect_equal(unname(p_esm[2L]), 0.1, tolerance = 1e-14)
    sh <- bivrf_shapley(bun, background = data.frame(x1 = c(-1, 1), x2 = c(0, 0)),
                        newdata = data.frame(x1 = c(-1, 1), x2 = c(0, 0)))
    expect_equal(unname(sh$pred[2L]), 0.1, tolerance = 1e-14)
    expect_equal(unname(sh$shapley[2L, "x2"]), 0.0, tolerance = 1e-14)
  }
})

test_that("categorical SpatRaster labels, disk-streaming Shapley & background weight alignment", {
  skip_if_not_installed("ranger")
  skip_if_not_installed("terra")
  set.seed(505)
  df <- data.frame(
    cat1 = factor(rep(c("A", "B"), each = 30), levels = c("A", "B")),
    x2   = rep(c(1, 2), times = 30),
    y    = rep(c(10, 20), each = 30)
  )
  m <- ranger::ranger(y ~ cat1 + x2, data = df, num.trees = 20, mtry = 2, min.node.size = 1,
                      respect.unordered.factors = "partition", num.threads = 1, seed = 1)
  bun <- as_biv_esm_bundle(list(m), vars = c("cat1", "x2"))

  # Deliberately reversed arbitrary IDs: 10 = "B" (pred 20), 20 = "A" (pred 10)
  r1 <- terra::rast(nrows = 10, ncols = 10, vals = rep(c(10, 20), 50))
  levels(r1) <- data.frame(id = c(10, 20), lab = c("B", "A"))
  r2 <- terra::rast(nrows = 10, ncols = 10, vals = rep(1.0, 100))
  rs <- c(r1, r2); names(rs) <- c("cat1", "x2")

  pr_r <- predict_biv_esm_raster(bun, rs)
  v_pr <- as.numeric(terra::values(pr_r, mat = FALSE))
  expect_equal(v_pr[1:4], c(20, 10, 20, 10), tolerance = 1e-12)

  # max_bg_cells = 10 with 100-cell weights + newdata = NULL must query all 100 cells!
  w100 <- seq(1, 100)
  sh_mem <- bivrf_shapley(bun, background = rs, newdata = NULL,
                          background_weights = w100, max_bg_cells = 10L, chunk_rows = 3L,
                          return_interactions = TRUE)
  expect_true(inherits(sh_mem$pred, "SpatRaster"))
  expect_equal(terra::ncell(sh_mem$pred), 100)
  expect_equal(as.numeric(terra::values(sh_mem$pred, mat = FALSE))[1:4], c(20, 10, 20, 10), tolerance = 1e-12)

  # disk-streaming Raster Shapley matches in-memory exactly
  tf <- tempfile(fileext = ".tif")
  on.exit(unlink(tf), add = TRUE)
  sh_disk <- bivrf_shapley(bun, background = rs, newdata = rs,
                           background_weights = w100, max_bg_cells = 10L, chunk_rows = 3L,
                           return_interactions = TRUE, filename = tf, overwrite = TRUE)
  expect_true(file.exists(tf))
  expect_equal(as.numeric(terra::values(sh_disk$pred, mat = FALSE)),
               as.numeric(terra::values(sh_mem$pred, mat = FALSE)), tolerance = 1e-6)
  expect_equal(as.numeric(terra::values(sh_disk$shapley, mat = TRUE)),
               as.numeric(terra::values(sh_mem$shapley, mat = TRUE)), tolerance = 1e-6)
})

test_that("weights validation, overflow safety, zero-weight Welford, structural validation", {
  skip_if_not_installed("ranger")
  set.seed(606)
  df <- data.frame(x1 = rnorm(40), x2 = rnorm(40), y = rep(0.5, 40))
  m <- ranger::ranger(y ~ x1 + x2, data = df, num.trees = 10, num.threads = 1, seed = 1)

  # Extreme weights c(1e308, 1e308) must NOT overflow to 0
  bun_big <- as_biv_esm_bundle(list(m, m), weights = c(1e308, 1e308), vars = c("x1", "x2"))
  expect_equal(unname(predict_biv_esm(bun_big, df[1:5, ])), rep(0.5, 5), tolerance = 1e-12)
  sh_big <- bivrf_shapley(bun_big, background = df[1:2, c("x1", "x2")],
                          background_weights = c(1e308, 1e308), newdata = df[1:2, c("x1", "x2")])
  expect_equal(unname(sh_big$pred), c(0.5, 0.5), tolerance = 1e-12)

  # Negative background weights must error (not silently drop)
  expect_error(bivrf_shapley(bun_big, background = df[1:2, c("x1", "x2")], background_weights = c(-1, 1)),
               "non-negative")

  # Post-hoc zero weight in Welford / committee must NOT produce NaN
  bun_zw <- as_biv_esm_bundle(list(m, m), weights = c(1, 1), vars = c("x1", "x2"))
  bun_zw$weights <- c(0, 1)
  pr_zw <- predict_biv_esm(bun_zw, df[1:10, ], return_sd = TRUE)
  expect_false(any(is.nan(pr_zw$predictions)))
  expect_equal(unname(pr_zw$predictions), rep(0.5, 10), tolerance = 1e-12)

  # Corrupted cyclic compiled tree must be rejected cleanly (format 2 compact_blob AND legacy format 1)
  df_nc <- data.frame(x1 = rnorm(40), x2 = rnorm(40))
  df_nc$y <- df_nc$x1 + df_nc$x2
  m_nc <- ranger::ranger(y ~ x1 + x2, data = df_nc, num.trees = 5, num.threads = 1, seed = 2)
  bad_blob <- compile_biv_rf(m_nc)
  braw <- bad_blob$compact_blob
  # Node 0 starts at byte 129 (offset 128); bytes 137:140 hold int32 left (flags in bits 29..30, child in bits 0..28)
  # Preserve bits 29..30 (var/cat flags) and split_bin, but zero left child and right child -> self-cycle on node 0
  left0 <- readBin(braw[137:140], what = "integer", n = 1L, size = 4L, endian = "little")
  left0_self <- bitwAnd(left0, bitwShiftL(3L, 29L))
  braw[137:140] <- writeBin(as.integer(left0_self), raw(), size = 4L, endian = "little")
  braw[141:144] <- as.raw(0L)
  bad_blob$compact_blob <- braw
  bad_blob$cache_env <- new.env(parent = emptyenv())
  expect_error(predict_biv_rf(bad_blob, df_nc[1:5, c("x1", "x2")]), "Cycle detected")

  bad_leg <- structure(list(
    backend = "synthetic", task = "regression", leaf_mode = 1L,
    var_names = c("x1", "x2"), is_cat = c(FALSE, FALSE), is_ord = c(FALSE, FALSE),
    ncat = c(1L, 1L), xlevels = list(x1 = NULL, x2 = NULL), classes = character(0),
    cutoff = NULL, ntree = 1L,
    tree_offset = c(0L, 3L), node_var = c(0L, -1L, -1L),
    node_left = c(0L, -1L, -1L), node_right = c(0L, 0L, 0L),
    node_split = c(0.0, 0.0, 0.0), leaf_val = c(0.0, 0.5, 0.5),
    leaf_probs = numeric(1), cache_env = new.env(parent = emptyenv())
  ), class = "biv_rf_compiled")
  expect_error(predict_biv_rf(bad_leg, df[1:5, c("x1", "x2")]), "Cycle detected")
})

test_that("ordered predictors, partial dependence, raw votes and Shapley predictions", {
  skip_if_not_installed("randomForest")
  set.seed(707)
  df_ord <- data.frame(
    x1 = ordered(sample(c("low", "med", "high"), 60, TRUE), levels = c("low", "med", "high")),
    x2 = rnorm(60),
    y  = rnorm(60)
  )
  rf_f <- randomForest::randomForest(y ~ x1 + x2, data = df_ord, ntree = 25)
  rf_d <- randomForest::randomForest(x = df_ord[, c("x1", "x2")], y = df_ord$y, ntree = 25)
  expect_equal(as.numeric(predict_biv_rf(rf_f, df_ord[1:10, ])),
               as.numeric(stats::predict(rf_f, df_ord[1:10, ])), tolerance = 1e-12)
  expect_equal(as.numeric(predict_biv_rf(rf_d, df_ord[1:10, ])),
               as.numeric(stats::predict(rf_d, df_ord[1:10, ])), tolerance = 1e-12)

  # two opposite models with identical PDP (both average to 5) must have between-model PDP SD == 0
  make_x2_stump <- function(lv_lo, lv_hi) {
    structure(list(
      backend = "synthetic", task = "regression", leaf_mode = 1L,
      var_names = c("x1", "x2"), is_cat = c(FALSE, FALSE), is_ord = c(FALSE, FALSE),
      ncat = c(1L, 1L), xlevels = list(x1 = NULL, x2 = NULL), classes = character(0),
      cutoff = NULL, ntree = 1L,
      tree_offset = c(0L, 3L), node_var = c(1L, -1L, -1L),
      node_left = c(1L, -1L, -1L), node_right = c(2L, 0L, 0L),
      node_split = c(0.0, 0.0, 0.0), leaf_val = c(0.0, lv_lo, lv_hi),
      leaf_probs = numeric(1), cache_env = new.env(parent = emptyenv())
    ), class = "biv_rf_compiled")
  }
  bun_pdp <- as_biv_esm_bundle(list(make_x2_stump(0, 10), make_x2_stump(10, 0)),
                               weights = c(1, 1), vars = c("x1", "x2"))
  ref_pdp <- data.frame(x1 = c(-1, 1), x2 = c(-1, 1))
  rc <- bivrf_response_curve(bun_pdp, ref_pdp, vars = "x1", n_grid = 5L, fixed_method = "pdp", return_sd = TRUE)
  expect_equal(rc$pred, rep(5, 5), tolerance = 1e-12)
  expect_equal(rc$sd, rep(0, 5), tolerance = 1e-12)

  # exact integer raw votes through IMOS + honest n_valid / n_occupied stats
  df_cls <- data.frame(x1 = rnorm(80), x2 = rnorm(80))
  df_cls$y <- factor(ifelse(df_cls$x1 > 0, "1", "0"), levels = c("0", "1"))
  rf_22 <- randomForest::randomForest(y ~ x1 + x2, data = df_cls, ntree = 22)
  q_na <- data.frame(x1 = c(rnorm(512), rep(NA_real_, 512)), x2 = rnorm(1024))
  pr_v <- predict_biv_rf(rf_22, q_na, type = "vote", positive_class = "1", norm_votes = FALSE, return_stats = TRUE)
  ok_v <- !is.na(pr_v$predictions)
  expect_true(all(pr_v$predictions[ok_v] == floor(pr_v$predictions[ok_v])))
  expect_identical(as.integer(pr_v$stats$n_valid), 512L)
  expect_true(is.na(pr_v$stats$n_occupied))

  # Parallel Shapley above 2,048 query threshold with unequal background weights (<= 2T CRAN safe)
  q4k <- data.frame(x1 = rnorm(4096), x2 = rnorm(4096))
  bg_w <- seq(1, 80)
  sh1 <- bivrf_shapley(rf_22, background = df_cls[, c("x1", "x2")], newdata = q4k,
                       background_weights = bg_w, n_threads = 1L)
  sh2 <- bivrf_shapley(rf_22, background = df_cls[, c("x1", "x2")], newdata = q4k,
                       background_weights = bg_w, n_threads = 2L)
  expect_identical(sh1$shapley, sh2$shapley)
  expect_identical(sh1$pred, sh2$pred)
})

test_that("4096-query Shapley parallel determinism", {
  workers <- stress_threads(4L)
  skip_if_not_installed("randomForest")
  set.seed(707)
  df_cls <- data.frame(x1 = rnorm(80), x2 = rnorm(80))
  df_cls$y <- factor(ifelse(df_cls$x1 > 0, "1", "0"), levels = c("0", "1"))
  rf_22 <- randomForest::randomForest(y ~ x1 + x2, data = df_cls, ntree = 22)
  q4k <- data.frame(x1 = rnorm(4096), x2 = rnorm(4096))
  bg_w <- seq(1, 80)
  sh1 <- bivrf_shapley(rf_22, background = df_cls[, c("x1", "x2")], newdata = q4k,
                       background_weights = bg_w, n_threads = 1L)
  sh_parallel <- bivrf_shapley(rf_22, background = df_cls[, c("x1", "x2")], newdata = q4k,
                       background_weights = bg_w, n_threads = workers)
  expect_identical(sh1$shapley, sh_parallel$shapley)
  expect_identical(sh1$pred, sh_parallel$pred)
})
