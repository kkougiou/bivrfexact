test_that("compact_blob format 2L retains all n_class probs and matches native predict bit-for-bit", {
  skip_if_not_installed("ranger")
  skip_if_not_installed("randomForest")

  set.seed(1101)
  n <- 120L
  df3 <- data.frame(
    x1 = rnorm(n),
    x2 = runif(n, -2, 2),
    y  = factor(sample(c("A", "B", "C"), n, replace = TRUE))
  )
  q3 <- data.frame(x1 = rnorm(60), x2 = runif(60, -2, 2))

  # 3-class ranger probability forest (tests CL-03 / A03: ALL n_class probs preserved, never 1 - p_pos)
  rg_p3 <- ranger::ranger(y ~ x1 + x2, data = df3, num.trees = 30,
                          probability = TRUE, num.threads = 1, seed = 11)
  comp_p3 <- compile_biv_rf(rg_p3)
  expect_identical(comp_p3$format, 2L)
  expect_true(is.raw(comp_p3$compact_blob))
  expect_null(comp_p3$node_var)
  expect_true(is.integer(comp_p3$n_nodes) && comp_p3$n_nodes > 0L)

  expect_true(isTRUE(bivrfexact:::validate_biv_blob_header_cpp(comp_p3$compact_blob)))

  ref_p3 <- stats::predict(rg_p3, data = q3, num.threads = 1)$predictions
  got_p3 <- predict_biv_rf(comp_p3, q3, type = "prob")
  expect_identical(colnames(got_p3), c("A", "B", "C"))
  expect_equal(unname(got_p3), unname(ref_p3[, colnames(got_p3)]), tolerance = 1e-14)
  for (cls in c("A", "B", "C")) {
    got_c <- predict_biv_rf(comp_p3, q3, positive_class = cls)
    expect_equal(unname(got_c), unname(ref_p3[, cls]), tolerance = 1e-14)
  }

  # 3-class randomForest classification forest (vote + prob + response + split audit)
  rf_c3 <- randomForest::randomForest(y ~ x1 + x2, data = df3, ntree = 25)
  comp_c3 <- compile_biv_rf(rf_c3)
  expect_identical(comp_c3$format, 2L)
  expect_true(is.raw(comp_c3$compact_blob))
  ref_rf_p <- stats::predict(rf_c3, newdata = q3, type = "prob")
  got_rf_p <- predict_biv_rf(comp_c3, q3, type = "prob")
  expect_equal(unname(got_rf_p), unname(unclass(ref_rf_p)), tolerance = 1e-14)
  ref_rf_v <- stats::predict(rf_c3, newdata = q3, type = "vote", norm.votes = FALSE)
  got_rf_v <- predict_biv_rf(comp_c3, q3, type = "vote", norm_votes = FALSE)
  expect_equal(unname(got_rf_v), unname(unclass(ref_rf_v)), tolerance = 1e-14)

  aud <- bivrfexact:::audit_biv_rf_splits(comp_c3, q3$x1, q3$x2)
  expect_identical(aud$n_nodes, comp_c3$n_nodes)
  expect_true(aud$n_splits_total_x1 >= aud$n_splits_closed_x1)
})

test_that("R_ExternalPtrProtected identity check detects compact_blob copy-on-modify", {
  skip_if_not_installed("ranger")
  set.seed(1102)
  df1 <- data.frame(x1 = rnorm(50), x2 = rnorm(50), y = rep(1.0, 50))
  df2 <- data.frame(x1 = rnorm(50), x2 = rnorm(50), y = rep(9.0, 50))
  c1 <- compile_biv_rf(ranger::ranger(y ~ x1 + x2, data = df1, num.trees = 10, num.threads = 1, seed = 1))
  c2 <- compile_biv_rf(ranger::ranger(y ~ x1 + x2, data = df2, num.trees = 10, num.threads = 1, seed = 2))

  q <- df1[1:5, c("x1", "x2")]
  expect_equal(unname(predict_biv_rf(c1, q)), rep(1.0, 5), tolerance = 1e-14)

  # Shallow copy shares cache_env; swapping compact_blob must invalidate cached XPtr via R_ExternalPtrProtected
  c_mut <- c1
  c_mut$compact_blob <- c2$compact_blob
  expect_equal(unname(predict_biv_rf(c_mut, q)), rep(9.0, 5), tolerance = 1e-14)
  # Original c1 must also remain valid and re-match its own blob
  expect_equal(unname(predict_biv_rf(c1, q)), rep(1.0, 5), tolerance = 1e-14)
})

test_that("malformed compact_blob headers and payloads are rejected cleanly", {
  skip_if_not_installed("ranger")
  set.seed(1103)
  df <- data.frame(x1 = rnorm(40), x2 = rnorm(40), y = rnorm(40))
  comp <- compile_biv_rf(ranger::ranger(y ~ x1 + x2, data = df, num.trees = 5, num.threads = 1, seed = 1))
  b0 <- comp$compact_blob

  # Truncated header
  expect_error(bivrfexact:::validate_biv_blob_header_cpp(b0[1:32]), "truncated")
  # Bad magic
  b_mag <- b0; b_mag[1] <- as.raw(0x00)
  expect_error(bivrfexact:::validate_biv_blob_header_cpp(b_mag), "magic")
  # Bad version
  b_ver <- b0; b_ver[9] <- as.raw(0x09)
  expect_error(bivrfexact:::validate_biv_blob_header_cpp(b_ver), "version")
  # Bad endian tag
  b_end <- b0; b_end[13] <- as.raw(0xFF)
  expect_error(bivrfexact:::validate_biv_blob_header_cpp(b_end), "endianness")
  # Truncated body
  expect_error(bivrfexact:::validate_biv_blob_header_cpp(b0[1:(length(b0) - 8L)]), "total_bytes")
})

test_that("legacy 1.0.0 7-vector RDS backward compatibility, parallel hydration, and gzip default", {
  skip_if_not_installed("ranger")
  set.seed(1104)
  df <- data.frame(x1 = rnorm(80), x2 = rnorm(80), x3 = rnorm(80), y = rnorm(80))
  m1 <- ranger::ranger(y ~ x1 + x2, data = df, num.trees = 15, num.threads = 1, seed = 1)
  m2 <- ranger::ranger(y ~ x1 + x3, data = df, num.trees = 15, num.threads = 1, seed = 2)

  # Build a genuine legacy format-1 (7-vector) compiled model
  make_legacy <- function(v1, v2, lv_l, lv_r) {
    structure(list(
      backend = "synthetic", task = "regression", leaf_mode = 1L,
      var_names = c(v1, v2), is_cat = c(FALSE, FALSE), is_ord = c(FALSE, FALSE),
      ncat = c(1L, 1L), xlevels = setNames(list(NULL, NULL), c(v1, v2)),
      classes = character(0), cutoff = NULL, ntree = 1L,
      tree_offset = c(0L, 3L), node_var = c(0L, -1L, -1L),
      node_left = c(1L, -1L, -1L), node_right = c(2L, 0L, 0L),
      node_split = c(0.0, 0.0, 0.0), leaf_val = c(0.0, lv_l, lv_r),
      leaf_probs = numeric(1), cache_env = new.env(parent = emptyenv())
    ), class = "biv_rf_compiled")
  }
  leg1 <- make_legacy("x1", "x2", 0.25, 0.75)
  leg2 <- make_legacy("x1", "x3", 0.10, 0.90)
  bun_leg <- as_biv_esm_bundle(list(leg1, leg2), weights = c(0.4, 0.6), vars = c("x1", "x2", "x3"))

  tf_leg <- tempfile(fileext = ".rds")
  on.exit(unlink(tf_leg), add = TRUE)
  save_biv_bundle(bun_leg, tf_leg)

  # Verify default compress = "gzip" via gzip magic bytes 0x1f 0x8b
  magic2 <- readBin(tf_leg, what = "raw", n = 2L)
  expect_identical(magic2, as.raw(c(0x1fL, 0x8bL)))

  bun_leg_re <- read_biv_bundle(tf_leg)
  p1 <- predict_biv_esm(bun_leg_re, df[1:20, ], n_threads = 1L)
  # Clear cache_env and hydrate in parallel (2T CRAN-safe)
  for (i in seq_along(bun_leg_re$models)) {
    bun_leg_re$models[[i]]$cache_env <- new.env(parent = emptyenv())
  }
  p2 <- predict_biv_esm(bun_leg_re, df[1:20, ], n_threads = 2L)
  expect_identical(serialize(p1, NULL), serialize(p2, NULL))

  # Also verify format 2 bundle round-trip and parallel hydration
  bun_v2 <- as_biv_esm_bundle(list(m1, m2), weights = c(0.5, 0.5), vars = c("x1", "x2", "x3"))
  tf_v2 <- tempfile(fileext = ".rds")
  on.exit(unlink(tf_v2), add = TRUE)
  save_biv_bundle(bun_v2, tf_v2)
  bun_v2_re <- read_biv_bundle(tf_v2)
  pv1 <- predict_biv_esm(bun_v2, df[1:25, ], n_threads = 1L)
  pv2 <- predict_biv_esm(bun_v2_re, df[1:25, ], n_threads = 2L)
  expect_identical(serialize(pv1, NULL), serialize(pv2, NULL))
})

test_that("ExactInt128 u128 fast path is bit-identical to portable 128-bit division", {
  # Cover zero, hi==0 fast path, wide 128-bit positive & negative sums, exact half-ULP ties (even/odd),
  # sticky bit (rem != 0), power-of-two and prime denominators, and positive/negative scale exponents.
  hi_vals <- c(
    0, 0, 0, 0, 0, 0, 0, 0,
    -1, -1, -1, -1,
    1, 1, 2, -2, 7, -7, 1024, -1024,
    2^30, -2^30, 2^45, -2^45,
    3, -3, 15, -15, 31, -31, 127, -127
  )
  lo_vals <- c(
    0, 1, 2, 3, 2^52, 2^52 + 1, 2^53 - 1, 2^53,
    0, 1, 2^52, 2^53 - 1,
    0, 1, 3, 5, 17, 19, 999999, 1234567,
    2^40 + 7, 2^40 + 9, 2^50 + 3, 2^50 + 11,
    2^53 + 1, 2^53 + 2, 2^53 + 3, 2^53 + 5, 7777777, 8888888, 2^48 + 1, 2^48 + 3
  )
  denoms <- as.integer(c(
    1, 2, 3, 4, 2, 2, 3, 5,
    1, 3, 7, 11,
    3, 7, 10, 100, 250, 500, 997, 1000,
    500, 501, 1000, 1001,
    2, 4, 6, 8, 13, 29, 64, 127
  ))
  scale_exps <- as.integer(c(
    0, -1, -10, -56, -52, -52, -56, -56,
    0, -56, -40, -56,
    -56, -56, -20, -30, -56, -56, -56, -56,
    -40, -40, -56, -56,
    -53, -53, -53, -53, 5, -5, 12, -12
  ))
  res <- bivrfexact:::test_exact_int128_parity_cpp(hi_vals, lo_vals, denoms, scale_exps)
  expect_identical(serialize(res$portable, NULL), serialize(res$u128, NULL))
})

test_that("wi <= 0 skip preserves NA/categorical validation and matches positive-weight subset", {
  skip_if_not_installed("ranger")
  set.seed(1105)
  df <- data.frame(
    x1 = factor(sample(c("a", "b", "c"), 60, TRUE)),
    x2 = rnorm(60),
    x3 = rnorm(60),
    y  = rnorm(60)
  )
  m1 <- ranger::ranger(y ~ x1 + x2, data = df, num.trees = 15, num.threads = 1, seed = 1)
  m2 <- ranger::ranger(y ~ x2 + x3, data = df, num.trees = 15, num.threads = 1, seed = 2)
  bun <- as_biv_esm_bundle(list(m1, m2), weights = c(1, 1), vars = c("x1", "x2", "x3"))
  bun$weights <- c(0, 1)

  q <- df[1:20, c("x1", "x2", "x3")]
  q$x1[3L] <- NA
  p_fast  <- predict_biv_esm(bun, q, n_threads = 1L, return_stats = FALSE)
  p_stats <- predict_biv_esm(bun, q, n_threads = 1L, return_stats = TRUE)$predictions
  expect_true(is.na(p_fast[3L]))
  expect_true(is.na(p_stats[3L]))
  expect_identical(serialize(p_fast, NULL), serialize(p_stats, NULL))

  p_m2 <- predict_biv_rf(m2, q[, c("x2", "x3")])
  expect_equal(unname(p_fast[-3L]), unname(p_m2[-3L]), tolerance = 1e-14)
})

test_that("exact_lut_unscaled cache is isolated from lut_norm, scale, norm_votes, and tight budget", {
  skip_if_not_installed("ranger")
  set.seed(1106)
  df <- data.frame(x1 = rnorm(120), x2 = rnorm(120), y = rnorm(120))
  rg <- ranger::ranger(y ~ x1 + x2, data = df, num.trees = 40, num.threads = 1, seed = 7)
  comp <- compile_biv_rf(rg)
  q <- data.frame(x1 = rnorm(1500), x2 = rnorm(1500))

  # First call populates exact_lut_unscaled cache
  p_s1   <- predict_biv_rf(comp, q, scale = 1.0,    imos_mem_mb = 64, n_threads = 1L)
  p_s1k  <- predict_biv_rf(comp, q, scale = 1000.0, imos_mem_mb = 64, n_threads = 2L)
  p_dir  <- predict_biv_rf(comp, q, scale = 1.0,    engine = "direct", n_threads = 1L)
  p_dirk <- predict_biv_rf(comp, q, scale = 1000.0, engine = "direct", n_threads = 1L)
  expect_equal(unname(p_s1), unname(p_dir), tolerance = 1e-12)
  expect_equal(unname(p_s1k), unname(p_dirk), tolerance = 1e-9)

  # Tight budget must NOT bypass budget check via cached dense LUT
  r_zero <- predict_biv_rf(comp, q, imos_mem_mb = 0, return_stats = TRUE)
  expect_false(grepl("imos", r_zero$stats$engine_used, fixed = TRUE))

  # Parallel 2-pass 2D prefix sum (cells >= 16384), compressed rank-binning, and coarse tiled IMOS (1T == 2T exact)
  df_big <- data.frame(x1 = rnorm(400), x2 = rnorm(400), y = rnorm(400))
  rg_big <- ranger::ranger(y ~ x1 + x2, data = df_big, num.trees = 60, num.threads = 1, seed = 9)
  comp_big1 <- compile_biv_rf(rg_big)
  comp_big2 <- compile_biv_rf(rg_big)
  q_big <- data.frame(x1 = rnorm(2500), x2 = rnorm(2500))
  # Dense exact IMOS 1T vs 2T (fresh caches)
  d1 <- predict_biv_rf(comp_big1, q_big, imos_mem_mb = 64, n_threads = 1L)
  d2 <- predict_biv_rf(comp_big2, q_big, imos_mem_mb = 64, n_threads = 2L)
  expect_identical(serialize(d1, NULL), serialize(d2, NULL))
  # Tiled / compressed IMOS under tight memory cap 1T vs 2T (bit-identical to dense)
  comp_big1$cache_env <- new.env(parent = emptyenv())
  comp_big2$cache_env <- new.env(parent = emptyenv())
  t1 <- predict_biv_rf(comp_big1, q_big, imos_mem_mb = 0.25, n_threads = 1L)
  t2 <- predict_biv_rf(comp_big2, q_big, imos_mem_mb = 0.25, n_threads = 2L)
  expect_identical(serialize(t1, NULL), serialize(t2, NULL))
  expect_identical(serialize(t1, NULL), serialize(d1, NULL))

  # Interventional & conditional Shapley after predict_biv_rf must remain exact
  bun <- as_biv_esm_bundle(list(comp), weights = 1, vars = c("x1", "x2"))
  sh_int  <- bivrf_shapley(bun, background = df[1:30, 1:2], newdata = q[1:25, ], n_threads = 1L)
  sh_int2 <- bivrf_shapley(bun, background = df[1:30, 1:2], newdata = q[1:25, ], n_threads = 2L)
  expect_identical(serialize(sh_int$shapley, NULL), serialize(sh_int2$shapley, NULL))
  expect_equal(unname(sh_int$baseline + rowSums(sh_int$shapley)), unname(sh_int$pred), tolerance = 1e-12)

  sh_cond1 <- bivrf_shapley(bun, background = df[1:30, 1:2], newdata = q[1:25, ],
                            type = "conditional", n_threads = 1L)
  sh_cond2 <- bivrf_shapley(bun, background = df[1:30, 1:2], newdata = q[1:25, ],
                            type = "conditional", n_threads = 2L)
  expect_identical(serialize(sh_cond1$shapley, NULL), serialize(sh_cond2$shapley, NULL))

  # ALE 1D and 2D without forcing IMOS LUT build (1T == 2T)
  ale1_t1 <- bivrf_ale(bun, background = df[, 1:2], vars = c("x1", "x2"), order = 1L, n_bins = 10L, n_threads = 1L)
  ale1_t2 <- bivrf_ale(bun, background = df[, 1:2], vars = c("x1", "x2"), order = 1L, n_bins = 10L, n_threads = 2L)
  expect_identical(serialize(ale1_t1$effects, NULL), serialize(ale1_t2$effects, NULL))

  ale2_t1 <- bivrf_ale(bun, background = df[, 1:2], vars = c("x1", "x2"), order = 2L, n_bins = 6L, n_threads = 1L)
  ale2_t2 <- bivrf_ale(bun, background = df[, 1:2], vars = c("x1", "x2"), order = 2L, n_bins = 6L, n_threads = 2L)
  expect_identical(serialize(ale2_t1$effects, NULL), serialize(ale2_t2$effects, NULL))
})

test_that("forced scalar vs runtime SIMD direct traversal is strictly 0.0-ULP bit-identical", {
  skip_if_not_installed("ranger")
  skip_if_not_installed("randomForest")

  set.seed(1107)
  n <- 150L
  df_reg <- data.frame(x1 = rnorm(n), x2 = rnorm(n), y = rnorm(n))
  df_bin <- data.frame(x1 = rnorm(n), x2 = rnorm(n), y = factor(sample(c("0", "1"), n, TRUE)))
  models <- list(
    reg  = list(comp = compile_biv_rf(ranger::ranger(y ~ x1 + x2, data = df_reg, num.trees = 40, num.threads = 1, seed = 1)), pos0 = 0L),
    prob = list(comp = compile_biv_rf(ranger::ranger(y ~ x1 + x2, data = df_bin, num.trees = 40, probability = TRUE, num.threads = 1, seed = 2)), pos0 = 1L),
    cls  = list(comp = compile_biv_rf(randomForest::randomForest(y ~ x1 + x2, data = df_bin, ntree = 40)), pos0 = 1L)
  )

  for (nm in names(models)) {
    comp <- models[[nm]]$comp
    pos0 <- models[[nm]]$pos0
    xp <- bivrfexact:::.ensure_biv_xptr(comp, pos0)
    sp <- bivrfexact:::bivrf_blob_splits_cpp(comp$compact_blob)
    s1_tie <- if (length(sp$all_s1) > 0L) sp$all_s1[1L] else 0.0
    s2_tie <- if (length(sp$all_s2) > 0L) sp$all_s2[1L] else 0.0

    edge_x1 <- c(s1_tie, -0.0, 0.0, -Inf, Inf, NA_real_, NaN, s1_tie - 1e-12, s1_tie + 1e-12)
    edge_x2 <- c(s2_tie,  0.0, -0.0, Inf, -Inf, 0.5,     1.0, s2_tie + 1e-12, s2_tie - 1e-12)

    for (len in c(0L, 1L, 2L, 3L, 4L, 5L, 7L, 8L, 9L, 15L, 16L, 17L, 63L, 64L, 65L, 257L)) {
      if (len == 0L) {
        X1 <- matrix(numeric(0), nrow = 0L, ncol = 1L)
        X2 <- matrix(numeric(0), nrow = 0L, ncol = 1L)
      } else {
        k_edge <- min(len, length(edge_x1))
        x1 <- c(edge_x1[seq_len(k_edge)], rnorm(len - k_edge))
        x2 <- c(edge_x2[seq_len(k_edge)], rnorm(len - k_edge))
        X1 <- matrix(x1, ncol = 1L)
        X2 <- matrix(x2, ncol = 1L)
      }
      r_simd <- bivrfexact:::predict_biv_cached_scalar_cpp(
        xp, X1, X2, TRUE, 1.0, "direct", 0.65, 1L, FALSE, 0
      )
      r_scal <- bivrfexact:::predict_biv_cached_scalar_cpp(
        xp, X1, X2, TRUE, 1.0, "direct", 0.65, 1L, TRUE, 0
      )
      expect_identical(
        serialize(r_simd$pred, NULL),
        serialize(r_scal$pred, NULL),
        info = sprintf("model=%s len=%d", nm, len)
      )
    }
  }
})

test_that("PSOCK worker auto-clamps .bivrf_resolve_threads() to 1L", {
  old_env <- Sys.getenv("ESMVERSE_PSOCK_WORKER", unset = NA_character_)
  on.exit({
    if (is.na(old_env)) Sys.unsetenv("ESMVERSE_PSOCK_WORKER") else Sys.setenv(ESMVERSE_PSOCK_WORKER = old_env)
  }, add = TRUE)

  Sys.setenv(ESMVERSE_PSOCK_WORKER = "1")
  expect_identical(bivrfexact:::.bivrf_resolve_threads(4L), 1L)
  Sys.setenv(ESMVERSE_PSOCK_WORKER = "TRUE")
  expect_identical(bivrfexact:::.bivrf_resolve_threads(4L), 1L)
  Sys.unsetenv("ESMVERSE_PSOCK_WORKER")

  # Real 1-worker PSOCK child (<= 2 cores, CRAN-safe) must auto-detect RSOCK/MASTER= and clamp to 1L
  cl <- parallel::makePSOCKcluster(1L)
  on.exit(try(parallel::stopCluster(cl), silent = TRUE), add = TRUE)
  parallel::clusterCall(cl, .libPaths, .libPaths())
  res <- parallel::clusterEvalQ(cl, {
    bivrfexact:::.bivrf_resolve_threads(4L)
  })[[1L]]
  expect_identical(res, 1L)
})
