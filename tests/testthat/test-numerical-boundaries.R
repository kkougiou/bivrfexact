##============================================================================##
## Numerical and parallel boundary checks ----
##============================================================================##

.v101_make_stump <- function(var0 = 0L, split = 0.0, left = 0.0, right = 1.0,
                             var_names = c("x1", "x2"),
                             leaf_mode = 1L, is_cat = c(FALSE, FALSE),
                             ncat = c(1L, 1L), xlevels = NULL) {
  if (is.null(xlevels)) {
    xlevels <- stats::setNames(list(NULL, NULL), var_names)
  }
  task <- if (leaf_mode == 1L) "regression" else if (leaf_mode == 2L) "probability" else "classification"
  classes <- if (leaf_mode == 1L) character(0) else c("0", "1")
  leaf_val <- if (leaf_mode == 1L) c(0.0, left, right) else numeric(1L)
  leaf_probs <- if (leaf_mode == 2L) c(1.0 - left, left, 1.0 - right, right) else numeric(1L)
  node_left <- if (leaf_mode == 2L) c(1L, 0L, 1L) else c(1L, -1L, -1L)
  node_right <- if (leaf_mode == 0L) c(2L, as.integer(left), as.integer(right)) else c(2L, 0L, 0L)
  structure(list(
    backend = "synthetic", task = task, leaf_mode = as.integer(leaf_mode),
    var_names = var_names, is_cat = is_cat, is_ord = c(FALSE, FALSE),
    ncat = as.integer(ncat), xlevels = xlevels, classes = classes,
    cutoff = if (leaf_mode == 1L) NULL else c(0.5, 0.5),
    ntree = 1L, tree_offset = c(0L, 3L),
    node_var = c(as.integer(var0), -1L, -1L),
    node_left = node_left, node_right = node_right,
    node_split = c(as.numeric(split), 0.0, 0.0),
    leaf_val = leaf_val, leaf_probs = leaf_probs,
    cache_env = new.env(parent = emptyenv())
  ), class = "biv_rf_compiled")
}

##============================================================================##
## ALE OpenMP raw-pointer safety (incl. ALTREP vectors) ----
##============================================================================##
test_that("bivrf_ale 1D and 2D with OpenMP 2T match 1T on ALTREP sequences", {
  skip_if_not_installed("ranger")
  set.seed(10101L)
  n <- 300L
  bg <- data.frame(x1 = as.numeric(seq_len(n)), x2 = stats::rnorm(n))
  mod <- ranger::ranger(y ~ x1 + x2, data = transform(bg, y = 0.01 * x1 * x2 + x2 ^ 2),
                        num.trees = 24L, num.threads = 1L, seed = 10101L)
  strip_meta <- function(x) { attr(x, "esmverse_meta") <- NULL; x }
  for (ord in 1:2) {
    a1 <- bivrf_ale(mod, bg, order = ord, n_bins = 10L, n_threads = 1L)
    a2 <- bivrf_ale(mod, bg, order = ord, n_bins = 10L, n_threads = 2L)
    expect_identical(strip_meta(a1), strip_meta(a2))
  }
})

##============================================================================##
## OpenMP weighted median pre-allocated buffers & edges ----
##============================================================================##
test_that("weighted median OpenMP handles empty and >= 4096 rows bit-identically", {
  empty_res <- bivrfexact:::bivrf_weighted_median_cpp(matrix(numeric(0), 0L, 3L), c(1, 2, 3), TRUE, 2L)
  expect_length(empty_res$median, 0L)
  expect_length(empty_res$sd, 0L)

  set.seed(10102L)
  mat <- matrix(stats::runif(5000L * 5L), nrow = 5000L, ncol = 5L)
  w <- c(0.1, 0.2, 0.2, 0.25, 0.25)
  r1 <- bivrfexact:::bivrf_weighted_median_cpp(mat, w, TRUE, 1L)
  r2 <- bivrfexact:::bivrf_weighted_median_cpp(mat, w, TRUE, 2L)
  expect_identical(r1, r2)
})

##============================================================================##
## Categorical bounds, bin_val_safe, NaN sort & ingress ----
##============================================================================##
test_that("out-of-range categorical codes return NA and never corrupt memoization", {
  # Categorical x1 with 3 levels; bitmask 1 (bit 0 -> level 1 goes left = 0.2, levels 2..3 go right = 0.8)
  cm <- .v101_make_stump(
    var0 = 0L, split = 1.0, left = 0.2, right = 0.8,
    leaf_mode = 2L, is_cat = c(TRUE, FALSE), ncat = c(3L, 1L),
    xlevels = list(x1 = c("A", "B", "C"), x2 = NULL)
  )
  # Invalid code 54, 0, 1.5, Inf placed BEFORE valid code 3 (ncat) and 1:
  # Old predict_biv_forest_cpp clamped 54 -> cell 2 (level 3) and 0 -> cell 0 (level 1),
  # corrupting memoized predictions for valid queries!
  X1 <- matrix(c(54, 0, 1.5, Inf, 1, 2, 3), ncol = 1L)
  X2 <- matrix(rep(0, 7L), ncol = 1L)
  for (eng in c("auto", "sparse", "direct")) {
    res <- bivrfexact:::predict_biv_forest_cpp(
      X1 = X1, X2 = X2,
      tree_offset = cm$tree_offset, node_var = cm$node_var,
      node_left = cm$node_left, node_right = cm$node_right,
      node_split = cm$node_split, leaf_val = cm$leaf_val,
      leaf_probs = cm$leaf_probs,
      is_cat1 = TRUE, is_cat2 = FALSE, ncat1 = 3L, ncat2 = 1L,
      leaf_mode = 2L, n_class = 2L, pos_class_0 = 1L,
      scalar_output = TRUE, norm_votes = TRUE, scale = 1.0,
      engine = eng, fallback_ratio = 0.99, n_threads = 1L
    )
    preds <- as.numeric(res$pred)
    expect_true(all(is.na(preds[1:4])))
    expect_equal(preds[5:7], c(0.2, 0.8, 0.8), tolerance = 1e-15)
  }
})

test_that("bin_val_safe aligns with valid_cat_code and prevents ExpectationTable OOB", {
  cm <- .v101_make_stump(
    var0 = 0L, split = 1.0, left = 0.2, right = 0.8,
    leaf_mode = 2L, is_cat = c(TRUE, FALSE), ncat = c(3L, 1L),
    xlevels = list(x1 = c("A", "B", "C"), x2 = NULL)
  )
  xp <- bivrfexact:::.ensure_biv_xptr(cm, 1L)
  bg <- list(c(1, 2, 3, 1, 2, 3), c(0, 0.5, 1, -0.5, 0.2, 0.8))
  w <- rep(1 / 6, 6L)
  prep <- bivrfexact:::bivrf_shapley_prepare_cpp(list(xp), bg, w, 0L, 1L, 1.0, 1.0, 1L)
  ext <- bivrfexact:::bivrf_explain_prepare_cpp(prep, bg, w, matrix(numeric(0), 6L, 0L), 1.0)
  # Pass perturbed non-integer categorical code 1 + 1e-10 (previously accepted by bin_val_safe
  # but rejected by valid_cat_code -> mapping[i] == -1 -> heap OOB in ExpectationTable::build)
  q_pert <- list(c(1 + 1e-10, 2.0), c(0.0, 0.0))
  pt <- bivrfexact:::bivrf_shapley_query_cpp(list(xp), prep, q_pert, FALSE, 1L, TRUE)
  expect_true(is.na(pt$pred[1L]))
  expect_true(is.finite(pt$pred[2L]))
  # Even with a forged finite point result, bivrf_explain_query_cpp must stay safe (no crash/OOB)
  pt_forged <- pt
  pt_forged$pred[1L] <- 0.5
  pt_forged$pair_predictions[1L, 1L] <- 0.5
  pt_forged$shapley[1L, ] <- c(0.0, 0.0)
  res <- bivrfexact:::bivrf_explain_query_cpp(ext, q_pert, pt_forged, TRUE, FALSE, 3L, 3L, 1L)
  expect_true(all(is.na(res$shapley[1L, ])))
  expect_true(all(is.finite(res$shapley[2L, ])))
})

test_that("C++ ingress checks reject malformed inputs and NaN split thresholds safely", {
  # audit_splits_cpp length mismatch & NaN split guard
  expect_error(
    bivrfexact:::audit_splits_cpp(c(0L, 1L), c(0.5), FALSE, FALSE, 0, 1, 0, 1, FALSE),
    "equal length"
  )
  aud_nan <- bivrfexact:::audit_splits_cpp(c(0L, 0L, 1L), c(NaN, 0.5, NaN), FALSE, FALSE, 0, 1, 0, 1, TRUE)
  expect_identical(aud_nan$n_splits_total_x1, 1L)
  expect_identical(aud_nan$n_splits_total_x2, 0L)

  # Invalid agg_mode / engine in fused & cached scalar C++ exports
  cm <- .v101_make_stump()
  xp <- bivrfexact:::.ensure_biv_xptr(cm, 0L)
  expect_error(
    bivrfexact:::predict_biv_cached_scalar_cpp(xp, matrix(0, 2, 1), matrix(0, 2, 1),
                                               TRUE, 1.0, "bogus", 0.5, 1L),
    "engine"
  )
  expect_error(
    bivrfexact:::predict_biv_esm_fused_cpp(
      list(xp), list(matrix(0, 2, 1), matrix(0, 2, 1)), 0L, 1L,
      list(0L), list(0L), 1.0, 0.5, 99L, FALSE, 1.0, "auto", 0.5, 1L
    ),
    "agg_mode"
  )
  # Coerced integer matrices/vectors remain valid (no use-after-free)
  res_int <- bivrfexact:::predict_biv_esm_fused_cpp(
    list(xp), list(matrix(c(-1L, 1L), 2L, 1L), matrix(c(0L, 0L), 2L, 1L)),
    0L, 1L, list(0L), list(0L), 1.0, 0.5, 0L, FALSE, 1.0, "auto", 0.5, 1L
  )
  expect_equal(as.numeric(res_int$predictions), c(0.0, 1.0), tolerance = 1e-15)
})

##============================================================================##
## Non-inverted median & committee PDP + schema ----
##============================================================================##
test_that("median and committee PDP aggregate pairs BEFORE averaging over reference rows", {
  # 3 equal-weight pairs depending on non-focal x2 (split at 0) with 2 reference rows x2 = c(-1, +1):
  #   Row 1 (x2 = -1): pairs predict (0.0, 0.0, 1.0) -> row median = 0.0
  #   Row 2 (x2 = +1): pairs predict (1.0, 0.0, 0.0) -> row median = 0.0
  # True Friedman PDP of weighted median = mean(0.0, 0.0) = 0.0.
  # Inverted (old) code averaged pairs first -> (0.5, 0.0, 0.5) -> median = 0.5!
  m1 <- .v101_make_stump(var0 = 1L, split = 0.0, left = 0.0, right = 1.0, var_names = c("x1", "x2"))
  m2 <- .v101_make_stump(var0 = 1L, split = 0.0, left = 0.0, right = 0.0, var_names = c("x1", "x2"))
  m3 <- .v101_make_stump(var0 = 1L, split = 0.0, left = 1.0, right = 0.0, var_names = c("x1", "x2"))
  bun_med <- as_biv_esm_bundle(list(m1, m2, m3), weights = c(1, 1, 1), vars = c("x1", "x2", "x3"))
  ref_df <- data.frame(x1 = c(-1, 1), x2 = c(-1, 1), x3 = c(0, 1))

  rc_med_1d <- bivrf_response_curve(bun_med, ref_df, vars = "x1", type = "1d", n_grid = 5L,
                                    fixed_method = "pdp", agg = "median", return_sd = TRUE)
  expect_equal(rc_med_1d$pred, rep(0.0, 5L), tolerance = 1e-14)
  expect_identical(names(rc_med_1d), c("variable", "x_num", "x_label", "pred", "sd"))

  rc_med_2d <- bivrf_response_curve(bun_med, ref_df, vars = c("x1", "x3"), type = "2d", n_grid = 5L,
                                    fixed_method = "pdp", agg = "median", return_sd = TRUE)
  expect_equal(rc_med_2d$pred, rep(0.0, nrow(rc_med_2d)), tolerance = 1e-14)
  expect_identical(names(rc_med_2d), c("var1", "var2", "x1", "x2", "pred", "sd"))

  # Committee counterexample (A19):
  # Single/paired models predict 0.2 on row 1 (vote 0) and 0.9 on row 2 (vote 1) at cutoff 0.5.
  # True Friedman PDP of committee = mean(0, 1) = 0.5.
  # Inverted (old) code averaged first -> 0.55 >= 0.5 -> returned 1.0!
  mc1 <- .v101_make_stump(var0 = 1L, split = 0.0, left = 0.2, right = 0.9, var_names = c("x1", "x2"))
  bun_comm <- as_biv_esm_bundle(list(mc1), weights = 1.0, vars = c("x1", "x2", "x3"))
  rc_comm_1d <- bivrf_response_curve(bun_comm, ref_df, vars = "x1", type = "1d", n_grid = 5L,
                                     fixed_method = "pdp", agg = "committee", return_sd = TRUE)
  expect_equal(rc_comm_1d$pred, rep(0.5, 5L), tolerance = 1e-14)
  expect_equal(rc_comm_1d$sd, rep(0.0, 5L), tolerance = 1e-14)

  # Committee return_sd MUST be computed on binary votes, NOT unthresholded continuous predictions:
  # Two models predict 0.6 and 0.9 everywhere (both >= 0.5 -> both vote 1.0 -> binary-vote SD == 0.0!).
  ma <- .v101_make_stump(var0 = 1L, split = 0.0, left = 0.6, right = 0.6, var_names = c("x1", "x2"))
  mb <- .v101_make_stump(var0 = 1L, split = 0.0, left = 0.9, right = 0.9, var_names = c("x1", "x2"))
  bun_votes_agree <- as_biv_esm_bundle(list(ma, mb), weights = c(1, 1), vars = c("x1", "x2"))
  rc_agree <- bivrf_response_curve(bun_votes_agree, ref_df[, c("x1", "x2")], vars = "x1", type = "1d",
                                   n_grid = 5L, fixed_method = "pdp", agg = "committee",
                                   scale = 1000.0, return_sd = TRUE)
  expect_equal(rc_agree$pred, rep(1000.0, 5L), tolerance = 1e-12)
  expect_equal(rc_agree$sd, rep(0.0, 5L), tolerance = 1e-12)

  # When one model always votes 0 (0.2) and the other always votes 1 (0.9), binary-vote SD == 0.5 * scale!
  mlo <- .v101_make_stump(var0 = 1L, split = 0.0, left = 0.2, right = 0.2, var_names = c("x1", "x2"))
  bun_votes_split <- as_biv_esm_bundle(list(mlo, mb), weights = c(1, 1), vars = c("x1", "x2"))
  rc_split <- bivrf_response_curve(bun_votes_split, ref_df[, c("x1", "x2")], vars = "x1", type = "1d",
                                   n_grid = 5L, fixed_method = "pdp", agg = "committee",
                                   scale = 1000.0, return_sd = TRUE)
  expect_equal(rc_split$pred, rep(500.0, 5L), tolerance = 1e-12)
  expect_equal(rc_split$sd, rep(500.0, 5L), tolerance = 1e-12)
})

##============================================================================##
## Monotonic cond_log_density & Kish n_eff weighted bootstrap ----
##============================================================================##
test_that("cond_log_density decays strictly monotonically across 10*h_fixed without jump", {
  # Boundary case: 1 point at x_max and 15 points clustered just below x_max
  cm <- .v101_make_stump(var0 = 0L, split = 0.0, left = 0.0, right = 1.0)
  bg_x1 <- c(seq(-2.0, 0.0, length.out = 20L), rep(1.98, 15L), 2.0)
  bg <- data.frame(x1 = bg_x1, x2 = seq(-1.0, 1.0, length.out = length(bg_x1)))
  h_fixed <- 1.06 * stats::sd(bg_x1) * (length(bg_x1) ^ (-0.2))

  # Sweep finely across [x_max + 8*h, x_max + 12*h] (crossing 10*h_fixed)
  q_x1 <- max(bg_x1) + seq(8.0, 12.0, by = 0.05) * h_fixed
  qs <- data.frame(x1 = q_x1, x2 = rep(0.0, length(q_x1)))
  sh <- bivrf_shapley(cm, bg, newdata = qs, type = "conditional", cond_method = "kde",
                      k_min = 15L, n_threads = 1L)
  ld <- as.numeric(sh$cond_log_density[, "x1"])
  expect_true(all(is.finite(ld)))
  expect_true(all(diff(ld) < 0))

  # Verify exact agreement with full-background log-sum-exp oracle
  w_bg <- rep(1 / length(bg_x1), length(bg_x1))
  oracle_ld <- vapply(q_x1, function(q) {
    lp <- log(w_bg) - 0.5 * ((bg_x1 - q) / h_fixed) ^ 2
    m <- max(lp)
    m + log(sum(exp(lp - m)))
  }, numeric(1))
  expect_equal(ld, oracle_ld, tolerance = 1e-12)
})

test_that("unequal-weight bootstrap scales draw count and SE via Kish n_eff", {
  cm <- .v101_make_stump(var0 = 0L, split = 0.0, left = 0.0, right = 1.0)
  set.seed(10109L)
  n_bg <- 100L
  bg <- data.frame(x1 = c(1.0, rep(c(-1.0, 1.0), length.out = n_bg - 1L)), x2 = rep(0.0, n_bg))
  w_skew <- c(100.0, rep(1.0, n_bg - 1L))
  p_skew <- w_skew / sum(w_skew)
  n_eff <- 1 / sum(p_skew ^ 2) # ~ 3.92 -> round(n_eff) = 4L

  counts_skew <- bivrfexact:::bivrf_bootstrap_counts_cpp(w_skew, 20L, 7L)
  expect_identical(colSums(counts_skew), rep(as.double(round(n_eff)), 20L))

  counts_unif <- bivrfexact:::bivrf_bootstrap_counts_cpp(rep(1.0, n_bg), 20L, 7L)
  expect_identical(colSums(counts_unif), rep(as.double(n_bg), 20L))

  # Bootstrap SE of baseline / phi_1 under skewed weights matches theoretical sqrt(Var_p / n_eff)
  q <- data.frame(x1 = 1.0, x2 = 0.0)
  sh_boot <- bivrf_shapley(cm, bg, newdata = q, background_weights = w_skew,
                           background_boot = 400L, seed = 42L, n_threads = 1L)
  # f(x1) is Bernoulli with p_one = sum(p_skew[bg$x1 > 0]); phi1(q) = 1 - E[f(X1)]
  p_one <- sum(p_skew[bg$x1 > 0])
  se_theory_neff <- sqrt(p_one * (1 - p_one) / round(n_eff))
  se_wrong_nbg <- sqrt(p_one * (1 - p_one) / n_bg)
  obs_se <- as.numeric(sh_boot$shapley_se[1L, "x1"])
  expect_gt(obs_se, 3.0 * se_wrong_nbg)
  expect_lt(abs(obs_se - se_theory_neff) / se_theory_neff, 0.25)
})

##============================================================================##
## Portable IMOS, tiny probabilities & tile parity ----
##============================================================================##
test_that("tiny probabilities are batch-size invariant and tiles are bit-identical", {
  # Tiny probabilities (1e-18 vs 2e-18): previously crushed to 0.0 by 2^56 fixed-point at count >= 1024!
  cm_tiny <- .v101_make_stump(var0 = 0L, split = 0.0, left = 1e-18, right = 2e-18, leaf_mode = 2L)
  q_small <- data.frame(x1 = rep(c(-1, 1), 50L), x2 = 0)
  q_large <- data.frame(x1 = rep(c(-1, 1), 1024L), x2 = 0)
  p_small <- predict_biv_rf(cm_tiny, newdata = q_small, positive_class = "1", return_stats = TRUE)
  p_large <- predict_biv_rf(cm_tiny, newdata = q_large, positive_class = "1", return_stats = TRUE)
  expect_identical(p_large$stats$engine_used, "exact_imos_lut")
  expect_identical(unname(p_large$predictions[seq_len(100L)]), unname(p_small$predictions))
  expect_identical(unname(p_large$predictions[1:2]), c(1e-18, 2e-18))

  # Extreme dynamic-range probability forest (1.0 vs 1e-18, ratio > 2^40): routes safely & stays invariant
  cm_wide <- .v101_make_stump(var0 = 0L, split = 0.0, left = 1e-18, right = 1.0, leaf_mode = 2L)
  pw_small <- predict_biv_rf(cm_wide, newdata = q_small, positive_class = "1")
  pw_large <- predict_biv_rf(cm_wide, newdata = q_large, positive_class = "1", return_stats = TRUE)
  expect_false(grepl("imos", pw_large$stats$engine_used))
  expect_identical(unname(pw_large$predictions[seq_len(100L)]), unname(pw_small))

  # Hot and cold tiles in tiled_imos_lut are 0.0-ULP bit-identical to dense exact_imos_lut
  skip_if_not_installed("ranger")
  set.seed(10125L)
  dat <- data.frame(x1 = stats::rnorm(600L), x2 = stats::rnorm(600L))
  dat$y <- factor(ifelse(dat$x1 + dat$x2 > 0, "1", "0"), levels = c("0", "1"))
  rg <- ranger::ranger(y ~ x1 + x2, data = dat, probability = TRUE,
                       num.trees = 40L, min.node.size = 5L, num.threads = 1L, seed = 10125L)
  comp <- compile_biv_rf(rg)
  u <- stats::rnorm(4096L)
  q_tile <- data.frame(x1 = u, x2 = 0.85 * u + 0.3 * stats::rnorm(4096L))
  p_dense <- predict_biv_rf(comp, newdata = q_tile, positive_class = "1", imos_mem_mb = 64, return_stats = TRUE)
  p_tiled <- predict_biv_rf(comp, newdata = q_tile, positive_class = "1", imos_mem_mb = 0.3, return_stats = TRUE)
  expect_identical(p_tiled$stats$engine_used, "tiled_imos_lut")
  expect_identical(p_dense$predictions, p_tiled$predictions)

  # Deep 1000-tree probability forest engages portable double-double Shapley LUT cleanly
  rg_deep <- ranger::ranger(y ~ x1 + x2, data = dat[1:120, ], probability = TRUE,
                            num.trees = 1000L, min.node.size = 20L, num.threads = 1L, seed = 10126L)
  sh_deep <- bivrf_shapley(rg_deep, dat[1:40, c("x1", "x2")], newdata = dat[41:50, c("x1", "x2")],
                           positive_class = "1", n_threads = 1L)
  expect_lte(sh_deep$metadata$max_efficiency_err, 1e-12)
})

##============================================================================##
## Central CRAN core-cap resolver ----
##============================================================================##
test_that(".bivrf_resolve_threads caps at <= 2L under _R_CHECK_LIMIT_CORES_", {
  old_lim <- Sys.getenv("_R_CHECK_LIMIT_CORES_", unset = NA_character_)
  old_nc  <- Sys.getenv("NOT_CRAN", unset = NA_character_)
  old_omp <- Sys.getenv("OMP_THREAD_LIMIT", unset = NA_character_)
  on.exit({
    if (is.na(old_lim)) Sys.unsetenv("_R_CHECK_LIMIT_CORES_") else Sys.setenv("_R_CHECK_LIMIT_CORES_" = old_lim)
    if (is.na(old_nc))  Sys.unsetenv("NOT_CRAN")              else Sys.setenv("NOT_CRAN" = old_nc)
    if (is.na(old_omp)) Sys.unsetenv("OMP_THREAD_LIMIT")      else Sys.setenv("OMP_THREAD_LIMIT" = old_omp)
  }, add = TRUE)

  Sys.unsetenv("OMP_THREAD_LIMIT")
  Sys.setenv("_R_CHECK_LIMIT_CORES_" = "TRUE")
  Sys.unsetenv("NOT_CRAN")
  expect_identical(bivrfexact:::.bivrf_resolve_threads(8L), 2L)
  expect_identical(bivrfexact:::.bivrf_resolve_threads(1L), 1L)

  Sys.setenv("NOT_CRAN" = "true")
  expect_identical(bivrfexact:::.bivrf_resolve_threads(8L), 8L)

  Sys.setenv("OMP_THREAD_LIMIT" = "3")
  expect_identical(bivrfexact:::.bivrf_resolve_threads(8L), 3L)

  expect_error(bivrfexact:::.bivrf_resolve_threads(0L), "positive integer")
  expect_error(bivrfexact:::.bivrf_resolve_threads(2.5), "positive integer")
})
