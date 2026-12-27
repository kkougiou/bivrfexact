test_that("extreme weights, split cells, cache identity and scenario keys remain valid", {
  make_stump <- function(left, right) {
    structure(list(
      backend = "synthetic", task = "regression", leaf_mode = 1L,
      var_names = c("x1", "x2"), is_cat = c(FALSE, FALSE),
      is_ord = c(FALSE, FALSE), ncat = c(1L, 1L),
      xlevels = list(x1 = NULL, x2 = NULL), classes = character(), cutoff = NULL,
      ntree = 1L, tree_offset = c(0L, 3L),
      node_var = c(0L, -1L, -1L), node_left = c(1L, -1L, -1L),
      node_right = c(2L, 0L, 0L), node_split = c(0, 0, 0),
      leaf_val = c(0, left, right), leaf_probs = numeric(1),
      cache_env = new.env(parent = emptyenv())
    ), class = "biv_rf_compiled")
  }

  # Higham (1993) guard rejects cancellation-prone floating IMOS leaves and matches direct exactly
  m_cancel <- make_stump(1e12, 1e6 + 1e-8)
  x <- rep(c(-1, 1), 64L)
  a <- predict_biv_rf(m_cancel, x, rep(0, length(x)), engine = "auto", return_stats = TRUE)
  d <- predict_biv_rf(m_cancel, x, rep(0, length(x)), engine = "direct")
  expect_false(identical(a$stats$engine_used, "exact_imos_lut"))
  expect_equal(max(abs(a$predictions - d)), 0)

  # Rare background mass preserved via subtraction-free segment tree; dummy axiom holds
  s_rare <- bivrf_shapley(
    make_stump(0, 1e30),
    background = data.frame(x1 = c(-1, 1), x2 = c(0, 0)),
    background_weights = c(1, 1e-20),
    newdata = data.frame(x1 = -1, x2 = 0),
    return_interactions = TRUE
  )
  expect_equal(as.numeric(s_rare$shapley[1L, "x1"]), -1e10, tolerance = 1e-12)
  expect_equal(as.numeric(s_rare$shapley[1L, "x2"]), 0, tolerance = 1e-12)
  expect_equal(as.numeric(s_rare$interactions[1L, 1L]), 0, tolerance = 1e-12)

  # Overflow-safe weighted median, SD, and fused Welford aggregation at 1e308
  wm <- bivrfexact:::bivrf_weighted_median_cpp(matrix(c(1e308, 1e308), 1L), c(1, 1), TRUE, 1L)
  expect_equal(wm$median[1L], 1e308)
  expect_equal(wm$sd[1L], 0)

  bundle_big <- as_biv_esm_bundle(list(make_stump(1e308, 1e308), make_stump(1e308, 1e308)))
  p_med <- predict_biv_esm(bundle_big, env_data = data.frame(x1 = 0, x2 = 0), agg = "median", return_sd = TRUE)
  expect_equal(as.numeric(p_med$predictions), 1e308)
  expect_equal(as.numeric(p_med$sd), 0)

  bundle_opp <- as_biv_esm_bundle(list(make_stump(1e308, 1e308), make_stump(-1e308, -1e308)))
  p_mean <- predict_biv_esm(bundle_opp, env_data = data.frame(x1 = 0, x2 = 0), agg = "mean", return_sd = TRUE)
  expect_equal(as.numeric(p_mean$predictions), 0)
  expect_equal(as.numeric(p_mean$sd), 1e308, tolerance = 1e-12)

  # Scaled Welford accumulator in bivrf_welford_update_cpp avoids M2 overflow at +/-1e308
  mm <- matrix(0, 1L, 1L); m2 <- matrix(0, 1L, 1L); ws <- matrix(0, 1L, 1L); sc <- matrix(0, 1L, 1L)
  bivrfexact:::bivrf_welford_update_cpp(mm, m2, ws, matrix(1e308, 1L, 1L), integer(0), 0.5, FALSE, 0, 1L, sc)
  bivrfexact:::bivrf_welford_update_cpp(mm, m2, ws, matrix(-1e308, 1L, 1L), integer(0), 0.5, FALSE, 0, 1L, sc)
  expect_equal(mm[1L, 1L], 0)
  expect_equal(sc[1L, 1L] * sqrt(m2[1L, 1L] / ws[1L, 1L]), 1e308, tolerance = 1e-12)

  # Native bounds guards reject mismatched Welford matrices & empty fused maps cleanly
  expect_error(
    bivrfexact:::bivrf_welford_update_cpp(
      matrix(0, 1, 1), matrix(0, 0, 0), matrix(0, 0, 0),
      matrix(1, 1, 1), 1L, 1, FALSE, 0, 1L
    ),
    "wsum_mat"
  )
  m_ref <- make_stump(0, 1)
  xp_ref <- bivrfexact:::.ensure_biv_xptr(m_ref, 0L)
  expect_error(
    bivrfexact:::predict_biv_esm_fused_cpp(
      xptrs = list(xp_ref),
      var_mats = list(matrix(0, 1L, 2L), matrix(0, 1L, 2L)),
      var1_idx0 = 0L, var2_idx0 = 1L,
      rep_cols_0 = list(0L), map_cols_0 = list(integer(0)),
      weights = 1, pair_thresholds = 0.5, agg_mode = 0L,
      return_sd = FALSE, scale = 1, engine = "auto",
      fallback_ratio = 0.2, n_threads = 1L, force_scalar = FALSE, return_stats = FALSE
    ),
    "map_cols_0"
  )

  # Prepared Shapley cache rejects mismatched forest external pointers
  m_alt <- make_stump(1, 2)
  xp_alt <- bivrfexact:::.ensure_biv_xptr(m_alt, 0L)
  sh_cache <- bivrfexact:::bivrf_shapley_prepare_cpp(
    xptrs = list(xp_ref), bg_vecs = list(c(-1, 1), c(0, 0)), bg_weights = c(0.5, 0.5),
    var1_idx0 = 0L, var2_idx0 = 1L, model_weights = 1, scale = 1, n_threads = 1L
  )
  expect_error(
    bivrfexact:::bivrf_shapley_query_cpp(
      xptrs = list(xp_alt), prep_xp = sh_cache,
      q_vecs = list(0, 0), return_interactions = FALSE, n_threads = 1L
    ),
    "forest"
  )

  # Scenario key tuple encoding resists embedded carriage-return collisions (fused + fallback)
  b_key <- as_biv_esm_bundle(list(make_stump(0, 1)))
  env_k <- list(x1 = matrix(c(-1, 1), 1L), x2 = matrix(c(0, 0), 1L))
  sep <- intToUtf8(13L)
  keys <- list(x1 = c(paste0("a", sep, "b"), "a"), x2 = c("c", paste0("b", sep, "c")))
  p0 <- predict_biv_esm(b_key, env_k, auto_cache_columns = FALSE)
  p1 <- predict_biv_esm(b_key, env_k, scenario_keys = keys, auto_cache_columns = FALSE)
  expect_equal(as.numeric(p1), as.numeric(p0))

  # Heterogeneous fallback path exercises scaled Welford SD and scenario keys
  b_fb <- as_biv_esm_bundle(list(make_stump(0, 1e308), make_stump(0, -1e308)))
  b_fb$schema$levels_consistent <- FALSE
  p_fb <- predict_biv_esm(b_fb, env_k, scenario_keys = keys, return_sd = TRUE, auto_cache_columns = FALSE)
  expect_equal(as.numeric(p_fb$predictions), c(0, 0))
  expect_equal(as.numeric(p_fb$sd), c(0, 1e308), tolerance = 1e-12)
  keys_na <- list(x1 = c("a", NA_character_), x2 = c("c", "d"))
  expect_error(
    predict_biv_esm(b_fb, env_k, scenario_keys = keys_na, auto_cache_columns = FALSE),
    "scenario_keys"
  )

  # Empty valid background stops cleanly; safe midpoint handles (-Inf, finite)
  expect_error(
    bivrfexact:::bivrf_shapley_prepare_cpp(
      xptrs = list(xp_ref), bg_vecs = list(c(NA_real_, NA_real_), c(0, 0)), bg_weights = c(0.5, 0.5),
      var1_idx0 = 0L, var2_idx0 = 1L, model_weights = 1, scale = 1, n_threads = 1L
    ),
    "zero valid"
  )
  wm_inf <- bivrfexact:::bivrf_weighted_median_cpp(matrix(c(-Inf, 1.0), 1L), c(1, 1), FALSE, 1L)
  expect_true(is.infinite(wm_inf$median[1L]) && wm_inf$median[1L] < 0)
})
