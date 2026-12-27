##============================================================================##
## Compact synthetic forest corpus for every registered bivrfexact kernel ----
##============================================================================##
cycle1_bivrfexact_kernels <- function(n_threads = 1L) {
  # The tree layouts follow R/compile.R; no upstream model fitting is needed.
  had_seed <- exists('.Random.seed', envir = .GlobalEnv, inherits = FALSE)
  if (had_seed) saved_seed <- get('.Random.seed', envir = .GlobalEnv)
  on.exit({
    if (had_seed) assign('.Random.seed', saved_seed, envir = .GlobalEnv)
    else if (exists('.Random.seed', envir = .GlobalEnv, inherits = FALSE)) {
      rm('.Random.seed', envir = .GlobalEnv)
    }
  }, add = TRUE)
  set.seed(120208L)
  kernel <- function(name, ...) getFromNamespace(name, 'bivrfexact')(...)
  result <- list()

  # Runtime metadata is platform-specific; hash equality across platforms is not promised.
  result$has_openmp_cpp <- kernel('has_openmp_cpp')
  result$bivrf_simd_info_cpp <- kernel('bivrf_simd_info_cpp')
  status <- matrix(c(-3L, -3L, -3L, -1L, -1L, -1L, -1L), ncol = 1L)
  variable <- matrix(c(1L, 2L, 2L, 0L, 0L, 0L, 0L), ncol = 1L)
  split <- matrix(c(0, 0.2, -0.2, 0, 0, 0, 0), ncol = 1L)
  leaves <- matrix(c(0, 0, 0, 0.1, 0.3, 0.6, 0.8), ncol = 1L)
  left <- matrix(c(2L, 4L, 6L, 0L, 0L, 0L, 0L), ncol = 1L)
  right <- matrix(c(3L, 5L, 7L, 0L, 0L, 0L, 0L), ncol = 1L)
  flat <- kernel('flatten_rf_forest_cpp', 7L, status, variable, split,
                 NULL, left, right, leaves, TRUE)
  result$flatten_rf_forest_cpp <- flat
  result$flatten_ranger_forest_cpp <- kernel('flatten_ranger_forest_cpp',
    list(list(c(1L, 3L, 5L, 0L, 0L, 0L, 0L), c(2L, 4L, 6L, 0L, 0L, 0L, 0L))),
    list(c(0L, 1L, 1L, 0L, 0L, 0L, 0L)),
    list(c(0, 0.2, -0.2, 0.1, 0.3, 0.6, 0.8)), NULL,
    c(TRUE, TRUE), 1L, 1L, numeric(1L), integer(1L))
  result$audit_splits_cpp <- kernel('audit_splits_cpp', flat$node_var,
    flat$node_split, FALSE, FALSE, -1, 1, -1, 1, TRUE)

  # Include exact split boundaries, repeated scenarios and a missing query.
  query_x <- matrix(c(-1, 0, 1, runif(61L, -1, 1)), ncol = 2L)
  query_y <- matrix(c(-0.2, 0.2, NA_real_, runif(61L, -1, 1)), ncol = 2L)
  tree_arguments <- c(flat, list(leaf_probs = numeric(1L),
    is_cat1 = FALSE, is_cat2 = FALSE, ncat1 = 1L, ncat2 = 1L,
    leaf_mode = 1L, n_class = 1L, pos_class_0 = 0L))
  pointer <- do.call(getFromNamespace('build_biv_xptr_cpp', 'bivrfexact'), tree_arguments)
  cached <- kernel('predict_biv_cached_scalar_cpp', pointer, query_x, query_y,
                    TRUE, 1, 'direct', 0.8, n_threads, FALSE)
  # Requested thread count is execution metadata, not a numerical output.
  cached$stats$n_threads <- NULL
  # Pointer constructors are represented by their semantic prediction payload, not addresses.
  result$build_biv_xptr_cpp <- cached
  result$biv_xptr_valid_cpp <- kernel('biv_xptr_valid_cpp', pointer, 0L)
  result$predict_biv_cached_scalar_cpp <- cached
  result$predict_biv_forest_cpp <- do.call(
    getFromNamespace('predict_biv_forest_cpp', 'bivrfexact'),
    c(list(X1 = query_x, X2 = query_y), tree_arguments,
      list(scalar_output = TRUE, norm_votes = TRUE, scale = 1,
           engine = 'direct', fallback_ratio = 0.8, n_threads = n_threads)))

  result$predict_biv_forest_cpp$stats$n_threads <- NULL

  result$predict_biv_esm_fused_cpp <- lapply(0:2, function(aggregation) {
    kernel('predict_biv_esm_fused_cpp', list(pointer, pointer),
      list(query_x, query_y), c(0L, 0L), c(1L, 1L),
      list(0:1, 0:1), list(0:1, 0:1), c(0.25, 0.75), c(0.25, 0.5),
      aggregation, TRUE, 1, 'direct', 0.8, n_threads, FALSE, FALSE)
  })
  predictions <- matrix(runif(64L), ncol = 2L)
  mean_matrix <- matrix(0, nrow = 32L, ncol = 2L)
  m2_matrix <- matrix(0, nrow = 32L, ncol = 2L)
  weight_matrix <- matrix(0, nrow = 32L, ncol = 2L)
  kernel('bivrf_welford_update_cpp', mean_matrix, m2_matrix, weight_matrix,
         predictions, 1:2, 0.4, FALSE, 0.5, n_threads)
  kernel('bivrf_welford_update_cpp', mean_matrix, m2_matrix, weight_matrix,
         1 - predictions, 1:2, 0.6, TRUE, 0.25, n_threads)
  result$bivrf_welford_update_cpp <- list(mean = mean_matrix, m2 = m2_matrix,
                                         weight = weight_matrix)
  result$bivrf_weighted_median_cpp <- kernel('bivrf_weighted_median_cpp',
    cbind(as.numeric(predictions), as.numeric(1 - predictions),
          as.numeric(predictions * 0.5), as.numeric(predictions * 0.75)),
    c(0.1, 0.2, 0.3, 0.4), TRUE, n_threads)

  background <- list(seq(-1, 1, length.out = 9L), seq(1, -1, length.out = 9L))
  background_weights <- rep(1 / 9, 9L)
  query_vectors <- list(as.numeric(query_x[, 1L]), as.numeric(query_y[, 1L]))
  prep <- kernel('bivrf_shapley_prepare_cpp', list(pointer), background,
                  background_weights, 0L, 1L, 1, 1, n_threads)
  shapley <- kernel('bivrf_shapley_query_cpp', list(pointer), prep,
                     query_vectors, TRUE, n_threads)
  result$bivrf_shapley_prepare_cpp <- shapley
  result$bivrf_shapley_query_cpp <- shapley
  result$bivrf_shapley_esm_cpp <- kernel('bivrf_shapley_esm_cpp', list(pointer),
    background, background_weights, query_vectors, 0L, 1L, 1, 1, TRUE, n_threads)
  counts <- kernel('bivrf_bootstrap_counts_cpp', background_weights, 4L, 72L)
  result$bivrf_bootstrap_counts_cpp <- counts
  training <- cbind(1:12, rep(1:3, 4))
  result$bivrf_fit_exact_cpp <- kernel('bivrf_fit_exact_cpp', training,
    rep(0:1, 6), 91L, 6L, 1L, 2L, 17L, n_threads, TRUE, NULL)$trees
  extended <- kernel('bivrf_explain_prepare_cpp', prep, background, background_weights, counts, 1)
  point <- kernel('bivrf_shapley_query_cpp', list(pointer), prep, query_vectors, TRUE, n_threads, TRUE)
  conditional <- kernel('bivrf_explain_query_cpp', extended, query_vectors, point,
                         TRUE, FALSE, 3L, 3L, n_threads)
  result$bivrf_explain_prepare_cpp <- conditional
  result$bivrf_explain_query_cpp <- conditional
  result$bivrf_ale_pair_cpp <- lapply(1:2, function(order) kernel('bivrf_ale_pair_cpp',
    pointer, background[[1L]], background[[2L]], background_weights,
    c(-1, 0, 1), c(-1, 0, 1), as.integer(order), 0L, n_threads))

  # Format-2 compact_blob & ExactInt128 kernels
  blob <- kernel('pack_biv_blob_cpp', flat$tree_offset, flat$node_var,
                 flat$node_left, flat$node_right, flat$node_split, flat$leaf_val,
                 numeric(1L), FALSE, FALSE, 1L, 1L, 1L, 1L)
  result$pack_biv_blob_cpp <- blob
  result$validate_biv_blob_header_cpp <- kernel('validate_biv_blob_header_cpp', blob)
  result$bivrf_blob_splits_cpp <- kernel('bivrf_blob_splits_cpp', blob)
  result$audit_splits_blob_cpp <- kernel('audit_splits_blob_cpp', blob, -1, 1, -1, 1, TRUE)
  blob_ptr <- kernel('build_biv_xptr_from_blob_cpp', blob, 0L)
  blob_cached <- kernel('predict_biv_cached_scalar_cpp', blob_ptr, query_x, query_y,
                        TRUE, 1, 'direct', 0.8, n_threads, FALSE)
  blob_cached$stats$n_threads <- NULL
  result$build_biv_xptr_from_blob_cpp <- blob_cached
  comp_blob_stub <- list(compact_blob = blob)
  hyd_ptrs <- kernel('hydrate_biv_xptrs_batch_cpp', list(comp_blob_stub, comp_blob_stub),
                     c(0L, 0L), n_threads)
  hyd_pred <- kernel('predict_biv_cached_scalar_cpp', hyd_ptrs[[2L]], query_x, query_y,
                     TRUE, 1, 'direct', 0.8, n_threads, FALSE)
  hyd_pred$stats$n_threads <- NULL
  result$hydrate_biv_xptrs_batch_cpp <- hyd_pred
  pred_blob <- kernel('predict_biv_blob_cpp', query_x, query_y, blob, 0L, TRUE, TRUE, 1,
                      'direct', 0.8, n_threads)
  pred_blob$stats$n_threads <- NULL
  result$predict_biv_blob_cpp <- pred_blob
  result$test_exact_int128_parity_cpp <- kernel('test_exact_int128_parity_cpp',
    c(0, 0, 1, -1, 7, -7), c(0, 1234567, 987654321, 555555, 1, 999999),
    c(1L, 3L, 7L, 100L, 500L, 997L), c(0L, -10L, -20L, -56L, 5L, -30L))

  result[sort(names(result))]
}
