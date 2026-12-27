#' Inspect Stored Split Thresholds of a Bivariate Random Forest
#'
#' Inspects the actual stored unique split thresholds of a bivariate Random Forest
#' (either globally across the forest or restricted to the range of supplied query
#' values `x1`, `x2`). Useful for diagnosing split density and determining whether
#' a fixed-cap threshold grid would trigger quantile thinning.
#'
#' @param object A `randomForest`, `ranger`, or `biv_rf_compiled` object.
#' @param x1 Optional numeric/factor vector or matrix for predictor 1.
#' @param x2 Optional numeric/factor vector or matrix for predictor 2.
#' @param thin_cap Optional integer cap (e.g., `220L`) to flag whether either axis
#'   exceeds `thin_cap` unique thresholds in `[min, max]`.
#'
#' @return A one-row `data.frame` containing total stored splits, active half-open
#'   `[min, max)` splits, closed `[min, max]` splits, and thinning flag.
#' @references
#' Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.
#' https://doi.org/10.1023/A:1010933404324.
#'
#' Liaw, A. & Wiener, M. (2002). Classification and regression by randomForest.
#' *R News*, 2(3), 18-22. https://cran.r-project.org/doc/Rnews/Rnews_2002-3.pdf.
#' (R package `randomForest`.)
#'
#' Wright, M. N. & Ziegler, A. (2017). ranger: A fast implementation of random
#' forests for high dimensional data in C++ and R. *Journal of Statistical Software*,
#' 77(1), 1-17. https://doi.org/10.18637/jss.v077.i01. (R package `ranger`.)
#' @keywords internal
audit_biv_rf_splits <- function(object, x1 = NULL, x2 = NULL, thin_cap = 220L) {
  comp <- compile_biv_rf(object)
  has_bounds <- !is.null(x1) && !is.null(x2)
  mn1 <- NA_real_; mx1 <- NA_real_; mn2 <- NA_real_; mx2 <- NA_real_

  if (has_bounds) {
    ord1 <- !is.null(comp$is_ord) && isTRUE(comp$is_ord[1L])
    ord2 <- !is.null(comp$is_ord) && isTRUE(comp$is_ord[2L])
    c1 <- .coerce_axis_matrix(x1, comp$var_names[1L], comp$xlevels[[1L]], comp$is_cat[1L],
                              allow_ordered = ord1)
    c2 <- .coerce_axis_matrix(x2, comp$var_names[2L], comp$xlevels[[2L]], comp$is_cat[2L],
                              expected_dim = c(c1$nrow, c1$ncol), allow_ordered = ord2)
    ok <- !is.na(c1$mat) & !is.nan(c1$mat) & !is.na(c2$mat) & !is.nan(c2$mat)
    if (any(ok)) {
      if (!comp$is_cat[1L]) {
        v1 <- c1$mat[ok]
        mn1 <- min(v1); mx1 <- max(v1)
      }
      if (!comp$is_cat[2L]) {
        v2 <- c2$mat[ok]
        mn2 <- min(v2); mx2 <- max(v2)
      }
    } else {
      has_bounds <- FALSE
    }
  }

  res <- if (!is.null(comp$compact_blob)) {
    audit_splits_blob_cpp(
      blob       = comp$compact_blob,
      mn1        = if (is.na(mn1)) 0.0 else mn1,
      mx1        = if (is.na(mx1)) 0.0 else mx1,
      mn2        = if (is.na(mn2)) 0.0 else mn2,
      mx2        = if (is.na(mx2)) 0.0 else mx2,
      has_bounds = has_bounds
    )
  } else {
    audit_splits_cpp(
      node_var   = comp$node_var,
      node_split = comp$node_split,
      is_cat1    = comp$is_cat[1L],
      is_cat2    = comp$is_cat[2L],
      mn1        = if (is.na(mn1)) 0.0 else mn1,
      mx1        = if (is.na(mx1)) 0.0 else mx1,
      mn2        = if (is.na(mn2)) 0.0 else mn2,
      mx2        = if (is.na(mx2)) 0.0 else mx2,
      has_bounds = has_bounds
    )
  }

  exceeds_cap <- if (has_bounds && !is.null(thin_cap)) {
    (res$n_splits_closed_x1 > thin_cap) || (res$n_splits_closed_x2 > thin_cap)
  } else if (!is.null(thin_cap)) {
    (res$n_splits_total_x1 > thin_cap) || (res$n_splits_total_x2 > thin_cap)
  } else {
    NA
  }

  n_nd <- if (!is.null(comp$n_nodes)) as.integer(comp$n_nodes) else length(comp$node_var)

  data.frame(
    var1               = comp$var_names[1L],
    var2               = comp$var_names[2L],
    is_cat1            = comp$is_cat[1L],
    is_cat2            = comp$is_cat[2L],
    ntree              = comp$ntree,
    n_nodes            = n_nd,
    n_splits_total_x1  = res$n_splits_total_x1,
    n_splits_total_x2  = res$n_splits_total_x2,
    n_splits_active_x1 = res$n_splits_active_x1,
    n_splits_active_x2 = res$n_splits_active_x2,
    n_splits_closed_x1 = res$n_splits_closed_x1,
    n_splits_closed_x2 = res$n_splits_closed_x2,
    exceeds_thin_cap   = exceeds_cap,
    stringsAsFactors   = FALSE
  )
}

#' Exact Multi-Scenario Prediction for a Bivariate Random Forest
#'
#' Predicts a fitted bivariate `randomForest` or `ranger` model across single or
#' multi-scenario query inputs using **Sparse Exact Split-Cell Memoization** with
#' actual observed predictor pairs as cell representatives and early-abort adaptive
#' fallback to exact blocked tree-major (`t`-outer) C++17 traversal.
#'
#' @param object A `randomForest`, `ranger`, or `biv_rf_compiled` object.
#' @param x1 Numeric/factor vector or matrix (`n_cells x n_scenarios`) for predictor 1,
#'   or a `data.frame` containing both model predictors (when `x2` and `newdata` are `NULL`).
#' @param x2 Numeric/factor vector or matrix (`n_cells x n_scenarios`) for predictor 2.
#' @param newdata Optional `data.frame` containing each predictor named in `object` exactly once.
#' @param type Prediction type for classification models: `"prob"` (default; class
#'   probabilities / normalized votes), `"vote"` (raw or normalized vote counts),
#'   or `"response"` (predicted class factor using `cutoff`). Ignored for regression.
#' @param positive_class Optional single class label (e.g. `"1"`) or 1-based class
#'   index to extract a single class probability via the scalar fast path.
#' @param norm_votes Logical; if `TRUE` (default), divides vote sums by `ntree`.
#'   Set `FALSE` with `type = "vote"` to match `predict.randomForest(..., type = "vote", norm.votes = FALSE)`.
#' @param cutoff Optional numeric class cutoff vector for `type = "response"`.
#'   Defaults to the model's stored `cutoff` (or uniform cutoffs).
#' @param scale Numeric multiplier applied to continuous/probability predictions
#'   (default `1.0`, matching native `predict()`; set `1000.0` for `biomod2`/`ecospat` scale).
#' @param engine Prediction execution mode: `"auto"` (default; sparse exact memoization
#'   with early-abort adaptive fallback), `"sparse"` (force sparse exact memoization),
#'   or `"direct"` (force direct blocked tree-major evaluation).
#' @param fallback_ratio Numeric threshold in `(0, 1]` for early-abort fallback in
#'   `"auto"` mode (default `0.65`). Memoization aborts to `"direct"` if the occupied
#'   split-cell count exceeds `fallback_ratio * n_valid`.
#' @param n_threads Integer number of OpenMP threads (default `1L`). Parallelisation
#'   partitions occupied cells/queries into blocks while summing trees strictly in
#'   `1..ntree` order, guaranteeing bit-for-bit identical results across thread counts.
#' @param return_stats Logical; if `TRUE`, returns `list(predictions = ..., stats = ...)`.
#' @param imos_mem_mb Finite non-negative budget in MiB for IMOS lookup
#'   construction and lookup-planning buffers. Zero disables IMOS.
#'   `imos_bytes_used` reports this workspace. Cold tiles use a separate buffer
#'   of up to 65,536 queries, with 32 bytes per query on 64-bit platforms.
#'   `imos_cold_queries` counts all queries sent to cold tiles;
#'   `imos_cold_workspace_bytes` is the peak cold buffer size.
#'   `imos_peak_workspace_bytes` sums the two workspaces and excludes thread
#'   scratch, input and output arrays, and the compiled forest.
#' @details Automatic prediction uses dense, occupied-bin compressed, or
#'   64-by-64 tiled lookup when the query count and memory budget support it.
#'   Compression retains the original split boundaries. Cold tiles accumulate
#'   leaf values in the same 128-bit exact integer representation as hot tiles
#'   for bit-identical tiled lookup. Regression and probability leaves use an
#'   exact power-of-two binary mantissa representation when their non-zero
#'   absolute dynamic range is at most \eqn{2^{40}} (and within 128-bit sum
#'   bounds). Wider ranges retain the subtraction-free direct or sparse
#'   evaluator. The legacy interventional Shapley preparation uses portable
#'   double-double arithmetic for platform-invariant precision.
#'
#' @details
#' **Majority-vote ties (`ranger` classification):** For non-probability
#' `ranger` classification forests (`type = "response"`), `predict_biv_rf()`
#' breaks exact vote ties deterministically by class order, whereas
#' `ranger::predict.ranger()` resolves ties at random. Vote counts
#' (`type = "vote"`) and class probabilities (`type = "prob"`) are unaffected.
#'
#' @return A numeric vector, matrix, 3D array, or factor depending on `type`,
#'   `positive_class`, and input dimensionality (or a list with `$predictions` and
#'   `$stats` when `return_stats = TRUE`).
#' @references
#' Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.
#' https://doi.org/10.1023/A:1010933404324.
#'
#' Liaw, A. & Wiener, M. (2002). Classification and regression by randomForest.
#' *R News*, 2(3), 18-22. https://cran.r-project.org/doc/Rnews/Rnews_2002-3.pdf.
#' (Parity reference: `randomForest::predict.randomForest()`.)
#'
#' Wright, M. N. & Ziegler, A. (2017). ranger: A fast implementation of random
#' forests for high dimensional data in C++ and R. *Journal of Statistical Software*,
#' 77(1), 1-17. https://doi.org/10.18637/jss.v077.i01.
#' (Parity reference: `ranger::predict.ranger()`.)
#' @export
predict_biv_rf <- function(object,
                           x1 = NULL,
                           x2 = NULL,
                           newdata = NULL,
                           type = c("prob", "response", "vote"),
                           positive_class = NULL,
                           norm_votes = TRUE,
                           cutoff = NULL,
                           scale = 1.0,
                           engine = c("auto", "sparse", "direct"),
                           fallback_ratio = 0.65,
                           n_threads = 1L,
                           return_stats = FALSE,
                           imos_mem_mb = 64) {
  comp <- compile_biv_rf(object)
  type <- match.arg(type)
  engine <- match.arg(engine)
  if (!is.numeric(imos_mem_mb) || length(imos_mem_mb) != 1L ||
      !is.finite(imos_mem_mb) || imos_mem_mb < 0) {
    stop("`imos_mem_mb` must be a single finite non-negative numeric value.", call. = FALSE)
  }

  if (!is.numeric(scale) || length(scale) != 1L || !is.finite(scale)) {
    stop("`scale` must be a single finite numeric value.", call. = FALSE)
  }
  if (!is.numeric(fallback_ratio) || length(fallback_ratio) != 1L ||
      !is.finite(fallback_ratio) || fallback_ratio <= 0 || fallback_ratio > 1) {
    stop("`fallback_ratio` must be a single numeric value in (0, 1].", call. = FALSE)
  }
  n_threads <- .bivrf_resolve_threads(n_threads)

  # Allow predict_biv_rf(model, df) shorthand
  if (is.null(newdata) && is.data.frame(x1) && is.null(x2)) {
    newdata <- x1
    x1 <- NULL
  }

  from_df <- FALSE
  df_rn <- NULL
  if (!is.null(newdata)) {
    if (!is.data.frame(newdata)) {
      stop("`newdata` must be a data.frame.", call. = FALSE)
    }
    # Reject ambiguous names before [[ can silently take the first match.
    supplied <- names(newdata)
    missing_names <- setdiff(comp$var_names, supplied)
    ambiguous <- intersect(comp$var_names, supplied[duplicated(supplied)])
    problems <- character()
    if (length(missing_names)) {
      problems <- paste("missing required predictor(s):", paste(missing_names, collapse = ", "))
    }
    if (length(ambiguous)) {
      problems <- c(problems, paste("ambiguous predictor(s):", paste(ambiguous, collapse = ", ")))
    }
    if (length(problems)) {
      stop("`newdata` has ", paste(problems, collapse = ". "),
           ". Supply each trained predictor exactly once.", call. = FALSE)
    }
    x1 <- newdata[[comp$var_names[1L]]]
    x2 <- newdata[[comp$var_names[2L]]]
    from_df <- TRUE
    df_rn <- rownames(newdata)
  } else if (is.null(x1) || is.null(x2)) {
    stop("Supply either `newdata` (data.frame) or both `x1` and `x2`.", call. = FALSE)
  }

  ord1 <- !is.null(comp$is_ord) && isTRUE(comp$is_ord[1L])
  ord2 <- !is.null(comp$is_ord) && isTRUE(comp$is_ord[2L])
  c1 <- .coerce_axis_matrix(x1, comp$var_names[1L], comp$xlevels[[1L]], comp$is_cat[1L], allow_ordered = ord1)
  c2 <- .coerce_axis_matrix(x2, comp$var_names[2L], comp$xlevels[[2L]], comp$is_cat[2L],
                            expected_dim = c(c1$nrow, c1$ncol), allow_ordered = ord2)

  X1 <- c1$mat
  X2 <- c2$mat
  n  <- c1$nrow
  nsc <- c1$ncol
  was_mat <- c1$was_matrix && !from_df

  is_reg <- identical(comp$task, "regression")
  n_class <- length(comp$classes)
  pos_0 <- .resolve_positive_class(comp, positive_class)

  if (type == "response" && !is_reg && !is.null(pos_0)) {
    stop("`positive_class` cannot be combined with `type = 'response'`.", call. = FALSE)
  }

  scalar_output <- is_reg || (!is.null(pos_0))
  eff_norm <- if (is_reg) {
    TRUE
  } else if (type == "vote") {
    isTRUE(norm_votes)
  } else {
    TRUE
  }
  eff_scale <- if (!is_reg && type == "response") 1.0 else as.numeric(scale)

  if (scalar_output) {
    xp <- .ensure_biv_xptr(comp, if (is.null(pos_0)) 0L else pos_0)
    res_cpp <- predict_biv_cached_scalar_cpp(
      xp             = xp,
      X1             = X1,
      X2             = X2,
      norm_votes     = eff_norm,
      scale          = eff_scale,
      engine         = engine,
      fallback_ratio = as.numeric(fallback_ratio),
      n_threads      = n_threads,
      force_scalar   = FALSE,
      imos_mem_mb    = imos_mem_mb
    )
  } else if (!is.null(comp$compact_blob)) {
    res_cpp <- predict_biv_blob_cpp(
      X1             = X1,
      X2             = X2,
      blob           = comp$compact_blob,
      pos_class_0    = if (is.null(pos_0)) 0L else pos_0,
      scalar_output  = scalar_output,
      norm_votes     = eff_norm,
      scale          = eff_scale,
      engine         = engine,
      fallback_ratio = as.numeric(fallback_ratio),
      n_threads      = n_threads
    )
  } else {
    res_cpp <- predict_biv_forest_cpp(
      X1             = X1,
      X2             = X2,
      tree_offset    = comp$tree_offset,
      node_var       = comp$node_var,
      node_left      = comp$node_left,
      node_right     = comp$node_right,
      node_split     = comp$node_split,
      leaf_val       = comp$leaf_val,
      leaf_probs     = comp$leaf_probs,
      is_cat1        = comp$is_cat[1L],
      is_cat2        = comp$is_cat[2L],
      ncat1          = comp$ncat[1L],
      ncat2          = comp$ncat[2L],
      leaf_mode      = comp$leaf_mode,
      n_class        = if (is_reg) 1L else n_class,
      pos_class_0    = if (is.null(pos_0)) 0L else pos_0,
      scalar_output  = scalar_output,
      norm_votes     = eff_norm,
      scale          = eff_scale,
      engine         = engine,
      fallback_ratio = as.numeric(fallback_ratio),
      n_threads      = n_threads
    )
  }

  raw_pred <- res_cpp$pred
  if (is.null(res_cpp$stats$imos_bytes_used)) res_cpp$stats$imos_bytes_used <- 0
  if (is.null(res_cpp$stats$imos_cold_queries)) res_cpp$stats$imos_cold_queries <- 0
  if (is.null(res_cpp$stats$imos_cold_workspace_bytes)) res_cpp$stats$imos_cold_workspace_bytes <- 0
  if (is.null(res_cpp$stats$imos_peak_workspace_bytes)) res_cpp$stats$imos_peak_workspace_bytes <- 0

  if (scalar_output) {
    if (was_mat) {
      dimnames(raw_pred) <- c1$dimnames
      out <- raw_pred
    } else {
      out <- as.numeric(raw_pred[, 1L])
      if (!is.null(df_rn) && length(df_rn) == n) names(out) <- df_rn
    }
  } else if (type == "response") {
    use_cut <- if (!is.null(cutoff)) as.numeric(cutoff) else comp$cutoff
    if (is.null(use_cut)) use_cut <- rep(1 / n_class, n_class)
    if (length(use_cut) != n_class || any(!is.finite(use_cut) | use_cut <= 0)) {
      stop(sprintf("`cutoff` must be a positive numeric vector of length %d.", n_class), call. = FALSE)
    }
    scaled_votes <- sweep(raw_pred, 2L, use_cut, "/")
    na_row <- is.na(scaled_votes[, 1L])
    cls_idx <- rep(NA_integer_, nrow(scaled_votes))
    if (any(!na_row)) {
      cls_idx[!na_row] <- max.col(scaled_votes[!na_row, , drop = FALSE], ties.method = "first")
    }
    fac <- factor(cls_idx, levels = seq_len(n_class), labels = comp$classes)
    if (was_mat && nsc > 1L) {
      out <- matrix(as.character(fac), nrow = n, ncol = nsc, dimnames = c1$dimnames)
    } else {
      out <- fac
      if (!is.null(df_rn) && length(df_rn) == n) names(out) <- df_rn
    }
  } else {
    # Multiclass prob or vote: raw_pred is [tot x n_class]
    if (nsc == 1L) {
      out <- raw_pred
      rn <- if (!is.null(df_rn)) df_rn else if (!is.null(c1$dimnames)) c1$dimnames[[1L]] else NULL
      dimnames(out) <- list(rn, comp$classes)
    } else {
      out <- array(raw_pred, dim = c(n, nsc, n_class),
                   dimnames = list(
                     if (!is.null(c1$dimnames)) c1$dimnames[[1L]] else NULL,
                     if (!is.null(c1$dimnames)) c1$dimnames[[2L]] else NULL,
                     comp$classes
                   ))
    }
  }

  if (isTRUE(return_stats)) {
    res_obj <- list(predictions = out, stats = res_cpp$stats)
    return(.bivrf_attach_meta(
      res_obj,
      function_name   = "predict_biv_rf",
      engine_used     = res_cpp$stats$engine_used,
      split_grid_dims = c(x1 = as.integer(res_cpp$stats$n_splits_x1),
                          x2 = as.integer(res_cpp$stats$n_splits_x2)),
      n_threads       = n_threads,
      seed            = NA_integer_,
      imos_mem_mb     = imos_mem_mb,
      parity_ref      = .bivrf_parity_ref(.bivrf_bundle_backends(comp))
    ))
  }
  out
}
