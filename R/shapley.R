#' Bivariate Shapley Values, Conditional Expectations and Background Uncertainty
#'
#' Computes exact interventional Shapley feature contributions (\eqn{\phi_j})
#' and exact 2D pairwise interaction terms (\eqn{\Delta_{ij}}) over a fixed
#' empirical background distribution for a single bivariate Random Forest
#' (`randomForest`, `ranger`, or `biv_rf_compiled`) or a weighted-mean
#' `biv_esm_bundle`, directly from the cached 2D IMOS lookup table (with
#' automatic Higham-certified cancellation-safe direct fallback on extreme
#' dynamic-range regression leaves). For a bivariate submodel
#' \eqn{f_k(x_1, x_2)} with normalised bundle weight \eqn{\tilde{w}_k},
#' exact interventional marginal expectations are evaluated over the weighted
#' empirical background via subtraction-free 1D/2D non-negative segment trees,
#' yielding \eqn{\phi_j(x) = \sum_k \tilde{w}_k \phi_{k,j}(x)} and
#' unordered-pair total interaction effects
#' \eqn{\Delta_{12,k}(x) = f_k(x_1, x_2) - E[f_k(x_1, X_2)] - E[f_k(X_1, x_2)] + E[f_k(X_1, X_2)] = 2 \Phi_{12,k}(x)}
#' (twice the Lundberg et al., 2020 off-diagonal SHAP interaction index
#' \eqn{\Phi_{12,k}}, so the full functional-ANOVA decomposition holds with
#' unit weight). Interventional attribution satisfies Shapley efficiency
#' (\eqn{\phi_0 + \sum_j \phi_j(x) = \hat{y}(x)}), dummy invariance, zero
#' Monte Carlo error over the supplied background, and bit-identical
#' determinism across `n_threads`. Estimated local conditional attribution is
#' available with `type = "conditional"` (`cond_method = "kde"` or `"knn"`);
#' dummy invariance applies strictly to the interventional estimator.
#'
#' @param object A `biv_esm_bundle`, `biv_rf_compiled`, `randomForest`, or
#'   `ranger` bivariate model.
#' @param background Reference `data.frame` (or `terra::SpatRaster`) supplying
#'   the empirical background distribution over which marginal interventional
#'   expectations are computed. Must contain all model predictors.
#' @param newdata Query `data.frame`, named list of equal-length numeric/factor
#'   vectors, or `terra::SpatRaster` at which Shapley values are evaluated.
#'   Defaults to the original `background` object when `NULL`.
#' @param background_weights Optional non-negative finite numeric weight vector
#'   matching the rows/cells of `background` (defaults to uniform weights).
#' @param positive_class Positive class label or 1-based index for single
#'   classification/probability forests (ignored for `biv_esm_bundle`, which uses
#'   its stored `positive_class`, and for regression forests).
#' @param scale Numeric prediction scale multiplier (default `1.0`).
#' @param return_interactions Logical; if `TRUE`, also returns per-pair weighted
#'   unordered-pair 2D interaction terms
#'   \eqn{\tilde{w}_k \Delta_{12,k}(x) = 2 \tilde{w}_k \Phi_{12,k}(x)}
#'   (default `FALSE`).
#' @param max_bg_cells Maximum background cells sampled when `background` is a
#'   `terra::SpatRaster` (default `50000L`; deterministic cell-ID sampling if
#'   larger, preserving `background_weights` alignment).
#' @param chunk_rows Number of raster rows processed per chunk when `newdata` is
#'   a `terra::SpatRaster` (default `256L`).
#' @param filename Optional output file path (e.g. `.tif`) for bounded-memory
#'   disk-streaming when `newdata` is a `terra::SpatRaster`. Writes Shapley
#'   layers plus `"pred"` (and `"inter_*"` layers if `return_interactions = TRUE`)
#'   to disk chunk-by-chunk using `terra::writeStart()`.
#' @param overwrite Logical; passed to `terra::writeStart()` when `filename` is
#'   supplied (default `FALSE`).
#' @param wopt Optional list of write options passed to `terra::writeStart()`.
#' @param n_threads Integer OpenMP threads (default `1L`).
#' @param type Exact interventional (default) or estimated conditional
#'   two-player attribution.
#' @param cond_method Conditional expectation estimator: Gaussian kernel
#'   density (`"kde"`) or one-dimensional k-nearest neighbours (`"knn"`).
#' @param bw_mult Positive multiplier for weighted Scott bandwidths.
#' @param k_min Minimum KDE neighbourhood size; defaults to
#'   `max(15L, ceiling(0.02 * n_bg))`, capped at the available background size.
#' @param k_nn Number of nearest neighbours, with the same default as `k_min`.
#' @param background_boot Number of weighted multinomial background resamples:
#'   zero (default) or an integer of at least two.
#' @param ci_level Coverage of percentile bootstrap intervals, strictly between
#'   zero and one (default `0.95`).
#' @param seed Non-negative integer seed for deterministic per-replicate
#'   xoshiro256** streams; the R random-number state is preserved.
#'
#' @details
#' **Conditional estimator (estimated local expectations):** Each bivariate
#' submodel estimates conditional expectations given its observed axis using
#' the supplied background sample (so estimates depend on the background
#' sample, chosen bandwidth or `k_nn`, and kernel truncation). KDE uses a
#' weighted Scott bandwidth with weighted sample variance and effective
#' background size, enlarged to the distance of the `k_min`-th neighbour.
#' Gaussian weights are stabilised in log space and truncated at four
#' bandwidths. kNN uses uniform kernel weights multiplied by background
#' weights. Distance ties prefer the lower coordinate, then the deterministic
#' sorted window order. Categorical axes use empirical level strata; a known
#' model level absent from the background uses marginal expectations and
#' reports weight-concentration ESS zero. `ess` is the inverse sum of
#' squared normalised weights (\eqn{1 / \sum_i w_i^2}), measuring weight
#' concentration. This quantity cannot establish empirical environmental support. Adaptive smoothing
#' widens the kernel in sparse extrapolation tails so `ess` can approach `n_bg`
#' far outside the background. Always interpret `ess` alongside the paired
#' empirical-support diagnostics `cond_bandwidth_ratio` (ratio \eqn{d_k / h_{\text{fixed}}}
#' of the `k`-th nearest-neighbour distance to the fixed weighted Scott bandwidth;
#' `0` for present categorical levels, `Inf` for absent levels) and
#' `cond_log_density` (fixed-bandwidth log Gaussian kernel mass, or log stratum
#' weight for categorical levels, `-Inf` for absent levels), which degrade
#' monotonically under extrapolation. For a bundle, each predictor reports the
#' minimum `ess`, maximum `cond_bandwidth_ratio`, and minimum `cond_log_density`
#' across incident submodels; unused predictors have `NA`.
#'
#' **Background bootstrap:** The fitted models and query predictions remain
#' fixed. Each replicate draws `round(n_eff)` rows (where
#' \eqn{n_{\text{eff}} = (\sum_i w_i)^2 / \sum_i w_i^2} is Kish's effective
#' background sample size, equalling `n_bg` under uniform weights) with
#' probabilities proportional to the background weights. Shared draws preserve
#' dependence across ensemble submodels. Conditional bandwidths and neighbour
#' windows are recomputed using resample multiplicities. Returned intervals are
#' percentile intervals for background sampling uncertainty, not model-fitting
#' uncertainty. Global importance intervals are calculated after aggregating
#' pair contributions. The default interventional output with zero resamples
#' retains the original structure and arithmetic.
#'
#' **Interventional off-manifold caveat:** `bivrf_shapley()` evaluates
#' interventional marginal expectations \eqn{E[f_k(x_1, X_2)]} and
#' \eqn{E[f_k(X_1, x_2)]} over the product of background marginals. Neither is a
#' conditional expectation given the observed predictor. Under strongly
#' correlated bioclimatic variables, interventional pairs \eqn{(x_1, X_2)} can
#' therefore lie outside the empirical data manifold. These attributions explain
#' how the fitted bivariate forest responds to its inputs. They do not identify causal or
#' observational dependence in the data-generating process (Janzing et al.,
#' 2020; Chen et al., 2020).
#'
#' **Ensemble aggregation scope:** Exact Shapley linearity and efficiency
#' (\eqn{\phi_0 + \sum_j \phi_j(x) = \hat{y}(x)}) hold specifically for
#' weighted-mean ensemble aggregation (`predict_biv_esm(..., agg = "mean")`),
#' not for non-linear aggregations such as `agg = "median"` or
#' `agg = "committee"`.
#'
#' @return An object of class `"bivrf_shapley"` containing:
#'   - `shapley`: numeric matrix (`n_queries x n_vars`) or multi-layer
#'     `SpatRaster` of exact per-predictor Shapley contributions,
#'   - `baseline`: scalar exact expected background prediction \eqn{\phi_0},
#'   - `pred`: exact predictions matching `baseline + rowSums(shapley)`,
#'   - `global_importance`: `data.frame` ranking predictors by `mean_abs_shap`
#'     and `mean_shap`,
#'   - `interactions`: optional matrix or `SpatRaster` of per-pair weighted
#'     interaction strengths when `return_interactions = TRUE`,
#'   - `metadata`: model/task/efficiency diagnostics.
#'   Conditional output also contains `ess` (weight-concentration effective
#'   sample size), `cond_bandwidth_ratio` (\eqn{d_k / h_{\text{fixed}}}), and
#'   `cond_log_density` (fixed-bandwidth log kernel mass), each a matrix or
#'   `SpatRaster` aligned with `shapley`. With bootstrap enabled, `shapley_se`, `shapley_ci_lo` and
#'   `shapley_ci_hi` have the same dimensions, and `global_importance` includes
#'   `_se`, `_ci_lo` and `_ci_hi` columns for both importance summaries.
#' @references
#' Shapley, L. S. (1953). A value for n-person games. In H. W. Kuhn & A. W. Tucker
#' (Eds.), *Contributions to the Theory of Games, Volume II* (pp. 307-317).
#' Princeton University Press.
#'
#' Lundberg, S. M. & Lee, S.-I. (2017). A unified approach to interpreting model
#' predictions. *Advances in Neural Information Processing Systems*, 30, 4765-4774.
#'
#' Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B.,
#' Katz, R., Himmelfarb, J., Bansal, N. & Lee, S.-I. (2020). From local
#' explanations to global understanding with explainable AI for trees.
#' *Nature Machine Intelligence*, 2(1), 56-67.
#' https://doi.org/10.1038/s42256-019-0138-9. (Off-diagonal 2D SHAP
#' interaction index.)
#'
#' Janzing, D., Minorics, L. & Bloebaum, P. (2020). Feature relevance quantification
#' in explainable AI: A causal problem. *Proceedings of Machine Learning Research*,
#' 108, 2907-2916. https://proceedings.mlr.press/v108/janzing20a.html.
#' (Interventional Shapley values.)
#'
#' Chen, H., Janizek, J. D., Lundberg, S. & Lee, S.-I. (2020). True to the model
#' or true to the data? *arXiv preprint*, arXiv:2006.16234.
#' https://doi.org/10.48550/arXiv.2006.16234. (Interventional vs.
#' observational Shapley attributions under correlated predictors.)
#'
#' Aas, K., Jullum, M. & Løland, A. (2021). Explaining individual predictions
#' when features are dependent: More accurate approximations to Shapley values.
#' *Artificial Intelligence*, 298, 103502.
#' https://doi.org/10.1016/j.artint.2021.103502. (Empirical and kernel
#' conditional Shapley expectation estimation.)
#'
#' Greenwell, B. (2024). *fastshap: Fast Approximate Shapley Values*. R package
#' version 0.1.1. https://doi.org/10.32614/CRAN.package.fastshap.
#' (Archived on CRAN; maintained via GitHub / R-universe.)
#' @export
bivrf_shapley <- function(object,
                          background,
                          newdata = NULL,
                          background_weights = NULL,
                          positive_class = NULL,
                          scale = 1.0,
                          return_interactions = FALSE,
                          max_bg_cells = 50000L,
                          chunk_rows = 256L,
                          filename = NULL,
                          overwrite = FALSE,
                          wopt = list(),
                          n_threads = 1L,
                          type = c("interventional", "conditional"),
                          cond_method = c("kde", "knn"),
                          bw_mult = 1.0,
                          k_min = NULL,
                          k_nn = NULL,
                          background_boot = 0L,
                          ci_level = 0.95,
                          seed = 1L) {
  type <- match.arg(type)
  cond_method <- match.arg(cond_method)
  config <- .biv_explain_config(type, cond_method, bw_mult, k_min, k_nn,
                                background_boot, ci_level, seed)
  scale <- as.numeric(scale)
  if (length(scale) != 1L || !is.finite(scale) || scale <= 0) {
    stop("`scale` must be a single positive finite number.", call. = FALSE)
  }
  nt <- .bivrf_resolve_threads(n_threads)
  if (!is.numeric(max_bg_cells) || length(max_bg_cells) != 1L ||
      !is.finite(max_bg_cells) || max_bg_cells < 1) {
    stop("`max_bg_cells` must be a single positive finite integer.", call. = FALSE)
  }
  if (!is.numeric(chunk_rows) || length(chunk_rows) != 1L ||
      !is.finite(chunk_rows) || chunk_rows < 1) {
    stop("`chunk_rows` must be a single positive finite integer.", call. = FALSE)
  }
  if (!is.null(filename) && (!is.character(filename) || length(filename) != 1L || is.na(filename))) {
    stop("`filename` must be a single non-NA character path or NULL.", call. = FALSE)
  }

  # Normalize single model vs. ESM bundle into a uniform bundle interface
  if (inherits(object, "biv_esm_bundle")) {
    bundle <- object
  } else {
    comp <- compile_biv_rf(object)
    pos_c <- if (comp$task == "regression") {
      NULL
    } else if (!is.null(positive_class)) {
      positive_class
    } else if ("1" %in% comp$classes) {
      "1"
    } else {
      comp$classes[length(comp$classes)]
    }
    bundle <- as_biv_esm_bundle(
      models         = list(comp),
      weights        = 1.0,
      vars           = comp$var_names,
      positive_class = pos_c,
      compile        = FALSE
    )
  }

  schema <- .inspect_bundle_schema(bundle)
  vars <- schema$vars
  n_vars <- length(vars)
  n_models <- bundle$n_models
  mw_norm <- .normalize_positive_weights(bundle$weights, "bundle$weights", allow_zero = TRUE)

  # Extract background data.frame (decoding terra categorical labels & preserving cell-ID weight alignment)
  bg_orig <- background
  sampled_cells <- NULL
  if (inherits(background, "SpatRaster")) {
    if (!requireNamespace("terra", quietly = TRUE)) {
      stop("Package 'terra' is required for SpatRaster inputs.", call. = FALSE)
    }
    miss <- setdiff(vars, names(background))
    if (length(miss) > 0L) {
      stop(sprintf("`background` SpatRaster missing layer(s): %s", paste(miss, collapse = ", ")), call. = FALSE)
    }
    r_bg <- background[[vars]]
    n_tot_bg <- terra::ncell(r_bg)
    if (!is.null(background_weights)) {
      if (!is.numeric(background_weights) || length(background_weights) != n_tot_bg) {
        stop("`background_weights` length must match `terra::ncell(background)` for SpatRaster background.", call. = FALSE)
      }
      if (any(!is.finite(background_weights)) || any(background_weights < 0)) {
        stop("`background_weights` must contain only finite non-negative numbers.", call. = FALSE)
      }
    }
    max_bg <- as.integer(min(as.numeric(n_tot_bg), floor(as.numeric(max_bg_cells))))
    if (n_tot_bg > max_bg) {
      sampled_cells <- unique(as.integer(round(seq(1, n_tot_bg, length.out = max_bg))))
      raw_mat <- terra::extract(r_bg, sampled_cells, raw = TRUE)
      if (is.data.frame(raw_mat)) raw_mat <- as.matrix(raw_mat)
      bg_list <- lapply(seq_len(n_vars), function(j) .decode_raster_layer_vals(raw_mat[, j], r_bg[[j]]))
    } else {
      raw_mat <- terra::values(r_bg, mat = TRUE)
      bg_list <- lapply(seq_len(n_vars), function(j) .decode_raster_layer_vals(raw_mat[, j], r_bg[[j]]))
    }
    names(bg_list) <- vars
    bg_df <- as.data.frame(bg_list, stringsAsFactors = FALSE)
    bg_w_raw <- if (is.null(background_weights)) {
      rep(1.0, nrow(bg_df))
    } else if (!is.null(sampled_cells)) {
      as.numeric(background_weights[sampled_cells])
    } else {
      as.numeric(background_weights)
    }
  } else if (is.data.frame(background)) {
    miss <- setdiff(vars, names(background))
    if (length(miss) > 0L) {
      stop(sprintf("`background` missing column(s): %s", paste(miss, collapse = ", ")), call. = FALSE)
    }
    bg_df <- background[, vars, drop = FALSE]
    if (is.null(background_weights)) {
      bg_w_raw <- rep(1.0, nrow(bg_df))
    } else {
      if (!is.numeric(background_weights) || length(background_weights) != nrow(bg_df)) {
        stop("`background_weights` length must match `nrow(background)`.", call. = FALSE)
      }
      if (any(!is.finite(background_weights)) || any(background_weights < 0)) {
        stop("`background_weights` must contain only finite non-negative numbers.", call. = FALSE)
      }
      bg_w_raw <- as.numeric(background_weights)
    }
  } else {
    stop("`background` must be a `data.frame` or `terra::SpatRaster`.", call. = FALSE)
  }

  # Default query domain preserves the ORIGINAL background object (not the subsampled bg_df)
  if (is.null(newdata)) newdata <- bg_orig

  used_vars <- schema$used_vars
  pair_names <- vapply(bundle$models, function(m) paste0(m$var_names[1L], "__", m$var_names[2L]), character(1))

  # Prepare background marginals ONCE for either the fused consistent-level path or
  # the per-model heterogeneous factor-level path, exposing a uniform block evaluator
  if (isTRUE(schema$levels_consistent)) {
    coerce_vec <- function(col_val, vn) {
      if (vn %in% used_vars) {
        as.numeric(.coerce_axis_matrix(
          col_val, vn,
          schema$xlevels[[vn]],
          schema$is_cat[[vn]],
          allow_ordered = isTRUE(schema$is_ord[[vn]])
        )$mat)
      } else {
        v <- rep(0.0, length(col_val))
        v[is.na(col_val)] <- NA_real_
        v
      }
    }

    bg_coerced <- lapply(seq_len(n_vars), function(j) coerce_vec(bg_df[[vars[j]]], vars[j]))
    bg_ok <- rep(TRUE, nrow(bg_df))
    for (j in seq_len(n_vars)) bg_ok <- bg_ok & is.finite(bg_coerced[[j]])
    bg_ok <- bg_ok & (bg_w_raw > 0)
    if (!any(bg_ok)) stop("No complete background rows with positive weights remain.", call. = FALSE)
    n_bg_valid <- sum(bg_ok)
    bg_vecs <- lapply(bg_coerced, function(v) v[bg_ok])
    bg_w    <- .normalize_positive_weights(bg_w_raw[bg_ok], "background_weights", allow_zero = FALSE)

    pos_0_vec <- integer(n_models)
    v1_idx0 <- integer(n_models)
    v2_idx0 <- integer(n_models)
    for (pi in seq_len(n_models)) {
      m <- bundle$models[[pi]]
      pos_0_vec[pi] <- if (m$task == "regression") 0L else .resolve_positive_class(m, bundle$positive_class)
      v1_idx0[pi] <- match(m$var_names[1L], vars) - 1L
      v2_idx0[pi] <- match(m$var_names[2L], vars) - 1L
    }
    xptrs <- .ensure_biv_xptrs_batch(bundle$models, pos_0_vec, nt)

    prep_xp <- bivrf_shapley_prepare_cpp(
      xptrs = xptrs, bg_vecs = bg_vecs, bg_weights = bg_w,
      var1_idx0 = v1_idx0, var2_idx0 = v2_idx0, model_weights = mw_norm,
      scale = scale, n_threads = nt
    )

    if (config$enabled) {
      neighbours <- .biv_neighbours(config, n_bg_valid)
      boot_counts <- bivrf_bootstrap_counts_cpp(bg_w, config$background_boot, config$seed)
      extended_xp <- bivrf_explain_prepare_cpp(prep_xp, bg_vecs, bg_w, boot_counts, bw_mult, nt)
    }

    eval_query_block <- function(raw_q_list) {
      q_vecs <- lapply(seq_len(n_vars), function(j) coerce_vec(raw_q_list[[vars[j]]], vars[j]))
      point <- bivrf_shapley_query_cpp(
        xptrs = xptrs, prep_xp = prep_xp, q_vecs = q_vecs,
        return_interactions = isTRUE(return_interactions), n_threads = nt,
        return_pair_predictions = config$enabled
      )
      if (!config$enabled) return(point)
      bivrf_explain_query_cpp(extended_xp, q_vecs, point, type == "conditional",
        cond_method == "knn", neighbours$k_min, neighbours$k_nn, nt)
    }
  } else {
    # Heterogeneous factor-level path: pre-prepare per-model marginals ONCE and stream blocks cleanly
    bg_ok <- rep(TRUE, nrow(bg_df))
    for (j in seq_len(n_vars)) {
      col_j <- bg_df[[vars[j]]]
      bg_ok <- bg_ok & !is.na(col_j)
      if (is.numeric(col_j)) bg_ok <- bg_ok & is.finite(col_j)
    }
    bg_ok <- bg_ok & (bg_w_raw > 0)
    if (!any(bg_ok)) stop("No complete background rows with positive weights remain.", call. = FALSE)
    n_bg_valid <- sum(bg_ok)
    bg_clean <- bg_df[bg_ok, , drop = FALSE]
    bg_w_clean <- .normalize_positive_weights(bg_w_raw[bg_ok], "background_weights", allow_zero = FALSE)

    xptr_list <- vector("list", n_models)
    prep_list <- vector("list", n_models)
    if (config$enabled) {
      neighbours <- .biv_neighbours(config, n_bg_valid)
      boot_counts <- bivrf_bootstrap_counts_cpp(bg_w_clean, config$background_boot, config$seed)
      extended_list <- vector("list", n_models)
    }
    for (pi in seq_len(n_models)) {
      m <- bundle$models[[pi]]
      pos_idx0 <- if (m$task == "regression") 0L else .resolve_positive_class(m, bundle$positive_class)
      xp_pi <- .ensure_biv_xptr(m, pos_idx0)
      ord1 <- !is.null(m$is_ord) && isTRUE(m$is_ord[1L])
      ord2 <- !is.null(m$is_ord) && isTRUE(m$is_ord[2L])
      bg_v1 <- as.numeric(.coerce_axis_matrix(
        bg_clean[[m$var_names[1L]]], m$var_names[1L],
        m$xlevels[[1L]], m$is_cat[1L], allow_ordered = ord1
      )$mat)
      bg_v2 <- as.numeric(.coerce_axis_matrix(
        bg_clean[[m$var_names[2L]]], m$var_names[2L],
        m$xlevels[[2L]], m$is_cat[2L], allow_ordered = ord2
      )$mat)
      xptr_list[[pi]] <- xp_pi
      prep_list[[pi]] <- bivrf_shapley_prepare_cpp(
        xptrs = list(xp_pi),
        bg_vecs = list(bg_v1, bg_v2),
        bg_weights = bg_w_clean,
        var1_idx0 = 0L,
        var2_idx0 = 1L,
        model_weights = 1.0,
        scale = scale,
        n_threads = nt
      )
      if (config$enabled) extended_list[[pi]] <- bivrf_explain_prepare_cpp(
        prep_list[[pi]], list(bg_v1, bg_v2), bg_w_clean, boot_counts, bw_mult, nt)
    }

    eval_query_block <- function(raw_q_list) {
      lens <- vapply(raw_q_list, length, integer(1))
      if (length(unique(lens)) != 1L) {
        stop("Query predictor vector length mismatch.", call. = FALSE)
      }
      n_q <- lens[1L]
      q_na <- rep(FALSE, n_q)
      for (j in seq_len(n_vars)) q_na <- q_na | is.na(raw_q_list[[vars[j]]])

      shap_acc <- matrix(0.0, nrow = n_q, ncol = n_vars, dimnames = list(NULL, vars))
      pred_acc <- numeric(n_q)
      inter_acc <- if (isTRUE(return_interactions)) {
        matrix(0.0, nrow = n_q, ncol = n_models, dimnames = list(NULL, pair_names))
      } else NULL
      base_acc <- 0.0
      ess_acc <- if (type == "conditional") matrix(Inf, n_q, n_vars) else NULL
      bw_ratio_acc <- if (type == "conditional") matrix(-Inf, n_q, n_vars) else NULL
      log_dens_acc <- if (type == "conditional") matrix(Inf, n_q, n_vars) else NULL
      boot_acc <- if (config$background_boot > 0L) array(0, c(n_q, n_vars, config$background_boot)) else NULL

      for (pi in seq_len(n_models)) {
        m <- bundle$models[[pi]]
        wk <- mw_norm[pi]
        ord1 <- !is.null(m$is_ord) && isTRUE(m$is_ord[1L])
        ord2 <- !is.null(m$is_ord) && isTRUE(m$is_ord[2L])
        qv1 <- as.numeric(.coerce_axis_matrix(
          raw_q_list[[m$var_names[1L]]], m$var_names[1L],
          m$xlevels[[1L]], m$is_cat[1L], allow_ordered = ord1
        )$mat)
        qv2 <- as.numeric(.coerce_axis_matrix(
          raw_q_list[[m$var_names[2L]]], m$var_names[2L],
          m$xlevels[[2L]], m$is_cat[2L], allow_ordered = ord2
        )$mat)
        sr <- bivrf_shapley_query_cpp(
          xptrs = list(xptr_list[[pi]]),
          prep_xp = prep_list[[pi]],
          q_vecs = list(qv1, qv2),
          return_interactions = isTRUE(return_interactions),
          n_threads = nt,
          return_pair_predictions = config$enabled
        )
        if (config$enabled) sr <- bivrf_explain_query_cpp(
          extended_list[[pi]], list(qv1, qv2), sr, type == "conditional",
          cond_method == "knn", neighbours$k_min, neighbours$k_nn, nt)
        base_acc <- base_acc + wk * sr$baseline
        if (n_q > 0L) {
          pred_acc <- pred_acc + wk * sr$pred
          shap_acc[, m$var_names[1L]] <- shap_acc[, m$var_names[1L]] + wk * sr$shapley[, 1L]
          shap_acc[, m$var_names[2L]] <- shap_acc[, m$var_names[2L]] + wk * sr$shapley[, 2L]
          if (isTRUE(return_interactions)) inter_acc[, pi] <- wk * sr$interactions[, 1L]
          for (axis in seq_len(2L)) {
            variable <- match(m$var_names[axis], vars)
            if (type == "conditional") {
              ess_acc[, variable] <- pmin(ess_acc[, variable], sr$ess[, axis])
              bw_ratio_acc[, variable] <- pmax(bw_ratio_acc[, variable], sr$cond_bandwidth_ratio[, axis])
              log_dens_acc[, variable] <- pmin(log_dens_acc[, variable], sr$cond_log_density[, axis])
            }
            if (config$background_boot > 0L) {
              boot_acc[, variable, ] <- boot_acc[, variable, ] + wk * sr$bootstrap_shapley[, axis, ]
            }
          }
        }
      }

      if (n_q > 0L && any(q_na)) {
        shap_acc[q_na, ] <- NA_real_
        pred_acc[q_na]   <- NA_real_
        if (isTRUE(return_interactions)) inter_acc[q_na, ] <- NA_real_
        if (type == "conditional") {
          ess_acc[q_na, ] <- NA_real_
          bw_ratio_acc[q_na, ] <- NA_real_
          log_dens_acc[q_na, ] <- NA_real_
        }
        if (config$background_boot > 0L) boot_acc[q_na, , ] <- NA_real_
      }

      result <- list(
        shapley      = shap_acc,
        pred         = pred_acc,
        baseline     = base_acc,
        interactions = inter_acc
      )
      if (type == "conditional") {
        ess_acc[is.infinite(ess_acc)] <- NA_real_
        bw_ratio_acc[bw_ratio_acc == -Inf] <- NA_real_
        log_dens_acc[log_dens_acc == Inf] <- NA_real_
        result$ess <- ess_acc
        result$cond_bandwidth_ratio <- bw_ratio_acc
        result$cond_log_density <- log_dens_acc
      }
      if (config$background_boot > 0L) result$bootstrap_shapley <- boot_acc
      result
    }
  }

  # Unified raster chunked streaming branch (bounded memory when filename is provided;
  # works identically for both homogeneous and heterogeneous factor-level bundles!)
  if (inherits(newdata, "SpatRaster")) {
    if (!requireNamespace("terra", quietly = TRUE)) {
      stop("Package 'terra' is required for SpatRaster inputs.", call. = FALSE)
    }
    miss <- setdiff(vars, names(newdata))
    if (length(miss) > 0L) {
      stop(sprintf("`newdata` SpatRaster missing layer(s): %s", paste(miss, collapse = ", ")), call. = FALSE)
    }
    r_in <- newdata[[vars]]
    nr_r <- terra::nrow(r_in)
    nc_r <- terra::ncol(r_in)
    n_tot <- nr_r * nc_r
    cr <- as.integer(max(1, min(as.numeric(nr_r), floor(as.numeric(chunk_rows)))))
    r_tmpl <- r_in[[1L]]

    write_to_disk <- !is.null(filename) && nzchar(filename)
    terra::readStart(r_in)
    on.exit(try(terra::readStop(r_in), silent = TRUE), add = TRUE)

    n_out_lyrs <- n_vars + 1L + if (isTRUE(return_interactions)) n_models else 0L
    n_point_lyrs <- n_out_lyrs
    extra_names <- .biv_extra_names(config, vars)
    n_out_lyrs <- n_out_lyrs + length(extra_names)
    out_names <- c(paste0("shap_", vars), "pred",
                   if (isTRUE(return_interactions)) paste0("inter_", pair_names) else character(0),
                   extra_names)

    if (write_to_disk) {
      r_out_all <- terra::rast(r_tmpl, nlyrs = n_out_lyrs)
      names(r_out_all) <- out_names
      terra::writeStart(r_out_all, filename = filename, overwrite = overwrite, wopt = wopt)
      write_open <- TRUE
      on.exit(if (write_open) try(terra::writeStop(r_out_all), silent = TRUE), add = TRUE)
    } else {
      shap_all <- matrix(NA_real_, nrow = n_tot, ncol = n_vars, dimnames = list(NULL, vars))
      pred_all <- rep(NA_real_, n_tot)
      inter_all <- if (isTRUE(return_interactions)) {
        matrix(NA_real_, nrow = n_tot, ncol = n_models, dimnames = list(NULL, pair_names))
      } else NULL
      if (config$enabled) extra_all <- matrix(NA_real_, n_tot, length(extra_names))
    }

    boot_global <- list(absolute = matrix(0, n_vars, config$background_boot),
                        signed = matrix(0, n_vars, config$background_boot), count = 0)

    sum_abs <- numeric(n_vars)
    sum_val <- numeric(n_vars)
    n_val_tot <- 0
    max_eff_err <- 0.0
    baseline_val <- NA_real_

    r_starts <- seq.int(1L, nr_r, by = cr)
    for (r0 in r_starts) {
      nrows_blk <- min(cr, nr_r - r0 + 1L)
      vals_blk <- terra::readValues(r_in, row = r0, nrows = nrows_blk, mat = TRUE)
      raw_q_list <- lapply(seq_len(n_vars), function(j) {
        .decode_raster_layer_vals(vals_blk[, j], r_in[[j]])
      })
      names(raw_q_list) <- vars

      res_b <- eval_query_block(raw_q_list)
      baseline_val <- res_b$baseline
      if (config$enabled) extra_block <- .biv_block_extra(res_b, config, vars)
      if (config$background_boot > 0L) {
        block_global <- .biv_boot_global_sums(res_b, vars, config$background_boot)
        boot_global$absolute <- boot_global$absolute + block_global$absolute
        boot_global$signed <- boot_global$signed + block_global$signed
        boot_global$count <- boot_global$count + block_global$count
      }

      ok_b <- is.finite(res_b$pred)
      if (any(ok_b)) {
        n_val_tot <- n_val_tot + sum(ok_b)
        sb <- res_b$shapley[ok_b, , drop = FALSE]
        sum_abs <- sum_abs + colSums(abs(sb))
        sum_val <- sum_val + colSums(sb)
        eff_b <- max(abs(baseline_val + rowSums(sb) - res_b$pred[ok_b]))
        if (eff_b > max_eff_err) max_eff_err <- eff_b
      }

      if (write_to_disk) {
        blk_out <- if (isTRUE(return_interactions)) {
          cbind(res_b$shapley, res_b$pred, res_b$interactions)
        } else {
          cbind(res_b$shapley, res_b$pred)
        }
        if (config$enabled) blk_out <- cbind(blk_out, extra_block)
        terra::writeValues(r_out_all, blk_out, start = r0, nrows = nrows_blk)
      } else {
        c0 <- (r0 - 1L) * nc_r + 1L
        c1 <- (r0 + nrows_blk - 1L) * nc_r
        shap_all[c0:c1, ] <- res_b$shapley
        pred_all[c0:c1]   <- res_b$pred
        if (isTRUE(return_interactions)) inter_all[c0:c1, ] <- res_b$interactions
        if (config$enabled) extra_all[c0:c1, ] <- extra_block
      }
    }

    if (write_to_disk) {
      terra::writeStop(r_out_all)
      write_open <- FALSE
      r_disk <- terra::rast(filename)
      names(r_disk) <- out_names
      r_shap  <- r_disk[[seq_len(n_vars)]]
      r_pred  <- r_disk[[n_vars + 1L]]
      r_inter <- if (isTRUE(return_interactions)) r_disk[[(n_vars + 2L):n_point_lyrs]] else NULL
      if (config$enabled) extra_raster <- r_disk[[n_point_lyrs + seq_along(extra_names)]]
    } else {
      r_shap <- terra::rast(lapply(seq_len(n_vars), function(j) {
        rj <- terra::rast(r_tmpl); terra::values(rj) <- shap_all[, j]; names(rj) <- paste0("shap_", vars[j]); rj
      }))
      r_pred <- terra::rast(r_tmpl); terra::values(r_pred) <- pred_all; names(r_pred) <- "pred"
      r_inter <- if (isTRUE(return_interactions)) {
        terra::rast(lapply(seq_len(n_models), function(k) {
          rk <- terra::rast(r_tmpl); terra::values(rk) <- inter_all[, k]; names(rk) <- paste0("inter_", pair_names[k]); rk
        }))
      } else NULL
      if (config$enabled) {
        extra_raster <- terra::rast(r_tmpl, nlyrs = length(extra_names))
        terra::values(extra_raster) <- extra_all
        names(extra_raster) <- extra_names
      }
    }

    g_imp <- data.frame(
      predictor     = vars,
      mean_abs_shap = if (n_val_tot > 0) sum_abs / n_val_tot else rep(NA_real_, n_vars),
      mean_shap     = if (n_val_tot > 0) sum_val / n_val_tot else rep(NA_real_, n_vars),
      stringsAsFactors = FALSE
    )
    g_imp <- g_imp[order(-g_imp$mean_abs_shap), , drop = FALSE]
    rownames(g_imp) <- NULL

    result <- structure(list(
      shapley           = r_shap,
      baseline          = baseline_val,
      pred              = r_pred,
      global_importance = g_imp,
      interactions      = r_inter,
      metadata          = list(n_queries = n_tot, n_valid = n_val_tot, n_bg = n_bg_valid,
                               n_models = n_models, scale = scale, max_efficiency_err = max_eff_err,
                               filename = if (write_to_disk) filename else NULL)
    ), class = "bivrf_shapley")
    if (config$enabled) result <- .biv_finish_explanation(result, extra_raster, boot_global, config, vars)
    return(.bivrf_attach_meta(
      result,
      function_name   = "bivrf_shapley",
      engine_used     = if (type == "conditional") paste0("shapley_conditional_", cond_method) else "shapley_interventional",
      split_grid_dims = c(n_models = as.integer(n_models), n_vars = as.integer(n_vars)),
      n_threads       = nt,
      seed            = if (config$background_boot > 0L) config$seed else NA_integer_,
      imos_mem_mb     = NA_real_,
      parity_ref      = .bivrf_parity_ref(.bivrf_bundle_backends(bundle)),
      extra           = list(type = type, cond_method = if (type == "conditional") cond_method else NA_character_,
                             background_boot = config$background_boot, n_bg = as.integer(n_bg_valid))
    ))
  }

  # Unified tabular data.frame or named list branch
  if (is.data.frame(newdata)) {
    miss <- setdiff(vars, names(newdata))
    if (length(miss) > 0L) stop(sprintf("`newdata` missing column(s): %s", paste(miss, collapse = ", ")), call. = FALSE)
    raw_q_list <- lapply(vars, function(v) newdata[[v]])
    names(raw_q_list) <- vars
  } else if (is.list(newdata)) {
    miss <- setdiff(vars, names(newdata))
    if (length(miss) > 0L) stop(sprintf("`newdata` list missing predictor(s): %s", paste(miss, collapse = ", ")), call. = FALSE)
    raw_q_list <- lapply(vars, function(v) newdata[[v]])
    names(raw_q_list) <- vars
  } else {
    stop("`newdata` must be a `data.frame`, named list of vectors, or `terra::SpatRaster`.", call. = FALSE)
  }

  res <- eval_query_block(raw_q_list)
  colnames(res$shapley) <- vars
  if (isTRUE(return_interactions)) colnames(res$interactions) <- pair_names

  g_imp <- data.frame(
    predictor     = vars,
    mean_abs_shap = vapply(seq_len(n_vars), function(j) {
      vj <- res$shapley[, j]
      if (any(is.finite(vj))) mean(abs(vj), na.rm = TRUE) else NA_real_
    }, numeric(1)),
    mean_shap     = vapply(seq_len(n_vars), function(j) {
      vj <- res$shapley[, j]
      if (any(is.finite(vj))) mean(vj, na.rm = TRUE) else NA_real_
    }, numeric(1)),
    stringsAsFactors = FALSE
  )
  g_imp <- g_imp[order(-g_imp$mean_abs_shap), , drop = FALSE]
  rownames(g_imp) <- NULL

  ok_e <- is.finite(res$pred)
  max_eff_err <- if (any(ok_e)) {
    max(abs(res$baseline + rowSums(res$shapley[ok_e, , drop = FALSE]) - res$pred[ok_e]))
  } else 0.0

  result <- structure(list(
    shapley           = res$shapley,
    baseline          = res$baseline,
    pred              = res$pred,
    global_importance = g_imp,
    interactions      = if (isTRUE(return_interactions)) res$interactions else NULL,
    metadata          = list(n_queries = length(res$pred), n_valid = sum(ok_e), n_bg = n_bg_valid,
                             n_models = n_models, scale = scale, max_efficiency_err = max_eff_err)
  ), class = "bivrf_shapley")
  if (config$enabled) {
    extra <- .biv_block_extra(res, config, vars)
    global <- if (config$background_boot > 0L) .biv_boot_global_sums(res, vars, config$background_boot) else NULL
    result <- .biv_finish_explanation(result, extra, global, config, vars)
  }
  .bivrf_attach_meta(
    result,
    function_name   = "bivrf_shapley",
    engine_used     = if (type == "conditional") paste0("shapley_conditional_", cond_method) else "shapley_interventional",
    split_grid_dims = c(n_models = as.integer(n_models), n_vars = as.integer(n_vars)),
    n_threads       = nt,
    seed            = if (config$background_boot > 0L) config$seed else NA_integer_,
    imos_mem_mb     = NA_real_,
    parity_ref      = .bivrf_parity_ref(.bivrf_bundle_backends(bundle)),
    extra           = list(type = type, cond_method = if (type == "conditional") cond_method else NA_character_,
                           background_boot = config$background_boot, n_bg = as.integer(n_bg_valid))
  )
}

#' @export
print.bivrf_shapley <- function(x, ...) {
  cat(sprintf("<bivrf_shapley> %d queries (%d valid) | %d models | baseline=%.5f | max_eff_err=%.2e\n",
              x$metadata$n_queries, x$metadata$n_valid, x$metadata$n_models,
              x$baseline, x$metadata$max_efficiency_err))
  print(x$global_importance, row.names = FALSE)
  invisible(x)
}
