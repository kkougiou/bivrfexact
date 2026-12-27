# Shared internal 1D/2D Friedman PDP evaluator over a focal grid
.eval_pdp_grid <- function(bundle,
                           ref,
                           focal_grid,
                           pdp_sample_n,
                           scale,
                           agg,
                           return_sd,
                           n_threads) {
  nr <- length(focal_grid[[1L]])
  pdp_n <- as.integer(max(1, min(as.numeric(nrow(ref)), floor(as.numeric(pdp_sample_n)))))
  sub_idx <- if (nrow(ref) > pdp_n) seq(1L, nrow(ref), length.out = pdp_n) else seq_len(nrow(ref))
  ref_s <- ref[round(sub_idx), , drop = FALSE]
  n_ref <- nrow(ref_s)
  w_norm <- .normalize_positive_weights(bundle$weights, "bundle$weights", allow_zero = TRUE)
  n_models <- bundle$n_models
  focal_names <- names(focal_grid)

  use_comm <- identical(agg, "committee")
  use_med  <- identical(agg, "median")
  thr_c <- if (!is.null(bundle$threshold)) as.numeric(bundle$threshold) else 0.5 * scale

  pdp_by_model <- if (!use_comm || isTRUE(return_sd)) matrix(NA_real_, nrow = nr, ncol = n_models) else NULL
  comm_num  <- if (use_comm) matrix(0.0, nrow = nr, ncol = n_ref) else NULL
  comm_wsum <- if (use_comm) matrix(0.0, nrow = nr, ncol = n_ref) else NULL
  med_cells <- if (use_med) matrix(NA_real_, nrow = nr * n_ref, ncol = n_models) else NULL

  for (pi in seq_len(n_models)) {
    cm <- bundle$models[[pi]]
    pv <- cm$var_names
    mk_pair_mat <- function(axis_idx) {
      u <- pv[axis_idx]
      ord_k <- !is.null(cm$is_ord) && isTRUE(cm$is_ord[axis_idx])
      if (u %in% focal_names) {
        vec_u <- as.numeric(.coerce_axis_matrix(
          focal_grid[[u]], u, cm$xlevels[[axis_idx]], cm$is_cat[axis_idx],
          allow_ordered = ord_k
        )$mat)
        matrix(rep(vec_u, times = n_ref), nrow = nr, ncol = n_ref)
      } else {
        vec_u <- as.numeric(.coerce_axis_matrix(
          ref_s[[u]], u, cm$xlevels[[axis_idx]], cm$is_cat[axis_idx],
          allow_ordered = ord_k
        )$mat)
        matrix(rep(vec_u, each = nr), nrow = nr, ncol = n_ref)
      }
    }
    pm_i <- predict_biv_rf(
      cm,
      x1 = mk_pair_mat(1L),
      x2 = mk_pair_mat(2L),
      type = "prob",
      positive_class = bundle$positive_class,
      scale = scale,
      n_threads = n_threads
    )
    if (use_comm) {
      # Threshold each (grid, reference) cell before aggregating across pairs and averaging over reference rows.
      v_i <- matrix(NA_real_, nrow = nr, ncol = n_ref)
      ok <- !is.na(pm_i)
      if (any(ok)) {
        v_i[ok] <- ifelse(pm_i[ok] >= thr_c, scale, 0.0)
        if (w_norm[pi] > 0) {
          comm_num[ok]  <- comm_num[ok] + w_norm[pi] * v_i[ok]
          comm_wsum[ok] <- comm_wsum[ok] + w_norm[pi]
        }
      }
      if (isTRUE(return_sd)) {
        pdp_by_model[, pi] <- rowMeans(v_i, na.rm = TRUE)
      }
    } else if (use_med) {
      med_cells[, pi] <- as.numeric(pm_i)
      if (isTRUE(return_sd)) {
        pdp_by_model[, pi] <- rowMeans(pm_i, na.rm = TRUE)
      }
    } else {
      pdp_by_model[, pi] <- rowMeans(pm_i, na.rm = TRUE)
    }
  }

  pos_w <- w_norm > 0
  if (agg == "mean") {
    ens_pred <- as.numeric(pdp_by_model[, pos_w, drop = FALSE] %*% w_norm[pos_w])
  } else if (use_med) {
    # Aggregate weighted median across pairs row-by-row BEFORE averaging over reference rows.
    med_flat <- bivrf_weighted_median_cpp(med_cells, w_norm, FALSE, n_threads)$median
    med_mat <- matrix(med_flat, nrow = nr, ncol = n_ref)
    ens_pred <- rowMeans(med_mat, na.rm = TRUE)
    ens_pred[is.nan(ens_pred)] <- NA_real_
  } else {
    ens_mat <- matrix(NA_real_, nrow = nr, ncol = n_ref)
    ok_c <- comm_wsum > 0
    ens_mat[ok_c] <- comm_num[ok_c] / comm_wsum[ok_c]
    ens_pred <- rowMeans(ens_mat, na.rm = TRUE)
    ens_pred[is.nan(ens_pred)] <- NA_real_
  }

  sd_out <- if (isTRUE(return_sd)) {
    p_pos <- pdp_by_model[, pos_w, drop = FALSE]
    w_pos <- w_norm[pos_w]
    w_mu <- as.numeric(p_pos %*% w_pos)
    w_var <- as.numeric(((p_pos - w_mu)^2) %*% w_pos)
    sqrt(pmax(0.0, w_var))
  } else {
    NULL
  }

  list(pred = ens_pred, sd = sd_out)
}

#' Exact 1D and 2D Bivariate RF-ESM Response Curves
#'
#' Evaluates exact partial or evaluation-strip response curves for 1 or 2 focal
#' predictors from a compiled `"biv_esm_bundle"` using Sparse Exact Split-Cell
#' Memoization, returning both exact ensemble predictions and optional
#' between-pair uncertainty (`sd`).
#'
#' @param bundle A `"biv_esm_bundle"` object.
#' @param env_data Reference calibration `data.frame` containing all predictors
#'   in `bundle$vars` (used to set variable ranges and fixed/marginal values).
#' @param vars Character vector of focal predictor names. If `NULL`, evaluates
#'   all predictors in `bundle$vars` (for `type = "1d"`).
#' @param type `"1d"` (default; one 1D curve per variable in `vars`) or `"2d"`
#'   (joint 2D interaction surface for exactly 2 variables in `vars`).
#' @param n_grid Number of grid points per continuous focal predictor
#'   (default `100L` for `"1d"`, `50L` for `"2d"`).
#' @param fixed_method How non-focal predictors are handled: `"median"`
#'   (default; evaluation strip holding non-focal continuous predictors at their
#'   median and categoricals at their mode), `"mean"`, or `"pdp"` (exact
#'   Friedman Partial Dependence averaged over up to `pdp_sample_n` calibration
#'   rows!).
#' @param pdp_sample_n Maximum reference rows averaged when
#'   `fixed_method = "pdp"` (default `200L`).
#' @param scale Prediction output scale (default `1.0`).
#' @param agg Ensemble aggregation mode passed to [predict_biv_esm()]. When
#'   `fixed_method = "pdp"` and `agg` is `"median"` or `"committee"`,
#'   aggregation across bivariate pairs is evaluated row-by-row for each
#'   reference observation before averaging over reference rows (exact Friedman
#'   partial dependence of the aggregated ensemble).
#' @param return_sd Logical; include weighted between-pair SD (`sd`) alongside
#'   response values (default `TRUE`). Under `agg = "committee"`, `sd` is
#'   computed on the binary thresholded votes (scaled by `scale`).
#' @param n_threads Integer OpenMP threads (default `1L`).
#'
#' @return A `data.frame` with an attached `"esmverse_meta"` attribute:
#'   - For `type = "1d"`: columns `variable` (predictor name), `x_num` (numeric
#'     grid value, or `NA_real_` for categorical/character predictors),
#'     `x_label` (character label of each grid value or factor level), `pred`,
#'     and optional `sd` (when `return_sd = TRUE`).
#'   - For `type = "2d"`: columns `var1`, `var2` (focal predictor names),
#'     `x1`, `x2` (focal grid values preserving predictor types), `pred`, and
#'     optional `sd` (when `return_sd = TRUE`).
#' @references
#' Elith, J., Ferrier, S., Huettmann, F. & Leathwick, J. (2005). The evaluation
#' strip: A new and robust method for plotting predicted responses from species
#' distribution models. *Ecological Modelling*, 186(3), 280-289.
#' https://doi.org/10.1016/j.ecolmodel.2004.12.007.
#'
#' Friedman, J. H. (2001). Greedy function approximation: A gradient boosting
#' machine. *The Annals of Statistics*, 29(5), 1189-1232.
#' https://doi.org/10.1214/aos/1013203451. (Partial dependence plots.)
#' @export
bivrf_response_curve <- function(bundle,
                                 env_data,
                                 vars = NULL,
                                 type = c("1d", "2d"),
                                 n_grid = NULL,
                                 fixed_method = c("median", "mean", "pdp"),
                                 pdp_sample_n = 200L,
                                 scale = 1.0,
                                 agg = c("mean", "committee", "median"),
                                 return_sd = TRUE,
                                 n_threads = 1L) {
  if (!inherits(bundle, "biv_esm_bundle")) {
    stop("`bundle` must be a `biv_esm_bundle` object.", call. = FALSE)
  }
  if (!is.data.frame(env_data)) {
    stop("`env_data` must be a data.frame.", call. = FALSE)
  }
  type         <- match.arg(type)
  fixed_method <- match.arg(fixed_method)
  agg          <- match.arg(agg)
  n_threads    <- .bivrf_resolve_threads(n_threads)
  if (!is.numeric(scale) || length(scale) != 1L || !is.finite(scale)) {
    stop("`scale` must be a single finite numeric value.", call. = FALSE)
  }
  if (fixed_method == "pdp") {
    if (!is.numeric(pdp_sample_n) || length(pdp_sample_n) != 1L ||
        !is.finite(pdp_sample_n) || pdp_sample_n < 1) {
      stop("`pdp_sample_n` must be a single positive finite integer.", call. = FALSE)
    }
  }

  schema <- .inspect_bundle_schema(bundle)
  miss <- setdiff(schema$vars, names(env_data))
  if (length(miss) > 0L) {
    stop(sprintf("`env_data` missing predictor(s): %s", paste(miss, collapse = ", ")), call. = FALSE)
  }
  ref <- env_data[stats::complete.cases(env_data[, schema$vars, drop = FALSE]), schema$vars, drop = FALSE]
  if (nrow(ref) == 0L) stop("`env_data` has zero complete rows.", call. = FALSE)

  make_grid_vals <- function(col, ng) {
    if (is.ordered(col)) {
      lv <- levels(col)
      present <- lv[lv %in% as.character(col)]
      ordered(present, levels = lv)
    } else if (is.factor(col)) {
      lv <- levels(col)
      present <- lv[lv %in% as.character(col)]
      factor(present, levels = lv)
    } else if (is.character(col)) {
      unique(col)
    } else {
      rng <- range(as.numeric(col), na.rm = TRUE)
      seq(rng[1L], rng[2L], length.out = ng)
    }
  }

  get_fixed_row <- function() {
    row1 <- ref[1L, , drop = FALSE]
    for (v in schema$vars) {
      col <- ref[[v]]
      if (is.ordered(col)) {
        tb <- sort(table(as.character(col)), decreasing = TRUE)
        row1[[v]] <- ordered(names(tb)[1L], levels = levels(col))
      } else if (is.factor(col)) {
        tb <- sort(table(as.character(col)), decreasing = TRUE)
        row1[[v]] <- factor(names(tb)[1L], levels = levels(col))
      } else if (is.character(col)) {
        tb <- sort(table(col), decreasing = TRUE)
        row1[[v]] <- names(tb)[1L]
      } else {
        row1[[v]] <- if (fixed_method == "mean") mean(col, na.rm = TRUE) else stats::median(col, na.rm = TRUE)
      }
    }
    row1
  }

  # 2D bivariate surface
  if (type == "2d") {
    if (is.null(vars) || length(vars) != 2L) {
      stop("`type = '2d'` requires exactly 2 predictor names in `vars`.", call. = FALSE)
    }
    v1 <- vars[1L]; v2 <- vars[2L]
    if (!all(vars %in% schema$vars)) stop("Requested `vars` must exist in `bundle$vars`.", call. = FALSE)
    ng <- if (is.null(n_grid)) 50L else max(5L, as.integer(n_grid))
    g1 <- make_grid_vals(ref[[v1]], ng)
    g2 <- make_grid_vals(ref[[v2]], ng)
    eg <- expand.grid(x1 = g1, x2 = g2, stringsAsFactors = FALSE)
    nr <- nrow(eg)

    if (fixed_method == "pdp") {
      fg <- stats::setNames(list(eg$x1, eg$x2), c(v1, v2))
      pdp_res <- .eval_pdp_grid(bundle, ref, fg, pdp_sample_n, scale, agg, return_sd, n_threads)
      out <- data.frame(var1 = v1, var2 = v2, x1 = eg$x1, x2 = eg$x2,
                        pred = pdp_res$pred, stringsAsFactors = FALSE)
      if (isTRUE(return_sd)) out$sd <- pdp_res$sd
      return(.bivrf_attach_meta(
        out,
        function_name   = "bivrf_response_curve",
        engine_used     = "response_2d_pdp",
        split_grid_dims = c(n_grid = as.integer(ng), n_models = as.integer(bundle$n_models)),
        n_threads       = as.integer(n_threads),
        seed            = NA_integer_,
        imos_mem_mb     = NA_real_,
        parity_ref      = .bivrf_parity_ref(.bivrf_bundle_backends(bundle)),
        extra           = list(type = type, fixed_method = fixed_method, agg = agg)
      ))
    }

    r1 <- get_fixed_row()
    df_q <- r1[rep(1L, nr), , drop = FALSE]
    df_q[[v1]] <- eg$x1; df_q[[v2]] <- eg$x2
    pr <- predict_biv_esm(bundle, df_q, scale = scale, agg = agg,
                          return_sd = return_sd, n_threads = n_threads)
    out <- data.frame(var1 = v1, var2 = v2, x1 = eg$x1, x2 = eg$x2,
                      pred = if (is.list(pr)) pr$predictions else pr, stringsAsFactors = FALSE)
    if (isTRUE(return_sd)) out$sd <- pr$sd
    return(.bivrf_attach_meta(
      out,
      function_name   = "bivrf_response_curve",
      engine_used     = paste0("response_2d_", fixed_method),
      split_grid_dims = c(n_grid = as.integer(ng), n_models = as.integer(bundle$n_models)),
      n_threads       = as.integer(n_threads),
      seed            = NA_integer_,
      imos_mem_mb     = NA_real_,
      parity_ref      = .bivrf_parity_ref(.bivrf_bundle_backends(bundle)),
      extra           = list(type = type, fixed_method = fixed_method, agg = agg)
    ))
  }

  # 1D response curves (one or all predictors)
  target_vars <- if (is.null(vars)) schema$vars else as.character(vars)
  if (!all(target_vars %in% schema$vars)) stop("Requested `vars` must exist in `bundle$vars`.", call. = FALSE)
  ng <- if (is.null(n_grid)) 100L else max(5L, as.integer(n_grid))

  rows <- vector("list", length(target_vars))
  for (vi in seq_along(target_vars)) {
    v <- target_vars[vi]
    gv <- make_grid_vals(ref[[v]], ng)
    m  <- length(gv)

    if (fixed_method == "pdp") {
      fg <- stats::setNames(list(gv), v)
      pdp_res <- .eval_pdp_grid(bundle, ref, fg, pdp_sample_n, scale, agg, return_sd, n_threads)
      df_v <- data.frame(
        variable = v,
        x_num    = if (is.numeric(gv)) gv else NA_real_,
        x_label  = as.character(gv),
        pred     = pdp_res$pred,
        stringsAsFactors = FALSE
      )
      if (isTRUE(return_sd)) df_v$sd <- pdp_res$sd
    } else {
      r1 <- get_fixed_row()
      df_q <- r1[rep(1L, m), , drop = FALSE]
      df_q[[v]] <- gv
      pr <- predict_biv_esm(bundle, df_q, scale = scale, agg = agg,
                            return_sd = return_sd, n_threads = n_threads)
      df_v <- data.frame(
        variable = v,
        x_num    = if (is.numeric(gv)) gv else NA_real_,
        x_label  = as.character(gv),
        pred     = if (is.list(pr)) pr$predictions else pr,
        stringsAsFactors = FALSE
      )
      if (isTRUE(return_sd)) df_v$sd <- pr$sd
    }
    rows[[vi]] <- df_v
  }
  out <- do.call(rbind, rows)
  .bivrf_attach_meta(
    out,
    function_name   = "bivrf_response_curve",
    engine_used     = paste0("response_1d_", fixed_method),
    split_grid_dims = c(n_grid = as.integer(ng), n_models = as.integer(bundle$n_models)),
    n_threads       = as.integer(n_threads),
    seed            = NA_integer_,
    imos_mem_mb     = NA_real_,
    parity_ref      = .bivrf_parity_ref(.bivrf_bundle_backends(bundle)),
    extra           = list(type = type, fixed_method = fixed_method, agg = agg)
  )
}

#' Save and Read Compact Versioned `"biv_esm_bundle"` Archives
#'
#' Serializes a compiled `"biv_esm_bundle"` with schema version metadata and
#' compression (`"gzip"` by default) for lightweight sharing and long-term
#' archiving, and validates format integrity on load.
#'
#' @param bundle A `"biv_esm_bundle"` object.
#' @param path Output `.rds` file path.
#' @param compress Compression method passed to [base::saveRDS()] (default `"gzip"`).
#' @param metadata Optional named list of user metadata (e.g., taxon name,
#'   study ID, calibration CRS) stored alongside the bundle.
#'
#' @return Normalized file path (invisibly) for `save_biv_bundle()`; a
#'   validated `"biv_esm_bundle"` object (with `attr(., "archive_meta")`) for
#'   `read_biv_bundle()`.
#' @references
#' Breiner, F. T., Guisan, A., Bergamini, A. & Nobis, M. P. (2015). Overcoming
#' limitations of modelling rare species by using ensembles of small models.
#' *Methods in Ecology and Evolution*, 6(10), 1210-1218.
#' https://doi.org/10.1111/2041-210X.12403.
#'
#' R Core Team (2026). *R: A Language and Environment for Statistical Computing*.
#' R Foundation for Statistical Computing, Vienna, Austria. (Base serialization via
#' `saveRDS()` and `readRDS()`.)
#' @export
save_biv_bundle <- function(bundle, path, compress = "gzip", metadata = list()) {
  if (!inherits(bundle, "biv_esm_bundle")) {
    stop("`bundle` must be a `biv_esm_bundle` object.", call. = FALSE)
  }
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  payload <- list(
    format_version     = 2L,
    bivrfexact_version = as.character(utils::packageVersion("bivrfexact")),
    saved_at           = format(Sys.time(), "%Y-%m-%dT%H:%M:%S%z"),
    metadata           = metadata,
    bundle             = bundle
  )
  saveRDS(payload, file = path, compress = compress)
  invisible(normalizePath(path, winslash = "/", mustWork = FALSE))
}

#' @rdname save_biv_bundle
#' @export
read_biv_bundle <- function(path) {
  if (!file.exists(path)) stop(sprintf("Bundle archive not found: %s", path), call. = FALSE)
  # Include the archive path while retaining the original deserialisation error.
  obj <- tryCatch(
    readRDS(path),
    error = function(err) {
      stop("Cannot read bundle archive '", path, "'. Check that the file is complete. ",
           conditionMessage(err), call. = FALSE)
    }
  )
  if (inherits(obj, "biv_esm_bundle")) {
    b <- obj
  } else if (is.list(obj) && !is.null(obj$bundle) && inherits(obj$bundle, "biv_esm_bundle")) {
    b <- obj$bundle
    attr(b, "archive_meta") <- list(
      format_version     = obj$format_version,
      bivrfexact_version = obj$bivrfexact_version,
      saved_at           = obj$saved_at,
      metadata           = obj$metadata
    )
  } else {
    stop("File does not contain a valid `biv_esm_bundle` archive.", call. = FALSE)
  }
  if (!is.list(b$models) || length(b$models) == 0L) {
    stop("Restored `biv_esm_bundle` has no models.", call. = FALSE)
  }
  for (m in b$models) .validate_biv_rf_compiled(m)
  b
}
