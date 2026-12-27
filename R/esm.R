# Internal exact column-identity detector for automatic pair-level scenario caching
.detect_column_groups <- function(mat) {
  nc <- ncol(mat)
  if (nc <= 1L) {
    return(rep("G1", nc))
  }
  n <- nrow(mat)
  if (n == 0L) {
    return(rep("G1", nc))
  }

  # Cheap fingerprint per column to avoid O(nc^2 * n) full comparisons on distinct columns
  mid <- max(1L, n %/% 2L)
  sigs <- character(nc)
  for (j in seq_len(nc)) {
    col <- mat[, j]
    if (is.numeric(col)) {
      n_na <- sum(is.na(col))
      sm <- if (n_na == n) NA_real_ else sum(col, na.rm = TRUE)
      sigs[j] <- sprintf("%d|%.15g|%.15g|%.15g|%.15g", n_na, sm, col[1L], col[mid], col[n])
    } else {
      n_na <- sum(is.na(col))
      sigs[j] <- sprintf(
        "%d|%s|%s|%s",
        n_na,
        as.character(col[1L]),
        as.character(col[mid]),
        as.character(col[n])
      )
    }
  }

  grp <- integer(nc)
  rep_cols <- integer(0)
  for (j in seq_len(nc)) {
    matched <- 0L
    # Only test exact identical() against representatives with the same cheap signature
    for (g in seq_along(rep_cols)) {
      rj <- rep_cols[g]
      if (identical(sigs[j], sigs[rj]) && identical(mat[, j], mat[, rj])) {
        matched <- g
        break
      }
    }
    if (matched == 0L) {
      rep_cols <- c(rep_cols, j)
      grp[j] <- length(rep_cols)
    } else {
      grp[j] <- matched
    }
  }
  paste0("G", grp)
}

#' Construct a Bivariate RF Ensemble of Small Models (ESM) Bundle
#'
#' Wraps a weighted collection of bivariate `randomForest`, `ranger`, or
#' `biv_rf_compiled` models into a serializable `"biv_esm_bundle"` object for
#' exact multi-scenario ensemble prediction with pair-level scenario-invariance
#' caching.
#'
#' @param models A non-empty list of bivariate `randomForest`, `ranger`, or
#'   `biv_rf_compiled` models.
#' @param weights Optional numeric vector of ensemble weights (same length as
#'   `models`). Models with non-finite or `<= 0` weights are dropped cleanly,
#'   following `ecospat`/`biomod2` ESM conventions. Defaults to equal weights.
#' @param vars Optional character vector of all predictor names in the ensemble
#'   (used to propagate `NA` masks identically across all predictors even if some
#'   bivariate pairs received zero weight). Defaults to the union of model predictors.
#' @param positive_class Optional positive class label or 1-based index for
#'   classification/probability ESMs (default `"1"` for classification/probability,
#'   ignored / `NULL` for regression ESMs).
#' @param threshold Optional default binary classification threshold (`>= threshold`)
#'   on the prediction scale.
#' @param compile Logical; if `TRUE` (default), compiles all retained models into
#'   compact `"biv_rf_compiled"` objects immediately. If `FALSE`, requires all
#'   retained elements of `models` to already be `"biv_rf_compiled"` objects and
#'   validates them without recompiling (raising an error if any raw uncompiled
#'   model is supplied).
#'
#' @return An object of class `"biv_esm_bundle"`.
#' @references
#' Breiner, F. T., Guisan, A., Bergamini, A. & Nobis, M. P. (2015). Overcoming
#' limitations of modelling rare species by using ensembles of small models.
#' *Methods in Ecology and Evolution*, 6(10), 1210-1218.
#' https://doi.org/10.1111/2041-210X.12403.
#'
#' Breiner, F. T., Nobis, M. P., Bergamini, A. & Guisan, A. (2018). Optimizing
#' ensembles of small models for predicting the distribution of species with few
#' occurrences. *Methods in Ecology and Evolution*, 9(4), 802-808.
#' https://doi.org/10.1111/2041-210X.12957.
#'
#' Di Cola, V., Broennimann, O., Petitpierre, B., Breiner, F. T., D'Amen, M.,
#' Randin, C., Engler, R., Pottier, J., Pio, D., Dubuis, A., Pellissier, L.,
#' Mateo, R. G., Hordijk, W., Salamin, N. & Guisan, A. (2017). ecospat: An R
#' package to support spatial analyses and modeling of species niches and
#' distributions. *Ecography*, 40(6), 774-787. https://doi.org/10.1111/ecog.02671.
#' (R package `ecospat`.)
#' @export
as_biv_esm_bundle <- function(
  models,
  weights = NULL,
  vars = NULL,
  positive_class = NULL,
  threshold = NULL,
  compile = TRUE
) {
  if (!is.list(models) || length(models) == 0L) {
    stop("`models` must be a non-empty list of bivariate RF models.", call. = FALSE)
  }
  n_in <- length(models)
  if (is.null(weights)) {
    weights <- rep(1.0, n_in)
  } else {
    if (!is.numeric(weights) || length(weights) != n_in) {
      stop("`weights` must be a numeric vector with the same length as `models`.", call. = FALSE)
    }
  }

  keep <- is.finite(weights) & (weights > 0)
  if (!any(keep)) {
    stop("No models with positive finite weights remain in the ESM bundle.", call. = FALSE)
  }

  if (!is.logical(compile) || length(compile) != 1L || is.na(compile)) {
    stop("`compile` must be a single logical value (`TRUE` or `FALSE`).", call. = FALSE)
  }

  kept_models <- models[keep]
  kept_weights <- as.numeric(weights[keep])
  if (isTRUE(compile)) {
    compiled_models <- lapply(kept_models, compile_biv_rf)
  } else {
    not_comp <- !vapply(kept_models, inherits, logical(1), "biv_rf_compiled")
    if (any(not_comp)) {
      stop(
        sprintf(
          "`compile = FALSE` requires all retained models to be pre-compiled `biv_rf_compiled` objects (found %d uncompiled model(s); pass `compile = TRUE` to compile them automatically).",
          sum(not_comp)
        ),
        call. = FALSE
      )
    }
    compiled_models <- lapply(kept_models, .validate_biv_rf_compiled)
  }

  tasks <- unique(vapply(compiled_models, `[[`, character(1), "task"))
  is_reg <- all(tasks == "regression")
  if (!is_reg && any(tasks == "regression")) {
    stop(
      "Cannot mix regression and classification/probability models in one ESM bundle.",
      call. = FALSE
    )
  }

  if (is_reg) {
    pos_cls <- NULL
  } else if (is.null(positive_class)) {
    # Default to "1" if present in the first model's classes, otherwise the last class
    cls1 <- compiled_models[[1L]]$classes
    pos_cls <- if ("1" %in% cls1) "1" else cls1[length(cls1)]
  } else {
    pos_cls <- positive_class
  }

  # Validate positive_class against every compiled model upfront
  if (!is_reg) {
    for (i in seq_along(compiled_models)) {
      .resolve_positive_class(compiled_models[[i]], pos_cls)
    }
  }

  model_vars <- unique(unlist(lapply(compiled_models, `[[`, "var_names"), use.names = FALSE))
  all_vars <- if (is.null(vars)) model_vars else unique(c(as.character(vars), model_vars))

  if (
    !is.null(threshold) &&
      (!is.numeric(threshold) || length(threshold) != 1L || !is.finite(threshold))
  ) {
    stop("`threshold` must be a single finite numeric value or NULL.", call. = FALSE)
  }

  structure(
    list(
      models = compiled_models,
      weights = kept_weights,
      weight_sum = sum(kept_weights),
      vars = all_vars,
      task = if (is_reg) "regression" else "binary_suitability",
      positive_class = pos_cls,
      threshold = threshold,
      n_models = length(compiled_models),
      dropped_zero_weight = sum(!keep)
    ),
    class = "biv_esm_bundle"
  )
}

#' Import a Fitted RF ESM Bundle from biomod2 or ecospat
#'
#' Loads fitted bivariate `randomForest` models from an `ecospat` / `biomod2`
#' ESM output directory and wraps them into a compiled `"biv_esm_bundle"` ready
#' for exact sparse prediction.
#'
#' @param models_obj Object returned by `ecospat::ecospat.ESM.Modeling()`
#'   (containing `$mymodels` and `$data`).
#' @param eval_obj Object returned by `ecospat::ecospat.ESM.EnsembleModeling()`
#'   (containing `$weights`).
#' @param biomod_root Path to the `ESM.BIOMOD.output_<taxon>` directory holding
#'   saved `biomod2` RF model files.
#' @param positive_class Positive class label (default `"1"`).
#' @param threshold Optional binary threshold on the ensemble prediction scale.
#'
#' @param manifest Optional data frame with one row per positively weighted
#'   pair. Required columns are `run`, `pair`, `algorithm` (`"RF"`), `file`
#'   (path relative to `biomod_root`), `scale` (`1` for vote proportions),
#'   `class` (the resolved positive class label) and `weight`. Pair, run and
#'   weight must match the modeling and evaluation records. The file must have
#'   a full-run filename under the named run directory.
#'
#' @details Automatic discovery supports the `<pair>/models/<run>/` layout.
#'   Each included pair must have exactly one full-run RF archive for all data
#'   or a named pseudo-absence replicate. Use a manifest to specify the intended
#'   full-run file if the archive has multiple such files. The archive must
#'   contain one model wrapper holding a fitted classification
#'   `randomForest` model.
#'
#' @return An object of class `"biv_esm_bundle"`.
#' @references
#' Breiner, F. T., Guisan, A., Bergamini, A. & Nobis, M. P. (2015). Overcoming
#' limitations of modelling rare species by using ensembles of small models.
#' *Methods in Ecology and Evolution*, 6(10), 1210-1218.
#' https://doi.org/10.1111/2041-210X.12403.
#'
#' Di Cola, V., Broennimann, O., Petitpierre, B., Breiner, F. T., D'Amen, M.,
#' Randin, C., Engler, R., Pottier, J., Pio, D., Dubuis, A., Pellissier, L.,
#' Mateo, R. G., Hordijk, W., Salamin, N. & Guisan, A. (2017). ecospat: An R
#' package to support spatial analyses and modeling of species niches and
#' distributions. *Ecography*, 40(6), 774-787. https://doi.org/10.1111/ecog.02671.
#' (R package `ecospat`.)
#'
#' Thuiller, W., Lafourcade, B., Engler, R. & Araújo, M. B. (2009). BIOMOD - a
#' platform for ensemble forecasting of species distributions. *Ecography*,
#' 32(3), 369-373. https://doi.org/10.1111/j.1600-0587.2008.05742.x.
#' (R package `biomod2`.)
#' @export
as_biv_esm_bundle_biomod <- function(
  models_obj,
  eval_obj,
  biomod_root,
  positive_class = "1",
  threshold = NULL,
  manifest = NULL
) {
  if (!is.list(models_obj) || !is.list(models_obj$mymodels)) {
    stop("`models_obj` must be an ecospat ESM modeling list containing `$mymodels`.", call. = FALSE)
  }
  weights <- if (is.list(eval_obj)) eval_obj$weights else NULL
  if (!is.numeric(weights) || !is.null(dim(weights))) {
    stop("`eval_obj$weights` must be a named numeric vector.", call. = FALSE)
  }
  if (
    !is.character(biomod_root) ||
      length(biomod_root) != 1L ||
      is.na(biomod_root) ||
      !dir.exists(biomod_root)
  ) {
    stop("`biomod_root` must identify an existing directory.", call. = FALSE)
  }
  root <- normalizePath(biomod_root, winslash = "/", mustWork = TRUE)

  positive <- which(is.finite(weights) & weights > 0)
  if (length(positive) == 0L) {
    stop("No valid positively-weighted RF pairs in `eval_obj$weights`.", call. = FALSE)
  }
  weight_names <- names(weights)
  if (is.null(weight_names)) {
    stop("No pair names for the positive weights in `eval_obj$weights`.", call. = FALSE)
  }

  fail_pair <- function(pair, message) {
    stop(sprintf("Pair '%s': %s", pair, message), call. = FALSE)
  }
  scalar_name <- function(value) {
    is.character(value) && length(value) == 1L && !is.na(value) && nzchar(value)
  }
  path_component <- function(value) {
    scalar_name(value) && !value %in% c(".", "..") && !grepl("[/\\\\:]", value)
  }
  full_run_file <- function(file, pair) {
    name <- basename(file)
    prefix <- paste0(pair, "_")
    startsWith(name, prefix) &&
      grepl("^(allData|PA[1-9][0-9]*)_allRun_RF$", substring(name, nchar(prefix) + 1L))
  }

  pair_names <- sub("^RF\\.", "", weight_names[positive])
  for (index in seq_along(positive)) {
    weight_name <- weight_names[positive[index]]
    pair <- pair_names[index]
    if (!scalar_name(weight_name)) {
      fail_pair(paste("weight row", positive[index]), "missing name.")
    }
    if (!startsWith(weight_name, "RF.") || !path_component(pair)) {
      fail_pair(pair, "unrecognised RF weight name.")
    }
    if (sum(weight_names == weight_name, na.rm = TRUE) != 1L) {
      fail_pair(pair, "duplicate weight records.")
    }
  }

  records <- models_obj$mymodels
  record_pairs <- vapply(
    records,
    function(record) {
      pair <- tryCatch(record@sp.name, error = function(e) NULL)
      if (scalar_name(pair)) pair else NA_character_
    },
    character(1)
  )

  columns <- c("run", "pair", "algorithm", "file", "scale", "class", "weight")
  if (!is.null(manifest)) {
    if (
      !is.data.frame(manifest) ||
        anyDuplicated(names(manifest)) ||
        !all(columns %in% names(manifest))
    ) {
      fail_pair(
        paste(pair_names, collapse = ", "),
        "manifest requires run, pair, algorithm, file, scale, class and weight columns."
      )
    }
    for (index in seq_len(nrow(manifest))) {
      pair <- manifest$pair[index]
      if (!scalar_name(pair)) {
        fail_pair(paste("manifest row", index), "missing pair name.")
      }
      if (!pair %in% pair_names) fail_pair(pair, "manifest pair has no positive RF weight.")
    }
  }

  # Follow the modeling record order so weighted summation is reproducible.
  ordered_pairs <- c(intersect(record_pairs, pair_names), setdiff(pair_names, record_pairs))
  models <- vector("list", length(ordered_pairs))
  retained_weights <- numeric(length(ordered_pairs))
  resolved_classes <- character(length(ordered_pairs))
  files <- character(length(ordered_pairs))
  for (index in seq_along(ordered_pairs)) {
    pair <- ordered_pairs[index]
    record_index <- which(record_pairs == pair)
    if (length(record_index) != 1L) {
      fail_pair(pair, "expected exactly one modeling record.")
    }
    record <- records[[record_index]]
    run <- tryCatch(record@modeling.id, error = function(e) NULL)
    if (!path_component(run)) {
      fail_pair(pair, "invalid modeling run.")
    }
    weight <- unname(weights[[paste0("RF.", pair)]])

    # Resolve only full-run files from the exact recorded modeling directory.
    if (is.null(manifest)) {
      candidates <- list.files(file.path(root, pair, "models", run), full.names = TRUE)
      full_runs <- candidates[vapply(candidates, full_run_file, logical(1), pair = pair)]
      if (length(full_runs) != 1L) {
        fail_pair(pair, "expected exactly one full-run RF file for the recorded run.")
      }
      file <- full_runs[[1L]]
    } else {
      rows <- which(manifest$pair == pair)
      if (length(rows) != 1L) {
        fail_pair(pair, "expected exactly one manifest row.")
      }
      entry <- manifest[rows, columns, drop = FALSE]
      if (
        !identical(entry$run, run) ||
          !identical(entry$algorithm, "RF") ||
          !is.numeric(entry$scale) ||
          !isTRUE(entry$scale == 1) ||
          !scalar_name(entry[["class"]]) ||
          !is.numeric(entry$weight) ||
          !isTRUE(entry$weight == weight)
      ) {
        fail_pair(
          pair,
          "manifest run, algorithm, scale, class or weight does not match the RF archive."
        )
      }
      relative <- entry$file
      if (
        !scalar_name(relative) || grepl("^[/\\\\]|:", relative) || !full_run_file(relative, pair)
      ) {
        fail_pair(pair, "manifest file must be a relative path to a full-run RF file.")
      }
      file <- file.path(root, relative)
    }

    if (!file.exists(file) || dir.exists(file)) {
      fail_pair(pair, "missing full-run RF file.")
    }
    file <- normalizePath(file, winslash = "/", mustWork = TRUE)
    file_key <- if (.Platform$OS.type == "windows") tolower(file) else file
    root_key <- if (.Platform$OS.type == "windows") tolower(root) else root
    if (
      !startsWith(file_key, paste0(root_key, "/")) ||
        !identical(basename(dirname(file)), run) ||
        !full_run_file(file, pair)
    ) {
      fail_pair(pair, "resolved file is outside the named run or archive root.")
    }
    if (file_key %in% files) {
      fail_pair(pair, "duplicate full-run RF file.")
    }
    files[index] <- file_key

    model_env <- new.env(parent = emptyenv())
    loaded <- tryCatch(load(file, envir = model_env), error = function(e) {
      fail_pair(pair, conditionMessage(e))
    })
    if (length(loaded) != 1L) {
      fail_pair(pair, "expected one model object in the archive file.")
    }
    wrapper <- model_env[[loaded]]
    model <- tryCatch(wrapper@model, error = function(e) NULL)
    if (is.null(model)) {
      fail_pair(pair, "unrecognised model wrapper.")
    }
    if (!inherits(model, "randomForest") || !identical(model$type, "classification")) {
      fail_pair(pair, "expected a fitted classification randomForest model.")
    }
    compiled <- tryCatch(compile_biv_rf(model), error = function(e) {
      fail_pair(pair, conditionMessage(e))
    })
    if (is.null(positive_class)) {
      positive_class <- if ("1" %in% compiled$classes) {
        "1"
      } else {
        compiled$classes[[length(compiled$classes)]]
      }
    }
    class_index <- tryCatch(.resolve_positive_class(compiled, positive_class), error = function(e) {
      fail_pair(pair, conditionMessage(e))
    })
    class_label <- compiled$classes[[class_index + 1L]]
    if (!is.null(manifest) && !identical(entry[["class"]], class_label)) {
      fail_pair(pair, "manifest positive class does not match the fitted model.")
    }
    if (index > 1L && !identical(class_label, resolved_classes[[1L]])) {
      fail_pair(pair, "the positive class label differs across fitted models.")
    }
    models[[index]] <- compiled
    retained_weights[index] <- weight
    resolved_classes[index] <- class_label
  }

  predictor_names <- tryCatch(colnames(models_obj$data@data.env.var), error = function(e) NULL)
  as_biv_esm_bundle(
    models = models,
    weights = retained_weights,
    vars = predictor_names,
    positive_class = resolved_classes[[1L]],
    threshold = threshold,
    compile = FALSE
  )
}

#' @export
print.biv_esm_bundle <- function(x, ...) {
  backends <- unique(vapply(x$models, `[[`, character(1), "backend"))
  cat(sprintf(
    "<biv_esm_bundle> [%s | %d bivariate models | %d predictors]\n",
    paste(backends, collapse = "+"),
    x$n_models,
    length(x$vars)
  ))
  cat(sprintf("  Task           : %s\n", x$task))
  cat(sprintf(
    "  Weight sum     : %.6g (dropped <=0/NA: %d)\n",
    x$weight_sum,
    x$dropped_zero_weight
  ))
  cat(sprintf("  Predictors     : %s\n", paste(x$vars, collapse = ", ")))
  if (!is.null(x$positive_class)) {
    cat(sprintf("  Positive class : %s\n", as.character(x$positive_class)))
  }
  if (!is.null(x$threshold)) {
    cat(sprintf("  Threshold      : %.4g\n", x$threshold))
  }
  invisible(x)
}

#' Exact Multi-Scenario Prediction for a Bivariate RF ESM Bundle
#'
#' Evaluates all positively-weighted bivariate models in a `"biv_esm_bundle"`
#' using Sparse Exact Split-Cell Memoization and exact pair-level
#' scenario-invariance caching, preserving exact weighted ensemble averaging,
#' missing-value masking across all bundle predictors, and optional binary
#' thresholding (`>= threshold`).
#'
#' @param bundle A `"biv_esm_bundle"` created by [as_biv_esm_bundle()] or
#'   [as_biv_esm_bundle_biomod()].
#' @param env_data Either:
#'   - a named list of predictor matrices (`n_cells x n_scenarios`), one per
#'     predictor in `bundle$vars`, or
#'   - a single-scenario `data.frame` containing all predictors in `bundle$vars`.
#' @param scenario_keys Optional named list mapping predictor names to character
#'   vectors of length `n_scenarios` giving scenario invariance keys (e.g.,
#'   constant keys for static layers, climate-only keys for bioclim layers).
#'   When `NULL` and `auto_cache_columns = TRUE`, identical columns are detected
#'   automatically with exact `identical()` verification.
#' @param auto_cache_columns Logical; if `TRUE` (default) and `scenario_keys` is
#'   `NULL`, automatically deduplicates identical scenario columns per predictor
#'   for exact pair-level scenario-invariance caching.
#' @param scale Numeric output scale multiplier (default `1.0`; set `1000.0` for
#'   `biomod2`/`ecospat` scale).
#' @param threshold Optional numeric threshold (`>= threshold`) for binary
#'   classification on the `scale` units. Defaults to `bundle$threshold`.
#' @param engine Execution engine passed to [predict_biv_rf()]: `"auto"` (default),
#'   `"sparse"`, or `"direct"`.
#' @param fallback_ratio Early-abort adaptive fallback occupancy threshold in `(0, 1]`
#'   (default `0.65`).
#' @param n_threads Integer number of OpenMP threads (default `1L`).
#' @param agg Ensemble aggregation mode across bivariate models: `"mean"`
#'   (default; exact weighted ensemble mean), `"committee"` (exact weighted
#'   committee-averaging proportion of models predicting `>= pair_thresholds`,
#'   matching `biomod2::EMca` semantics), or `"median"` (exact weighted median via C++17).
#' @param pair_thresholds Optional scalar or length-`bundle$n_models` numeric
#'   threshold vector (on the `scale` units) used when `agg = "committee"`.
#'   Defaults to `threshold` if supplied, else `0.5 * scale`.
#'   In contrast, `fastesm::esm_project()` takes `pair_thresholds` on `[0, 1]`,
#'   independently of its output `scale`.
#' @param return_sd Logical; if `TRUE`, computes exact weighted between-pair
#'   standard deviation (`$sd`) in the same streaming pass for epistemic
#'   ensemble uncertainty mapping (default `FALSE`).
#' @param return_stats Logical; if `TRUE`, returns per-pair diagnostics alongside
#'   predictions.
#'
#' @return When `threshold` is `NULL`, `return_sd = FALSE`, and
#'   `return_stats = FALSE`, returns the ensemble prediction matrix
#'   (`n_cells x n_scenarios`) or numeric vector (for `data.frame` input).
#'   Otherwise returns a list with `$predictions`, optional `$sd`, optional
#'   `$binary` (`0L`/`1L`/`NA_integer_`), and optional `$stats`.
#' @references
#' Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.
#' https://doi.org/10.1023/A:1010933404324.
#'
#' Breiner, F. T., Guisan, A., Bergamini, A. & Nobis, M. P. (2015). Overcoming
#' limitations of modelling rare species by using ensembles of small models.
#' *Methods in Ecology and Evolution*, 6(10), 1210-1218.
#' https://doi.org/10.1111/2041-210X.12403.
#'
#' Breiner, F. T., Nobis, M. P., Bergamini, A. & Guisan, A. (2018). Optimizing
#' ensembles of small models for predicting the distribution of species with few
#' occurrences. *Methods in Ecology and Evolution*, 9(4), 802-808.
#' https://doi.org/10.1111/2041-210X.12957.
#'
#' Thuiller, W., Lafourcade, B., Engler, R. & Araújo, M. B. (2009). BIOMOD - a
#' platform for ensemble forecasting of species distributions. *Ecography*,
#' 32(3), 369-373. https://doi.org/10.1111/j.1600-0587.2008.05742.x.
#' (Committee averaging conventions in `biomod2`.)
#' @export
#' @param imos_mem_mb Finite non-negative budget in MiB for IMOS lookup
#'   construction and planning, applied separately to each sequential pair.
#'   Zero disables IMOS. Cold tiles use a separate bounded query buffer.
#'   See [predict_biv_rf()] for the lookup and cold-query diagnostics.
predict_biv_esm <- function(
  bundle,
  env_data,
  scenario_keys = NULL,
  auto_cache_columns = TRUE,
  scale = 1.0,
  threshold = bundle$threshold,
  engine = c("auto", "sparse", "direct"),
  fallback_ratio = 0.65,
  n_threads = 1L,
  agg = c("mean", "committee", "median"),
  pair_thresholds = NULL,
  return_sd = FALSE,
  return_stats = FALSE,
  imos_mem_mb = 64
) {
  if (!inherits(bundle, "biv_esm_bundle")) {
    stop("`bundle` must be a `biv_esm_bundle` object.", call. = FALSE)
  }
  engine <- match.arg(engine)
  if (
    !is.numeric(imos_mem_mb) ||
      length(imos_mem_mb) != 1L ||
      !is.finite(imos_mem_mb) ||
      imos_mem_mb < 0
  ) {
    stop("`imos_mem_mb` must be a single finite non-negative numeric value.", call. = FALSE)
  }
  agg <- match.arg(agg)
  if (!is.numeric(scale) || length(scale) != 1L || !is.finite(scale)) {
    stop("`scale` must be a single finite numeric value.", call. = FALSE)
  }
  if (
    !is.numeric(fallback_ratio) ||
      length(fallback_ratio) != 1L ||
      !is.finite(fallback_ratio) ||
      fallback_ratio <= 0 ||
      fallback_ratio > 1
  ) {
    stop("`fallback_ratio` must be a single numeric value in (0, 1].", call. = FALSE)
  }
  n_threads <- .bivrf_resolve_threads(n_threads)

  schema <- .inspect_bundle_schema(bundle)
  env_c <- .coerce_env_to_bundle(env_data, schema)

  from_df <- env_c$from_df
  df_rn <- env_c$df_rn
  n_rows <- env_c$n_rows
  n_cols <- env_c$n_cols
  row_names <- env_c$row_names
  col_names <- env_c$col_names
  vmat_list <- env_c$raw_vars

  # Handle zero-row or zero-column scenario matrices cleanly before native indexing
  if (n_rows == 0L || n_cols == 0L) {
    empty_m <- matrix(
      numeric(0),
      nrow = n_rows,
      ncol = n_cols,
      dimnames = list(row_names, col_names)
    )
    res_out <- if (from_df) numeric(0) else empty_m
    sd_out <- if (isTRUE(return_sd)) (if (from_df) numeric(0) else empty_m) else NULL
    bin_out <- if (!is.null(threshold)) {
      if (from_df) {
        integer(0)
      } else {
        matrix(integer(0), nrow = n_rows, ncol = n_cols, dimnames = list(row_names, col_names))
      }
    } else {
      NULL
    }
    stats_df <- if (isTRUE(return_stats)) {
      data.frame(
        pair_idx = seq_len(bundle$n_models),
        var1 = vapply(bundle$models, function(m) m$var_names[1L], character(1)),
        var2 = vapply(bundle$models, function(m) m$var_names[2L], character(1)),
        weight = bundle$weights,
        n_unique_scenarios = rep(0L, bundle$n_models),
        n_queries = rep(0, bundle$n_models),
        n_valid = rep(0, bundle$n_models),
        n_splits_x1 = rep(0L, bundle$n_models),
        n_splits_x2 = rep(0L, bundle$n_models),
        cartesian_bound = rep(0, bundle$n_models),
        n_occupied = rep(0, bundle$n_models),
        occupancy_ratio = rep(NA_real_, bundle$n_models),
        engine_used = rep("empty", bundle$n_models),
        imos_bytes_used = rep(0, bundle$n_models),
        imos_cold_queries = rep(0, bundle$n_models),
        imos_cold_workspace_bytes = rep(0, bundle$n_models),
        imos_peak_workspace_bytes = rep(0, bundle$n_models),
        fallback_triggered = rep(FALSE, bundle$n_models),
        stringsAsFactors = FALSE
      )
    } else {
      NULL
    }
    if (is.null(bin_out) && !isTRUE(return_stats) && !isTRUE(return_sd)) {
      return(res_out)
    }
    out <- list(predictions = res_out)
    if (!is.null(sd_out)) {
      out$sd <- sd_out
    }
    if (!is.null(bin_out)) {
      out$binary <- bin_out
    }
    if (isTRUE(return_stats)) {
      out$stats <- stats_df
    }
    return(.bivrf_attach_meta(
      out,
      function_name = "predict_biv_esm",
      engine_used = "empty",
      split_grid_dims = c(x1 = 0L, x2 = 0L),
      n_threads = n_threads,
      seed = NA_integer_,
      imos_mem_mb = imos_mem_mb,
      parity_ref = .bivrf_parity_ref(.bivrf_bundle_backends(bundle)),
      extra = list(agg = agg, n_models = bundle$n_models)
    ))
  }

  # Prepare per-variable scenario keys for exact pair-level scenario-invariance caching
  var_keys <- NULL
  if (n_cols > 1L) {
    if (!is.null(scenario_keys)) {
      var_keys <- lapply(bundle$vars, function(v) {
        k <- scenario_keys[[v]]
        if (is.null(k)) as.character(seq_len(n_cols)) else as.character(k)
      })
      names(var_keys) <- bundle$vars
      for (v in bundle$vars) {
        if (length(var_keys[[v]]) != n_cols) {
          stop(sprintf("`scenario_keys[['%s']]` must have length %d.", v, n_cols), call. = FALSE)
        }
      }
    } else if (isTRUE(auto_cache_columns)) {
      var_keys <- lapply(bundle$vars, function(v) .detect_column_groups(vmat_list[[v]]))
      names(var_keys) <- bundle$vars
    }
  }

  # Resolve per-pair thresholds for committee averaging
  p_thrs <- rep(if (!is.null(threshold)) as.numeric(threshold) else 0.5 * scale, bundle$n_models)
  if (!is.null(pair_thresholds)) {
    if (length(pair_thresholds) == 1L) {
      p_thrs <- rep(as.numeric(pair_thresholds), bundle$n_models)
    } else if (length(pair_thresholds) == bundle$n_models) {
      p_thrs <- as.numeric(pair_thresholds)
    } else {
      stop("`pair_thresholds` must have length 1 or `bundle$n_models`.", call. = FALSE)
    }
  }

  # Fast fused single-call C++17 multi-pair path (zero intermediate R pair matrices!)
  if (isTRUE(schema$levels_consistent)) {
    num_mats <- env_c$num_mats

    pos_0_vec <- integer(bundle$n_models)
    v1_idx0 <- integer(bundle$n_models)
    v2_idx0 <- integer(bundle$n_models)
    rep_list <- vector("list", bundle$n_models)
    map_list <- vector("list", bundle$n_models)

    for (pi in seq_len(bundle$n_models)) {
      cm <- bundle$models[[pi]]
      pos_0_vec[pi] <- if (identical(cm$task, "regression")) {
        0L
      } else {
        .resolve_positive_class(cm, bundle$positive_class)
      }
      pv <- cm$var_names
      v1_idx0[pi] <- match(pv[1L], bundle$vars) - 1L
      v2_idx0[pi] <- match(pv[2L], bundle$vars) - 1L

      if (!is.null(var_keys)) {
        k1 <- var_keys[[pv[1L]]]
        k2 <- var_keys[[pv[2L]]]
        if (anyNA(k1) || anyNA(k2)) {
          stop("`scenario_keys` must not contain missing (`NA`) values.", call. = FALSE)
        }
        gk <- paste0(match(k1, unique(k1)), ":", match(k2, unique(k2)))
        ug <- unique(gk)
        rep_list[[pi]] <- as.integer(match(ug, gk) - 1L)
        map_list[[pi]] <- as.integer(match(gk, ug) - 1L)
      } else {
        rep_list[[pi]] <- seq.int(0L, n_cols - 1L)
        map_list[[pi]] <- seq.int(0L, n_cols - 1L)
      }
    }
    xptrs_l <- .ensure_biv_xptrs_batch(bundle$models, pos_0_vec, n_threads)

    agg_code <- switch(agg, mean = 0L, committee = 1L, median = 2L)
    fused <- predict_biv_esm_fused_cpp(
      xptrs = xptrs_l,
      var_mats = num_mats,
      var1_idx0 = v1_idx0,
      var2_idx0 = v2_idx0,
      rep_cols_0 = rep_list,
      map_cols_0 = map_list,
      weights = as.numeric(bundle$weights),
      pair_thresholds = as.numeric(p_thrs),
      agg_mode = agg_code,
      return_sd = isTRUE(return_sd),
      scale = as.numeric(scale),
      engine = engine,
      fallback_ratio = as.numeric(fallback_ratio),
      n_threads = as.integer(n_threads),
      force_scalar = FALSE,
      return_stats = isTRUE(return_stats),
      imos_mem_mb = imos_mem_mb
    )

    res <- fused$predictions
    dimnames(res) <- list(row_names, col_names)
    sd_mat <- if (isTRUE(return_sd)) {
      sm <- fused$sd
      dimnames(sm) <- list(row_names, col_names)
      sm
    } else {
      NULL
    }
    stats_df <- if (isTRUE(return_stats)) {
      st <- fused$stats
      data.frame(
        pair_idx = seq_len(bundle$n_models),
        var1 = vapply(bundle$models, function(m) m$var_names[1L], character(1)),
        var2 = vapply(bundle$models, function(m) m$var_names[2L], character(1)),
        weight = bundle$weights,
        n_unique_scenarios = st$n_unique_scenarios,
        n_queries = st$n_queries,
        n_valid = st$n_valid,
        n_splits_x1 = st$n_splits_x1,
        n_splits_x2 = st$n_splits_x2,
        cartesian_bound = st$cartesian_bound,
        n_occupied = st$n_occupied,
        occupancy_ratio = st$occupancy_ratio,
        engine_used = st$engine_used,
        imos_bytes_used = st$imos_bytes_used,
        imos_cold_queries = st$imos_cold_queries,
        imos_cold_workspace_bytes = st$imos_cold_workspace_bytes,
        imos_peak_workspace_bytes = st$imos_peak_workspace_bytes,
        fallback_triggered = st$fallback_triggered,
        stringsAsFactors = FALSE
      )
    } else {
      NULL
    }
  } else {
    # Heterogeneous factor-level fallback: per-model path preserving original ordered/unordered vectors
    na_mask <- matrix(FALSE, nrow = n_rows, ncol = n_cols)
    for (v in bundle$vars) {
      mv <- vmat_list[[v]]
      na_mask <- na_mask | matrix(is.na(mv), nrow = n_rows, ncol = n_cols)
    }
    use_median <- identical(agg, "median")
    use_comm <- identical(agg, "committee")
    use_welf <- (!use_median) && (isTRUE(return_sd) || use_comm)

    acc <- if (!use_median && !use_welf) {
      matrix(0.0, nrow = n_rows, ncol = n_cols, dimnames = list(row_names, col_names))
    } else {
      NULL
    }
    mean_mat <- if (use_welf) {
      matrix(0.0, nrow = n_rows, ncol = n_cols, dimnames = list(row_names, col_names))
    } else {
      NULL
    }
    m2_mat <- if (use_welf && isTRUE(return_sd)) {
      matrix(0.0, nrow = n_rows, ncol = n_cols)
    } else {
      matrix(0.0, nrow = 0L, ncol = 0L)
    }
    sc_mat <- if (use_welf && isTRUE(return_sd)) {
      matrix(0.0, nrow = n_rows, ncol = n_cols)
    } else {
      matrix(0.0, nrow = 0L, ncol = 0L)
    }
    wsum_mat <- if (use_welf) matrix(0.0, nrow = n_rows, ncol = n_cols) else NULL
    med_store <- if (use_median) {
      matrix(NA_real_, nrow = n_rows * n_cols, ncol = bundle$n_models)
    } else {
      NULL
    }
    pair_stats <- if (isTRUE(return_stats)) vector("list", bundle$n_models) else NULL

    w_norm_fb <- .normalize_positive_weights(bundle$weights, "bundle$weights", allow_zero = TRUE)
    for (pi in seq_len(bundle$n_models)) {
      cm <- bundle$models[[pi]]
      wi <- w_norm_fb[pi]
      pv <- cm$var_names
      if (isTRUE(env_c$is_matrix)) {
        if (!is.null(var_keys)) {
          k1 <- var_keys[[pv[1L]]]
          k2 <- var_keys[[pv[2L]]]
          if (anyNA(k1) || anyNA(k2)) {
            stop("`scenario_keys` must not contain missing (`NA`) values.", call. = FALSE)
          }
          gk <- paste0(match(k1, unique(k1)), ":", match(k2, unique(k2)))
          ug <- unique(gk)
          rep_idx <- match(ug, gk)
          map_col <- match(gk, ug)
          X1_sub <- vmat_list[[pv[1L]]][, rep_idx, drop = FALSE]
          X2_sub <- vmat_list[[pv[2L]]][, rep_idx, drop = FALSE]
        } else {
          rep_idx <- seq_len(n_cols)
          map_col <- NULL
          X1_sub <- vmat_list[[pv[1L]]]
          X2_sub <- vmat_list[[pv[2L]]]
        }
      } else {
        rep_idx <- 1L
        map_col <- NULL
        X1_sub <- vmat_list[[pv[1L]]]
        X2_sub <- vmat_list[[pv[2L]]]
      }
      pr <- predict_biv_rf(
        cm,
        x1 = X1_sub,
        x2 = X2_sub,
        type = "prob",
        positive_class = bundle$positive_class,
        scale = scale,
        engine = engine,
        fallback_ratio = fallback_ratio,
        n_threads = n_threads,
        return_stats = isTRUE(return_stats),
        imos_mem_mb = imos_mem_mb
      )
      p_u <- if (isTRUE(return_stats)) pr$predictions else pr
      if (!is.matrix(p_u)) {
        p_u <- matrix(p_u, nrow = n_rows, ncol = length(rep_idx))
      }
      if (use_median) {
        p_full <- if (!is.null(map_col)) p_u[, map_col, drop = FALSE] else p_u
        med_store[, pi] <- as.numeric(p_full)
      } else if (use_welf) {
        bivrf_welford_update_cpp(
          mean_mat,
          m2_mat,
          wsum_mat,
          p_u,
          if (is.null(map_col)) integer(0) else as.integer(map_col),
          wi,
          use_comm,
          p_thrs[pi],
          n_threads,
          sc_mat
        )
      } else {
        acc <- acc + wi * (if (!is.null(map_col)) p_u[, map_col, drop = FALSE] else p_u)
      }
      if (isTRUE(return_stats)) {
        st <- pr$stats
        pair_stats[[pi]] <- data.frame(
          pair_idx = pi,
          var1 = pv[1L],
          var2 = pv[2L],
          weight = bundle$weights[pi],
          n_unique_scenarios = length(rep_idx),
          n_queries = st$n_queries,
          n_valid = st$n_valid,
          n_splits_x1 = st$n_splits_x1,
          n_splits_x2 = st$n_splits_x2,
          cartesian_bound = st$cartesian_bound,
          n_occupied = st$n_occupied,
          occupancy_ratio = st$occupancy_ratio,
          engine_used = st$engine_used,
          imos_bytes_used = st$imos_bytes_used,
          imos_cold_queries = st$imos_cold_queries,
          imos_cold_workspace_bytes = st$imos_cold_workspace_bytes,
          imos_peak_workspace_bytes = st$imos_peak_workspace_bytes,
          fallback_triggered = st$fallback_triggered,
          stringsAsFactors = FALSE
        )
      }
    }
    sd_mat <- NULL
    if (use_median) {
      wm <- bivrf_weighted_median_cpp(med_store, w_norm_fb, isTRUE(return_sd), n_threads)
      res <- matrix(wm$median, nrow = n_rows, ncol = n_cols, dimnames = list(row_names, col_names))
      if (isTRUE(return_sd)) {
        sd_mat <- matrix(wm$sd, nrow = n_rows, ncol = n_cols, dimnames = list(row_names, col_names))
        sd_mat[na_mask] <- NA_real_
      }
    } else if (use_welf) {
      res <- mean_mat
      res[wsum_mat <= 0] <- NA_real_
      if (use_comm && scale != 1.0) {
        res <- res * scale
      }
      if (isTRUE(return_sd)) {
        sd_mat <- matrix(
          sc_mat * sqrt(pmax(0.0, m2_mat / pmax(wsum_mat, 1e-300))),
          nrow = n_rows,
          ncol = n_cols,
          dimnames = list(row_names, col_names)
        )
        if (use_comm && scale != 1.0) {
          sd_mat <- sd_mat * scale
        }
        sd_mat[na_mask | wsum_mat <= 0] <- NA_real_
      }
    } else {
      res <- acc
    }
    res[na_mask] <- NA_real_
    stats_df <- if (isTRUE(return_stats)) do.call(rbind, pair_stats) else NULL
  }

  if (from_df) {
    res_out <- as.numeric(res[, 1L])
    if (!is.null(df_rn) && length(df_rn) == n_rows) {
      names(res_out) <- df_rn
    }
    sd_out <- if (!is.null(sd_mat)) {
      sv <- as.numeric(sd_mat[, 1L])
      if (!is.null(df_rn) && length(df_rn) == n_rows) {
        names(sv) <- df_rn
      }
      sv
    } else {
      NULL
    }
  } else {
    res_out <- res
    sd_out <- sd_mat
  }

  bin_out <- NULL
  if (!is.null(threshold)) {
    if (!is.numeric(threshold) || length(threshold) != 1L || !is.finite(threshold)) {
      stop("`threshold` must be a single finite numeric value.", call. = FALSE)
    }
    if (is.matrix(res_out)) {
      bin_out <- matrix(
        ifelse(is.na(res_out), NA_integer_, as.integer(res_out >= threshold)),
        nrow = nrow(res_out),
        ncol = ncol(res_out),
        dimnames = dimnames(res_out)
      )
    } else {
      bin_out <- ifelse(is.na(res_out), NA_integer_, as.integer(res_out >= threshold))
      names(bin_out) <- names(res_out)
    }
  }

  if (is.null(bin_out) && !isTRUE(return_stats) && !isTRUE(return_sd)) {
    return(res_out)
  }

  out <- list(predictions = res_out)
  if (!is.null(sd_out)) {
    out$sd <- sd_out
  }
  if (!is.null(bin_out)) {
    out$binary <- bin_out
  }
  if (isTRUE(return_stats)) {
    out$stats <- stats_df
  }
  eng_used <- if (!is.null(stats_df) && nrow(stats_df) > 0L) {
    paste(unique(as.character(stats_df$engine_used)), collapse = ";")
  } else {
    engine
  }
  sgrid <- if (!is.null(stats_df) && nrow(stats_df) > 0L) {
    c(
      max_x1 = max(as.integer(stats_df$n_splits_x1)),
      max_x2 = max(as.integer(stats_df$n_splits_x2))
    )
  } else {
    NULL
  }
  .bivrf_attach_meta(
    out,
    function_name = "predict_biv_esm",
    engine_used = eng_used,
    split_grid_dims = sgrid,
    n_threads = n_threads,
    seed = NA_integer_,
    imos_mem_mb = imos_mem_mb,
    parity_ref = .bivrf_parity_ref(.bivrf_bundle_backends(bundle)),
    extra = list(agg = agg, n_models = bundle$n_models)
  )
}
