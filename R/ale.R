.biv_ale_edges <- function(values, weights, n_bins) {
  ordering <- order(values)
  values <- values[ordering]
  cumulative <- cumsum(weights[ordering])
  cumulative <- cumulative / cumulative[length(cumulative)]
  probabilities <- seq(0, 1, length.out = n_bins + 1L)
  # Count cumulative weights strictly below each probability, so exact
  # ties still select the first row at or above the quantile threshold.
  positions <- findInterval(probabilities, cumulative, left.open = TRUE) + 1L
  unique(values[positions])
}

.biv_ale_mass <- function(weights, index, size) {
  # The public entry point filters incomplete rows. Preserve the previous
  # semantics for missing indices and unusual weight classes as well.
  if (anyNA(index) || is.object(weights) || size <= 1L) {
    return(vapply(seq_len(size), function(bin) sum(weights[index == bin]), numeric(1)))
  }
  # A single stable partition retains the original within-bin order for
  # sum(). Out-of-range IDs are omitted, just as in tabulate().
  ids <- seq_len(size)
  group <- structure(match(index, ids), levels = as.character(ids), class = "factor")
  vapply(split(weights, group, drop = FALSE), sum, numeric(1), USE.NAMES = FALSE)
}

.biv_ale_zero <- function(background, weights, edges, variables) {
  if (length(variables) == 1L) {
    x <- edges[[variables]]
    bins <- pmax(1L, findInterval(background[[variables]], x, left.open = TRUE))
    size <- max(1L, length(x) - 1L)
    return(list(x = x, ale = numeric(length(x)), local_effect = numeric(size),
      bin_weight = .biv_ale_mass(weights, bins, size),
      bin_count = tabulate(bins, nbins = size), imputed = rep(FALSE, size)))
  }
  x <- edges[variables]
  size <- pmax(1L, lengths(x) - 1L)
  bins <- lapply(variables, function(variable) pmax(1L,
    findInterval(background[[variable]], edges[[variable]], left.open = TRUE)))
  index <- bins[[1L]] + (bins[[2L]] - 1L) * size[1L]
  mass <- .biv_ale_mass(weights, index, prod(size))
  list(x = unname(x), ale = matrix(0, length(x[[1L]]), length(x[[2L]])),
       local_effect = matrix(0, size[1L], size[2L]),
       bin_weight = matrix(mass, size[1L], size[2L]),
       bin_count = matrix(tabulate(index, nbins = prod(size)), size[1L], size[2L]),
       imputed = matrix(mass == 0, size[1L], size[2L]))
}

#' Accumulated Local Effects for Bivariate Random Forests
#'
#' Computes weighted one-dimensional ALE curves or pure second-order interaction
#' surfaces from compiled bivariate forests. Weighted bundles use Shapley-style
#' linear aggregation of their pair contributions.
#'
#' @param object A `biv_esm_bundle`, `biv_rf_compiled`, `randomForest`, or `ranger`.
#' @param background Reference `data.frame` or `terra::SpatRaster` containing all
#'   bundle predictors. Complete rows with positive weights define the reference.
#' @param vars Character vector of predictor names, or `NULL` for all predictors.
#'   ALE axes must be numeric. Categorical partners retain their observed levels
#'   during one-dimensional differences. An unordered axis requires a specified
#'   scientific ordering. The function rejects unordered axes.
#' @param order `1L` for main effects or `2L` for interactions on modelled pairs.
#' @param n_bins Positive integer number of weighted quantile intervals. Duplicate
#'   quantiles are collapsed; constant axes return zero effects.
#' @param background_weights Optional finite non-negative weights, one per
#'   background row or raster cell.
#' @param positive_class Positive class for a single classification forest.
#' @param scale Positive finite output multiplier, default `1.0`.
#' @param n_threads Positive integer OpenMP thread count, default `1L`.
#'
#' @details Bin edges use the inverse weighted empirical distribution (the
#'   unweighted case is `stats::quantile(type = 1)`). Intervals are right-closed
#'   and include the minimum in the first bin. Centring follows ALEPlot's
#'   bin-corner averaging convention, with background mass replacing counts.
#'   Second-order surfaces remove both accumulated first-order effects before
#'   centring. Empty two-dimensional bins inherit the local difference of the
#'   nearest occupied bin centre using range-normalised Euclidean distance;
#'   exact distance ties use column-major bin order. `imputed` identifies these
#'   bins and `imputation_source` gives their one-based source-cell indices.
#'
#'   Finite differences evaluate bin boundaries and corners. These local
#'   evaluations can leave the observed data manifold. Interpolated empty bins
#'   are estimates and do not become observed support. Effects are exact for the
#'   stated finite-bin estimator, subject to floating-point arithmetic.
#'
#' @return A `bivrf_ale` list with `order`, `vars`, `effects` and `metadata`.
#'   Each named effect contains `x` (edges, or a list of two edge vectors), `ale`
#'   (a vector or matrix), `local_effect`, `bin_weight`, `bin_count` and `imputed`.
#'   Matrix rows correspond to the first axis and columns to the second.
#' @references Apley, D. W. & Zhu, J. (2020). Visualizing the effects of predictor
#'   variables in black box supervised learning models. *Journal of the Royal
#'   Statistical Society Series B: Statistical Methodology*, 82(4), 1059-1086.
#'   https://doi.org/10.1111/rssb.12377.
#' @export
bivrf_ale <- function(object, background, vars = NULL, order = 1L, n_bins = 20L,
                       background_weights = NULL, positive_class = NULL,
                       scale = 1.0, n_threads = 1L) {
  positive_integer <- function(value) is.numeric(value) && length(value) == 1L &&
    is.finite(value) && value >= 1 && value <= .Machine$integer.max && value == floor(value)
  if (!positive_integer(order) || !order %in% c(1L, 2L)) stop("`order` must be 1L or 2L.", call. = FALSE)
  if (!positive_integer(n_bins)) stop("`n_bins` must be a positive integer.", call. = FALSE)
  n_threads <- .bivrf_resolve_threads(n_threads)
  if (!is.numeric(scale) || length(scale) != 1L || !is.finite(scale) || scale <= 0) {
    stop("`scale` must be positive finite.", call. = FALSE)
  }
  if (inherits(object, "biv_esm_bundle")) {
    bundle <- object
  } else {
    model <- compile_biv_rf(object)
    positive <- if (model$task == "regression") NULL else if (!is.null(positive_class)) positive_class else
      if ("1" %in% model$classes) "1" else model$classes[length(model$classes)]
    bundle <- as_biv_esm_bundle(list(model), positive_class = positive, compile = FALSE)
  }
  schema <- .inspect_bundle_schema(bundle)
  all_vars <- schema$vars
  if (is.null(vars)) vars <- all_vars
  if (!is.character(vars) || !length(vars) || anyNA(vars) || anyDuplicated(vars) ||
      any(!vars %in% all_vars)) stop("`vars` must contain unique model predictor names.", call. = FALSE)
  if (order == 2L && length(vars) < 2L) stop("Second-order ALE needs at least two selected predictors.", call. = FALSE)
  if (inherits(background, "SpatRaster")) {
    if (!requireNamespace("terra", quietly = TRUE)) stop("Package 'terra' is required for raster backgrounds.", call. = FALSE)
    if (any(!all_vars %in% names(background))) stop("Background is missing model predictors.", call. = FALSE)
    raster <- background[[all_vars]]
    values <- terra::values(raster, mat = TRUE)
    background <- as.data.frame(stats::setNames(lapply(seq_along(all_vars), function(index) {
      .decode_raster_layer_vals(values[, index], raster[[index]])
    }), all_vars), stringsAsFactors = FALSE)
  }
  if (!is.data.frame(background) || any(!all_vars %in% names(background))) {
    stop("`background` must contain all model predictors in a data.frame or SpatRaster.", call. = FALSE)
  }
  background <- background[, all_vars, drop = FALSE]
  if (any(!vapply(background[vars], is.numeric, logical(1)))) {
    stop("ALE axes must be numeric; select numeric predictors with `vars`.", call. = FALSE)
  }
  weights <- if (is.null(background_weights)) rep(1, nrow(background)) else background_weights
  if (!is.numeric(weights) || length(weights) != nrow(background) ||
      any(!is.finite(weights)) || any(weights < 0)) stop("`background_weights` must be aligned, finite and non-negative.", call. = FALSE)
  valid <- stats::complete.cases(background) & weights > 0
  for (variable in all_vars) if (is.numeric(background[[variable]])) valid <- valid & is.finite(background[[variable]])
  if (!any(valid)) stop("No complete background rows with positive weights remain.", call. = FALSE)
  background <- background[valid, , drop = FALSE]
  weights <- .normalize_positive_weights(weights[valid], "background_weights", allow_zero = FALSE)
  n_bins <- min(as.integer(n_bins), nrow(background))
  edges <- lapply(background[vars], .biv_ale_edges, weights = weights, n_bins = n_bins)
  model_weights <- .normalize_positive_weights(bundle$weights, "bundle$weights", allow_zero = TRUE)
  pos_0_vec <- vapply(bundle$models, function(model) {
    if (model$task == "regression") 0L else .resolve_positive_class(model, bundle$positive_class)
  }, integer(1))
  xptrs <- .ensure_biv_xptrs_batch(bundle$models, pos_0_vec, n_threads)
  prepared <- lapply(seq_along(bundle$models), function(i) {
    model <- bundle$models[[i]]
    axes <- lapply(seq_len(2L), function(axis) as.numeric(.coerce_axis_matrix(
      background[[model$var_names[axis]]], model$var_names[axis], model$xlevels[[axis]],
      model$is_cat[axis], allow_ordered = isTRUE(model$is_ord[axis]))$mat))
    list(pointer = xptrs[[i]], axes = axes)
  })
  if (order == 1L) {
    groups <- lapply(vars, function(variable) which(vapply(bundle$models,
      function(model) variable %in% model$var_names, logical(1))))
    targets <- lapply(vars, identity)
    names(groups) <- vars
  } else {
    indices <- lapply(bundle$models, function(model) sort(match(model$var_names, all_vars)))
    retained <- which(vapply(bundle$models, function(model) all(model$var_names %in% vars), logical(1)))
    if (!length(retained)) stop("No modelled pair is contained in the selected variables.", call. = FALSE)
    keys <- vapply(indices[retained], paste, character(1), collapse = ":")
    groups <- lapply(unique(keys), function(key) retained[keys == key])
    targets <- lapply(groups, function(group) all_vars[indices[[group[1L]]]])
    names(groups) <- make.unique(vapply(targets, paste, character(1), collapse = "__"))
  }
  effects <- vector("list", length(groups))
  names(effects) <- names(groups)
  for (effect in seq_along(groups)) {
    selected <- targets[[effect]]
    total <- .biv_ale_zero(background, weights, edges, selected)
    constant <- any(lengths(edges[selected]) < 2L)
    if (!constant) for (index in groups[[effect]]) {
      model <- bundle$models[[index]]
      current <- prepared[[index]]
      bins <- lapply(model$var_names, function(variable) if (variable %in% selected) edges[[variable]] else c(0, 1))
      axis <- if (order == 1L) match(selected, model$var_names) - 1L else 0L
      reverse_axes <- order == 2L && !identical(model$var_names, selected)
      value <- bivrf_ale_pair_cpp(current$pointer, current$axes[[1L]], current$axes[[2L]],
        weights, bins[[1L]], bins[[2L]], as.integer(order), as.integer(axis),
        as.integer(n_threads), reverse_axes)
      if (reverse_axes) {
        value$x <- rev(value$x)
        for (field in c("ale", "local_effect", "bin_weight", "bin_count", "imputed")) value[[field]] <- t(value[[field]])
        # Source-cell indices refer to the displayed matrix orientation.
        source <- value$imputation_source
        old_rows <- nrow(source)
        mapped <- (source - 1L) %/% old_rows + 1L + ((source - 1L) %% old_rows) * ncol(source)
        value$imputation_source <- t(mapped)
      }
      total$ale <- total$ale + model_weights[index] * scale * value$ale
      total$local_effect <- total$local_effect + model_weights[index] * scale * value$local_effect
      total$imputed <- value$imputed
      if (!is.null(value$imputation_source)) total$imputation_source <- value$imputation_source
    }
    total$variables <- selected
    effects[[effect]] <- total
  }
  out <- structure(list(order = as.integer(order), vars = vars, effects = effects,
    metadata = list(n_bg = nrow(background), n_models = bundle$n_models,
                    n_bins = n_bins, scale = scale, centring = "bin_corner_average",
                    empty_bins = "nearest_range_normalised_bin_centre")), class = "bivrf_ale")
  .bivrf_attach_meta(
    out,
    function_name   = "bivrf_ale",
    engine_used     = paste0("ale_order", as.integer(order)),
    split_grid_dims = c(n_models = as.integer(bundle$n_models), n_bins = as.integer(n_bins)),
    n_threads       = as.integer(n_threads),
    seed            = NA_integer_,
    imos_mem_mb     = NA_real_,
    parity_ref      = .bivrf_parity_ref(.bivrf_bundle_backends(bundle)),
    extra           = list(order = as.integer(order), n_bg = as.integer(nrow(background)))
  )
}
