.biv_explain_config <- function(type, cond_method, bw_mult, k_min, k_nn,
                                 background_boot, ci_level, seed) {
  integer_scalar <- function(value, minimum = 0) {
    is.numeric(value) && length(value) == 1L && is.finite(value) &&
      value >= minimum && value <= .Machine$integer.max && value == floor(value)
  }
  if (!integer_scalar(background_boot) || background_boot == 1) {
    stop("`background_boot` must be zero or at least two (an integer).", call. = FALSE)
  }
  if (!integer_scalar(seed)) stop("`seed` must be a non-negative integer.", call. = FALSE)
  for (name in c("k_min", "k_nn")) {
    value <- get(name, inherits = FALSE)
    if (!is.null(value) && !integer_scalar(value, 1)) {
      stop(sprintf("`%s` must be NULL or a positive integer.", name), call. = FALSE)
    }
  }
  if (!is.numeric(bw_mult) || length(bw_mult) != 1L || !is.finite(bw_mult) || bw_mult <= 0) {
    stop("`bw_mult` must be a positive finite number.", call. = FALSE)
  }
  if (!is.numeric(ci_level) || length(ci_level) != 1L || !is.finite(ci_level) ||
      ci_level <= 0 || ci_level >= 1) {
    stop("`ci_level` must be strictly between zero and one.", call. = FALSE)
  }
  list(type = type, cond_method = cond_method, bw_mult = bw_mult,
       k_min = k_min, k_nn = k_nn, background_boot = as.integer(background_boot),
       ci_level = ci_level, seed = as.integer(seed),
       enabled = type == "conditional" || background_boot > 0)
}

.biv_neighbours <- function(config, n_background) {
  default <- max(15L, ceiling(0.02 * n_background))
  list(k_min = as.integer(min(n_background, if (is.null(config$k_min)) default else config$k_min)),
       k_nn = as.integer(min(n_background, if (is.null(config$k_nn)) default else config$k_nn)))
}

.biv_boot_intervals <- function(replicates, ci_level) {
  # Rows are quantities, columns are background replicates. Percentile intervals
  # describe background sampling only; the fitted forest and queries stay fixed.
  probabilities <- c((1 - ci_level) / 2, (1 + ci_level) / 2)
  result <- matrix(NA_real_, nrow(replicates), 3L)
  for (row in seq_len(nrow(replicates))) {
    values <- replicates[row, ]
    if (all(is.finite(values))) {
      result[row, ] <- c(stats::sd(values), stats::quantile(values, probabilities,
                                                           names = FALSE, type = 7L))
    }
  }
  colnames(result) <- c("se", "ci_lo", "ci_hi")
  result
}

.biv_extra_names <- function(config, vars) {
  c(if (config$type == "conditional") c(
      paste0("ess_", vars),
      paste0("cond_bandwidth_ratio_", vars),
      paste0("cond_log_density_", vars)
    ),
    if (config$background_boot > 0L) unlist(lapply(
      c("shapley_se", "shapley_ci_lo", "shapley_ci_hi"),
      function(prefix) paste0(prefix, "_", vars)), use.names = FALSE))
}

.biv_block_extra <- function(raw, config, vars) {
  rows <- nrow(raw$shapley)
  values <- matrix(numeric(), rows, 0L)
  if (config$type == "conditional") {
    values <- cbind(values, raw$ess, raw$cond_bandwidth_ratio, raw$cond_log_density)
  }
  if (config$background_boot > 0L) {
    samples <- matrix(raw$bootstrap_shapley, rows * length(vars), config$background_boot)
    intervals <- .biv_boot_intervals(samples, config$ci_level)
    for (column in seq_len(3L)) values <- cbind(values, matrix(intervals[, column], rows, length(vars)))
  }
  colnames(values) <- .biv_extra_names(config, vars)
  values
}

.biv_boot_global_sums <- function(raw, vars, n_boot) {
  absolute <- signed <- matrix(0, length(vars), n_boot)
  valid <- is.finite(raw$pred)
  if (any(valid)) {
    for (replicate in seq_len(n_boot)) {
      block <- matrix(raw$bootstrap_shapley[, , replicate], nrow(raw$shapley), length(vars))
      absolute[, replicate] <- colSums(abs(block[valid, , drop = FALSE]))
      signed[, replicate] <- colSums(block[valid, , drop = FALSE])
    }
  }
  list(absolute = absolute, signed = signed, count = sum(valid))
}

.biv_finish_explanation <- function(result, extra, global, config, vars) {
  if (!config$enabled) return(result)
  fields <- c(if (config$type == "conditional") c("ess", "cond_bandwidth_ratio", "cond_log_density"),
              if (config$background_boot > 0L) c("shapley_se", "shapley_ci_lo", "shapley_ci_hi"))
  for (index in seq_along(fields)) {
    columns <- (index - 1L) * length(vars) + seq_along(vars)
    value <- if (inherits(extra, "SpatRaster")) extra[[columns]] else extra[, columns, drop = FALSE]
    if (is.matrix(value)) colnames(value) <- vars
    result[[fields[index]]] <- value
  }
  if (config$background_boot > 0L) {
    for (name in c("absolute", "signed")) {
      estimates <- global[[name]] / if (global$count > 0) global$count else NA_real_
      intervals <- .biv_boot_intervals(estimates, config$ci_level)
      prefix <- if (name == "absolute") "mean_abs_shap" else "mean_shap"
      order <- match(result$global_importance$predictor, vars)
      for (column in seq_len(3L)) {
        result$global_importance[[paste0(prefix, "_", colnames(intervals)[column])]] <- intervals[order, column]
      }
    }
  }
  result$metadata$type <- config$type
  if (config$type == "conditional") result$metadata$cond_method <- config$cond_method
  result$metadata$background_boot <- config$background_boot
  if (config$background_boot > 0L) {
    result$metadata$ci_level <- config$ci_level
    result$metadata$seed <- config$seed
  }
  result
}
