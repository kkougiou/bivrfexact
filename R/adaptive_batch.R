##============================================================================##
## 1. Plan one worker's memory in bytes and preserve all split boundaries ----
##============================================================================##

# Estimate retained and per-query storage for the existing fused engine.
# The bundle is already compiled. Each model can retain one dense lookup,
# while the fused loop reuses its temporary workspace across pairs.
.batch_plan <- function(bundle, env, budget_mb, workers, threads, imos_mem_mb, rf_chunk) {
  check_number <- function(value, name, integer = FALSE) {
    if (!is.numeric(value) || length(value) != 1L || !is.finite(value) || value < 0 ||
        (integer && (value < 1 || value != trunc(value) || value > .Machine$integer.max))) {
      stop("Invalid ", name, ".")
    }
  }
  check_number(budget_mb, "budget_mb")
  check_number(workers, "workers", TRUE)
  if (!is.null(imos_mem_mb)) check_number(imos_mem_mb, "imos_mem_mb")
  if (!is.null(rf_chunk)) check_number(rf_chunk, "rf_chunk", TRUE)
  mib <- 1024^2
  budget <- budget_mb * mib / workers
  rows <- nrow(env[[1]])
  scenarios <- ncol(env[[1]])
  queries <- as.double(rows) * scenarios
  if (!is.finite(budget) || budget <= 0) stop("Insufficient worker budget.")
  if (as.numeric(utils::object.size(env)) + 8 * queries >= budget) stop("Inputs and output exceed budget.")

  # The audit reads exact counts once per model, outside the row loop.
  split_counts <- function(model) {
    cache <- model$cache_env
    if (is.environment(cache) && !is.null(cache$batch_counts) &&
        !is.null(model$compact_blob) && identical(model$compact_blob, cache$batch_blob)) {
      return(cache$batch_counts)
    }
    counts <- audit_biv_rf_splits(model, thin_cap = NULL)
    if (is.environment(cache) && !is.null(model$compact_blob)) {
      cache$batch_counts <- counts
      cache$batch_blob <- model$compact_blob
    }
    counts
  }
  splits <- do.call(rbind, lapply(bundle$models, split_counts))
  cells <- (1 + as.double(splits$n_splits_total_x1)) * (1 + splits$n_splits_total_x2)
  categorical <- any(splits$is_cat1 | splits$is_cat2)
  forest <- sum(128 * as.double(splits$n_nodes) + 32 * splits$ntree +
                  16 * (splits$n_splits_total_x1 + splits$n_splits_total_x2))
  # Include input, output copies, model metadata, native tree buffers and thread scratch.
  fixed <- as.numeric(utils::object.size(env)) + as.numeric(utils::object.size(bundle)) +
    24 * queries + 32 * rows + forest + threads * (65536 + 16 * max(splits$ntree)) +
    128 * scenarios * (length(env) + nrow(splits))
  per_row <- scenarios * (192 + 40 * length(env))
  # A previous call can leave a dense table resident even when lookup is disabled.
  dense_bytes <- ifelse(cells <= 2^21, 8 * cells, 0)
  hydrated <- vapply(bundle$models, function(m) !is.null(m$cache_env$xptr), logical(1))
  resident <- sum(dense_bytes[hydrated])
  available <- budget - fixed - resident
  minimum <- if (is.null(rf_chunk)) 1 else min(rf_chunk, rows)
  if (available < per_row * minimum) stop("Worker budget cannot hold requested rows.")
  room <- available - per_row * minimum
  # The native dense cache is limited to 2^21 cells. Compressed grids are transient.
  retained <- function(bytes) sum(pmin(bytes, dense_bytes[!hydrated]))
  if (is.null(imos_mem_mb)) {
    target <- min(max(32 * cells + 64 * splits$n_nodes), 64 * queries + 65536)
    lookup <- min(target, room / (2 * (1 + nrow(splits))))
    if (categorical || queries < 1024 || lookup < 1024) lookup <- 0
  } else {
    lookup <- imos_mem_mb * mib
    if (lookup + retained(lookup) > room) stop("Lookup and requested rows exceed worker budget.")
  }
  reserve <- lookup + retained(lookup)
  # Keep both the block records and their combined table within the allowance.
  record_size <- 8192 + 1024 * nrow(splits)
  chunk <- if (is.null(rf_chunk)) floor((available - reserve) / per_row) else rf_chunk
  chunk <- min(rows, chunk)
  if (is.null(rf_chunk) && chunk < rows) chunk <- max(1, floor(chunk * .8))
  diagnostic <- record_size * ceiling(rows / chunk)
  if (is.null(rf_chunk) && chunk * per_row + diagnostic > available - reserve) {
    chunk <- min(rows, max(1, ceiling(sqrt(rows * record_size / per_row))))
    diagnostic <- record_size * ceiling(rows / chunk)
  }
  if (chunk * per_row + diagnostic > available - reserve && is.null(imos_mem_mb)) {
    lookup <- reserve <- 0
  }
  if (chunk * per_row + diagnostic > available - reserve) {
    stop("Worker budget cannot hold both row blocks and diagnostics.")
  }
  chunk <- as.integer(chunk)
  list(budget_mb = budget / mib, workers = workers, n_threads = threads,
       estimated_bytes = fixed + resident + reserve + chunk * per_row + diagnostic, fixed_bytes = fixed,
       diagnostic_bytes = diagnostic,
       temporary_bytes = chunk * per_row + lookup, cache_bytes = resident + retained(lookup),
       rf_chunk = chunk, imos_mem_mb = lookup / mib, splits = splits,
       reason = if (categorical) "factor traversal" else if (lookup > 0) "adaptive lookup" else
         if (!is.null(imos_mem_mb)) "disabled" else "small query or constrained budget")
}

##============================================================================##
## 2. Verify invariance groups before reusing a predictor column ----
##============================================================================##

# A shared key is a claim of exact identity across all rows, including missingness.
.batch_keys <- function(env, keys) {
  if (is.null(keys)) return(lapply(env, .detect_column_groups))
  if (!is.list(keys) || any(!nzchar(names(keys))) || is.null(names(keys)) || anyDuplicated(names(keys)) ||
      !all(names(keys) %in% names(env))) stop("Invalid scenario keys.")
  for (name in names(env)) {
    value <- env[[name]]
    key <- keys[[name]]
    if (is.null(key)) key <- seq_len(ncol(value))
    if (length(key) != ncol(value) || anyNA(key)) stop("Missing or incomplete scenario key.")
    key <- as.character(key)
    first <- match(key, key)
    for (j in which(duplicated(key))) {
      if (!identical(value[, j], value[, first[j]])) stop("Inconsistent scenario key for ", name)
    }
    keys[[name]] <- key
  }
  keys
}

#' Predict an ordered set of scenarios within a shared memory budget
#'
#' Calls the existing fused ensemble predictor on consecutive row blocks.
#' No split is thinned. A constrained or disabled lookup uses exact traversal.
#' Estimates cover campaign data and working storage, excluding unrelated process
#' memory. System commit admission remains the caller's responsibility.
#' Lifecycle: experimental (added in v1.1.0 / ESM-verse v2.4.0).
#'
#' @param bundle A compiled ensemble from [as_biv_esm_bundle()].
#' @param env_data Named predictor matrices with common cell rows and scenario columns.
#' @param scenario_keys Optional named column identity keys as in [predict_biv_esm()].
#' @param budget_mb Total planning budget in MiB across workers.
#' @param workers Number of workers sharing the budget. This call starts no workers.
#' @param imos_mem_mb Per-worker lookup override in MiB. Zero disables lookup.
#' @param rf_chunk Maximum rows per call. NULL selects a block size automatically.
#' @param n_threads OpenMP threads per worker.
#' @return A list with predictions, optional binary classifications, the memory
#'   plan and per-block engine statistics. Columns retain input order.
#' @examples
#' if (requireNamespace("randomForest", quietly = TRUE)) {
#'   set.seed(13)
#'   fit <- randomForest::randomForest(mpg ~ wt + hp, data = mtcars, ntree = 5)
#'   env <- list(wt = matrix(mtcars$wt), hp = matrix(mtcars$hp))
#'   bivrfexact_predict_batch(as_biv_esm_bundle(list(fit)), env)$plan$rf_chunk
#' }
#' @export
bivrfexact_predict_batch <- function(bundle, env_data, scenario_keys = NULL, budget_mb = 512,
                                     workers = 1L, imos_mem_mb = NULL, rf_chunk = NULL,
                                     n_threads = 1L) {
  if (!inherits(bundle, "biv_esm_bundle")) stop("Supply a compiled biv_esm_bundle.")
  if (!is.list(env_data) || anyDuplicated(names(env_data)) ||
      !all(bundle$vars %in% names(env_data))) stop("Supply named predictor matrices.")
  env <- env_data[bundle$vars]
  template <- env[[1]]
  if (!is.matrix(template) || any(dim(template) == 0L)) stop("Use non-empty matrices.")
  for (value in env) {
    if (!is.matrix(value) || !identical(dim(value), dim(template)) ||
        !identical(dimnames(value), dimnames(template))) stop("Inconsistent row or scenario order.")
  }
  threads <- .bivrf_resolve_threads(n_threads)
  plan <- .batch_plan(bundle, env, budget_mb, workers, threads, imos_mem_mb, rf_chunk)
  keys <- .batch_keys(env, scenario_keys)
  predictions <- matrix(NA_real_, nrow(template), ncol(template),
                        dimnames = list(rownames(template), colnames(template)))
  starts <- seq.int(1L, nrow(template), by = plan$rf_chunk)
  stats <- vector("list", length(starts))
  for (i in seq_along(starts)) {
    rows <- seq.int(starts[i], min(nrow(template), starts[i] + as.double(plan$rf_chunk) - 1))
    inputs <- lapply(env, function(x) x[rows, , drop = FALSE])
    out <- predict_biv_esm(bundle, inputs, scenario_keys = keys, n_threads = threads,
                           imos_mem_mb = plan$imos_mem_mb, return_stats = TRUE,
                           engine = if (plan$imos_mem_mb == 0) "direct" else "auto")
    predictions[rows, ] <- out$predictions
    block <- out$stats
    block$first_row <- rows[1]
    block$last_row <- max(rows)
    stats[[i]] <- block
  }
  details <- do.call(rbind, stats)
  details$fallback_reason <- ifelse(grepl("imos", details$engine_used), NA_character_,
                                    if (plan$reason == "adaptive lookup") "native exact fallback" else plan$reason)
  result <- list(predictions = predictions, plan = plan, stats = details)
  if (!is.null(bundle$threshold)) result$binary <- 1L * (predictions >= bundle$threshold)
  .bivrf_attach_meta(result, function_name = "bivrfexact_predict_batch",
                     engine_used = unique(details$engine_used), n_threads = threads,
                     imos_mem_mb = plan$imos_mem_mb,
                     parity_ref = .bivrf_parity_ref(.bivrf_bundle_backends(bundle)))
}