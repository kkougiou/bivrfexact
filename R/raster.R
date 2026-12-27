#' Chunked Multi-Scenario `terra::SpatRaster` Projection for Bivariate RF ESMs
#'
#' Streams predictions of a `"biv_esm_bundle"` across a single `terra::SpatRaster`
#' or a named list of multi-scenario `terra::SpatRaster` stacks in memory-bounded
#' row chunks while preserving exact Sparse Split-Cell Memoization and pair-level
#' scenario-invariance caching within every chunk.
#'
#' @param bundle A `"biv_esm_bundle"` object.
#' @param rasters Either a single `terra::SpatRaster` containing all layers in
#'   `bundle$vars`, or a named `list` of `terra::SpatRaster` objects (one per
#'   scenario) with matching spatial geometry and layers containing `bundle$vars`.
#' @param filename Optional output raster path (e.g. `.tif`) passed to
#'   `terra::writeStart()`. When `NULL` (default), returns an in-memory `SpatRaster`.
#' @param overwrite Logical; passed to `terra::writeStart()` when `filename` is set.
#' @param chunk_cells Target number of grid cells per streaming row block
#'   (default `100000L`), automatically converted to `chunk_rows = max(1, floor(chunk_cells / ncol))`.
#' @param scenario_keys Optional per-predictor scenario invariance keys passed to
#'   [predict_biv_esm()].
#' @param auto_cache_columns Logical; passed to [predict_biv_esm()].
#' @param scale Numeric output scale multiplier (default `1.0`).
#' @param threshold Optional numeric threshold (`>= threshold`). When supplied,
#'   the returned `SpatRaster` contains binary `0`/`1` layers (`INT1U` when writing
#'   with `datatype = "INT1U"` via `wopt`); when `NULL`, returns continuous suitability.
#' @param engine Execution engine passed to [predict_biv_esm()].
#' @param fallback_ratio Adaptive fallback threshold passed to [predict_biv_esm()].
#' @param n_threads Integer number of OpenMP threads passed to [predict_biv_esm()].
#' @param wopt Optional list of write options passed to `terra::writeStart()`.
#'
#' @return A `terra::SpatRaster` with one layer per scenario. When
#'   `return_stats = TRUE`, a list with `predictions` (the raster) and `stats`
#'   (per-chunk, per-pair engine and working-memory diagnostics).
#' @references
#' Breiner, F. T., Guisan, A., Bergamini, A. & Nobis, M. P. (2015). Overcoming
#' limitations of modelling rare species by using ensembles of small models.
#' *Methods in Ecology and Evolution*, 6(10), 1210-1218.
#' https://doi.org/10.1111/2041-210X.12403.
#'
#' Hijmans, R. J., Brown, A., Barbosa, A. M., Cordano, E., Dyba, K. &
#' Sumner, M. D. (2026). *terra: Spatial Data Analysis*. R package version 1.9-67.
#' https://doi.org/10.32614/CRAN.package.terra.
#' @export
#' @param imos_mem_mb Finite non-negative IMOS working-memory limit in MiB
#'   passed to each chunk. Zero disables IMOS.
#' @param return_stats Return a list containing the prediction raster and
#'   per-chunk, per-pair engine and memory diagnostics.
predict_biv_esm_raster <- function(bundle,
                                   rasters,
                                   filename = NULL,
                                   overwrite = FALSE,
                                   chunk_cells = 100000L,
                                   scenario_keys = NULL,
                                   auto_cache_columns = TRUE,
                                   scale = 1.0,
                                   threshold = NULL,
                                   engine = c("auto", "sparse", "direct"),
                                   fallback_ratio = 0.65,
                                   n_threads = 1L,
                                   wopt = list(),
                                   imos_mem_mb = 64,
                                   return_stats = FALSE) {
  if (!requireNamespace("terra", quietly = TRUE)) {
    stop("Package `terra` is required for `predict_biv_esm_raster()`.", call. = FALSE)
  }
  if (!inherits(bundle, "biv_esm_bundle")) {
    stop("`bundle` must be a `biv_esm_bundle` object.", call. = FALSE)
  }
  engine <- match.arg(engine)
  n_threads <- .bivrf_resolve_threads(n_threads)
  if (!is.numeric(imos_mem_mb) || length(imos_mem_mb) != 1L ||
      !is.finite(imos_mem_mb) || imos_mem_mb < 0) {
    stop("`imos_mem_mb` must be a single finite non-negative numeric value.", call. = FALSE)
  }
  if (!is.numeric(chunk_cells) || length(chunk_cells) != 1L ||
      !is.finite(chunk_cells) || chunk_cells < 1) {
    stop("`chunk_cells` must be a single positive finite integer.", call. = FALSE)
  }
  if (!is.null(filename) && (!is.character(filename) || length(filename) != 1L || is.na(filename))) {
    stop("`filename` must be a single non-NA character path or NULL.", call. = FALSE)
  }

  if (inherits(rasters, "SpatRaster")) {
    r_list <- list(scenario_1 = rasters)
  } else if (is.list(rasters) && length(rasters) > 0L &&
             all(vapply(rasters, inherits, logical(1), "SpatRaster"))) {
    r_list <- rasters
    if (is.null(names(r_list)) || any(!nzchar(names(r_list)))) {
      names(r_list) <- paste0("scenario_", seq_along(r_list))
    }
  } else {
    stop("`rasters` must be a `terra::SpatRaster` or a non-empty list of `SpatRaster` objects.", call. = FALSE)
  }

  sc_names <- names(r_list)
  n_sc <- length(r_list)
  vars <- bundle$vars

  # Validate geometry and required layers across all scenarios
  tmpl <- r_list[[1L]][[1L]]
  for (si in seq_len(n_sc)) {
    miss <- setdiff(vars, names(r_list[[si]]))
    if (length(miss) > 0L) {
      stop(sprintf("Scenario raster '%s' is missing layer(s): %s", sc_names[si], paste(miss, collapse = ", ")),
           call. = FALSE)
    }
    if (si > 1L && !terra::compareGeom(tmpl, r_list[[si]][[1L]], stopOnError = FALSE)) {
      stop(sprintf("Scenario raster '%s' geometry does not match scenario '%s'.", sc_names[si], sc_names[1L]),
           call. = FALSE)
    }
    r_list[[si]] <- r_list[[si]][[vars]]
  }

  nr <- terra::nrow(tmpl)
  nc <- terra::ncol(tmpl)
  chunk_rows <- as.integer(max(1, min(as.numeric(nr), floor(as.numeric(chunk_cells) / max(1, as.numeric(nc))))))

  out_r <- terra::rast(tmpl, nlyrs = n_sc)
  names(out_r) <- sc_names

  # Open read handles cleanly and guarantee closure
  for (si in seq_len(n_sc)) terra::readStart(r_list[[si]])
  on.exit({
    for (si in seq_len(n_sc)) try(terra::readStop(r_list[[si]]), silent = TRUE)
  }, add = TRUE)

  write_to_disk <- !is.null(filename) && nzchar(filename)
  write_open <- FALSE
  if (write_to_disk) {
    terra::writeStart(out_r, filename = filename, overwrite = overwrite, wopt = wopt)
    write_open <- TRUE
    on.exit(if (write_open) try(terra::writeStop(out_r), silent = TRUE), add = TRUE)
  } else {
    out_mat <- matrix(NA_real_, nrow = nr * nc, ncol = n_sc, dimnames = list(NULL, sc_names))
  }

  # Detect whether any scenario layer is a terra categorical (factor) raster
  layer_is_fac <- vapply(seq_along(vars), function(vi) {
    any(vapply(seq_len(n_sc), function(si) isTRUE(terra::is.factor(r_list[[si]][[vi]])), logical(1)))
  }, logical(1))

  row_starts <- seq.int(1L, nr, by = chunk_rows)
  chunk_stats <- if (isTRUE(return_stats)) vector("list", length(row_starts)) else NULL
  chunk_index <- 0L
  for (r0 in row_starts) {
    chunk_index <- chunk_index + 1L
    n_blk <- min(chunk_rows, nr - r0 + 1L)
    n_blk_cells <- n_blk * nc

    vmat_list <- lapply(seq_along(vars), function(vi) {
      if (layer_is_fac[vi]) {
        matrix(NA_character_, nrow = n_blk_cells, ncol = n_sc, dimnames = list(NULL, sc_names))
      } else {
        matrix(NA_real_, nrow = n_blk_cells, ncol = n_sc, dimnames = list(NULL, sc_names))
      }
    })
    names(vmat_list) <- vars

    for (si in seq_len(n_sc)) {
      vals <- terra::readValues(r_list[[si]], row = r0, nrows = n_blk, mat = TRUE)
      for (vi in seq_along(vars)) {
        r_lyr <- r_list[[si]][[vi]]
        if (layer_is_fac[vi]) {
          vmat_list[[vi]][, si] <- as.character(.decode_raster_layer_vals(vals[, vi], r_lyr))
        } else {
          vmat_list[[vi]][, si] <- vals[, vi]
        }
      }
    }

    pr <- predict_biv_esm(
      bundle             = bundle,
      env_data           = vmat_list,
      scenario_keys      = scenario_keys,
      auto_cache_columns = auto_cache_columns,
      scale              = scale,
      threshold          = threshold,
      engine             = engine,
      fallback_ratio     = fallback_ratio,
      n_threads          = n_threads,
      return_stats       = return_stats,
      imos_mem_mb        = imos_mem_mb
    )

    if (isTRUE(return_stats)) {
      chunk_stats[[chunk_index]] <- cbind(row_start = r0, n_rows = n_blk, pr$stats)
    }
    blk_vals <- if (!is.null(threshold)) pr$binary else if (isTRUE(return_stats)) pr$predictions else pr
    if (write_to_disk) {
      terra::writeValues(out_r, blk_vals, start = r0, nrows = n_blk)
    } else {
      c0 <- (r0 - 1L) * nc + 1L
      c1 <- c0 + n_blk_cells - 1L
      out_mat[c0:c1, ] <- blk_vals
    }
  }

  if (write_to_disk) {
    terra::writeStop(out_r)
    write_open <- FALSE
    result <- terra::rast(filename)
    if (isTRUE(return_stats)) {
      st_all <- do.call(rbind, chunk_stats)
      return(.bivrf_attach_meta(
        list(predictions = result, stats = st_all),
        function_name   = "predict_biv_esm_raster",
        engine_used     = if (!is.null(st_all) && nrow(st_all) > 0L) paste(unique(as.character(st_all$engine_used)), collapse = ";") else engine,
        split_grid_dims = if (!is.null(st_all) && nrow(st_all) > 0L) c(max_x1 = max(as.integer(st_all$n_splits_x1)), max_x2 = max(as.integer(st_all$n_splits_x2))) else NULL,
        n_threads       = n_threads,
        seed            = NA_integer_,
        imos_mem_mb     = imos_mem_mb,
        parity_ref      = .bivrf_parity_ref(.bivrf_bundle_backends(bundle))
      ))
    }
    return(result)
  }

  terra::values(out_r) <- out_mat
  if (isTRUE(return_stats)) {
    st_all <- do.call(rbind, chunk_stats)
    return(.bivrf_attach_meta(
      list(predictions = out_r, stats = st_all),
      function_name   = "predict_biv_esm_raster",
      engine_used     = if (!is.null(st_all) && nrow(st_all) > 0L) paste(unique(as.character(st_all$engine_used)), collapse = ";") else engine,
      split_grid_dims = if (!is.null(st_all) && nrow(st_all) > 0L) c(max_x1 = max(as.integer(st_all$n_splits_x1)), max_x2 = max(as.integer(st_all$n_splits_x2))) else NULL,
      n_threads       = n_threads,
      seed            = NA_integer_,
      imos_mem_mb     = imos_mem_mb,
      parity_ref      = .bivrf_parity_ref(.bivrf_bundle_backends(bundle))
    ))
  }
  out_r
}
