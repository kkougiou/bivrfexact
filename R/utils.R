# Internal input coercion, raster category decoding, weight & structure validation helpers

# Central CRAN-safe & PSOCK-safe thread count resolver:
# - Clamps to 1L inside PSOCK workers (A13/CL-19, zero parallel:::)
# - Caps at <= 2L under _R_CHECK_LIMIT_CORES_ (unless NOT_CRAN == "true")
# - Honours OMP_THREAD_LIMIT when set.
.bivrf_resolve_threads <- function(n_threads = 1L) {
  if (is.null(n_threads)) {
    nt <- 1L
  } else {
    if (!is.numeric(n_threads) || length(n_threads) != 1L ||
        !is.finite(n_threads) || n_threads < 1 ||
        n_threads > .Machine$integer.max || n_threads != floor(n_threads)) {
      stop("`n_threads` must be a positive integer.", call. = FALSE)
    }
    nt <- as.integer(n_threads)
  }
  cargs <- commandArgs()
  psock_env <- trimws(Sys.getenv("ESMVERSE_PSOCK_WORKER", ""))
  in_psock <- any(grepl("RSOCK", cargs, fixed = TRUE)) ||
    any(startsWith(cargs, "MASTER=")) ||
    (nzchar(psock_env) && !(tolower(psock_env) %in% c("false", "0", "no", "off")))
  if (in_psock) {
    return(1L)
  }
  limit_cores <- trimws(Sys.getenv("_R_CHECK_LIMIT_CORES_", ""))
  if (nzchar(limit_cores) && !(tolower(limit_cores) %in% c("false", "0")) &&
      !identical(Sys.getenv("NOT_CRAN"), "true")) {
    nt <- min(nt, 2L)
  }
  omp_lim <- suppressWarnings(as.integer(Sys.getenv("OMP_THREAD_LIMIT", "")))
  if (length(omp_lim) == 1L && !is.na(omp_lim) && omp_lim >= 1L) {
    nt <- min(nt, omp_lim)
  }
  nt
}

.coerce_axis_matrix <- function(x, axis_name, xlevels, is_cat, expected_dim = NULL, allow_ordered = FALSE) {
  is_mat <- is.matrix(x)
  if (is_mat) {
    nr <- nrow(x)
    nc <- ncol(x)
    dn <- dimnames(x)
  } else {
    nr <- length(x)
    nc <- 1L
    dn <- NULL
  }

  if (!is.null(expected_dim) && (nr != expected_dim[1L] || nc != expected_dim[2L])) {
    stop(
      sprintf(
        "Predictor '%s' has dimensions (%d x %d), expected (%d x %d).",
        axis_name, nr, nc, expected_dim[1L], expected_dim[2L]
      ),
      call. = FALSE
    )
  }

  if (!is.null(xlevels)) {
    k <- length(xlevels)
    if (is.factor(x) || is.character(x)) {
      chr <- as.character(x)
      is_na_orig <- is.na(chr)
      idx <- match(chr, xlevels)
      bad <- !is_na_orig & is.na(idx)
      if (any(bad)) {
        unseen <- unique(chr[bad])
        stop(
          sprintf(
            "Unseen factor level(s) in predictor '%s': %s",
            axis_name, paste(utils::head(unseen, 5L), collapse = ", ")
          ),
          call. = FALSE
        )
      }
      vals <- as.numeric(idx)
    } else if (is.numeric(x) || is.integer(x)) {
      vals <- as.numeric(x)
      ok <- !is.na(vals) & !is.nan(vals)
      if (any(ok)) {
        v_ok <- vals[ok]
        if (any(!is.finite(v_ok) | v_ok < 1 | v_ok > k | v_ok != floor(v_ok))) {
          stop(
            sprintf(
              "Numeric level codes for categorical predictor '%s' must be integers in 1..%d.",
              axis_name, k
            ),
            call. = FALSE
          )
        }
      }
    } else {
      stop(
        sprintf("Predictor '%s' expects factor, character, or 1-based integer codes.", axis_name),
        call. = FALSE
      )
    }
    mat <- matrix(vals, nrow = nr, ncol = nc, dimnames = dn)
  } else {
    if (is.ordered(x) && isTRUE(allow_ordered)) {
      mat <- matrix(as.numeric(x), nrow = nr, ncol = nc, dimnames = dn)
    } else if (is.factor(x) || is.character(x)) {
      stop(
        sprintf("Predictor '%s' expects numeric input, got %s.", axis_name, class(x)[1L]),
        call. = FALSE
      )
    } else if (is_mat && is.double(x)) {
      mat <- x
    } else {
      mat <- matrix(as.numeric(x), nrow = nr, ncol = nc, dimnames = dn)
    }
  }

  list(mat = mat, was_matrix = is_mat, nrow = nr, ncol = nc, dimnames = dn)
}

# Decode a single terra SpatRaster layer's raw numeric values using its active category table
.decode_raster_layer_vals <- function(raw_vals, r_layer) {
  if (!isTRUE(terra::is.factor(r_layer))) {
    return(as.numeric(raw_vals))
  }
  cats_list <- terra::cats(r_layer)
  if (is.null(cats_list) || length(cats_list) < 1L || is.null(cats_list[[1L]])) {
    return(as.numeric(raw_vals))
  }
  ct <- cats_list[[1L]]
  if (!is.data.frame(ct) || ncol(ct) < 2L) {
    return(as.numeric(raw_vals))
  }
  ac <- tryCatch(terra::activeCat(r_layer), error = function(e) 1L)
  lab_col <- if (is.numeric(ac) && length(ac) == 1L && is.finite(ac)) {
    as.integer(ac) + 1L
  } else if (is.character(ac) && ac %in% names(ct)) {
    match(ac, names(ct))
  } else {
    2L
  }
  if (is.na(lab_col) || lab_col < 2L || lab_col > ncol(ct)) lab_col <- 2L
  ids  <- ct[[1L]]
  labs <- as.character(ct[[lab_col]])
  idx  <- match(raw_vals, ids)
  out  <- rep(NA_character_, length(raw_vals))
  ok   <- !is.na(idx)
  out[ok] <- labs[idx[ok]]
  bad <- !is.na(raw_vals) & !ok
  if (any(bad)) {
    bad_ids <- unique(raw_vals[bad])
    stop(
      sprintf(
        "Categorical raster layer '%s' contains unmapped category ID(s): %s",
        names(r_layer)[1L], paste(utils::head(bad_ids, 5L), collapse = ", ")
      ),
      call. = FALSE
    )
  }
  out
}

# Overflow-safe max-scaled positive weight normalizer with strict validation
.normalize_positive_weights <- function(w, label = "weights", allow_zero = FALSE) {
  if (!is.numeric(w) || length(w) == 0L) {
    stop(sprintf("`%s` must be a non-empty numeric vector.", label), call. = FALSE)
  }
  w_num <- as.numeric(w)
  if (any(!is.finite(w_num))) {
    stop(sprintf("`%s` must contain only finite numbers (no NA/NaN/Inf).", label), call. = FALSE)
  }
  if (isTRUE(allow_zero)) {
    if (any(w_num < 0)) {
      stop(sprintf("`%s` must be non-negative.", label), call. = FALSE)
    }
  } else {
    if (any(w_num <= 0)) {
      stop(sprintf("`%s` must be strictly positive.", label), call. = FALSE)
    }
  }
  w_max <- max(w_num)
  if (!(w_max > 0)) {
    stop(sprintf("Sum of `%s` must be strictly positive.", label), call. = FALSE)
  }
  w_sc <- w_num / w_max
  s <- sum(w_sc)
  if (!is.finite(s) || !(s > 0)) {
    stop(sprintf("Failed to normalize `%s`.", label), call. = FALSE)
  }
  w_sc / s
}

# Validate structural integrity of a compiled bivariate RF object before native use.
# Supports both format = 2L portable compact_blob and legacy 1.0.0 7-vector objects.
.validate_biv_rf_compiled <- function(comp) {
  if (!inherits(comp, "biv_rf_compiled") || !is.list(comp)) {
    stop("Object is not a valid `biv_rf_compiled` instance.", call. = FALSE)
  }
  is_blob <- !is.null(comp$compact_blob) || identical(comp$format, 2L)
  if (is_blob) {
    req <- c("task", "leaf_mode", "var_names", "is_cat", "ncat", "ntree", "compact_blob")
    miss <- setdiff(req, names(comp))
    if (length(miss) > 0L) {
      stop(sprintf("Malformed `biv_rf_compiled` missing field(s): %s", paste(miss, collapse = ", ")), call. = FALSE)
    }
    if (!is.character(comp$var_names) || length(comp$var_names) != 2L) {
      stop("Malformed `biv_rf_compiled`: `var_names` must have length 2.", call. = FALSE)
    }
    if (!is.logical(comp$is_cat) || length(comp$is_cat) != 2L || any(is.na(comp$is_cat))) {
      stop("Malformed `biv_rf_compiled`: `is_cat` must be a logical vector of length 2.", call. = FALSE)
    }
    lm <- as.integer(comp$leaf_mode)
    if (length(lm) != 1L || is.na(lm) || !(lm %in% 0:2)) {
      stop("Malformed `biv_rf_compiled`: `leaf_mode` must be 0, 1, or 2.", call. = FALSE)
    }
    if (lm != 1L && (!is.character(comp$classes) || length(comp$classes) < 1L)) {
      stop("Malformed `biv_rf_compiled`: missing class labels.", call. = FALSE)
    }
    if (!is.raw(comp$compact_blob) || length(comp$compact_blob) < 128L) {
      stop("Malformed `biv_rf_compiled`: invalid `compact_blob`.", call. = FALSE)
    }
    validate_biv_blob_header_cpp(comp$compact_blob)
    if (!is.environment(comp$cache_env)) {
      comp$cache_env <- new.env(parent = emptyenv())
    }
    return(invisible(comp))
  }

  req <- c("task", "leaf_mode", "var_names", "is_cat", "ncat", "ntree",
           "tree_offset", "node_var", "node_left", "node_right", "node_split",
           "leaf_val", "leaf_probs")
  miss <- setdiff(req, names(comp))
  if (length(miss) > 0L) {
    stop(sprintf("Malformed `biv_rf_compiled` missing field(s): %s", paste(miss, collapse = ", ")), call. = FALSE)
  }
  if (!is.character(comp$var_names) || length(comp$var_names) != 2L) {
    stop("Malformed `biv_rf_compiled`: `var_names` must have length 2.", call. = FALSE)
  }
  if (!is.logical(comp$is_cat) || length(comp$is_cat) != 2L || any(is.na(comp$is_cat))) {
    stop("Malformed `biv_rf_compiled`: `is_cat` must be a logical vector of length 2.", call. = FALSE)
  }
  if (!is.integer(comp$tree_offset) || length(comp$tree_offset) < 2L || any(is.na(comp$tree_offset))) {
    stop("Malformed `biv_rf_compiled`: invalid `tree_offset`.", call. = FALSE)
  }
  ntree <- length(comp$tree_offset) - 1L
  if (!identical(as.integer(comp$ntree), ntree) || ntree < 1L) {
    stop("Malformed `biv_rf_compiled`: `ntree` does not match `tree_offset`.", call. = FALSE)
  }
  n_nodes <- length(comp$node_var)
  if (n_nodes < 1L || length(comp$node_left) != n_nodes ||
      length(comp$node_right) != n_nodes || length(comp$node_split) != n_nodes) {
    stop("Malformed `biv_rf_compiled`: node array length mismatch.", call. = FALSE)
  }
  if (comp$tree_offset[1L] != 0L || comp$tree_offset[ntree + 1L] != n_nodes ||
      any(diff(comp$tree_offset) <= 0L)) {
    stop("Malformed `biv_rf_compiled`: non-monotonic or out-of-range `tree_offset`.", call. = FALSE)
  }
  lm <- as.integer(comp$leaf_mode)
  if (length(lm) != 1L || is.na(lm) || !(lm %in% 0:2)) {
    stop("Malformed `biv_rf_compiled`: `leaf_mode` must be 0, 1, or 2.", call. = FALSE)
  }
  if (lm == 1L && length(comp$leaf_val) != n_nodes) {
    stop("Malformed `biv_rf_compiled`: `leaf_val` length mismatch.", call. = FALSE)
  }
  if (lm != 1L && (!is.character(comp$classes) || length(comp$classes) < 1L)) {
    stop("Malformed `biv_rf_compiled`: missing class labels.", call. = FALSE)
  }
  if (!is.environment(comp$cache_env)) {
    comp$cache_env <- new.env(parent = emptyenv())
  }
  invisible(comp)
}

# Centralized bundle factor / ordered-factor schema inspector
.inspect_bundle_schema <- function(bundle) {
  vars <- bundle$vars
  n_vars <- length(vars)
  var_xlevels <- stats::setNames(vector("list", n_vars), vars)
  var_iscat   <- stats::setNames(rep(FALSE, n_vars), vars)
  var_isord   <- stats::setNames(rep(FALSE, n_vars), vars)
  var_has_null_xl <- stats::setNames(rep(FALSE, n_vars), vars)
  var_has_nonord_null <- stats::setNames(rep(FALSE, n_vars), vars)
  used_vars <- character(0)
  levels_consistent <- TRUE

  for (cm in bundle$models) {
    used_vars <- c(used_vars, cm$var_names)
    for (k in 1:2) {
      vn <- cm$var_names[k]
      lv <- cm$xlevels[[k]]
      ic <- isTRUE(cm$is_cat[k])
      io <- !is.null(cm$is_ord) && isTRUE(cm$is_ord[k])
      if (io) var_isord[[vn]] <- TRUE
      if (ic) var_iscat[[vn]] <- TRUE
      if (!is.null(lv)) {
        if (is.null(var_xlevels[[vn]])) {
          if (var_has_null_xl[[vn]]) {
            levels_consistent <- FALSE
          }
          var_xlevels[[vn]] <- lv
        } else if (!identical(var_xlevels[[vn]], lv)) {
          levels_consistent <- FALSE
        }
      } else {
        if (!is.null(var_xlevels[[vn]])) {
          levels_consistent <- FALSE
        }
        var_has_null_xl[[vn]] <- TRUE
        if (!io) {
          var_has_nonord_null[[vn]] <- TRUE
        }
      }
    }
  }
  used_vars <- unique(used_vars)

  # Mixed continuous vs ordered-without-xlevels on the same predictor must run per-model
  if (levels_consistent) {
    for (vn in used_vars) {
      if (is.null(var_xlevels[[vn]]) && var_isord[[vn]] && var_has_nonord_null[[vn]]) {
        levels_consistent <- FALSE
        break
      }
    }
  }

  list(
    vars              = vars,
    used_vars         = used_vars,
    xlevels           = var_xlevels,
    is_cat            = var_iscat,
    is_ord            = var_isord,
    levels_consistent = levels_consistent
  )
}

# Validate and coerce environmental data (data.frame, list of vectors, or list of matrices)
# against a bundle schema while preserving ordered/unordered factor vectors for per-model fallback
.coerce_env_to_bundle <- function(env_data, schema) {
  vars <- schema$vars
  from_df <- is.data.frame(env_data)
  is_mat_in <- FALSE
  df_rn <- NULL

  if (from_df) {
    miss <- setdiff(vars, names(env_data))
    if (length(miss) > 0L) {
      stop(sprintf("`env_data` is missing predictor(s): %s", paste(miss, collapse = ", ")), call. = FALSE)
    }
    df_rn <- rownames(env_data)
    raw_vars <- lapply(vars, function(v) env_data[[v]])
    names(raw_vars) <- vars
    n_rows <- nrow(env_data)
    n_cols <- 1L
    col_names <- NULL
    row_names <- df_rn
  } else if (is.list(env_data)) {
    miss <- setdiff(vars, names(env_data))
    if (length(miss) > 0L) {
      stop(sprintf("`env_data` list is missing predictor(s): %s", paste(miss, collapse = ", ")), call. = FALSE)
    }
    first_v <- env_data[[vars[1L]]]
    if (!is.matrix(first_v)) {
      n_rows <- length(first_v)
      n_cols <- 1L
      col_names <- NULL
      row_names <- names(first_v)
      raw_vars <- lapply(vars, function(v) {
        x <- env_data[[v]]
        if (is.matrix(x) || length(x) != n_rows) {
          stop(sprintf("Predictor '%s' length mismatch.", v), call. = FALSE)
        }
        x
      })
      names(raw_vars) <- vars
    } else {
      is_mat_in <- TRUE
      n_rows <- nrow(first_v)
      n_cols <- ncol(first_v)
      col_names <- colnames(first_v)
      row_names <- rownames(first_v)
      raw_vars <- env_data[vars]
      for (v in vars) {
        m <- raw_vars[[v]]
        if (!is.matrix(m) || nrow(m) != n_rows || ncol(m) != n_cols) {
          stop(sprintf("Predictor matrix '%s' must have dimensions (%d x %d).", v, n_rows, n_cols), call. = FALSE)
        }
      }
    }
  } else {
    stop("`env_data` must be a named list of predictor matrices or a data.frame.", call. = FALSE)
  }

  num_mats <- NULL
  if (isTRUE(schema$levels_consistent) && n_rows > 0L && n_cols > 0L) {
    num_mats <- lapply(vars, function(v) {
      mv <- raw_vars[[v]]
      if (v %in% schema$used_vars) {
        .coerce_axis_matrix(
          mv, v,
          schema$xlevels[[v]],
          schema$is_cat[[v]],
          expected_dim = c(n_rows, n_cols),
          allow_ordered = isTRUE(schema$is_ord[[v]])
        )$mat
      } else {
        m_na <- matrix(0.0, nrow = n_rows, ncol = n_cols)
        m_na[is.na(mv)] <- NA_real_
        m_na
      }
    })
    names(num_mats) <- vars
  }

  list(
    from_df   = from_df,
    is_matrix = is_mat_in,
    n_rows    = n_rows,
    n_cols    = n_cols,
    row_names = row_names,
    col_names = col_names,
    df_rn     = df_rn,
    raw_vars  = raw_vars,
    num_mats  = num_mats
  )
}

.resolve_positive_class <- function(compiled, positive_class) {
  if (is.null(positive_class)) return(NULL)
  if (compiled$task == "regression") {
    stop("`positive_class` is not applicable to regression forests.", call. = FALSE)
  }
  if (length(positive_class) != 1L) {
    stop("`positive_class` must be a single class name or 1-based integer index.", call. = FALSE)
  }
  if (is.character(positive_class)) {
    idx <- match(positive_class, compiled$classes)
    if (is.na(idx)) {
      stop(
        sprintf(
          "`positive_class = '%s'` not found in model classes (%s).",
          positive_class, paste(compiled$classes, collapse = ", ")
        ),
        call. = FALSE
      )
    }
    return(as.integer(idx - 1L))
  }
  if (is.numeric(positive_class) && is.finite(positive_class)) {
    idx <- as.integer(positive_class)
    if (idx < 1L || idx > length(compiled$classes)) {
      stop(
        sprintf("`positive_class` index %d out of range 1..%d.", idx, length(compiled$classes)),
        call. = FALSE
      )
    }
    return(as.integer(idx - 1L))
  }
  stop("`positive_class` must be a character class label or 1-based integer index.", call. = FALSE)
}

# Standardised esmverse_meta provenance helpers (zero new exports)
.bivrf_parity_ref <- function(backends = NULL) {
  bks <- unique(as.character(backends))
  bks <- bks[nzchar(bks) & !is.na(bks)]
  if (!length(bks)) return(NA_character_)
  parts <- vapply(bks, function(bk) {
    ver <- tryCatch(as.character(utils::packageVersion(bk)), error = function(e) NA_character_)
    if (is.na(ver)) bk else paste(bk, ver)
  }, character(1))
  paste(parts, collapse = "; ")
}

.bivrf_bundle_backends <- function(obj) {
  if (inherits(obj, "biv_esm_bundle")) {
    return(vapply(obj$models, function(m) {
      if (is.character(m$backend) && length(m$backend) == 1L) m$backend else NA_character_
    }, character(1)))
  }
  if (inherits(obj, "biv_rf_compiled") && is.character(obj$backend) && length(obj$backend) == 1L) {
    return(obj$backend)
  }
  character(0)
}

.bivrf_make_meta <- function(function_name,
                             engine_used = NA_character_,
                             split_grid_dims = NULL,
                             n_threads = 1L,
                             seed = NA_integer_,
                             imos_mem_mb = NA_real_,
                             parity_ref = NA_character_,
                             extra = NULL) {
  meta <- list(
    schema          = "esmverse_meta_v1",
    package         = "bivrfexact",
    pkg_version     = as.character(utils::packageVersion("bivrfexact")),
    function_name   = as.character(function_name)[1L],
    r_version       = as.character(getRversion()),
    platform        = R.version$platform,
    engine_used     = if (is.null(engine_used) || !length(engine_used)) NA_character_ else as.character(engine_used),
    split_grid_dims = split_grid_dims,
    n_threads       = as.integer(n_threads)[1L],
    seed            = if (is.null(seed) || !length(seed)) NA_integer_ else as.integer(seed)[1L],
    imos_mem_mb     = if (is.null(imos_mem_mb) || !length(imos_mem_mb)) NA_real_ else as.numeric(imos_mem_mb)[1L],
    parity_ref      = if (is.null(parity_ref) || !length(parity_ref)) NA_character_ else as.character(parity_ref)[1L],
    timestamp_utc   = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")
  )
  if (is.list(extra) && length(extra) > 0L) {
    meta <- c(meta, extra)
  }
  meta
}

.bivrf_attach_meta <- function(x, ...) {
  attr(x, "esmverse_meta") <- .bivrf_make_meta(...)
  x
}
