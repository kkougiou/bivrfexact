#' Check OpenMP Support
#'
#' Reports whether the compiled C++17 engine in \pkg{bivrfexact} was built with
#' OpenMP multithreading enabled.
#'
#' @return A single logical value (`TRUE` if OpenMP is enabled, `FALSE` otherwise).
#' @references
#' Dagum, L. & Menon, R. (1998). OpenMP: An industry standard API for shared-memory
#' programming. *IEEE Computational Science and Engineering*, 5(1), 46-55.
#' https://doi.org/10.1109/99.660313.
#'
#' Eddelbuettel, D. & François, R. (2011). Rcpp: Seamless R and C++ integration.
#' *Journal of Statistical Software*, 40(8), 1-18.
#' https://doi.org/10.18637/jss.v040.i08.
#' @keywords internal
bivrf_has_openmp <- function() {
  has_openmp_cpp()
}

#' Inspect Runtime CPUID SIMD & OpenMP Capabilities
#'
#' Reports active OpenMP support and runtime x86-64 CPUID hardware SIMD flags
#' (`avx2`, `fma`, `popcnt`, `bmi2`, and `simd_dispatch`) detected by the
#' compiled C++17 engine.
#'
#' @return A named logical vector.
#' @references
#' Dagum, L. & Menon, R. (1998). OpenMP: An industry standard API for shared-memory
#' programming. *IEEE Computational Science and Engineering*, 5(1), 46-55.
#' https://doi.org/10.1109/99.660313.
#'
#' Eddelbuettel, D. & François, R. (2011). Rcpp: Seamless R and C++ integration.
#' *Journal of Statistical Software*, 40(8), 1-18.
#' https://doi.org/10.18637/jss.v040.i08.
#' @keywords internal
bivrf_simd_info <- function() {
  bivrf_simd_info_cpp()
}

# Internal self-healing lazy XPtr builder (survives saveRDS/readRDS & PSOCK serialization).
# Supports both format = 2L portable compact_blob (with R_ExternalPtrProtected identity check)
# and legacy 1.0.0 7-vector compiled forests.
.ensure_biv_xptr <- function(comp, pos_0 = 0L) {
  pos_0 <- as.integer(pos_0)
  ce <- comp$cache_env
  if (!is.null(comp$compact_blob)) {
    if (is.environment(ce) && !is.null(ce$xptr) &&
        biv_xptr_valid_cpp(ce$xptr, pos_0, comp$compact_blob)) {
      return(ce$xptr)
    }
    xp <- build_biv_xptr_from_blob_cpp(comp$compact_blob, pos_0)
    if (is.environment(ce)) ce$xptr <- xp
    return(xp)
  }
  if (is.environment(ce) && !is.null(ce$xptr) && biv_xptr_valid_cpp(ce$xptr, pos_0)) {
    return(ce$xptr)
  }
  is_reg <- identical(comp$task, "regression")
  xp <- build_biv_xptr_cpp(
    tree_offset = comp$tree_offset,
    node_var    = comp$node_var,
    node_left   = comp$node_left,
    node_right  = comp$node_right,
    node_split  = comp$node_split,
    leaf_val    = comp$leaf_val,
    leaf_probs  = comp$leaf_probs,
    is_cat1     = comp$is_cat[1L],
    is_cat2     = comp$is_cat[2L],
    ncat1       = comp$ncat[1L],
    ncat2       = comp$ncat[2L],
    leaf_mode   = comp$leaf_mode,
    n_class     = if (is_reg) 1L else length(comp$classes),
    pos_class_0 = pos_0
  )
  if (is.environment(ce)) ce$xptr <- xp
  xp
}

# Batch self-healing XPtr hydrator across K models (parallelized in C++ OpenMP on cold loads).
.ensure_biv_xptrs_batch <- function(models, pos_0_vec, n_threads = 1L) {
  k <- length(models)
  out <- vector("list", k)
  need <- integer(0)
  for (i in seq_len(k)) {
    cm <- models[[i]]
    p0 <- as.integer(pos_0_vec[i])
    ce <- cm$cache_env
    ok <- if (!is.null(cm$compact_blob)) {
      is.environment(ce) && !is.null(ce$xptr) && biv_xptr_valid_cpp(ce$xptr, p0, cm$compact_blob)
    } else {
      is.environment(ce) && !is.null(ce$xptr) && biv_xptr_valid_cpp(ce$xptr, p0)
    }
    if (ok) {
      out[[i]] <- ce$xptr
    } else {
      need <- c(need, i)
    }
  }
  if (length(need) == 1L || (length(need) > 1L && n_threads <= 1L)) {
    for (i in need) {
      out[[i]] <- .ensure_biv_xptr(models[[i]], pos_0_vec[i])
    }
  } else if (length(need) > 1L) {
    hydrated <- hydrate_biv_xptrs_batch_cpp(
      models[need],
      as.integer(pos_0_vec[need]),
      as.integer(n_threads)
    )
    for (j in seq_along(need)) {
      idx <- need[j]
      xp <- hydrated[[j]]
      out[[idx]] <- xp
      ce <- models[[idx]]$cache_env
      if (is.environment(ce)) ce$xptr <- xp
    }
  }
  out
}

#' Compile a Bivariate Random Forest for Exact Sparse Prediction
#'
#' Extracts and validates a bivariate (`d = 2`) Random Forest fitted with
#' \pkg{randomForest} or \pkg{ranger} into a compact, serializable flat array
#' representation (`biv_rf_compiled`) that preserves all original double-precision
#' split thresholds, class indexing, and categorical bitmask semantics.
#'
#' @param object A native [bivrf_fit_exact()] fit, a bivariate `randomForest` or `ranger` model, or an
#'   already-compiled `biv_rf_compiled` object.
#' @param ... Additional arguments passed to backend methods.
#'
#' @return An object of class `"biv_rf_compiled"`.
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
#' @export
compile_biv_rf <- function(object, ...) {
  UseMethod("compile_biv_rf")
}

#' @rdname compile_biv_rf
#' @export
compile_biv_rf.biv_rf_compiled <- function(object, ...) {
  .validate_biv_rf_compiled(object)
  object
}

#' @rdname compile_biv_rf
#' @export
compile_biv_rf.randomForest <- function(object, ...) {
  if (is.null(object$forest)) {
    stop(
      "The `randomForest` object does not retain a forest component (refit with `keep.forest = TRUE`).",
      call. = FALSE
    )
  }
  rf_type <- object$type
  if (!is.character(rf_type) || length(rf_type) != 1L || !(rf_type %in% c("classification", "regression"))) {
    stop(
      sprintf("Unsupported `randomForest` type '%s'; only 'classification' and 'regression' are supported.", as.character(rf_type)),
      call. = FALSE
    )
  }

  f <- object$forest
  ncat <- as.integer(f$ncat)
  if (length(ncat) != 2L) {
    stop(
      sprintf("`bivrfexact` requires a bivariate (2-predictor) forest, got %d predictors.", length(ncat)),
      call. = FALSE
    )
  }
  if (any(ncat > 53L)) {
    stop("Categorical predictors with more than 53 levels are not supported by IEEE-754 bitmask splits.", call. = FALSE)
  }

  var_names <- names(f$xlevels)
  if (is.null(var_names) || length(var_names) != 2L || any(!nzchar(var_names))) {
    imp_names <- rownames(object$importance)
    if (!is.null(imp_names) && length(imp_names) == 2L) {
      var_names <- imp_names
    } else {
      var_names <- c("V1", "V2")
    }
  }

  is_cat <- ncat > 1L
  is_ord <- rep(FALSE, 2L)
  term_dc <- if (!is.null(object$terms)) attr(object$terms, "dataClasses") else NULL
  xlevels <- list(NULL, NULL)
  names(xlevels) <- var_names
  for (j in 1:2) {
    xl_j <- if (!is.null(f$xlevels) && length(f$xlevels) >= j) f$xlevels[[j]] else NULL
    if (is_cat[j]) {
      xlevels[[j]] <- as.character(xl_j)
    } else if (is.character(xl_j) && length(xl_j) > 0L) {
      # Ordered factor fitted via randomForest.default(): keep level labels with continuous split semantics
      xlevels[[j]] <- as.character(xl_j)
      is_ord[j] <- TRUE
    } else if (!is.null(term_dc) && var_names[j] %in% names(term_dc) &&
               identical(unname(term_dc[var_names[j]]), "ordered")) {
      # Ordered factor fitted via randomForest.formula(): accept ordered input via numeric codes
      is_ord[j] <- TRUE
    }
  }

  is_reg <- identical(rf_type, "regression")
  flat <- flatten_rf_forest_cpp(
    ndbigtree     = as.integer(f$ndbigtree),
    nodestatus    = f$nodestatus,
    bestvar       = f$bestvar,
    xbestsplit    = f$xbestsplit,
    treemap       = if (is_reg) NULL else f$treemap,
    leftDaughter  = if (is_reg) f$leftDaughter else NULL,
    rightDaughter = if (is_reg) f$rightDaughter else NULL,
    nodepred      = f$nodepred,
    is_regression = is_reg
  )

  classes <- if (is_reg) character(0) else as.character(object$classes)
  cutoff <- if (is_reg) {
    NULL
  } else if (!is.null(f$cutoff) && length(f$cutoff) == length(classes)) {
    as.numeric(f$cutoff)
  } else {
    rep(1 / length(classes), length(classes))
  }

  lm <- if (is_reg) 1L else 0L
  n_cls <- if (is_reg) 1L else length(classes)
  blob <- pack_biv_blob_cpp(
    tree_offset = flat$tree_offset,
    node_var    = flat$node_var,
    node_left   = flat$node_left,
    node_right  = flat$node_right,
    node_split  = flat$node_split,
    leaf_val    = flat$leaf_val,
    leaf_probs  = numeric(1),
    is_cat1     = is_cat[1L],
    is_cat2     = is_cat[2L],
    ncat1       = ncat[1L],
    ncat2       = ncat[2L],
    leaf_mode   = lm,
    n_class     = n_cls
  )

  structure(
    list(
      format       = 2L,
      backend      = "randomForest",
      task         = if (is_reg) "regression" else "classification",
      leaf_mode    = lm,
      var_names    = as.character(var_names),
      is_cat       = is_cat,
      is_ord       = is_ord,
      ncat         = ncat,
      xlevels      = xlevels,
      classes      = classes,
      cutoff       = cutoff,
      ntree        = as.integer(f$ntree),
      n_nodes      = as.integer(length(flat$node_var)),
      compact_blob = blob,
      cache_env    = new.env(parent = emptyenv())
    ),
    class = "biv_rf_compiled"
  )
}

#' @rdname compile_biv_rf
#' @export
compile_biv_rf.bivrf_native <- function(object, ...) {
  if (is.null(object$forest)) stop("Missing native forest.")
  compile_biv_rf.ranger(object, ...)
}

#' @rdname compile_biv_rf
#' @export
compile_biv_rf.ranger <- function(object, ...) {
  if (is.null(object$forest)) {
    stop(
      "The `ranger` object does not retain a forest component (refit with `write.forest = TRUE`).",
      call. = FALSE
    )
  }
  f <- object$forest
  tt <- f$treetype
  if (!is.character(tt) || length(tt) != 1L ||
      !(tt %in% c("Probability estimation", "Classification", "Regression"))) {
    stop(
      sprintf(
        "Unsupported `ranger` treetype '%s'; supported types: 'Probability estimation', 'Classification', 'Regression'.",
        as.character(tt)
      ),
      call. = FALSE
    )
  }

  var_names <- as.character(f$independent.variable.names)
  if (length(var_names) != 2L) {
    stop(
      sprintf("`bivrfexact` requires a bivariate (2-predictor) forest, got %d predictors.", length(var_names)),
      call. = FALSE
    )
  }

  is_ordered <- if (!is.null(f$is.ordered) && length(f$is.ordered) == 2L) {
    as.logical(f$is.ordered)
  } else {
    c(TRUE, TRUE)
  }

  xlevels <- list(NULL, NULL)
  names(xlevels) <- var_names
  if (!is.null(f$covariate.levels)) {
    for (j in 1:2) {
      if (length(f$covariate.levels) >= j && !is.null(f$covariate.levels[[j]])) {
        xlevels[[j]] <- as.character(f$covariate.levels[[j]])
      }
    }
  }

  is_cat <- !is_ordered
  ncat <- integer(2L)
  for (j in 1:2) {
    if (is_cat[j]) {
      if (is.null(xlevels[[j]]) || length(xlevels[[j]]) < 1L) {
        stop(sprintf("Unordered partition predictor '%s' is missing `covariate.levels`.", var_names[j]), call. = FALSE)
      }
      ncat[j] <- length(xlevels[[j]])
      if (ncat[j] > 53L) {
        stop("Unordered categorical predictors with > 53 levels are not supported.", call. = FALSE)
      }
    } else {
      ncat[j] <- 1L
    }
  }

  task_code <- switch(
    tt,
    "Classification"         = 0L,
    "Regression"             = 1L,
    "Probability estimation" = 2L
  )
  task_str <- switch(
    tt,
    "Classification"         = "classification",
    "Regression"             = "regression",
    "Probability estimation" = "probability"
  )

  if (task_code == 1L) {
    classes <- character(0)
    n_class <- 1L
    class_vals_map <- numeric(1)
    prob_perm <- integer(1)
    cutoff <- NULL
  } else if (task_code == 0L) {
    if (!is.null(f$levels)) {
      classes <- as.character(f$levels)
      class_vals_map <- as.numeric(seq_along(classes))
    } else {
      classes <- as.character(f$class.values)
      class_vals_map <- as.numeric(f$class.values)
    }
    n_class <- length(classes)
    prob_perm <- integer(1)
    cutoff <- rep(1 / n_class, n_class)
  } else {
    if (!is.null(f$levels)) {
      classes <- as.character(f$levels)
      perm <- match(seq_along(f$levels), f$class.values)
      if (any(is.na(perm))) stop("Failed to align `ranger` class.values with `levels`.", call. = FALSE)
      prob_perm <- as.integer(perm - 1L)
    } else {
      classes <- as.character(f$class.values)
      prob_perm <- as.integer(seq_along(classes) - 1L)
    }
    n_class <- length(classes)
    class_vals_map <- numeric(1)
    cutoff <- rep(1 / n_class, n_class)
  }

  flat <- flatten_ranger_forest_cpp(
    child_nodeIDs         = f$child.nodeIDs,
    split_varIDs          = f$split.varIDs,
    split_values          = f$split.values,
    terminal_class_counts = if (task_code == 2L) f$terminal.class.counts else NULL,
    is_ordered            = is_ordered,
    task_code             = task_code,
    n_class               = n_class,
    class_vals_map        = class_vals_map,
    prob_perm             = prob_perm
  )

  blob <- pack_biv_blob_cpp(
    tree_offset = flat$tree_offset,
    node_var    = flat$node_var,
    node_left   = flat$node_left,
    node_right  = flat$node_right,
    node_split  = flat$node_split,
    leaf_val    = flat$leaf_val,
    leaf_probs  = flat$leaf_probs,
    is_cat1     = is_cat[1L],
    is_cat2     = is_cat[2L],
    ncat1       = ncat[1L],
    ncat2       = ncat[2L],
    leaf_mode   = task_code,
    n_class     = n_class
  )

  structure(
    list(
      format       = 2L,
      backend      = "ranger",
      task         = task_str,
      leaf_mode    = task_code,
      var_names    = var_names,
      is_cat       = is_cat,
      is_ord       = !is_cat & vapply(xlevels, function(xl) !is.null(xl), logical(1)),
      ncat         = ncat,
      xlevels      = xlevels,
      classes      = classes,
      cutoff       = cutoff,
      ntree        = as.integer(f$num.trees),
      n_nodes      = as.integer(length(flat$node_var)),
      compact_blob = blob,
      cache_env    = new.env(parent = emptyenv())
    ),
    class = "biv_rf_compiled"
  )
}

#' @rdname compile_biv_rf
#' @export
compile_biv_rf.default <- function(object, ...) {
  stop(
    sprintf(
      "No `compile_biv_rf()` method for object of class '%s'. Supported backends: `randomForest`, `ranger`.",
      paste(class(object), collapse = "/")
    ),
    call. = FALSE
  )
}

#' @export
print.biv_rf_compiled <- function(x, ...) {
  cat(sprintf("<biv_rf_compiled> [%s | %s]\n", x$backend, x$task))
  cat(sprintf(
    "  Predictors : %s (%s), %s (%s)\n",
    x$var_names[1L], if (x$is_cat[1L]) paste0("cat:", x$ncat[1L]) else "num",
    x$var_names[2L], if (x$is_cat[2L]) paste0("cat:", x$ncat[2L]) else "num"
  ))
  n_nd <- if (!is.null(x$n_nodes)) x$n_nodes else length(x$node_var)
  cat(sprintf("  Trees      : %d (%d total nodes)\n", x$ntree, n_nd))
  if (length(x$classes) > 0L) {
    cat(sprintf("  Classes    : %s\n", paste(x$classes, collapse = ", ")))
  }
  invisible(x)
}
