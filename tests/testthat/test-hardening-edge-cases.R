##============================================================================##
## Seeded training and prediction contracts ----
##============================================================================##

#' Fit a small reproducible forest with two presences.
#' The ordered gradient gives the end points distinct probabilities.
edge_forest <- function() {
  training <- data.frame(a = 1:24, b = rep(1:4, 6))
  bivrf_fit_exact(
    training,
    as.integer(training$a > 22),
    seed = 193L,
    min_node_size = 1L,
    mtry = 2L,
    num_trees = 11L
  )
}

test_that("seeded training respects the worker cap and never touches R's random stream", {
  # Restore both process settings even if an expectation fails.
  original_seed <- get0(".Random.seed", .GlobalEnv, inherits = FALSE)
  worker <- Sys.getenv("ESMVERSE_PSOCK_WORKER", unset = NA_character_)
  on.exit(
    {
      if (is.na(worker)) {
        Sys.unsetenv("ESMVERSE_PSOCK_WORKER")
      } else {
        Sys.setenv(ESMVERSE_PSOCK_WORKER = worker)
      }
      if (!is.null(original_seed)) {
        assign(".Random.seed", original_seed, envir = .GlobalEnv)
      } else if (exists(".Random.seed", .GlobalEnv, inherits = FALSE)) {
        rm(".Random.seed", envir = .GlobalEnv)
      }
    },
    add = TRUE
  )

  # A PSOCK worker must remain serial even when the caller requests a team.
  Sys.setenv(ESMVERSE_PSOCK_WORKER = "1")
  training <- data.frame(a = 1:24, b = rep(1:4, 6))
  labels <- as.integer(training$a > 22)
  fit <- function(only) {
    bivrf_fit_exact(
      training,
      labels,
      seed = 193L,
      num_trees = 11L,
      n_threads = 2L,
      newdata = training,
      prediction_only = only
    )
  }
  if (!is.null(original_seed)) {
    rm(".Random.seed", envir = .GlobalEnv)
  }
  forest <- fit(FALSE)
  direct <- fit(TRUE)
  expect_false(exists(".Random.seed", .GlobalEnv, inherits = FALSE))

  # A byte snapshot also detects changes to the generator state in place.
  set.seed(192L)
  before <- serialize(get(".Random.seed", .GlobalEnv), NULL)
  repeat_forest <- fit(FALSE)
  repeat_direct <- fit(TRUE)
  expect_identical(serialize(get(".Random.seed", .GlobalEnv), NULL), before)
  expect_identical(forest$forest, repeat_forest$forest)
  expect_identical(forest$direct_probability, direct$direct_probability)
  expect_identical(direct, repeat_direct)
  for (result in list(forest, direct)) {
    expect_identical(result$requested_threads, 2L)
    expect_identical(result$effective_threads, 1L)
    expect_identical(result$actual_threads, 1L)
  }
})

test_that("rare classes, constant features and non-syntactic names preserve row identity", {
  # Keep the second predictor constant so no valid split can depend on it.
  training <- data.frame("rain (mm)" = 1:24, "soil + pH" = 7, check.names = FALSE)
  labels <- as.integer(training[[1]] > 22)
  model <- bivrf_fit_exact(training, labels, 19L, mtry = 2L, min_node_size = 1L, num_trees = 9L)
  original <- predict_biv_rf(model, training, positive_class = "1")
  expect_true(all(is.finite(original) & original >= 0 & original <= 1))
  expect_lt(original[[1]], original[[24]])
  expect_identical(predict_biv_rf(model, newdata = training[2:1], positive_class = "1"), original)
  expect_identical(predict_biv_rf(model, training[24, ], positive_class = "1"), original[24])

  # Both a duplicate and a missing predictor must be named before any lookup.
  ambiguous <- training
  ambiguous$extra <- -training[[1]]
  names(ambiguous)[3] <- names(training)[1]
  expect_error(predict_biv_rf(model, newdata = ambiguous), "ambiguous.*rain")
  expect_error(
    predict_biv_rf(model, stats::setNames(ambiguous[c(1, 3)], rep("rain (mm)", 2))),
    "missing.*soil.*ambiguous.*rain"
  )
  expect_error(predict_biv_rf(model, training[2]), "missing.*rain")
  expect_error(predict_biv_rf(model, training, n_threads = 0L), "n_threads.*positive integer")

  # Reject non-finite training features before constructing an ordered split.
  for (invalid in c(NA_real_, NaN, -Inf, Inf)) {
    bad <- training
    bad[[1]] <- invalid
    expect_error(bivrf_fit_exact(bad, labels, 19L), "Finite predictors required")
  }
})

test_that("factor codes follow training labels even when columns and levels are reversed", {
  # Reversing both orderings would expose a positional lookup or a raw code cast.
  set.seed(319L)
  training <- data.frame(soil = factor(rep(c("dry", "wet"), 12)), slope = 1:24)
  model <- randomForest::randomForest(
    x = training,
    y = as.numeric(training$soil) + training$slope / 100,
    ntree = 9L
  )
  reordered <- training[2:1]
  reordered$soil <- factor(training$soil, levels = rev(levels(training$soil)))
  expect_identical(predict_biv_rf(model, reordered), predict_biv_rf(model, training))
  reordered$soil <- rep("unknown", nrow(training))
  expect_error(predict_biv_rf(model, reordered), "Unseen factor.*soil.*unknown")
})

test_that("missing doubles stay missing and infinities follow the outer split cells", {
  # Exceed the 32768-query threshold for the parallel sparse range scan.
  model <- compile_biv_rf(edge_forest())
  bundle <- as_biv_esm_bundle(list(model), positive_class = "1")
  query <- data.frame(a = rep(c(NA_real_, NaN, -Inf, Inf, 1, 24), 5500), b = 1)
  reference <- predict_biv_rf(model, query, engine = "direct", positive_class = "1")
  expect_true(all(is.na(reference[1:2])))
  expect_identical(as.numeric(reference[3:4]), as.numeric(reference[5:6]))
  expect_lt(reference[[3]], reference[[4]])

  # Test the missingness rule independently of the selected engine or aggregation.
  for (threads in 1:2) {
    for (engine in c("auto", "sparse", "direct")) {
      observed <- predict_biv_rf(
        model,
        query,
        engine = engine,
        positive_class = "1",
        n_threads = threads
      )
      expect_identical(observed, reference)
    }
    for (aggregation in c("mean", "median")) {
      ensemble <- predict_biv_esm(bundle, query, agg = aggregation, n_threads = threads)
      expect_identical(as.numeric(ensemble), as.numeric(reference))
    }
    missing <- transform(query[1:4, ], a = NA_real_)
    expect_true(all(is.na(predict_biv_esm(bundle, missing, n_threads = threads))))
  }
})

test_that("scaled moments preserve opposite predictions at both range limits", {
  # With equal weights the population SD equals the magnitude in each column.
  magnitude <- c(1e308, .Machine$double.xmin / 4)
  centre <- matrix(0, 1, 2)
  moment <- matrix(0, 1, 2)
  mass <- matrix(0, 1, 2)
  scale <- matrix(0, 1, 2)
  for (direction in c(1, -1)) {
    bivrfexact:::bivrf_welford_update_cpp(
      centre,
      moment,
      mass,
      matrix(direction * magnitude, 1, 2),
      integer(0),
      0.5,
      FALSE,
      0,
      2L,
      scale
    )
  }
  expect_identical(as.numeric(centre), c(0, 0))
  expect_identical(as.numeric(scale), magnitude)
  expect_identical(as.numeric(moment / mass), c(1, 1))
})

test_that("an unsupported pair reports its background error after parallel work", {
  # Only the second model lacks complete background rows.
  model <- compile_biv_rf(edge_forest())
  pointer <- bivrfexact:::.ensure_biv_xptr(model, 1L)
  for (threads in 1:2) {
    expect_error(
      bivrfexact:::bivrf_shapley_prepare_cpp(
        xptrs = list(pointer, pointer),
        bg_vecs = list(c(1, 24), c(1, 1), c(NA_real_, NaN)),
        bg_weights = c(0.5, 0.5),
        var1_idx0 = c(0L, 0L),
        var2_idx0 = c(1L, 2L),
        model_weights = c(0.5, 0.5),
        n_threads = threads
      ),
      "zero valid complete observations with positive weight"
    )
  }
})

##============================================================================##

##============================================================================##
## Cell support, geometry and archive integrity ----
##============================================================================##

test_that("raster prediction preserves cells on southern, western and antimeridian grids", {
  # Cell-wise prediction must preserve the grid even beyond 180 degrees east.
  bundle <- as_biv_esm_bundle(list(edge_forest()), positive_class = "1")
  make_grid <- function(west, south, crs, cells = 2L) {
    grid <- terra::rast(
      ncols = cells,
      nrows = cells,
      nlyrs = 2L,
      xmin = west,
      xmax = west + 4,
      ymin = south,
      ymax = south + 4,
      crs = crs
    )
    names(grid) <- c("a", "b")
    terra::values(grid) <- if (cells == 1L) {
      matrix(c(24, 1), nrow = 1L)
    } else {
      cbind(c(NA_real_, NA_real_, 1, 24), c(NA_real_, NA_real_, 1, 1))
    }
    grid
  }
  western <- make_grid(-75, -24, "EPSG:4326")
  across_date_line <- make_grid(178, -20, "EPSG:4326")
  projected <- make_grid(500000, 7000000, "EPSG:32760")
  single <- make_grid(-74, -22, "EPSG:4326", 1L)
  expected <- predict_biv_esm(bundle, data.frame(a = c(1, 24), b = 1))

  # One row per chunk isolates the wholly missing first row.
  for (grid in list(western, across_date_line, projected, single)) {
    result <- predict_biv_esm_raster(bundle, grid, chunk_cells = 1L, n_threads = 2L)
    expect_true(terra::compareGeom(result, grid[[1]]))
    values <- as.numeric(terra::values(result))
    if (terra::ncell(grid) == 1L) {
      expect_identical(values, expected[[2]])
    } else {
      expect_identical(is.na(values), c(TRUE, TRUE, FALSE, FALSE))
      expect_identical(values[3:4], as.numeric(expected))
    }
  }

  # Reject shifted grids and CRS mismatches independently.
  empty <- western
  terra::values(empty) <- NA_real_
  expect_true(all(is.na(terra::values(predict_biv_esm_raster(bundle, empty)))))
  wrong_crs <- western
  terra::crs(wrong_crs) <- "EPSG:3857"
  for (other in list(across_date_line, wrong_crs)) {
    expect_error(predict_biv_esm_raster(bundle, list(western, other)), "geometry does not match")
  }
  expect_error(predict_biv_esm_raster(bundle, western, chunk_cells = 0), "chunk_cells.*positive")
})

test_that("archives round-trip through Greek paths and reject damaged payloads", {
  # Keep the source portable while exercising a real UTF-8 path and decimal comma.
  previous <- options(OutDec = ",")
  on.exit(options(previous), add = TRUE)
  folder <- tempfile("forest \u03b4\u03bf\u03ba\u03b9\u03bc\u03ae_bivrf ")
  path <- file.path(folder, "saved model.rds")
  bundle <- as_biv_esm_bundle(list(edge_forest()), positive_class = "1")
  query <- data.frame(a = c(1, 24), b = 1.5)
  expect_identical(format(0.125), "0,125")
  save_biv_bundle(bundle, path, metadata = list(cutoff = 0.125))
  restored <- read_biv_bundle(path)
  expect_identical(attr(restored, "archive_meta")$metadata$cutoff, 0.125)
  expect_identical(predict_biv_esm(restored, query), predict_biv_esm(bundle, query))

  # Truncate an uncompressed stream to isolate serialisation errors from gzip warnings.
  intact <- serialize(bundle, NULL)
  broken <- file.path(folder, "truncated.rds")
  writeBin(intact[seq_len(length(intact) %/% 2L)], broken)
  expect_error(read_biv_bundle(broken), "Cannot read.*truncated.rds")
  corrupt <- file.path(folder, "corrupt.rds")
  writeBin(charToRaw("invalid RDS"), corrupt)
  expect_error(read_biv_bundle(corrupt), "Cannot read.*corrupt.rds")
  saveRDS(list(other = TRUE), corrupt)
  expect_error(read_biv_bundle(corrupt), "valid .*biv_esm_bundle.* archive")
})

##============================================================================##
