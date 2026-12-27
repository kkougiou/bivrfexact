# Constant split trees give an independently known prediction on both sides.
cycle2_constant_forest <- function(value = 0.25) {
  structure(list(
    backend = "synthetic", task = "regression", leaf_mode = 1L,
    var_names = c("x1", "x2"), is_cat = c(FALSE, FALSE),
    is_ord = c(FALSE, FALSE), ncat = c(1L, 1L),
    xlevels = list(x1 = NULL, x2 = NULL), classes = character(0),
    cutoff = NULL, ntree = 1L, tree_offset = c(0L, 3L),
    node_var = c(0L, -1L, -1L), node_left = c(1L, -1L, -1L),
    node_right = c(2L, 0L, 0L), node_split = c(0, 0, 0),
    leaf_val = c(0, value, value), leaf_probs = numeric(1L),
    cache_env = new.env(parent = emptyenv())
  ), class = "biv_rf_compiled")
}

test_that("a zero IMOS budget disables lookup after an earlier lookup call", {
  model <- cycle2_constant_forest()
  query <- data.frame(x1 = seq(-1, 1, length.out = 2048L), x2 = 0)
  warm <- predict_biv_rf(model, newdata = query, return_stats = TRUE)
  expect_identical(warm$stats$engine_used, "exact_imos_lut")

  disabled <- predict_biv_rf(
    model, newdata = query, imos_mem_mb = 0, return_stats = TRUE
  )
  expect_true(disabled$stats$engine_used %in% c(
    "sparse_direct_idx", "sparse_hash", "direct_t_outer"
  ))
  expect_identical(unname(disabled$predictions), rep(0.25, nrow(query)))
  expect_identical(disabled$stats$imos_bytes_used, 0)
})

test_that("invalid IMOS budgets fail before prediction in both public APIs", {
  model <- cycle2_constant_forest()
  bundle <- as_biv_esm_bundle(list(model), weights = 1)
  query <- data.frame(x1 = 0, x2 = 0)
  for (budget in list(-1, NA_real_, Inf, NaN, numeric(), c(1, 2), "64")) {
    expect_error(
      predict_biv_rf(model, newdata = query, imos_mem_mb = budget),
      "single finite non-negative"
    )
    expect_error(
      predict_biv_esm(bundle, query, imos_mem_mb = budget),
      "single finite non-negative"
    )
  }
})

test_that("fused scenarios honour the IMOS budget and retain their predictions", {
  bundle <- as_biv_esm_bundle(
    list(cycle2_constant_forest(0.25), cycle2_constant_forest(0.75)),
    weights = c(1, 3)
  )
  scenarios <- list(
    x1 = cbind(seq(-1, 1, length.out = 2048L), rep(0, 2048L)),
    x2 = matrix(0, nrow = 2048L, ncol = 2L)
  )
  prediction <- predict_biv_esm(
    bundle, scenarios, imos_mem_mb = 0, return_stats = TRUE
  )
  expect_equal(unname(prediction$predictions), matrix(0.625, 2048L, 2L))
  expect_identical(prediction$stats$imos_bytes_used, c(0, 0))
  expect_false(any(grepl("imos", prediction$stats$engine_used)))
})

cycle2_grid_forest <- function(n_thresholds = 129L) {
  thresholds <- seq(-1, 1, length.out = n_thresholds)
  model <- cycle2_constant_forest()
  model$ntree <- 2L * length(thresholds)
  model$tree_offset <- as.integer(seq.int(0L, 3L * model$ntree, by = 3L))
  model$node_var <- as.integer(c(rbind(rep(0L, n_thresholds), -1L, -1L),
                                rbind(rep(1L, n_thresholds), -1L, -1L)))
  model$node_left <- rep(c(1L, -1L, -1L), model$ntree)
  model$node_right <- rep(c(2L, 0L, 0L), model$ntree)
  model$node_split <- rep(as.vector(rbind(thresholds, 0, 0)), 2L)
  model$leaf_val <- rep(c(0, 0, 1), model$ntree)
  model
}

test_that("dense, compressed and tiled lookup preserve exact split rectangles", {
  model <- cycle2_grid_forest()
  query <- data.frame(
    x1 = seq(-1.1, 1.1, length.out = 2048L),
    x2 = seq(-1.1, 1.1, length.out = 2048L)
  )
  query <- rbind(query, data.frame(
    x1 = c(-Inf, Inf, NA, 0.5 - .Machine$double.eps / 4,
           0.5, 0.5 + .Machine$double.eps / 2),
    x2 = 0
  ))
  thresholds <- seq(-1, 1, length.out = 129L)
  expected <- (vapply(query$x1, function(x) sum(x > thresholds), numeric(1)) +
                 vapply(query$x2, function(x) sum(x > thresholds), numeric(1))) / 258
  dense <- predict_biv_rf(model, newdata = query, return_stats = TRUE)
  expect_identical(dense$stats$engine_used, "exact_imos_lut")
  expect_equal(unname(dense$predictions), expected, tolerance = 1e-14)
  expect_lte(dense$stats$imos_bytes_used, 64 * 1024 ^ 2)

  tiled <- predict_biv_rf(
    model, newdata = query, imos_mem_mb = 0.25, return_stats = TRUE
  )
  expect_identical(tiled$stats$engine_used, "tiled_imos_lut")
  expect_equal(unname(tiled$predictions), expected, tolerance = 1e-14)
  expect_lte(tiled$stats$imos_bytes_used, 0.25 * 1024 ^ 2)

  quantised <- query
  quantised$x1 <- round(quantised$x1)
  quantised$x2 <- round(quantised$x2)
  compressed <- predict_biv_rf(
    model, newdata = quantised, imos_mem_mb = 0.1, return_stats = TRUE
  )
  oracle <- predict_biv_rf(model, newdata = quantised, engine = "direct")
  expect_identical(compressed$stats$engine_used, "compressed_subgrid_imos")
  expect_equal(compressed$predictions, oracle, tolerance = 1e-14)
  expect_lte(compressed$stats$imos_bytes_used, 0.1 * 1024 ^ 2)
})

test_that("IMOS bounds the live query buffers when most queries fall in cold tiles", {
  model <- cycle2_grid_forest(650L)
  axis <- seq(-1.01, 1.01, length.out = 651L)
  grid <- expand.grid(x1 = axis, x2 = axis, KEEP.OUT.ATTRS = FALSE)
  query <- data.frame(x1 = rep_len(grid$x1, 1000000L), x2 = rep_len(grid$x2, 1000000L))
  tiled <- predict_biv_rf(model, query, imos_mem_mb = 8, return_stats = TRUE)
  dense <- predict_biv_rf(model, query)

  expect_identical(tiled$stats$engine_used, "tiled_imos_lut")
  expect_gt(tiled$stats$imos_cold_queries, 65536)
  expect_lte(tiled$stats$imos_bytes_used, 8 * 1024^2)
  expect_equal(tiled$stats$imos_cold_workspace_bytes, 65536 * (.Machine$sizeof.pointer + 24))
  expect_identical(tiled$stats$imos_peak_workspace_bytes,
                   tiled$stats$imos_bytes_used + tiled$stats$imos_cold_workspace_bytes)
  expect_identical(tiled$predictions, dense)
})

test_that("fixed-point prediction is identical across thread limits", {
  workers <- stress_threads(8L)
  model <- cycle2_grid_forest()
  query <- data.frame(x1 = seq(-1.1, 1.1, length.out = 8192L), x2 = 0)
  query$x2 <- query$x1
  for (budget in c(0, 0.25, 64)) {
    one <- predict_biv_rf(model, newdata = query, imos_mem_mb = budget, n_threads = 1L)
    parallel_result <- predict_biv_rf(model, newdata = query, imos_mem_mb = budget, n_threads = workers)
    expect_identical(one, parallel_result)
  }
})

test_that("extreme regression dynamic range bypasses fixed-point lookup", {
  model <- cycle2_constant_forest()
  model$leaf_val <- c(0, 1e10, 1e-6)
  query <- data.frame(x1 = rep(c(-1, 1), 1024L), x2 = 0)
  prediction <- predict_biv_rf(model, newdata = query, return_stats = TRUE)
  expect_false(grepl("imos", prediction$stats$engine_used))
  expect_identical(unname(prediction$predictions), rep(c(1e10, 1e-6), 1024L))
})

test_that("all lookup layouts preserve 53-level categorical masks", {
  model <- cycle2_grid_forest()
  model$is_cat[1L] <- TRUE
  model$ncat[1L] <- 53L
  model$xlevels$x1 <- paste0("level", seq_len(53L))
  model$node_split[seq.int(1L, 3L * 129L, by = 3L)] <- 2 ^ 52 + 1
  query <- data.frame(
    x1 = factor(rep(model$xlevels$x1, length.out = 2048L), levels = model$xlevels$x1),
    x2 = seq(-1.1, 1.1, length.out = 2048L)
  )
  for (layout in c("dense", "compressed", "tiled")) {
    current <- query
    budget <- if (layout == "dense") 64 else 0.125
    if (layout == "compressed") current$x2 <- round(current$x2)
    observed <- predict_biv_rf(
      model, newdata = current, imos_mem_mb = budget, return_stats = TRUE
    )
    expected <- predict_biv_rf(model, newdata = current, engine = "direct")
    expect_equal(observed$predictions, expected, tolerance = 1e-14)
    expected_engine <- switch(layout,
      dense = "exact_imos_lut", compressed = "compressed_subgrid_imos",
      tiled = "tiled_imos_lut"
    )
    expect_identical(observed$stats$engine_used, expected_engine)
    expect_lte(observed$stats$imos_bytes_used, budget * 1024 ^ 2)
  }
})

test_that("ranger probability forests use the fixed-point dense grid", {
  skip_if_not_installed("ranger")
  set.seed(120201L)
  training <- data.frame(x1 = rnorm(240L), x2 = rnorm(240L))
  training$y <- factor(sample(c("no", "yes"), 240L, replace = TRUE))
  model <- ranger::ranger(
    y ~ x1 + x2, training, probability = TRUE,
    num.trees = 32L, num.threads = 1L, seed = 120201L
  )
  query <- training[rep(seq_len(240L), 64L), c("x1", "x2")]
  prediction <- predict_biv_rf(
    model, newdata = query, positive_class = "yes", return_stats = TRUE
  )
  oracle <- predict(model, data = query, num.threads = 1L)$predictions[, "yes"]
  expect_identical(prediction$stats$engine_used, "exact_imos_lut")
  # The value 2.22e-16 is the rounded decimal spelling of binary64 epsilon.
  expect_lte(max(abs(prediction$predictions - oracle)), .Machine$double.eps)
})

test_that("signed high-word accumulation retains small regression contributions", {
  model <- cycle2_constant_forest()
  model$ntree <- 3L
  model$tree_offset <- c(0L, 3L, 6L, 9L)
  for (field in c("node_var", "node_left", "node_right", "node_split")) {
    model[[field]] <- rep(model[[field]], 3L)
  }
  model$leaf_val <- c(0, 2 ^ 40, 2 ^ 40, 0, 1, 1, 0, -2 ^ 40, -2 ^ 40)
  query <- data.frame(x1 = rep(c(-1, 1), 1024L), x2 = 0)
  observed <- predict_biv_rf(model, newdata = query, return_stats = TRUE)
  expect_identical(observed$stats$engine_used, "exact_imos_lut")
  expect_identical(unname(observed$predictions), rep(1 / 3, nrow(query)))
})

test_that("raster chunks expose their engine and honour a zero memory budget", {
  skip_if_not_installed("terra")
  bundle <- as_biv_esm_bundle(list(cycle2_constant_forest()))
  layers <- terra::rast(nrows = 32L, ncols = 64L, nlyrs = 2L)
  names(layers) <- c("x1", "x2")
  terra::values(layers) <- cbind(seq(-1, 1, length.out = 2048L), 0)
  observed <- predict_biv_esm_raster(
    bundle, layers, chunk_cells = 1024L, imos_mem_mb = 0, return_stats = TRUE
  )
  expect_identical(as.vector(terra::values(observed$predictions)), rep(0.25, 2048L))
  expect_equal(observed$stats$row_start, c(1, 17))
  expect_true(all(observed$stats$imos_bytes_used == 0))
  expect_false(any(grepl("imos", observed$stats$engine_used)))
})

test_that("legacy Shapley arithmetic is independent of the query block size", {
  model <- cycle2_grid_forest()
  model$leaf_val <- rep(c(0, 100000000.1, 100000000.3), model$ntree)
  background <- data.frame(x1 = c(-0.2, 0.3), x2 = c(0.1, -0.5))
  query <- data.frame(x1 = 0.2, x2 = 0.4)
  single <- bivrf_shapley(model, background, query)
  block <- bivrf_shapley(model, background, query[rep(1L, 2048L), ])
  expect_identical(block$pred, rep(single$pred, 2048L))
  expect_identical(unname(block$shapley),
                   matrix(rep(single$shapley, each = 2048L), ncol = 2L))
})
