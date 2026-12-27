cycle2_ale_oracle <- function(model, background, weights, edges, order = 1L, axis = 1L) {
  weights <- weights / sum(weights)
  prediction <- function(data) predict(model, data = data, num.threads = 1L)$predictions
  bins <- lapply(seq_len(2L), function(j) pmax(1L,
    findInterval(background[[j]], edges[[j]], left.open = TRUE)))
  if (order == 1L) {
    local <- mass <- numeric(length(edges[[axis]]) - 1L)
    for (bin in seq_along(local)) {
      rows <- which(bins[[axis]] == bin)
      lower <- upper <- background[rows, , drop = FALSE]
      lower[[axis]] <- edges[[axis]][bin]
      upper[[axis]] <- edges[[axis]][bin + 1L]
      mass[bin] <- sum(weights[rows])
      local[bin] <- sum(weights[rows] * (prediction(upper) - prediction(lower))) / mass[bin]
    }
    accumulated <- c(0, cumsum(local))
    centre <- sum(mass * (head(accumulated, -1L) + tail(accumulated, -1L)) / 2)
    return(accumulated - centre)
  }
  size <- lengths(edges) - 1L
  local <- mass <- matrix(0, size[1L], size[2L])
  for (first in seq_len(size[1L])) for (second in seq_len(size[2L])) {
    rows <- which(bins[[1L]] == first & bins[[2L]] == second)
    mass[first, second] <- sum(weights[rows])
    if (!length(rows)) { local[first, second] <- NA_real_; next }
    corner <- expand.grid(x1 = edges[[1L]][first + 0:1], x2 = edges[[2L]][second + 0:1])
    values <- prediction(corner)
    local[first, second] <- values[4L] - values[3L] - values[2L] + values[1L]
  }
  occupied <- which(mass > 0, arr.ind = TRUE)
  middle <- lapply(edges, function(z) (head(z, -1L) + tail(z, -1L)) / 2)
  span <- vapply(edges, function(z) diff(range(z)), numeric(1))
  for (cell in which(is.na(local))) {
    index <- arrayInd(cell, dim(local))
    distance <- ((middle[[1L]][occupied[, 1L]] - middle[[1L]][index[1L]]) / span[1L]) ^ 2 +
      ((middle[[2L]][occupied[, 2L]] - middle[[2L]][index[2L]]) / span[2L]) ^ 2
    local[cell] <- local[occupied[which.min(distance), , drop = FALSE]]
  }
  accumulated <- matrix(0, size[1L] + 1L, size[2L] + 1L)
  for (row in seq_len(size[1L])) for (column in seq_len(size[2L])) {
    accumulated[row + 1L, column + 1L] <- sum(local[seq_len(row), seq_len(column), drop = FALSE])
  }
  first <- second <- numeric()
  for (row in seq_len(size[1L])) {
    difference <- (accumulated[row + 1L, ] - accumulated[row, ])
    first[row] <- sum(mass[row, ] * (head(difference, -1L) + tail(difference, -1L)) / 2) / sum(mass[row, ])
  }
  for (column in seq_len(size[2L])) {
    difference <- (accumulated[, column + 1L] - accumulated[, column])
    second[column] <- sum(mass[, column] * (head(difference, -1L) + tail(difference, -1L)) / 2) / sum(mass[, column])
  }
  pure <- accumulated - outer(c(0, cumsum(first)), rep(1, size[2L] + 1L)) -
    outer(rep(1, size[1L] + 1L), c(0, cumsum(second)))
  midpoint <- (pure[-1L, -1L] + pure[-nrow(pure), -1L] +
                 pure[-1L, -ncol(pure)] + pure[-nrow(pure), -ncol(pure)]) / 4
  pure - sum(mass * midpoint)
}

test_that("weighted 1D and 2D ALE match independent finite-difference oracles", {
  skip_if_not_installed("ranger")
  set.seed(120203L)
  background <- data.frame(x1 = rnorm(80L))
  background$x2 <- 0.8 * background$x1 + rnorm(80L, sd = 0.2)
  training <- transform(background, y = x1 * x2 + x1 ^ 2)
  model <- ranger::ranger(y ~ x1 + x2, training, num.trees = 16L, num.threads = 1L, seed = 120203L)
  weights <- seq_len(nrow(background))
  one <- bivrf_ale(model, background, n_bins = 5L, background_weights = weights)
  edges <- lapply(one$effects, function(effect) effect$x)
  for (axis in seq_len(2L)) {
    expected <- cycle2_ale_oracle(model, background, weights, edges, 1L, axis)
    expect_equal(one$effects[[axis]]$ale, expected, tolerance = 1e-12)
    expect_lte(max(abs(one$effects[[axis]]$ale - expected)), 1e-12)
    expect_equal(sum(one$effects[[axis]]$bin_weight), 1, tolerance = 1e-14)
  }
  two <- bivrf_ale(model, background, order = 2L, n_bins = 5L, background_weights = weights)
  expected <- cycle2_ale_oracle(model, background, weights, edges, 2L)
  expect_equal(two$effects[[1L]]$ale, expected, tolerance = 1e-12)
  expect_lte(max(abs(two$effects[[1L]]$ale - expected)), 1e-12)
  expect_true(any(two$effects[[1L]]$imputed))
  expect_identical(two$effects[[1L]]$imputed, two$effects[[1L]]$bin_weight == 0)
})

test_that("ALE handles constants, missing rows, weights and numeric axis selection", {
  skip_if_not_installed("ranger")
  set.seed(120206L)
  background <- data.frame(x1 = rep(1:4, 12L), x2 = rnorm(48L))
  model <- ranger::ranger(y ~ x1 + x2, transform(background, y = x1 * x2),
    num.trees = 8L, num.threads = 1L, seed = 120206L)
  weights <- rep(c(0, 1, 2), 16L)
  strip_meta <- function(x) { attr(x, "esmverse_meta") <- NULL; x }
  weighted <- bivrf_ale(model, background, order = 2L, n_bins = 20L,
                        background_weights = weights)
  scaled <- bivrf_ale(model, background, order = 2L, n_bins = 20L,
                      background_weights = weights * 1e200)
  expect_equal(strip_meta(weighted), strip_meta(scaled), tolerance = 1e-12)
  missing <- rbind(background, data.frame(x1 = NA_real_, x2 = 0))
  expect_equal(strip_meta(weighted), strip_meta(bivrf_ale(model, missing, order = 2L, n_bins = 20L,
                                  background_weights = c(weights, 1))), tolerance = 0)
  constant <- transform(background, x1 = 2)
  first <- bivrf_ale(model, constant, vars = "x1")
  second <- bivrf_ale(model, constant, order = 2L)
  expect_identical(first$effects$x1$ale, 0)
  expect_true(all(second$effects[[1L]]$ale == 0))
  expect_error(bivrf_ale(model, background, order = 3L), "order")
  expect_error(bivrf_ale(model, background, n_bins = 0), "n_bins")
  expect_error(bivrf_ale(model, background, background_weights = -weights), "non-negative")
  expect_error(bivrf_ale(model, background, background_weights = weights * 0), "positive weights")
  expect_error(bivrf_ale(model, background, vars = c("x1", "x1")), "unique")
  background$x1 <- factor(background$x1)
  expect_error(bivrf_ale(model, background), "numeric")
})

test_that("ALE with a categorical partner retains observed levels", {
  skip_if_not_installed("ranger")
  set.seed(120207L)
  background <- data.frame(x1 = rnorm(60L), x2 = factor(rep(letters[1:3], 20L)))
  model <- ranger::ranger(y ~ x1 + x2,
    transform(background, y = x1 * as.numeric(x2)), num.trees = 8L,
    num.threads = 1L, respect.unordered.factors = "partition", seed = 120207L)
  result <- bivrf_ale(model, background, vars = "x1", n_bins = 5L)
  expected <- cycle2_ale_oracle(model, background, rep(1, nrow(background)),
    list(result$effects$x1$x, 0:3), order = 1L)
  expect_lte(max(abs(result$effects$x1$ale - expected)), 1e-12)
})

test_that("ALE is bit-identical across OpenMP thread limits", {
  workers <- stress_threads(8L)
  skip_if_not_installed("ranger")
  set.seed(120208L)
  background <- data.frame(x1 = rnorm(80L))
  background$x2 <- background$x1 + rnorm(80L, sd = 0.1)
  model <- ranger::ranger(y ~ x1 + x2, transform(background, y = x1 * x2),
    num.trees = 12L, num.threads = 1L, seed = 120208L)
  strip_meta <- function(x) { attr(x, "esmverse_meta") <- NULL; x }
  for (order in 1:2) {
    one <- bivrf_ale(model, background, order = order, n_bins = 6L, n_threads = 1L)
    parallel_result <- bivrf_ale(model, background, order = order, n_bins = 6L, n_threads = workers)
    expect_identical(strip_meta(one), strip_meta(parallel_result))
    expect_identical(attr(one, "esmverse_meta")$n_threads, 1L)
    expect_identical(attr(parallel_result, "esmverse_meta")$n_threads, workers)
  }
})

test_that("reversed model axes use the displayed empty-bin tie convention", {
  skip_if_not_installed("ranger")
  background <- data.frame(x1 = rep(0:3, 10L), x2 = rep(3:0, 10L))
  training <- expand.grid(x1 = 0:3, x2 = 0:3)
  training$y <- training$x1 ^ 2 * training$x2
  first <- ranger::ranger(y ~ x1 + x2, training, num.trees = 12L,
    min.node.size = 1L, num.threads = 1L, seed = 120230L)
  second <- ranger::ranger(y ~ x2 + x1, training, num.trees = 12L,
    min.node.size = 1L, num.threads = 1L, seed = 120231L)
  result <- bivrf_ale(as_biv_esm_bundle(list(first, second)), background,
                      order = 2L, n_bins = 3L)
  edges <- result$effects[[1L]]$x
  expected <- (cycle2_ale_oracle(first, background, rep(1, nrow(background)), edges, 2L) +
    cycle2_ale_oracle(second, background, rep(1, nrow(background)), edges, 2L)) / 2
  expect_lte(max(abs(result$effects[[1L]]$ale - expected)), 1e-12)
})

test_that("ALE bundle aggregation and threaded execution preserve exact values", {
  skip_if_not_installed("ranger")
  set.seed(120204L)
  background <- data.frame(x1 = rnorm(60L), x2 = rnorm(60L))
  models <- lapply(1:2, function(index) ranger::ranger(
    y ~ x1 + x2, transform(background, y = x1 * x2 + index * x1),
    num.trees = 8L, num.threads = 1L, seed = index))
  bundle <- as_biv_esm_bundle(models, weights = c(1, 3))
  for (order in 1:2) {
    one <- bivrf_ale(models[[1L]], background, order = order, n_bins = 4L)
    two <- bivrf_ale(models[[2L]], background, order = order, n_bins = 4L)
    combined <- bivrf_ale(bundle, background, order = order, n_bins = 4L)
    for (index in seq_along(combined$effects)) {
      expect_equal(combined$effects[[index]]$ale,
        0.25 * one$effects[[index]]$ale + 0.75 * two$effects[[index]]$ale, tolerance = 1e-12)
    }
    strip_meta <- function(x) { attr(x, "esmverse_meta") <- NULL; x }
    expect_identical(strip_meta(combined), strip_meta(bivrf_ale(bundle, background, order = order, n_bins = 4L, n_threads = 2L)))
  }
})
