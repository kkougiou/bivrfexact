test_that("duplicated predictor pairs preserve ranger forests and invalid ranks fail", {
  skip_if_not_installed("ranger", "0.18.0")
  x <- data.frame(a = rep(1:4, 15), b = rep(1:3, 20))
  y <- rep(c(0L, 0L, 1L), 20)
  fit <- function(threads, cache = NULL) {
    bivrf_fit_exact(
      x,
      y,
      31L,
      num_trees = 21L,
      n_threads = threads,
      keep_inbag = TRUE,
      order_cache = cache,
      newdata = x
    )
  }
  one <- fit(1L)
  many <- fit(2L)
  ref <- ranger::ranger(
    x = x,
    y = factor(y),
    probability = TRUE,
    seed = 31L,
    num.trees = 21L,
    sample.fraction = rep(20 / 60, 2),
    keep.inbag = TRUE,
    num.threads = 1L,
    mtry = 1L,
    min.node.size = 5L,
    oob.error = FALSE
  )
  expect_native_forest(one, ref, y)
  expect_training_team(one, 1L)
  expect_training_team(many, 2L)
  expect_identical(one$forest, many$forest)
  expect_identical(one$inbag.counts, many$inbag.counts)
  expect_identical(one$direct_probability, many$direct_probability)
  cache <- list(x = x, ranks = vapply(x, order, integer(nrow(x))))
  cache$ranks[1, 1] <- cache$ranks[2, 1]
  expect_error(fit(1L, cache))
})
