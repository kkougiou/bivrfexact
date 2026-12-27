test_that("direct probability uses the exact forest in tree order", {
  skip_if_not_installed("ranger", "0.18.0")
  set.seed(2823)
  x <- data.frame(a = sample.int(9, 100, TRUE), b = rnorm(100))
  q <- rbind(x, data.frame(a = c(-100, 100), b = c(0, 0)))
  for (m in 1:2) for (reverse in c(FALSE, TRUE)) {
    y <- as.integer(seq_len(100) <= 25L)
    if (reverse) y <- rev(y)
    args <- list(x = x, y = y, mtry = m, seed = 193311L, num_trees = 57L, newdata = q)
    serial <- do.call(bivrf_fit_exact, c(args, list(keep_inbag = TRUE)))
    parallel <- do.call(bivrf_fit_exact, c(args, list(n_threads = 2L, prediction_only = TRUE)))
    ref <- ranger::ranger(x = x, y = factor(y), mtry = m, seed = args$seed, probability = TRUE,
      num.trees = 57L, min.node.size = 5L, sample.fraction = rep(.25, 2),
      num.threads = 1L, keep.inbag = TRUE, oob.error = FALSE)
    expected <- predict(ref, data = q, num.threads = 1L)$predictions[, "1"]
    expect_native_forest(serial, ref, y)
    expect_identical(serial$direct_probability, parallel$direct_probability)
    expect_training_team(serial, 1L)
    expect_training_team(parallel, 2L)
    expect_null(parallel$forest)
    if (seeded_reference_supported()) {
      expect_lte(max(abs(serial$direct_probability - expected)), 1e-14)
    } else {
      expect_true(all(serial$direct_probability >= 0 & serial$direct_probability <= 1))
      expect_lt(abs(mean(serial$direct_probability) - mean(expected)), 0.25)
    }
  }
  expect_error(bivrf_fit_exact(x, y, 42L, newdata = q[2:1]))
  expect_error(bivrf_fit_exact(x, y, 42L, prediction_only = TRUE))
  expect_error(bivrf_fit_exact(x, y, 42L, newdata = transform(q, a = NA_real_)))
})
