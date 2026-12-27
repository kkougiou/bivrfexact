cycle2_explain_fixture <- function() {
  skip_if_not_installed("ranger")
  set.seed(120202L)
  training <- data.frame(x1 = rnorm(80L))
  training$x2 <- 0.8 * training$x1 + rnorm(80L, sd = 0.3)
  training$y <- training$x1 * training$x2 + training$x2
  model <- ranger::ranger(y ~ x1 + x2, training, num.trees = 12L,
                          num.threads = 1L, seed = 120202L)
  list(model = model, background = training[seq_len(30L), c("x1", "x2")])
}

cycle2_conditional_oracle <- function(model, background, query, weights,
                                      method, k, bandwidth) {
  weights <- weights / sum(weights)
  prediction <- function(data) predict(model, data = data, num.threads = 1L)$predictions
  baseline <- sum(weights * prediction(background))
  output <- ess <- matrix(0, nrow(query), 2L)
  for (row in seq_len(nrow(query))) {
    means <- numeric(2L)
    for (axis in seq_len(2L)) {
      delta <- abs(background[[axis]] - query[[axis]][row])
      nearest <- order(delta, background[[axis]], seq_len(nrow(background)))
      if (method == "knn") {
        kernel <- as.numeric(seq_len(nrow(background)) %in% nearest[seq_len(k)])
      } else {
        centre <- sum(weights * background[[axis]])
        variance <- sum(weights * (background[[axis]] - centre) ^ 2) / (1 - sum(weights ^ 2))
        h <- max(bandwidth * 1.06 * sqrt(variance) * sum(weights ^ 2) ^ 0.2,
                 delta[nearest[k]])
        kernel <- exp(-0.5 * (delta / h) ^ 2) * (delta <= 4 * h)
      }
      conditional <- weights * kernel
      conditional <- conditional / sum(conditional)
      mixed <- background
      mixed[[axis]] <- query[[axis]][row]
      means[axis] <- sum(conditional * prediction(mixed))
      ess[row, axis] <- 1 / sum(conditional ^ 2)
    }
    predicted <- prediction(query[row, , drop = FALSE])
    output[row, ] <- c(means[1L] - baseline + predicted - means[2L],
                       means[2L] - baseline + predicted - means[1L]) / 2
  }
  list(shapley = output, ess = ess, baseline = baseline)
}

test_that("conditional Shapley matches direct weighted KDE and kNN definitions", {
  fixture <- cycle2_explain_fixture()
  query <- fixture$background[c(2L, 9L, 17L), ]
  query[3L, 1L] <- mean(fixture$background$x1) + 10 * sd(fixture$background$x1)
  weights <- seq_len(nrow(fixture$background))
  for (method in c("kde", "knn")) {
    observed <- bivrf_shapley(fixture$model, fixture$background, query,
      background_weights = weights, type = "conditional", cond_method = method,
      k_min = 5L, k_nn = 5L, bw_mult = 0.8)
    expected <- cycle2_conditional_oracle(fixture$model, fixture$background,
      query, weights, method, 5L, 0.8)
    expect_equal(unname(observed$shapley), expected$shapley, tolerance = 1e-12)
    expect_equal(unname(observed$ess), expected$ess, tolerance = 1e-12)
    expect_true(all(is.finite(observed$shapley)))
    expect_lte(max(abs(observed$baseline + rowSums(observed$shapley) - observed$pred)), 1e-12)
  }
})

test_that("background bootstrap preserves point estimates and the R RNG state", {
  fixture <- cycle2_explain_fixture()
  strip_meta <- function(x) { attr(x, "esmverse_meta") <- NULL; x }
  point <- bivrf_shapley(fixture$model, fixture$background)
  zero <- bivrf_shapley(fixture$model, fixture$background, background_boot = 0L)
  expect_identical(strip_meta(point), strip_meta(zero))
  before <- .Random.seed
  boot <- bivrf_shapley(fixture$model, fixture$background, background_boot = 50L, seed = 37L)
  expect_identical(before, .Random.seed)
  expect_identical(boot$shapley, point$shapley)
  expect_identical(boot$pred, point$pred)
  expect_true(all(is.finite(boot$shapley_se)))
  expect_true(any(boot$shapley_se > 0))
  expect_true(all(boot$shapley_ci_lo <= boot$shapley_ci_hi))
  expect_true(all(c("mean_abs_shap_se", "mean_abs_shap_ci_lo", "mean_abs_shap_ci_hi",
                    "mean_shap_se", "mean_shap_ci_lo", "mean_shap_ci_hi") %in%
                   names(boot$global_importance)))
  expect_error(bivrf_shapley(fixture$model, fixture$background, background_boot = 1L),
               "zero or at least two")
})

test_that("conditional estimates and bootstrap intervals are thread-identical", {
  workers <- stress_threads(8L)
  fixture <- cycle2_explain_fixture()
  strip_meta <- function(x) { attr(x, "esmverse_meta") <- NULL; x }
  for (method in c("kde", "knn")) {
    one <- bivrf_shapley(fixture$model, fixture$background, type = "conditional",
                         cond_method = method, background_boot = 50L, n_threads = 1L)
    parallel_result <- bivrf_shapley(fixture$model, fixture$background, type = "conditional",
                           cond_method = method, background_boot = 50L, n_threads = workers)
    expect_identical(strip_meta(one), strip_meta(parallel_result))
    expect_identical(attr(one, "esmverse_meta")$n_threads, 1L)
    expect_identical(attr(parallel_result, "esmverse_meta")$n_threads, workers)
  }
})

test_that("bootstrap SEs match literal multinomial background resampling", {
  fixture <- cycle2_explain_fixture()
  background <- fixture$background
  query <- background[c(2L, 8L), ]
  weights <- seq_len(nrow(background))
  counts <- bivrfexact:::bivrf_bootstrap_counts_cpp(as.double(weights), 8L, 83L)
  predict_native <- function(data) predict(fixture$model, data = data, num.threads = 1L)$predictions
  prediction <- predict_native(query)
  expected <- array(0, c(nrow(query), 2L, 8L))
  for (replicate in seq_len(8L)) {
    resampled <- background[rep(seq_len(nrow(background)), counts[, replicate]), ]
    baseline <- mean(predict_native(resampled))
    for (row in seq_len(nrow(query))) {
      first <- second <- resampled
      first$x1 <- query$x1[row]
      second$x2 <- query$x2[row]
      e1 <- mean(predict_native(first))
      e2 <- mean(predict_native(second))
      expected[row, , replicate] <- c(e1 - baseline + prediction[row] - e2,
                                      e2 - baseline + prediction[row] - e1) / 2
    }
  }
  observed <- bivrf_shapley(fixture$model, background, query,
    background_weights = weights, background_boot = 8L, seed = 83L)
  expect_equal(unname(observed$shapley_se), apply(expected, c(1L, 2L), sd), tolerance = 1e-12)
  expect_equal(unname(observed$shapley_ci_lo),
    apply(expected, c(1L, 2L), quantile, probs = 0.025, names = FALSE), tolerance = 1e-12)
  p_norm <- weights / sum(weights)
  expected_draws <- as.double(round(1 / sum(p_norm ^ 2)))
  expect_identical(colSums(counts), rep(expected_draws, 8L))
})

test_that("categorical absence is flagged and heterogeneous bundles remain linear", {
  skip_if_not_installed("ranger")
  training <- data.frame(x1 = factor(rep(c("a", "b", "c"), each = 20L)),
                          x2 = rep(seq(-1, 1, length.out = 20L), 3L))
  training$y <- as.integer(training$x1) + training$x2 ^ 2
  first <- ranger::ranger(y ~ x1 + x2, training, num.trees = 10L, num.threads = 1L,
                           respect.unordered.factors = "partition", seed = 41L)
  reversed <- training
  reversed$x1 <- factor(reversed$x1, levels = c("c", "b", "a"))
  second <- ranger::ranger(y ~ x1 + x2, reversed, num.trees = 10L, num.threads = 1L,
                            respect.unordered.factors = "partition", seed = 42L)
  background <- training[seq_len(40L), c("x1", "x2")]
  query <- training[c(1L, 22L, 45L), c("x1", "x2")]
  arguments <- list(background = background, newdata = query, type = "conditional",
                    cond_method = "knn", k_nn = 5L, background_boot = 8L)
  one <- do.call(bivrf_shapley, c(list(object = first), arguments))
  two <- do.call(bivrf_shapley, c(list(object = second), arguments))
  bundle <- as_biv_esm_bundle(list(first, second), weights = c(1, 3))
  combined <- do.call(bivrf_shapley, c(list(object = bundle), arguments))
  expect_identical(unname(one$ess[3L, "x1"]), 0)
  expect_true(all(is.finite(one$shapley)))
  expect_equal(combined$shapley, 0.25 * one$shapley + 0.75 * two$shapley, tolerance = 1e-12)
  expect_equal(combined$ess, pmin(one$ess, two$ess), tolerance = 1e-12)
  expect_lte(max(abs(combined$baseline + rowSums(combined$shapley) - combined$pred)), 1e-12)
})

test_that("conditional and bootstrap raster outputs preserve cells and NA masks", {
  skip_if_not_installed("terra")
  fixture <- cycle2_explain_fixture()
  query <- fixture$background[rep(seq_len(30L), 2L), ]
  query$x1[4L] <- NA_real_
  raster <- terra::rast(nrows = 6L, ncols = 10L, nlyrs = 2L)
  names(raster) <- names(query)
  terra::values(raster) <- as.matrix(query)
  arguments <- list(object = fixture$model, background = fixture$background,
                    type = "conditional", background_boot = 8L, return_interactions = TRUE)
  tabular <- do.call(bivrf_shapley, c(arguments, list(newdata = query)))
  spatial <- do.call(bivrf_shapley, c(arguments, list(newdata = raster, chunk_rows = 2L)))
  path <- tempfile(fileext = ".tif")
  on.exit(unlink(path), add = TRUE)
  disk <- do.call(bivrf_shapley, c(arguments, list(newdata = raster, chunk_rows = 3L,
    filename = path, wopt = list(datatype = "FLT8S"))))
  for (component in c("shapley", "ess", "shapley_se", "shapley_ci_lo", "shapley_ci_hi", "interactions")) {
    expect_equal(unname(terra::values(spatial[[component]])), unname(tabular[[component]]), tolerance = 1e-12)
    expect_equal(unname(terra::values(disk[[component]])), unname(tabular[[component]]), tolerance = 1e-12)
    expect_true(all(is.na(terra::values(spatial[[component]])[4L, ])))
  }
  expect_equal(spatial$global_importance, tabular$global_importance, tolerance = 1e-12)
  expect_equal(disk$global_importance, tabular$global_importance, tolerance = 1e-12)
})
