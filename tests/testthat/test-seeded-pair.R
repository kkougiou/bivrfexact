test_that("seeded forest traces, row mapping and thread schedules agree", {
  skip_if_not_installed("ranger", "0.18.0")
  set.seed(233)
  x <- data.frame(a = sample.int(10, 100, TRUE), b = rnorm(100))
  y <- sample(rep(c(1L, 0L), c(25L, 75L)))
  cache <- list(x = x, ranks = vapply(x, order, integer(nrow(x))))
  for (m in 1:2) {
    fit <- function(t, input = x, map = NULL, seed = 1765432109L) {
      bivrf_fit_exact(input, y, seed, mtry = m, num_trees = 41L, n_threads = t,
                      keep_inbag = TRUE, order_cache = map)
    }
    one <- fit(1L)
    many <- fit(2L, map = cache)
    ref <- ranger::ranger(x = x, y = factor(y), num.trees = 41L, seed = 1765432109L,
                          probability = TRUE, sample.fraction = rep(.25, 2), keep.inbag = TRUE,
                          num.threads = 1L, mtry = m, min.node.size = 5L, oob.error = FALSE)
    expect_native_forest(one, ref, y)
    expect_training_team(one, 1L)
    expect_training_team(many, 2L)
    expect_identical(one$forest, many$forest)
    expect_identical(one$inbag.counts, many$inbag.counts)
    expect_identical(one$actual, "bivrf_fit_exact_cpp")
    expect_error(fit(1L, transform(x, a = a + 1), cache), "changed")
    expect_error(fit(1L, x[100:1, ], cache), "changed")
    expect_false(identical(fit(1L, seed = 9L)$inbag.counts, one$inbag.counts))
    expect_error(fit(1L, transform(x, a = factor(a))))
    expect_error(bivrf_fit_exact(x, y, 42L, sample_fraction = 0))
    observed <- predict_biv_rf(many, newdata = x, positive_class = "1")
    expected <- predict(ref, data = x, num.threads = 1L)$predictions[, "1"]
    expect_identical(names(observed), rownames(x))
    compiled <- predict_biv_rf(compile_biv_rf(many), x, positive_class = "1")
    generic <- predict(many, newdata = x)$predictions[, "1"]
    bits <- function(z) writeBin(as.double(z), raw(), size = 8L)
    expect_identical(bits(observed), bits(compiled))
    expect_identical(bits(observed), bits(generic))
    if (seeded_reference_supported()) {
      expect_identical(bits(observed), bits(expected))
      expect_identical(bits(compiled), bits(expected))
    } else {
      expect_true(all(is.finite(observed) & observed >= 0 & observed <= 1))
      expect_gt(stats::sd(observed), 0)
      expect_lt(abs(mean(observed) - mean(expected)), 0.25)
    }
  }
})
