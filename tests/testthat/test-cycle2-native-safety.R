cycle2_native_cache_fixture <- function() {
  skip_if_not_installed("ranger")
  set.seed(120502L)
  background_data <- data.frame(x1 = rnorm(30L), x2 = rnorm(30L))
  training <- transform(background_data, response = x1 * x2 + x1)
  model <- ranger::ranger(response ~ x1 + x2, training, num.trees = 8L,
    num.threads = 1L, seed = 120502L)
  compiled <- compile_biv_rf(model)
  forest <- bivrfexact:::.ensure_biv_xptr(compiled, 0L)
  background <- lapply(background_data, as.numeric)
  weights <- rep(1 / nrow(background_data), nrow(background_data))
  queries <- lapply(background, function(values) values[1:2])
  point_cache <- bivrfexact:::bivrf_shapley_prepare_cpp(list(forest), background,
    weights, 0L, 1L, 1, 1, 1L)
  point <- bivrfexact:::bivrf_shapley_query_cpp(list(forest), point_cache,
    queries, TRUE, 1L, TRUE)
  extended <- bivrfexact:::bivrf_explain_prepare_cpp(point_cache, background,
    weights, matrix(numeric(), length(weights), 0L), 1)
  expected <- bivrfexact:::bivrf_explain_query_cpp(extended, queries, point,
    TRUE, FALSE, 5L, 5L, 1L)
  list(cache = extended, queries = queries, point = point, expected = expected)
}

test_that("extended native queries reject undersized caller output matrices", {
  fixture <- cycle2_native_cache_fixture()
  malformed <- fixture$point
  malformed$shapley <- matrix(numeric(), 0L, 0L)
  expect_error(bivrfexact:::bivrf_explain_query_cpp(fixture$cache, fixture$queries,
    malformed, TRUE, FALSE, 5L, 5L, 1L), "Shapley dimensions")
  malformed <- fixture$point
  malformed$interactions <- matrix(numeric(), 0L, 0L)
  expect_error(bivrfexact:::bivrf_explain_query_cpp(fixture$cache, fixture$queries,
    malformed, TRUE, FALSE, 5L, 5L, 1L), "interaction dimensions")
  expect_error(bivrfexact:::bivrf_explain_query_cpp(fixture$cache, fixture$queries,
    fixture$point, TRUE, FALSE, 5L, 5L, 0L), "positive")
})

test_that("invalid mapped coordinates remain safe with a forged finite point result", {
  fixture <- cycle2_native_cache_fixture()
  queries <- fixture$queries
  queries[[1L]][1L] <- NA_real_
  result <- bivrfexact:::bivrf_explain_query_cpp(fixture$cache, queries, fixture$point,
    TRUE, FALSE, 5L, 5L, 1L)
  expect_true(all(is.na(result$shapley[1L, ])))
  expect_true(all(is.finite(result$shapley[2L, ])))
})

test_that("extended caches retain their forest owners after local scope and GC", {
  fixture <- cycle2_native_cache_fixture()
  owners <- attr(attr(fixture$cache, "point_cache"), "forest_owners")
  expect_type(owners, "list")
  expect_length(owners, 1L)
  rm(owners)
  invisible(gc())
  result <- bivrfexact:::bivrf_explain_query_cpp(fixture$cache, fixture$queries,
    fixture$point, TRUE, FALSE, 5L, 5L, 1L)
  expect_identical(result, fixture$expected)
})
