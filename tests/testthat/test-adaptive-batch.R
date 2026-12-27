test_that("31 scenarios retain exact predictions on warm, cold and disabled lookups", {
  set.seed(1313)
  train <- data.frame(a = rep(-5:5, 11), b = rep(-5:5, each = 11))
  train$y <- factor(as.integer(train$a > train$b))
  forest <- randomForest::randomForest(y ~ ., train, ntree = 15, nodesize = 3)
  bundle <- as_biv_esm_bundle(list(forest), positive_class = "1")
  query <- matrix(sample(c(-5:5, NA, Inf), 256 * 31, replace = TRUE), 256, 31)
  colnames(query) <- paste0("s", 31:1)
  env <- list(a = query, b = query[256:1, , drop = FALSE])
  env$a[, 31] <- env$a[, 1]
  env$b[, 31] <- env$b[, 1]
  keys <- list(a = c(1:30, 1), b = c(1:30, 1))
  reference <- vapply(1:31, function(j) {
    predict_biv_rf(bundle$models[[1]], env$a[, j], env$b[, j], engine = "direct", positive_class = "1",
                   imos_mem_mb = 0)
  }, numeric(256))
  colnames(reference) <- colnames(query)
  cold <- bivrfexact_predict_batch(bundle, env, scenario_keys = keys, budget_mb = 32)
  warm <- bivrfexact_predict_batch(bundle, env, scenario_keys = keys, budget_mb = 32)
  off <- bivrfexact_predict_batch(bundle, env, scenario_keys = keys, budget_mb = 32,
                                 imos_mem_mb = 0, rf_chunk = 27)
  for (result in list(cold, warm, off)) {
    expect_identical(result$predictions, reference)
    expect_true(all(result$stats$n_unique_scenarios == 30L))
    expect_lte(result$plan$estimated_bytes, 32 * 1024^2)
  }
  expect_true(any(grepl("imos", warm$stats$engine_used)))
  expect_true(all(off$stats$imos_bytes_used == 0))
  expect_identical(off$plan$rf_chunk, 27L)
  expect_error(bivrfexact_predict_batch(bundle, env, budget_mb = .00001), "budget")
  expect_error(bivrfexact_predict_batch(bundle, env, budget_mb = 1, imos_mem_mb = 2), "budget")
  env$a[1, 31] <- 100
  expect_error(bivrfexact_predict_batch(bundle, env, scenario_keys = keys), "key")
})

test_that("factor levels, worker shares and bounded row overrides are enforced", {
  set.seed(1314)
  train <- data.frame(a = rep(-10:10, 3), b = factor(rep(letters[1:3], each = 21)))
  train$y <- factor(as.integer(train$a + as.integer(train$b) > 0))
  fit <- randomForest::randomForest(y ~ ., train, ntree = 9)
  bundle <- as_biv_esm_bundle(list(fit), positive_class = "1", threshold = 0.3)
  env <- list(a = matrix(rep(train$a, 31), 63), b = matrix(rep(as.character(train$b), 31), 63))
  env$b[2, 1] <- NA_character_
  direct <- predict_biv_esm(bundle, env, engine = "direct", imos_mem_mb = 0)
  batch <- bivrfexact_predict_batch(bundle, env, budget_mb = 8, workers = 4, rf_chunk = 11)
  expect_identical(batch$predictions, direct$predictions)
  expect_identical(batch$binary, direct$binary)
  expect_identical(batch$plan$reason, "factor traversal")
  expect_equal(batch$plan$budget_mb, 2)
  expect_identical(batch$plan$imos_mem_mb, 0)
  expect_lte(batch$plan$estimated_bytes, 2 * 1024^2)
  expect_error(bivrfexact_predict_batch(bundle, env, workers = 0), "workers")
  expect_error(bivrfexact_predict_batch(bundle, env, rf_chunk = 1.1), "rf_chunk")
  expect_error(bivrfexact_predict_batch(bundle, env, imos_mem_mb = Inf), "imos_mem_mb")
  env$b[63, 31] <- "alien"
  expect_error(bivrfexact_predict_batch(bundle, env), "Unseen")
})

test_that("the budget accounts for retained diagnostics before allocating any row blocks", {
  set.seed(1315)
  fit <- randomForest::randomForest(mpg ~ hp + wt, data = mtcars, ntree = 11)
  bundle <- as_biv_esm_bundle(list(fit))
  env <- list(hp = matrix(rep(mtcars$hp, 31), 32), wt = matrix(rep(mtcars$wt, 31), 32))
  expect_error(bivrfexact_predict_batch(bundle, env, rf_chunk = 1, budget_mb = .2), "budget")
  plan <- bivrfexact_predict_batch(bundle, env, imos_mem_mb = .01, rf_chunk = 8)$plan
  expect_identical(plan$imos_mem_mb, .01)
  expect_equal(plan$estimated_bytes, plan$fixed_bytes + plan$temporary_bytes + plan$cache_bytes +
                 plan$diagnostic_bytes)
  expect_true(plan$diagnostic_bytes >= 4 * 4096)
  expect_identical(plan$rf_chunk, 8L)
  expect_equal(plan$splits$n_splits_total_x1, audit_biv_rf_splits(bundle$models[[1]])$n_splits_total_x1)
  expect_equal(plan$splits$n_splits_total_x2, audit_biv_rf_splits(bundle$models[[1]])$n_splits_total_x2)
})
test_that("a previously warmed ensemble keeps its cache allowance when lookup is switched off", {
  set.seed(1316)
  x <- data.frame(a = runif(160), b = runif(160), c = runif(160))
  x$y <- factor(as.integer(x$a + x$b + x$c > 1.5))
  fit <- list(randomForest::randomForest(y ~ a + b, x, ntree = 11),
              randomForest::randomForest(y ~ a + c, x, ntree = 13))
  bundle <- as_biv_esm_bundle(fit, weights = c(.25, .75), positive_class = "1")
  env <- lapply(x[1:3], function(v) matrix(sample(v, 600 * 31, TRUE), 600, 31))
  first <- bivrfexact_predict_batch(bundle, env)
  next_call <- bivrfexact_predict_batch(bundle, env, imos_mem_mb = 0)
  expect_gt(first$plan$cache_bytes, 0)
  expect_equal(next_call$plan$cache_bytes, first$plan$cache_bytes)
  expect_identical(next_call$predictions, first$predictions)
  expect_true(all(next_call$stats$fallback_reason == "disabled"))
  expect_equal(nrow(first$plan$splits), 2)
  constrained <- bivrfexact_predict_batch(bundle, env, budget_mb = 2)
  expect_lt(constrained$plan$rf_chunk, 600)
  expect_lte(constrained$plan$estimated_bytes, 2 * 1024^2)
  expect_identical(constrained$predictions, next_call$predictions)
  colnames(env$a) <- as.character(31:1)
  expect_error(bivrfexact_predict_batch(bundle, env), "order")
})
