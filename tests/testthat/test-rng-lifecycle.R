test_that("deterministic C++ exports do not create or mutate .Random.seed", {
  # 1. When .Random.seed is absent, deterministic calls must leave it absent
  old_seed <- if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
    get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  } else NULL
  on.exit({
    if (is.null(old_seed)) {
      if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) rm(".Random.seed", envir = .GlobalEnv)
    } else {
      assign(".Random.seed", old_seed, envir = .GlobalEnv)
    }
  }, add = TRUE)

  if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) rm(".Random.seed", envir = .GlobalEnv)
  expect_false(exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE))
  invisible(bivrfexact:::bivrf_has_openmp())
  invisible(bivrfexact:::bivrf_simd_info())
  expect_false(exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE))

  skip_if_not_installed("ranger")
  set.seed(42L)
  df <- data.frame(x1 = rnorm(40), x2 = rnorm(40))
  df$y <- factor(ifelse(df$x1 + df$x2 > 0, "1", "0"), levels = c("0", "1"))
  m <- ranger::ranger(y ~ x1 + x2, data = df, num.trees = 20L, probability = TRUE, num.threads = 1L, seed = 1L)
  cm <- compile_biv_rf(m)
  bun <- as_biv_esm_bundle(list(m), weights = 1, positive_class = "1")

  # Remove .Random.seed again and verify predict/audit/shapley leave it absent
  rm(".Random.seed", envir = .GlobalEnv)
  expect_false(exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE))
  p1 <- predict_biv_rf(cm, df$x1, df$x2, positive_class = "1", n_threads = 1L)
  p2 <- predict_biv_esm(bun, df, n_threads = 1L)
  au <- bivrfexact:::audit_biv_rf_splits(cm, df$x1, df$x2)
  sh <- bivrf_shapley(bun, background = df[, c("x1", "x2")], newdata = df[1:10, c("x1", "x2")], n_threads = 1L)
  expect_false(exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE))
  expect_equal(length(p1), nrow(df))
  expect_equal(length(p2), nrow(df))
  expect_true(is.list(au) && is.list(sh))

  # 2. When .Random.seed is present, deterministic calls leave it bit-identical
  set.seed(999L)
  snap <- get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  invisible(predict_biv_rf(cm, df$x1, df$x2, n_threads = 1L))
  invisible(predict_biv_esm(bun, df, n_threads = 1L))
  invisible(bivrf_shapley(bun, background = df[, c("x1", "x2")], newdata = df[1:10, c("x1", "x2")], n_threads = 1L))
  expect_identical(get(".Random.seed", envir = .GlobalEnv, inherits = FALSE), snap)
})
