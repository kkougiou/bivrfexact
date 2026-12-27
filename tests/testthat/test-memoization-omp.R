test_that("direct-index sparse path, flat-hash sparse path, and early-abort fallback all match identically", {
  skip_if_not_installed("randomForest")
  # 1. Small Cartesian bound (<= 262,144) with realistic multi-scenario reuse -> sparse_direct_idx
  set.seed(601)
  df_small <- data.frame(
    x1 = rnorm(80), x2 = rnorm(80),
    y = factor(sample(c("0", "1"), 80, TRUE), levels = c("0", "1"))
  )
  rf_small <- randomForest::randomForest(y ~ x1 + x2, data = df_small, ntree = 50)
  X1_s <- matrix(rnorm(3000 * 10), nrow = 3000, ncol = 10)
  X2_s <- matrix(rnorm(3000 * 10), nrow = 3000, ncol = 10)

  r_auto <- predict_biv_rf(rf_small, X1_s, X2_s, positive_class = "1", engine = "auto", return_stats = TRUE)
  r_sp1  <- predict_biv_rf(rf_small, X1_s, X2_s, positive_class = "1", engine = "sparse", return_stats = TRUE)
  r_dir  <- predict_biv_rf(rf_small, X1_s, X2_s, positive_class = "1", engine = "direct", return_stats = TRUE)
  expect_identical(r_auto$stats$engine_used, "exact_imos_lut")
  expect_identical(r_sp1$stats$engine_used, "sparse_direct_idx")
  expect_false(r_auto$stats$fallback_triggered)
  expect_lt(r_sp1$stats$occupancy_ratio, 0.65)
  expect_identical(r_auto$predictions, r_dir$predictions)
  expect_identical(r_sp1$predictions, r_dir$predictions)

  # 2. Large Cartesian bound (> 262,144) with collinear multi-scenario queries -> sparse_hash
  set.seed(602)
  n_big <- 1500
  df_big <- data.frame(
    x1 = rnorm(n_big), x2 = rnorm(n_big),
    y = factor(sample(c("0", "1"), n_big, TRUE), levels = c("0", "1"))
  )
  rf_big <- randomForest::randomForest(y ~ x1 + x2, data = df_big, ntree = 100, nodesize = 1)
  aud <- bivrfexact:::audit_biv_rf_splits(rf_big)
  expect_gt(aud$n_splits_total_x1 * aud$n_splits_total_x2, 262144)

  # Strongly collinear elevation-like ribbon across 20 scenarios -> G > 1M but U << N -> sparse_hash!
  z <- seq(-2.5, 2.5, length.out = 2000)
  X1_h <- matrix(rep(z, 20) + rep(seq(0, 0.2, length.out = 20), each = 2000), nrow = 2000, ncol = 20)
  X2_h <- X1_h * 0.95 + 0.05

  r_hash <- predict_biv_rf(rf_big, X1_h, X2_h, positive_class = "1", engine = "sparse", return_stats = TRUE)
  r_auto2 <- predict_biv_rf(rf_big, X1_h, X2_h, positive_class = "1", engine = "auto", return_stats = TRUE)
  r_dir2 <- predict_biv_rf(rf_big, X1_h, X2_h, positive_class = "1", engine = "direct", return_stats = TRUE)
  expect_identical(r_hash$stats$engine_used, "sparse_hash")
  expect_true(r_auto2$stats$engine_used %in% c(
    "sparse_hash", "exact_imos_lut", "compressed_subgrid_imos", "tiled_imos_lut",
    "fenwick_imos"
  ))
  expect_false(r_hash$stats$fallback_triggered)
  expect_lt(r_hash$stats$occupancy_ratio, 0.65)
  expect_identical(r_hash$predictions, r_dir2$predictions)
  expect_identical(r_auto2$predictions, r_dir2$predictions)

  # 3. High-occupancy uncorrelated single-scenario queries -> early-abort adaptive fallback to direct_t_outer
  X1_u <- matrix(rnorm(800), nrow = 800, ncol = 1)
  X2_u <- matrix(rnorm(800), nrow = 800, ncol = 1)
  r_fb <- predict_biv_rf(rf_big, X1_u, X2_u, positive_class = "1", engine = "auto",
                         fallback_ratio = 0.50, return_stats = TRUE)
  r_sp <- predict_biv_rf(rf_big, X1_u, X2_u, positive_class = "1", engine = "sparse", return_stats = TRUE)
  expect_true(r_fb$stats$fallback_triggered || r_fb$stats$engine_used == "exact_imos_lut")
  expect_true(r_fb$stats$engine_used %in% c("direct_t_outer", "exact_imos_lut"))
  expect_identical(r_fb$predictions, r_sp$predictions)
})

test_that("OpenMP multithreading (1T vs 2T) is bit-for-bit identical across engines", {
  skip_if_not_installed("randomForest")
  set.seed(707)
  df <- data.frame(x1 = rnorm(400), x2 = rnorm(400), y = rnorm(400))
  rf <- randomForest::randomForest(y ~ x1 + x2, data = df, ntree = 100)
  # Ensure enough occupied cells (> 2048 block size) to span multiple OpenMP blocks
  X1 <- matrix(rnorm(5000 * 2), nrow = 5000, ncol = 2)
  X2 <- matrix(rnorm(5000 * 2), nrow = 5000, ncol = 2)

  p1 <- predict_biv_rf(rf, X1, X2, engine = "sparse", n_threads = 1L)
  p2 <- predict_biv_rf(rf, X1, X2, engine = "sparse", n_threads = 2L)
  d1 <- predict_biv_rf(rf, X1, X2, engine = "direct", n_threads = 1L)
  d2 <- predict_biv_rf(rf, X1, X2, engine = "direct", n_threads = 2L)

  expect_identical(p1, p2)
  expect_identical(p1, d1)
  expect_identical(d1, d2)
})

test_that("OpenMP parallel determinism matches 1-thread", {
  workers <- stress_threads(4L)
  skip_if_not_installed("randomForest")
  set.seed(707)
  df <- data.frame(x1 = rnorm(400), x2 = rnorm(400), y = rnorm(400))
  rf <- randomForest::randomForest(y ~ x1 + x2, data = df, ntree = 100)
  X1 <- matrix(rnorm(5000 * 2), nrow = 5000, ncol = 2)
  X2 <- matrix(rnorm(5000 * 2), nrow = 5000, ncol = 2)

  p1 <- predict_biv_rf(rf, X1, X2, engine = "sparse", n_threads = 1L)
  p_parallel <- predict_biv_rf(rf, X1, X2, engine = "sparse", n_threads = workers)
  d1 <- predict_biv_rf(rf, X1, X2, engine = "direct", n_threads = 1L)
  d_parallel <- predict_biv_rf(rf, X1, X2, engine = "direct", n_threads = workers)

  expect_identical(p1, p_parallel)
  expect_identical(d1, d_parallel)
})
