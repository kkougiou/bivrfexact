test_that("ranger probability estimation matches predict.ranger across all unordered-factor modes and multiclass order", {
  skip_if_not_installed("ranger")
  set.seed(801)
  lvls_x <- c("Z_sh", "M_fo", "A_gr", "K_ba", "T_ur", "Q_cr")
  lvls_y <- c("high", "low", "mid") # non-alphabetical class order
  n_tr <- 260
  df_tr <- data.frame(
    bio1  = rnorm(n_tr, 14, 4),
    lulc  = factor(sample(lvls_x, n_tr, TRUE), levels = lvls_x),
    y3    = factor(sample(lvls_y, n_tr, TRUE, prob = c(0.5, 0.2, 0.3)), levels = lvls_y),
    y2    = factor(sample(c("0", "1"), n_tr, TRUE), levels = c("0", "1"))
  )

  nd <- data.frame(
    bio1 = rnorm(220, 14, 5),
    lulc = factor(sample(lvls_x, 220, TRUE), levels = lvls_x)
  )

  for (ruf in c("ignore", "order", "partition")) {
    # 3-class probability estimation
    rg3 <- ranger::ranger(y3 ~ bio1 + lulc, data = df_tr, num.trees = 60,
                          probability = TRUE, respect.unordered.factors = ruf, num.threads = 1L, seed = 11)
    ref3 <- predict(rg3, data = nd, num.threads = 1L)$predictions
    got3_sp <- predict_biv_rf(rg3, nd, type = "prob", engine = "sparse")
    got3_dr <- predict_biv_rf(rg3, nd, type = "prob", engine = "direct")

    expect_identical(got3_sp, got3_dr)
    expect_identical(colnames(got3_sp), colnames(ref3))
    expect_equal(unname(got3_sp), unname(ref3), tolerance = 1e-14)

    # Binary scalar positive_class fast path + scale = 1000
    rg2 <- ranger::ranger(y2 ~ bio1 + lulc, data = df_tr, num.trees = 60,
                          probability = TRUE, respect.unordered.factors = ruf, num.threads = 1L, seed = 12)
    ref2 <- predict(rg2, data = nd, num.threads = 1L)$predictions[, "1"]
    got2 <- predict_biv_rf(rg2, nd, positive_class = "1", engine = "sparse")
    got2_1000 <- predict_biv_rf(rg2, nd, positive_class = "1", scale = 1000, engine = "sparse")
    expect_equal(unname(got2), unname(ref2), tolerance = 1e-14)
    expect_equal(unname(got2_1000), unname(ref2) * 1000, tolerance = 1e-11)
  }
})

test_that("ranger classification and regression match predict.ranger (formula and x/y interfaces, NA handling)", {
  skip_if_not_installed("ranger")
  set.seed(802)
  lvls_x <- paste0("C", sprintf("%02d", 1:8))
  n_tr <- 260
  df_tr <- data.frame(
    x1 = rnorm(n_tr),
    x2 = factor(sample(lvls_x, n_tr, TRUE), levels = lvls_x),
    yc = factor(sample(c("absent", "present"), n_tr, TRUE), levels = c("absent", "present")),
    yr = rnorm(n_tr) + seq_len(n_tr) / 100
  )

  nd_ok <- data.frame(
    x1 = rnorm(200),
    x2 = factor(sample(lvls_x, 200, TRUE), levels = lvls_x)
  )

  for (ruf in c("ignore", "order", "partition")) {
    # Classification (odd ntree avoids ties)
    rg_c <- ranger::ranger(yc ~ x1 + x2, data = df_tr, num.trees = 51,
                           probability = FALSE, respect.unordered.factors = ruf, num.threads = 1L, seed = 21)
    ref_c <- predict(rg_c, data = nd_ok, num.threads = 1L)$predictions
    got_c_sp <- predict_biv_rf(rg_c, nd_ok, type = "response", engine = "sparse")
    got_c_dr <- predict_biv_rf(rg_c, nd_ok, type = "response", engine = "direct")
    expect_identical(got_c_sp, got_c_dr)
    expect_identical(unname(got_c_sp), unname(ref_c))

    # Regression
    rg_r <- ranger::ranger(yr ~ x1 + x2, data = df_tr, num.trees = 60,
                           respect.unordered.factors = ruf, num.threads = 1L, seed = 22)
    ref_r <- predict(rg_r, data = nd_ok, num.threads = 1L)$predictions
    got_r_sp <- predict_biv_rf(rg_r, nd_ok, engine = "sparse")
    got_r_dr <- predict_biv_rf(rg_r, nd_ok, engine = "direct")
    expect_identical(got_r_sp, got_r_dr)
    expect_equal(unname(got_r_sp), unname(ref_r), tolerance = 1e-13)
  }

  # x/y interface + multi-scenario continuous matrices with NAs + OpenMP determinism (<= 2T CRAN safe)
  df_num <- data.frame(a = rnorm(250), b = rnorm(250), y = rnorm(250))
  rg_xy <- ranger::ranger(x = df_num[, c("a", "b")], y = df_num$y, num.trees = 80, num.threads = 1L, seed = 23)
  X1 <- matrix(rnorm(600 * 10), nrow = 600, ncol = 10)
  X2 <- matrix(rnorm(600 * 10), nrow = 600, ncol = 10)
  X1[c(1, 50), 1] <- NA_real_
  X2[c(2, 50), 1] <- NaN

  p1 <- predict_biv_rf(rg_xy, X1, X2, engine = "sparse", n_threads = 1L)
  p2 <- predict_biv_rf(rg_xy, X1, X2, engine = "sparse", n_threads = 2L)
  pd <- predict_biv_rf(rg_xy, X1, X2, engine = "direct", n_threads = 1L)
  expect_identical(p1, p2)
  expect_identical(p1, pd)
  expect_true(all(is.na(p1[c(1, 2, 50), 1])))

  ok <- is.finite(X1[, 1]) & is.finite(X2[, 1])
  ref_s1 <- predict(rg_xy, data = data.frame(a = X1[ok, 1], b = X2[ok, 1]), num.threads = 1L)$predictions
  expect_equal(unname(p1[ok, 1]), unname(ref_s1), tolerance = 1e-13)
})

test_that("ranger sparse prediction parallel determinism matches 1-thread", {
  workers <- stress_threads(4L)
  skip_if_not_installed("ranger")
  set.seed(802)
  df_num <- data.frame(a = rnorm(250), b = rnorm(250), y = rnorm(250))
  rg_xy <- ranger::ranger(x = df_num[, c("a", "b")], y = df_num$y, num.trees = 80, num.threads = 1L, seed = 23)
  X1 <- matrix(rnorm(600 * 10), nrow = 600, ncol = 10)
  X2 <- matrix(rnorm(600 * 10), nrow = 600, ncol = 10)
  X1[c(1, 50), 1] <- NA_real_
  X2[c(2, 50), 1] <- NaN

  p1 <- predict_biv_rf(rg_xy, X1, X2, engine = "sparse", n_threads = 1L)
  p_parallel <- predict_biv_rf(rg_xy, X1, X2, engine = "sparse", n_threads = workers)
  expect_identical(p1, p_parallel)
})
