test_that("randomForest binary classification continuous x continuous matches predict.randomForest exactly", {
  skip_if_not_installed("randomForest")
  set.seed(101)
  n_tr <- 300
  df_tr <- data.frame(
    bio1 = rnorm(n_tr, 15, 5),
    bio12 = rnorm(n_tr, 800, 200),
    y = factor(ifelse(rnorm(n_tr) + 0.3 * rnorm(n_tr) > 0, "1", "0"), levels = c("0", "1"))
  )
  rf <- randomForest::randomForest(y ~ bio1 + bio12, data = df_tr, ntree = 120)

  # Multi-scenario matrix (n = 400 x 8 scenarios) with NAs, NaNs, Inf, -Inf
  set.seed(202)
  X1 <- matrix(rnorm(400 * 8, 15, 6), nrow = 400, ncol = 8,
               dimnames = list(NULL, paste0("sc", 1:8)))
  X2 <- matrix(rnorm(400 * 8, 800, 250), nrow = 400, ncol = 8,
               dimnames = list(NULL, paste0("sc", 1:8)))
  X1[c(1, 50), 1] <- NA_real_
  X2[c(2, 50), 1] <- NaN
  X1[3, 2] <- Inf
  X1[4, 2] <- -Inf
  X2[5, 3] <- Inf
  X2[6, 3] <- -Inf

  p_sparse <- predict_biv_rf(rf, X1, X2, positive_class = "1", engine = "sparse", return_stats = TRUE)
  p_direct <- predict_biv_rf(rf, X1, X2, positive_class = "1", engine = "direct")
  p_auto   <- predict_biv_rf(rf, X1, X2, positive_class = "1", engine = "auto")
  p_1000   <- predict_biv_rf(rf, X1, X2, positive_class = "1", scale = 1000, engine = "sparse")

  expect_identical(p_sparse$predictions, p_direct)
  expect_identical(p_auto, p_direct)
  expect_equal(p_1000, p_direct * 1000, tolerance = 0)
  expect_true(all(is.na(p_direct[c(1, 2, 50), 1])))

  # Exact parity with predict.randomForest on all finite cells of every scenario column
  for (sc in 1:8) {
    nd <- data.frame(bio1 = X1[, sc], bio12 = X2[, sc])
    ok <- is.finite(nd$bio1) & is.finite(nd$bio12)
    ref <- unname(predict(rf, newdata = nd[ok, , drop = FALSE], type = "prob")[, "1"])
    expect_equal(unname(p_sparse$predictions[ok, sc]), ref, tolerance = 0)
  }

  # Verify +/-Inf map identically to extreme finite values outside all split thresholds
  nd_ext <- data.frame(
    bio1 = c(1e9, -1e9, X1[5, 3], X1[6, 3]),
    bio12 = c(X2[3, 2], X2[4, 2], 1e9, -1e9)
  )
  ref_ext <- unname(predict(rf, newdata = nd_ext, type = "prob")[, "1"])
  got_inf <- c(p_sparse$predictions[3, 2], p_sparse$predictions[4, 2],
               p_sparse$predictions[5, 3], p_sparse$predictions[6, 3])
  expect_equal(unname(got_inf), ref_ext, tolerance = 0)

  # Data frame interface & full 2-column prob / raw vote / response
  nd1 <- data.frame(bio1 = X1[, 4], bio12 = X2[, 4])
  ref_prob <- predict(rf, newdata = nd1, type = "prob")
  got_prob <- predict_biv_rf(rf, nd1, type = "prob", engine = "sparse")
  expect_equal(unname(got_prob), unname(ref_prob), tolerance = 0)
  expect_identical(colnames(got_prob), colnames(ref_prob))

  ref_vote <- predict(rf, newdata = nd1, type = "vote", norm.votes = FALSE)
  got_vote <- predict_biv_rf(rf, nd1, type = "vote", norm_votes = FALSE, engine = "sparse")
  expect_equal(unname(got_vote), unname(ref_vote), tolerance = 0)

  # Response with custom cutoff (avoid exact ties by using odd ntree)
  rf_odd <- randomForest::randomForest(y ~ bio1 + bio12, data = df_tr, ntree = 101)
  ref_resp <- predict(rf_odd, newdata = nd1, type = "response", cutoff = c(0.35, 0.65))
  got_resp <- predict_biv_rf(rf_odd, nd1, type = "response", cutoff = c(0.35, 0.65), engine = "sparse")
  expect_identical(unname(got_resp), unname(ref_resp))
})

test_that("randomForest multiclass + categorical predictors (up to 35 levels) match predict.randomForest exactly", {
  skip_if_not_installed("randomForest")
  set.seed(303)
  lvls <- paste0("L", sprintf("%02d", 1:35)) # > 31 levels to exercise >32-bit uint64 bitmask!
  n_tr <- 400
  df_tr <- data.frame(
    x_num = rnorm(n_tr),
    x_cat = factor(sample(lvls, n_tr, replace = TRUE), levels = lvls),
    y = factor(sample(c("low", "mid", "high"), n_tr, replace = TRUE), levels = c("low", "mid", "high"))
  )
  rf_mc <- randomForest::randomForest(y ~ x_num + x_cat, data = df_tr, ntree = 60)

  nd <- data.frame(
    x_num = c(NA_real_, rnorm(250)),
    x_cat = factor(c("L01", sample(lvls, 250, replace = TRUE)), levels = lvls)
  )
  nd$x_cat[5] <- NA

  ref <- predict(rf_mc, newdata = nd, type = "prob")
  got_sp <- predict_biv_rf(rf_mc, nd, type = "prob", engine = "sparse")
  got_dr <- predict_biv_rf(rf_mc, nd, type = "prob", engine = "direct")

  expect_identical(got_sp, got_dr)
  expect_identical(colnames(got_sp), colnames(ref))
  ok <- complete.cases(nd)
  expect_equal(unname(got_sp[ok, ]), unname(ref[ok, ]), tolerance = 0)
  expect_true(all(is.na(got_sp[!ok, ])))

  # Categorical x Categorical classification
  lvls2 <- paste0("B", 1:12)
  df_cc <- data.frame(
    c1 = factor(sample(lvls[1:10], n_tr, TRUE), levels = lvls[1:10]),
    c2 = factor(sample(lvls2, n_tr, TRUE), levels = lvls2),
    y  = factor(sample(c("0", "1"), n_tr, TRUE), levels = c("0", "1"))
  )
  rf_cc <- randomForest::randomForest(y ~ c1 + c2, data = df_cc, ntree = 50)
  nd_cc <- expand.grid(c1 = factor(lvls[1:10], levels = lvls[1:10]),
                       c2 = factor(lvls2, levels = lvls2))
  ref_cc <- predict(rf_cc, newdata = nd_cc, type = "prob")[, "1"]
  got_cc <- predict_biv_rf(rf_cc, nd_cc, positive_class = "1", engine = "sparse")
  expect_equal(unname(got_cc), unname(ref_cc), tolerance = 0)

  # Numeric 1-based level codes match factor input identically
  got_codes <- predict_biv_rf(rf_cc, as.integer(nd_cc$c1), as.integer(nd_cc$c2),
                              positive_class = "1", engine = "sparse")
  expect_identical(unname(got_codes), unname(got_cc))

  # Unseen factor level raises an informative error
  nd_bad <- nd[2:5, ]
  nd_bad$x_cat <- factor(c("L01", "UNSEEN_LVL", "L02", "L03"))
  expect_error(predict_biv_rf(rf_mc, nd_bad), "Unseen factor level")
})

test_that("randomForest regression (numeric + categorical) matches predict.randomForest", {
  skip_if_not_installed("randomForest")
  set.seed(404)
  n_tr <- 250
  lvls <- LETTERS[1:8]
  df_r <- data.frame(
    x1 = rnorm(n_tr),
    x2 = factor(sample(lvls, n_tr, TRUE), levels = lvls),
    y  = 2 * rnorm(n_tr) + seq_len(n_tr) / 50
  )
  rf_reg <- randomForest::randomForest(y ~ x1 + x2, data = df_r, ntree = 80)

  nd <- data.frame(x1 = c(NA, rnorm(150)), x2 = factor(sample(lvls, 151, TRUE), levels = lvls))
  ref <- unname(predict(rf_reg, newdata = nd))
  got_sp <- predict_biv_rf(rf_reg, nd, engine = "sparse")
  got_dr <- predict_biv_rf(rf_reg, nd, engine = "direct")

  expect_identical(got_sp, got_dr)
  ok <- complete.cases(nd)
  expect_equal(unname(got_sp[ok]), ref[ok], tolerance = 1e-13)
  expect_true(is.na(got_sp[1]))
})

test_that("1-ULP adjacent split thresholds and zero-split degenerate axes remain bit-exact", {
  skip_if_not_installed("randomForest")
  set.seed(505)
  eps <- .Machine$double.eps
  # Construct 1-ULP separated x1 values where midpoints collapse onto boundaries
  vals_1ulp <- 1.0 + (0:25) * eps
  df_ulp <- data.frame(
    x1 = rep(vals_1ulp, each = 4),
    x2 = rnorm(length(vals_1ulp) * 4),
    y  = factor(rep(c("0", "1"), length.out = length(vals_1ulp) * 4), levels = c("0", "1"))
  )
  rf_ulp <- randomForest::randomForest(y ~ x1 + x2, data = df_ulp, ntree = 50, nodesize = 1)

  # Query exact 1-ULP boundary values across repeated grid
  nd_ulp <- expand.grid(x1 = vals_1ulp, x2 = seq(-1.5, 1.5, length.out = 10))
  ref_ulp <- unname(predict(rf_ulp, newdata = nd_ulp, type = "prob")[, "1"])
  got_sp  <- predict_biv_rf(rf_ulp, nd_ulp, positive_class = "1", engine = "sparse")
  got_dr  <- predict_biv_rf(rf_ulp, nd_ulp, positive_class = "1", engine = "direct")

  expect_identical(got_sp, got_dr)
  expect_equal(unname(got_sp), ref_ulp, tolerance = 0)

  # Degenerate zero-split axis (x2 constant in training data -> 0 splits on x2)
  df_deg <- data.frame(
    x1 = rnorm(120),
    x2 = rep(42.0, 120),
    y  = factor(ifelse(rnorm(120) > 0, "1", "0"), levels = c("0", "1"))
  )
  rf_deg <- randomForest::randomForest(y ~ x1 + x2, data = df_deg, ntree = 40)
  nd_deg <- data.frame(x1 = rnorm(200), x2 = rnorm(200, 42, 10))
  ref_deg <- unname(predict(rf_deg, newdata = nd_deg, type = "prob")[, "1"])
  got_deg <- predict_biv_rf(rf_deg, nd_deg, positive_class = "1", engine = "sparse", return_stats = TRUE)
  expect_equal(got_deg$stats$n_splits_x2, 0L)
  expect_equal(unname(got_deg$predictions), ref_deg, tolerance = 0)
})
