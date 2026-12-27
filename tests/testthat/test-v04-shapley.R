test_that("bivrf_shapley matches brute-force exact interventional Shapley & interactions <= 1e-12 (continuous + categorical)", {
  skip_if_not_installed("ranger")
  set.seed(42)
  n <- 120L
  df <- data.frame(
    x1  = rnorm(n),
    x2  = 0.6 * rnorm(n),
    cat = factor(sample(c("A", "B", "C", "D"), n, replace = TRUE)),
    x3  = runif(n, -2, 2)
  )
  # Correlate x2 with x1 explicitly to verify efficiency under correlated background!
  df$x2 <- 0.7 * df$x1 + 0.5 * df$x2
  y_prob <- stats::plogis(1.2 * df$x1 - 0.9 * df$x2 + ifelse(df$cat == "A", 0.8, -0.4) + 0.6 * df$x1 * df$x2)
  df$y <- factor(stats::rbinom(n, 1L, y_prob), levels = c(0L, 1L))

  m1 <- ranger::ranger(y ~ x1 + x2, data = df, num.trees = 80L, probability = TRUE, seed = 1L, num.threads = 1L)
  m2 <- ranger::ranger(y ~ x1 + cat, data = df, num.trees = 80L, probability = TRUE,
                       respect.unordered.factors = "partition", seed = 2L, num.threads = 1L)
  m3 <- ranger::ranger(y ~ x2 + x3, data = df, num.trees = 80L, probability = TRUE, seed = 3L, num.threads = 1L)

  bg <- df[1:40, c("x1", "x2", "cat", "x3")]
  qs <- df[41:65, c("x1", "x2", "cat", "x3")]
  qs$x3[5L] <- NA_real_ # verify exact NA propagation!

  # 1. Single bivariate model (continuous x continuous): compare to exact brute-force interventional formula
  sh1_1t <- bivrf_shapley(m1, background = bg[, c("x1", "x2")], newdata = qs[, c("x1", "x2")],
                          positive_class = "1", return_interactions = TRUE, n_threads = 1L)
  sh1_2t <- bivrf_shapley(m1, background = bg[, c("x1", "x2")], newdata = qs[, c("x1", "x2")],
                          positive_class = "1", return_interactions = TRUE, n_threads = 2L)
  expect_s3_class(sh1_1t, "bivrf_shapley")
  expect_equal(sh1_1t$shapley, sh1_2t$shapley, tolerance = 1e-15)
  expect_equal(sh1_1t$interactions, sh1_2t$interactions, tolerance = 1e-15)

  # Brute-force reference via native predict_biv_rf(engine = "direct")
  pred_bg <- predict_biv_rf(m1, newdata = bg[, c("x1", "x2")], positive_class = "1", engine = "direct")
  phi0_ref <- mean(pred_bg)
  expect_equal(sh1_1t$baseline, phi0_ref, tolerance = 1e-12)

  for (i in 1:6) {
    fx <- unname(as.numeric(predict_biv_rf(m1, newdata = qs[i, c("x1", "x2")], positive_class = "1", engine = "direct")))
    df_e1 <- data.frame(x1 = rep(qs$x1[i], nrow(bg)), x2 = bg$x2)
    df_e2 <- data.frame(x1 = bg$x1, x2 = rep(qs$x2[i], nrow(bg)))
    e1 <- mean(predict_biv_rf(m1, newdata = df_e1, positive_class = "1", engine = "direct"))
    e2 <- mean(predict_biv_rf(m1, newdata = df_e2, positive_class = "1", engine = "direct"))
    p1_ref <- 0.5 * ((e1 - phi0_ref) + (fx - e2))
    p2_ref <- 0.5 * ((e2 - phi0_ref) + (fx - e1))
    in_ref <- fx - e1 - e2 + phi0_ref
    expect_equal(unname(sh1_1t$shapley[i, "x1"]), p1_ref, tolerance = 1e-12)
    expect_equal(unname(sh1_1t$shapley[i, "x2"]), p2_ref, tolerance = 1e-12)
    expect_equal(unname(sh1_1t$interactions[i, 1L]), in_ref, tolerance = 1e-12)
  }

  # 2. Full weighted ESM bundle (continuous + unordered categorical partition!)
  bnd <- as_biv_esm_bundle(list(m1, m2, m3), weights = c(0.5, 0.3, 0.2), positive_class = "1")
  sh_esm <- bivrf_shapley(bnd, background = bg, newdata = qs, scale = 1000,
                          return_interactions = TRUE, n_threads = 2L)
  pred_dir <- as.numeric(predict_biv_esm(bnd, env_data = qs, scale = 1000, engine = "direct"))

  ok <- is.finite(pred_dir)
  expect_true(is.na(sh_esm$pred[5L]) && all(is.na(sh_esm$shapley[5L, ])))
  expect_equal(sh_esm$pred[ok], as.numeric(pred_dir[ok]), tolerance = 1e-11)
  expect_equal(sh_esm$baseline + rowSums(sh_esm$shapley[ok, ]), as.numeric(pred_dir[ok]), tolerance = 1e-11)
  expect_lt(sh_esm$metadata$max_efficiency_err, 1e-11)

  # 3. Survives saveRDS / readRDS lazy XPtr rebuild identically!
  tf <- tempfile(fileext = ".rds")
  on.exit(unlink(tf), add = TRUE)
  saveRDS(bnd, tf)
  bnd2 <- readRDS(tf)
  sh_re <- bivrf_shapley(bnd2, background = bg, newdata = qs, scale = 1000,
                         return_interactions = TRUE, n_threads = 1L)
  expect_equal(sh_re$shapley, sh_esm$shapley, tolerance = 1e-14)
  expect_equal(sh_re$interactions, sh_esm$interactions, tolerance = 1e-14)
})

test_that("bivrf_shapley streams chunked terra::SpatRaster stacks cleanly", {
  skip_if_not_installed("ranger")
  skip_if_not_installed("terra")
  set.seed(7)
  df <- data.frame(x1 = rnorm(80), x2 = rnorm(80), x3 = rnorm(80))
  df$y <- 2 * df$x1 - df$x2 + 0.5 * df$x3 + rnorm(80, 0, 0.2)
  m1 <- ranger::ranger(y ~ x1 + x2, data = df, num.trees = 50L, seed = 1L, num.threads = 1L)
  m2 <- ranger::ranger(y ~ x2 + x3, data = df, num.trees = 50L, seed = 2L, num.threads = 1L)
  bnd <- as_biv_esm_bundle(list(m1, m2), weights = c(0.6, 0.4))

  r_t <- terra::rast(nrows = 12, ncols = 10, xmin = 0, xmax = 10, ymin = 0, ymax = 12)
  r1 <- terra::rast(r_t); terra::values(r1) <- rnorm(120)
  r2 <- terra::rast(r_t); terra::values(r2) <- rnorm(120)
  r3 <- terra::rast(r_t); terra::values(r3) <- rnorm(120)
  terra::values(r2)[c(1L, 55L)] <- NA_real_
  stk <- c(r1, r2, r3); names(stk) <- c("x1", "x2", "x3")

  sh_r <- bivrf_shapley(bnd, background = df[, c("x1", "x2", "x3")], newdata = stk,
                        chunk_rows = 4L, return_interactions = TRUE, n_threads = 2L)
  expect_true(inherits(sh_r$shapley, "SpatRaster"))
  expect_equal(terra::nlyr(sh_r$shapley), 3L)
  expect_equal(terra::nlyr(sh_r$interactions), 2L)
  expect_lt(sh_r$metadata$max_efficiency_err, 1e-12)
  expect_true(all(is.na(terra::values(sh_r$shapley, mat = TRUE)[c(1L, 55L), ])))
})
