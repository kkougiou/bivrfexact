##============================================================================##
## Specification Tests Scaled Above IMOS & OpenMP Thresholds (CARB-049) ----
##============================================================================##

.spec_biv_make_data <- function(n = 120L, seed = 20261201L) {
  set.seed(seed)
  x1 <- stats::rnorm(n, mean = 12, sd = 4)
  x2 <- stats::rnorm(n, mean = 650, sd = 180)
  x3 <- stats::rnorm(n)
  lin <- 0.45 * (x1 - 12) - 0.008 * (x2 - 650) + 0.002 * (x1 - 12) * (x2 - 650)
  y_num <- stats::rbinom(n, 1L, stats::plogis(lin))
  data.frame(
    y_fac = factor(y_num, levels = c(0L, 1L)),
    y_num = as.numeric(y_num),
    x1 = x1,
    x2 = x2,
    x3 = x3,
    stringsAsFactors = FALSE
  )
}

##============================================================================##
## SPEC-BIV-01: Exact <= split boundaries, IEEE-754 extremes, IMOS & OMP ----
##============================================================================##
test_that("SPEC-BIV-01: exact <= split boundaries, IEEE-754 extremes, and IMOS/OpenMP 1T==2T", {
  skip_if_not_installed("randomForest")
  skip_if_not_installed("ranger")

  df <- .spec_biv_make_data(120L, seed = 101L)
  set.seed(102L)
  rf_cls <- randomForest::randomForest(y_fac ~ x1 + x2, data = df, ntree = 100L)
  rg_prb <- ranger::ranger(
    y_fac ~ x1 + x2, data = df, probability = TRUE,
    num.trees = 100L, num.threads = 1L, seed = 103L
  )

  rf_splits <- unique(as.numeric(rf_cls$forest$xbestsplit))
  rf_splits <- rf_splits[is.finite(rf_splits) & rf_splits != 0]
  s1 <- rf_splits[seq_len(min(15L, length(rf_splits)))]
  eps <- .Machine$double.eps

  # Boundary/extreme prefix followed by >= 8192 queries to trigger BOTH IMOS (>= 1024)
  # and OpenMP lookup/direct block parallelism (>= 8192 / > 2048).
  set.seed(104L)
  q_x1_edge <- c(s1, s1 * (1 - eps), s1 * (1 + eps), 0.0, -0.0, -Inf, Inf, NA_real_)
  q_x2_edge <- rep_len(c(650.0, 0.0, -0.0, -Inf, Inf, 500.0, 800.0, NA_real_), length(q_x1_edge))
  n_bulk <- 8200L
  q_df <- data.frame(
    x1 = c(q_x1_edge, stats::rnorm(n_bulk, 12, 4)),
    x2 = c(q_x2_edge, stats::rnorm(n_bulk, 650, 180))
  )
  n_edge <- length(q_x1_edge)
  edge_df <- q_df[seq_len(n_edge), , drop = FALSE]
  ok_fin <- is.finite(edge_df$x1) & is.finite(edge_df$x2)
  ok_non_na <- !is.na(edge_df$x1) & !is.na(edge_df$x2)

  cm_rf <- compile_biv_rf(rf_cls)
  cm_rg <- compile_biv_rf(rg_prb)

  # IMOS activation + 1T == 2T bit-identity (CRAN-safe, genuinely multi-threaded)
  pr_rf_1t <- predict_biv_rf(cm_rf, newdata = q_df, positive_class = "1",
                             n_threads = 1L, return_stats = TRUE)
  pr_rf_2t <- predict_biv_rf(cm_rf, newdata = q_df, positive_class = "1",
                             n_threads = 2L, return_stats = TRUE)
  pr_rg_1t <- predict_biv_rf(cm_rg, newdata = q_df, positive_class = "1",
                             n_threads = 1L, return_stats = TRUE)
  pr_rg_2t <- predict_biv_rf(cm_rg, newdata = q_df, positive_class = "1",
                             n_threads = 2L, return_stats = TRUE)

  expect_identical(pr_rf_1t$stats$engine_used, "exact_imos_lut")
  expect_identical(pr_rg_1t$stats$engine_used, "exact_imos_lut")
  expect_identical(pr_rf_1t$predictions, pr_rf_2t$predictions)
  expect_identical(pr_rg_1t$predictions, pr_rg_2t$predictions)

  # Direct engine OpenMP 1T == 2T bit-identity above block threshold
  pr_rg_dir1 <- predict_biv_rf(cm_rg, newdata = q_df, positive_class = "1",
                               engine = "direct", n_threads = 1L)
  pr_rg_dir2 <- predict_biv_rf(cm_rg, newdata = q_df, positive_class = "1",
                               engine = "direct", n_threads = 2L)
  expect_identical(pr_rg_dir1, pr_rg_dir2)
  expect_lte(max(abs(pr_rg_1t$predictions[!is.na(pr_rg_1t$predictions)] -
                       pr_rg_dir1[!is.na(pr_rg_dir1)])), 1e-14)

  # Upstream boundary parity
  ref_rf <- as.numeric(stats::predict(rf_cls, newdata = edge_df[ok_fin, , drop = FALSE], type = "prob")[, "1"])
  expect_true(all(is.na(pr_rf_1t$predictions[seq_len(n_edge)][!ok_non_na])))
  expect_lte(max(abs(as.numeric(pr_rf_1t$predictions[seq_len(n_edge)][ok_fin]) - ref_rf)), 1e-14)

  ref_rg <- as.numeric(stats::predict(rg_prb, data = edge_df[ok_non_na, , drop = FALSE], num.threads = 1L)$predictions[, "1"])
  expect_true(all(is.na(pr_rg_1t$predictions[seq_len(n_edge)][!ok_non_na])))
  expect_lte(max(abs(as.numeric(pr_rg_1t$predictions[seq_len(n_edge)][ok_non_na]) - ref_rg)), 1e-14)
})

test_that("SPEC-BIV-01: thread-invariant bit-identity above IMOS/OpenMP thresholds", {
  workers <- stress_threads(4L)
  skip_if_not_installed("ranger")
  df <- .spec_biv_make_data(120L, seed = 101L)
  rg_prb <- ranger::ranger(y_fac ~ x1 + x2, data = df, probability = TRUE,
                           num.trees = 80L, num.threads = 1L, seed = 103L)
  set.seed(105L)
  q_df <- data.frame(x1 = stats::rnorm(8200L, 12, 4), x2 = stats::rnorm(8200L, 650, 180))
  p1 <- predict_biv_rf(rg_prb, newdata = q_df, positive_class = "1", n_threads = 1L)
  p_parallel <- predict_biv_rf(rg_prb, newdata = q_df, positive_class = "1", n_threads = workers)
  expect_identical(p1, p_parallel)
})

##============================================================================##
## SPEC-BIV-03: Fused aggregation, weighted median ties & OpenMP >= 16384 ----
##============================================================================##
test_that("SPEC-BIV-03: fused mean, committee, median ties and SD match oracle above OMP thresholds", {
  skip_if_not_installed("ranger")

  df <- .spec_biv_make_data(150L, seed = 301L)
  m1 <- ranger::ranger(y_fac ~ x1 + x2, data = df, probability = TRUE, num.trees = 60L, num.threads = 1L, seed = 302L)
  m2 <- ranger::ranger(y_fac ~ x1 + x3, data = df, probability = TRUE, num.trees = 60L, num.threads = 1L, seed = 303L)
  m3 <- ranger::ranger(y_fac ~ x2 + x3, data = df, probability = TRUE, num.trees = 60L, num.threads = 1L, seed = 304L)
  m4 <- ranger::ranger(y_fac ~ x1 + x2, data = df, probability = TRUE, num.trees = 60L, num.threads = 1L, seed = 305L)

  # Exact half-weight tie weights: 0.1 + 0.4 == 0.5 == 0.2 + 0.3
  w <- c(0.1, 0.2, 0.3, 0.4)
  bundle <- as_biv_esm_bundle(
    models = list(m1, m2, m3, m4),
    weights = w,
    vars = c("x1", "x2", "x3"),
    positive_class = "1"
  )

  # 4100 rows x 4 scenarios = 16,400 cells (>= 16,384 fused mean/Welford OMP & >= 4096 median OMP)
  set.seed(306L)
  nq <- 4100L
  x1_s1 <- stats::rnorm(nq, 12, 4); x1_s2 <- x1_s1 + 2.0; x1_s4 <- x1_s1 - 1.5
  x2_s1 <- stats::rnorm(nq, 650, 180)
  x3_s1 <- stats::rnorm(nq)
  vm <- list(
    x1 = cbind(S1 = x1_s1, S2 = x1_s2, S3 = x1_s1, S4 = x1_s4),
    x2 = cbind(S1 = x2_s1, S2 = x2_s1, S3 = x2_s1, S4 = x2_s1),
    x3 = cbind(S1 = x3_s1, S2 = x3_s1, S3 = x3_s1, S4 = x3_s1)
  )

  thr <- c(0.45, 0.50, 0.55, 0.40)
  res_mean1 <- predict_biv_esm(bundle, vm, agg = "mean", return_sd = TRUE, return_stats = TRUE, n_threads = 1L)
  res_mean2 <- predict_biv_esm(bundle, vm, agg = "mean", return_sd = TRUE, n_threads = 2L)
  res_comm1 <- predict_biv_esm(bundle, vm, agg = "committee", pair_thresholds = thr, return_sd = TRUE, n_threads = 1L)
  res_comm2 <- predict_biv_esm(bundle, vm, agg = "committee", pair_thresholds = thr, return_sd = TRUE, n_threads = 2L)
  res_med1  <- predict_biv_esm(bundle, vm, agg = "median", return_sd = TRUE, n_threads = 1L)
  res_med2  <- predict_biv_esm(bundle, vm, agg = "median", return_sd = TRUE, n_threads = 2L)

  expect_true(all(res_mean1$stats$engine_used == "exact_imos_lut"))
  expect_identical(res_mean1$predictions, res_mean2$predictions)
  expect_identical(res_mean1$sd, res_mean2$sd)
  expect_identical(res_comm1$predictions, res_comm2$predictions)
  expect_identical(res_comm1$sd, res_comm2$sd)
  expect_identical(res_med1$predictions, res_med2$predictions)
  expect_identical(res_med1$sd, res_med2$sd)
  expect_identical(res_mean1$predictions[, "S1"], res_mean1$predictions[, "S3"])

  # Independent R oracle on first 100 rows of scenario S1
  idx <- seq_len(100L)
  q1 <- data.frame(x1 = x1_s1[idx], x2 = x2_s1[idx], x3 = x3_s1[idx])
  P1 <- cbind(
    stats::predict(m1, data = q1, num.threads = 1L)$predictions[, "1"],
    stats::predict(m2, data = q1, num.threads = 1L)$predictions[, "1"],
    stats::predict(m3, data = q1, num.threads = 1L)$predictions[, "1"],
    stats::predict(m4, data = q1, num.threads = 1L)$predictions[, "1"]
  )
  mu_ref <- as.numeric(P1 %*% w) / sum(w)
  sd_ref <- sqrt(as.numeric(((P1 - mu_ref)^2) %*% w) / sum(w))
  cm_ref <- as.numeric((sweep(P1, 2L, thr, `>=`) * 1.0) %*% w) / sum(w)

  wmed_oracle <- function(vals, wts) {
    ord <- order(vals)
    v <- vals[ord]; ww <- wts[ord]
    cs <- cumsum(ww); hw <- 0.5 * sum(ww)
    k <- which(cs >= hw - 1e-14 * max(1.0, hw))[1L]
    if (abs(cs[k] - hw) <= 1e-14 * max(1.0, hw) && k < length(v)) {
      0.5 * (v[k] + v[k + 1L])
    } else {
      v[k]
    }
  }
  med_ref <- apply(P1, 1L, wmed_oracle, wts = w)

  expect_lte(max(abs(res_mean1$predictions[idx, "S1"] - mu_ref)), 1e-14)
  expect_lte(max(abs(res_mean1$sd[idx, "S1"] - sd_ref)), 1e-14)
  expect_lte(max(abs(res_comm1$predictions[idx, "S1"] - cm_ref)), 1e-14)
  expect_lte(max(abs(res_med1$predictions[idx, "S1"] - med_ref)), 1e-14)
})

test_that("SPEC-BIV-03: thread-invariant fused median/mean above OMP thresholds", {
  workers <- stress_threads(4L)
  skip_if_not_installed("ranger")
  df <- .spec_biv_make_data(150L, seed = 301L)
  m1 <- ranger::ranger(y_fac ~ x1 + x2, data = df, probability = TRUE, num.trees = 40L, num.threads = 1L, seed = 302L)
  m2 <- ranger::ranger(y_fac ~ x1 + x3, data = df, probability = TRUE, num.trees = 40L, num.threads = 1L, seed = 303L)
  bundle <- as_biv_esm_bundle(list(m1, m2), weights = c(0.6, 0.4), vars = c("x1", "x2", "x3"), positive_class = "1")
  set.seed(307L)
  vm <- list(
    x1 = matrix(stats::rnorm(4100L * 4L, 12, 4), 4100L, 4L),
    x2 = matrix(stats::rnorm(4100L * 4L, 650, 180), 4100L, 4L),
    x3 = matrix(stats::rnorm(4100L * 4L), 4100L, 4L)
  )
  p1 <- predict_biv_esm(bundle, vm, agg = "median", return_sd = TRUE, n_threads = 1L)
  p_parallel <- predict_biv_esm(bundle, vm, agg = "median", return_sd = TRUE, n_threads = workers)
  expect_identical(p1$predictions, p_parallel$predictions)
  expect_identical(p1$sd, p_parallel$sd)
})

##============================================================================##
## SPEC-BIV-04: Closed-form interventional Shapley brute-force & OMP >= 2048 ----
##============================================================================##
test_that("SPEC-BIV-04: closed-form interventional Shapley matches brute force and OMP 1T==2T", {
  skip_if_not_installed("randomForest")
  skip_if_not_installed("ranger")

  df <- .spec_biv_make_data(120L, seed = 401L)
  df$dummy <- stats::rnorm(nrow(df))
  set.seed(402L)
  m1 <- randomForest::randomForest(y_fac ~ x1 + x2, data = df, ntree = 50L)
  m2 <- ranger::ranger(y_fac ~ x1 + x3, data = df, probability = TRUE, num.trees = 50L, num.threads = 1L, seed = 403L)
  m3 <- randomForest::randomForest(y_fac ~ x2 + x3, data = df, ntree = 50L)

  w_mod <- c(0.5, 0.3, 0.2)
  bundle <- as_biv_esm_bundle(
    models = list(m1, m2, m3),
    weights = w_mod,
    vars = c("x1", "x2", "x3", "dummy"),
    positive_class = "1"
  )

  bg <- df[seq_len(35L), c("x1", "x2", "x3", "dummy")]
  bg_w <- seq_len(nrow(bg)) / sum(seq_len(nrow(bg)))

  # 20 oracle rows + 2480 bulk rows = 2500 queries (>= 2048 Shapley query OMP threshold!)
  qry_oracle <- df[36:55, c("x1", "x2", "x3", "dummy")]
  set.seed(404L)
  qry_bulk <- data.frame(
    x1 = stats::rnorm(2480L, 12, 4),
    x2 = stats::rnorm(2480L, 650, 180),
    x3 = stats::rnorm(2480L),
    dummy = stats::rnorm(2480L)
  )
  qry <- rbind(qry_oracle, qry_bulk)

  sh_1t <- bivrf_shapley(bundle, background = bg, newdata = qry,
                         background_weights = bg_w, n_threads = 1L)
  sh_2t <- bivrf_shapley(bundle, background = bg, newdata = qry,
                         background_weights = bg_w, n_threads = 2L)
  pr_mean <- as.numeric(predict_biv_esm(bundle, env_data = qry, agg = "mean", n_threads = 1L))

  expect_identical(sh_1t$shapley, sh_2t$shapley)
  expect_identical(sh_1t$pred, sh_2t$pred)
  expect_lte(max(abs(sh_1t$baseline + rowSums(sh_1t$shapley) - pr_mean)), 1e-12)
  expect_identical(as.numeric(sh_1t$shapley[, "dummy"]), rep(0.0, nrow(qry)))

  # Brute-force oracle on the first 20 rows
  pred_mod <- function(mod, nd) {
    if (inherits(mod, "ranger")) {
      as.numeric(stats::predict(mod, data = nd, num.threads = 1L)$predictions[, "1"])
    } else {
      as.numeric(stats::predict(mod, newdata = nd, type = "prob")[, "1"])
    }
  }
  mods <- list(m1, m2, m3)
  pairs <- list(c("x1", "x2"), c("x1", "x3"), c("x2", "x3"))
  wn <- w_mod / sum(w_mod)

  n_or <- nrow(qry_oracle)
  phi_bf <- matrix(0.0, nrow = n_or, ncol = 4L, dimnames = list(NULL, c("x1", "x2", "x3", "dummy")))
  phi0_bf <- 0.0
  for (k in seq_along(mods)) {
    v1 <- pairs[[k]][1L]; v2 <- pairs[[k]][2L]
    f_bg <- pred_mod(mods[[k]], bg)
    p0_k <- sum(bg_w * f_bg)
    phi0_bf <- phi0_bf + wn[k] * p0_k
    for (i in seq_len(n_or)) {
      nd1 <- bg; nd1[[v1]] <- qry_oracle[[v1]][i]
      nd2 <- bg; nd2[[v2]] <- qry_oracle[[v2]][i]
      e1 <- sum(bg_w * pred_mod(mods[[k]], nd1))
      e2 <- sum(bg_w * pred_mod(mods[[k]], nd2))
      f_x <- pred_mod(mods[[k]], qry_oracle[i, , drop = FALSE])
      phi_bf[i, v1] <- phi_bf[i, v1] + wn[k] * 0.5 * ((e1 - p0_k) + (f_x - e2))
      phi_bf[i, v2] <- phi_bf[i, v2] + wn[k] * 0.5 * ((e2 - p0_k) + (f_x - e1))
    }
  }

  expect_lte(abs(sh_1t$baseline - phi0_bf), 1e-12)
  expect_lte(max(abs(sh_1t$shapley[seq_len(n_or), ] - phi_bf)), 1e-12)
})
