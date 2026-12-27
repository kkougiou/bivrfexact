test_that("predict_biv_esm matches exact weighted native predict() with NA propagation, caching, and thresholding", {
  skip_if_not_installed("randomForest")
  skip_if_not_installed("ranger")
  set.seed(901)

  # 4 predictors: clim1, lulc1, topo1, soil1 -> 6 bivariate pairs (2 dropped via <=0 / NA weights!)
  n_tr <- 180
  df_tr <- data.frame(
    clim1 = rnorm(n_tr, 12, 3),
    lulc1 = rnorm(n_tr, 500, 200),
    topo1 = rnorm(n_tr, 1000, 300),
    soil1 = rnorm(n_tr, 6.5, 0.5),
    y     = factor(sample(c("0", "1"), n_tr, TRUE), levels = c("0", "1"))
  )

  pairs <- list(
    c("clim1", "lulc1"), # dynamic-dynamic (6 unique scenarios)
    c("clim1", "topo1"), # climate-static  (3 unique scenarios)
    c("lulc1", "topo1"), # lulc-static     (2 unique scenarios)
    c("topo1", "soil1"), # static-static   (1 unique scenario)
    c("clim1", "soil1"), # weight = 0 -> dropped!
    c("lulc1", "soil1")  # weight = NA -> dropped!
  )

  rf_mods <- lapply(pairs, function(pv) {
    randomForest::randomForest(stats::reformulate(pv, "y"), data = df_tr, ntree = 50)
  })
  rg_mods <- lapply(pairs, function(pv) {
    ranger::ranger(stats::reformulate(pv, "y"), data = df_tr, num.trees = 50, probability = TRUE, num.threads = 1L, seed = 9)
  })
  wts <- c(0.45, 0.30, 0.15, 0.10, 0.0, NA_real_)

  bun_rf <- as_biv_esm_bundle(rf_mods, weights = wts, vars = c("clim1", "lulc1", "topo1", "soil1"), positive_class = "1")
  bun_rg <- as_biv_esm_bundle(rg_mods, weights = wts, vars = c("clim1", "lulc1", "topo1", "soil1"), positive_class = "1")
  expect_equal(bun_rf$n_models, 4L)
  expect_equal(bun_rf$dropped_zero_weight, 2L)

  # Build 6 scenarios = 3 climates (C1, C2, C3) x 2 LULCs (L1, L2), with static topo1 & soil1
  n_cells <- 300
  sc_names <- c("C1_L1", "C1_L2", "C2_L1", "C2_L2", "C3_L1", "C3_L2")
  c_base <- lapply(1:3, function(i) rnorm(n_cells, 12 + i, 3))
  l_base <- lapply(1:2, function(i) rnorm(n_cells, 500 + 80 * i, 200))
  t_stat <- rnorm(n_cells, 1000, 300)
  s_stat <- rnorm(n_cells, 6.5, 0.5)

  env_list <- list(
    clim1 = cbind(c_base[[1]], c_base[[1]], c_base[[2]], c_base[[2]], c_base[[3]], c_base[[3]]),
    lulc1 = cbind(l_base[[1]], l_base[[2]], l_base[[1]], l_base[[2]], l_base[[1]], l_base[[2]]),
    topo1 = matrix(t_stat, nrow = n_cells, ncol = 6),
    soil1 = matrix(s_stat, nrow = n_cells, ncol = 6)
  )
  for (v in names(env_list)) colnames(env_list[[v]]) <- sc_names
  # Inject NA in soil1 at row 10 (all scenarios) and clim1 at row 20 across climate C2 (cols 3 & 4)
  env_list$soil1[10, ] <- NA_real_
  env_list$clim1[20, c(3, 4)] <- NA_real_

  sc_keys <- list(
    clim1 = c("C1", "C1", "C2", "C2", "C3", "C3"),
    lulc1 = c("L1", "L2", "L1", "L2", "L1", "L2"),
    topo1 = rep("S", 6),
    soil1 = rep("S", 6)
  )

  # Compare auto_cache vs explicit scenario_keys vs uncached vs direct!
  p_auto   <- predict_biv_esm(bun_rf, env_list, auto_cache_columns = TRUE, scale = 1000, threshold = 500, return_stats = TRUE)
  p_keys   <- predict_biv_esm(bun_rf, env_list, scenario_keys = sc_keys, scale = 1000, threshold = 500, return_stats = TRUE)
  p_nocach <- predict_biv_esm(bun_rf, env_list, auto_cache_columns = FALSE, scale = 1000, threshold = 500)
  p_direct <- predict_biv_esm(bun_rf, env_list, auto_cache_columns = FALSE, scale = 1000, threshold = 500, engine = "direct")

  expect_identical(p_auto$predictions, p_keys$predictions)
  expect_identical(p_auto$predictions, p_nocach$predictions)
  expect_identical(p_auto$predictions, p_direct$predictions)
  expect_identical(p_auto$binary, p_direct$binary)
  expect_identical(p_auto$stats$n_unique_scenarios, c(6L, 3L, 2L, 1L))
  expect_identical(p_keys$stats$n_unique_scenarios, c(6L, 3L, 2L, 1L))
  expect_true(all(is.na(p_auto$predictions[10, ])))
  expect_true(all(is.na(p_auto$binary[10, ])))
  expect_true(is.na(p_auto$predictions[20, 3]))

  # Exact parity against native predict.randomForest loop across all 6 scenarios
  for (sc in 1:6) {
    df_sc <- as.data.frame(lapply(env_list, function(m) m[, sc]))
    ok <- complete.cases(df_sc)
    acc_ref <- numeric(sum(ok))
    for (pi in 1:4) {
      acc_ref <- acc_ref + wts[pi] * (predict(rf_mods[[pi]], newdata = df_sc[ok, pairs[[pi]], drop = FALSE], type = "prob")[, "1"] * 1000)
    }
    ref_sc <- unname(acc_ref / sum(wts[1:4]))
    got_sc <- unname(p_auto$predictions[ok, sc])
    expect_equal(got_sc, ref_sc, tolerance = 1e-12)
    expect_identical(unname(p_auto$binary[ok, sc]), as.integer(got_sc >= 500))
    non_tie <- abs(ref_sc - 500) > 1e-10
    expect_identical(unname(p_auto$binary[ok, sc])[non_tie], as.integer(ref_sc[non_tie] >= 500))
  }

  # Exact parity for ranger ESM bundle against native predict.ranger loop
  p_rg <- predict_biv_esm(bun_rg, env_list, auto_cache_columns = TRUE, scale = 1.0)
  for (sc in 1:6) {
    df_sc <- as.data.frame(lapply(env_list, function(m) m[, sc]))
    ok <- complete.cases(df_sc)
    acc_ref <- numeric(sum(ok))
    for (pi in 1:4) {
      acc_ref <- acc_ref + wts[pi] * predict(rg_mods[[pi]], data = df_sc[ok, pairs[[pi]], drop = FALSE], num.threads = 1L)$predictions[, "1"]
    }
    ref_sc <- unname(acc_ref / sum(wts[1:4]))
    expect_equal(unname(p_rg[ok, sc]), ref_sc, tolerance = 1e-14)
  }
})

test_that("chunked predict_biv_esm_raster matches in-memory predict_biv_esm bit-for-bit", {
  skip_if_not_installed("randomForest")
  skip_if_not_installed("terra")
  set.seed(902)

  df_tr <- data.frame(
    v1 = rnorm(120), v2 = rnorm(120), v3 = rnorm(120),
    y  = factor(sample(c("0", "1"), 120, TRUE), levels = c("0", "1"))
  )
  mods <- list(
    randomForest::randomForest(y ~ v1 + v2, data = df_tr, ntree = 40),
    randomForest::randomForest(y ~ v1 + v3, data = df_tr, ntree = 40),
    randomForest::randomForest(y ~ v2 + v3, data = df_tr, ntree = 40)
  )
  bun <- as_biv_esm_bundle(mods, weights = c(0.5, 0.3, 0.2), positive_class = "1")

  # 17 x 13 raster (221 cells) x 3 scenarios with an all-NA row chunk (rows 6..7)
  nr <- 17; nc <- 13; ncell_tot <- nr * nc
  make_sc <- function(shift) {
    r <- terra::rast(nrows = nr, ncols = nc, xmin = 0, xmax = 13, ymin = 0, ymax = 17, nlyrs = 3)
    names(r) <- c("v1", "v2", "v3")
    m <- cbind(rnorm(ncell_tot, shift), rnorm(ncell_tot, -shift), rnorm(ncell_tot))
    # All-NA band across rows 6..7
    na_rows <- ((5L * nc) + 1L):(7L * nc)
    m[na_rows, 1] <- NA_real_
    m[1, 2] <- NA_real_
    terra::values(r) <- m
    r
  }
  r_list <- list(cur = make_sc(0), fut1 = make_sc(0.5), fut2 = make_sc(1.0))

  # In-memory matrix ground truth
  env_mat <- lapply(c("v1", "v2", "v3"), function(v) {
    m <- sapply(r_list, function(r) terra::values(r[[v]], mat = FALSE))
    colnames(m) <- names(r_list)
    m
  })
  names(env_mat) <- c("v1", "v2", "v3")
  ref_mat <- predict_biv_esm(bun, env_mat, scale = 1000)

  # Tiny chunk_cells = 30 (forces 8+ row chunks including boundary & all-NA chunks!)
  r_mem <- predict_biv_esm_raster(bun, r_list, chunk_cells = 30L, scale = 1000)
  expect_identical(names(r_mem), names(r_list))
  expect_equal(unname(terra::values(r_mem, mat = TRUE)), unname(ref_mat), tolerance = 0)

  # Disk streaming GeoTIFF + thresholding
  tf <- tempfile(fileext = ".tif")
  on.exit(unlink(tf), add = TRUE)
  r_disk <- predict_biv_esm_raster(bun, r_list, filename = tf, overwrite = TRUE,
                                   chunk_cells = 40L, scale = 1000, threshold = 500)
  ref_bin <- ifelse(is.na(ref_mat), NA_real_, as.numeric(ref_mat >= 500))
  expect_equal(unname(terra::values(r_disk, mat = TRUE)), unname(ref_bin), tolerance = 0)
})
