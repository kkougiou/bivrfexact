# ==============================================================================
# Reproducible Multi-Replicate Synthetic Benchmark for `bivrfexact` (v0.5.3)
# 100% synthetic data (zero external/private datasets).
#
# Benchmark contract (v0.5.2):
# - Symmetric multi-replicate timing for BOTH upstream peers and `bivrfexact`
#   (identical replicate count `n_reps` per workload; identical warmup policy:
#    0 warmup + fresh compilation per replicate on cold rows; 1 warmup call
#    before `n_reps` timed replicates on warm rows).
# - Records every individual replicate to `reps_csv` for transparent
#   distribution visualization (raincloud plots) alongside median/IQR summaries.
# - Absolute-error-bounded agreement (`max|diff| <= 1e-13`; `2^56` fixed-point
#   per-leaf bound <= 2^-57 on probability IMOS paths) verified against upstream
#   learners; bit-identical `1T == 8T` (`0.00e+00`) verified across thread counts.
# ==============================================================================

run_bivrfexact_benchmark <- function(
    out_csv = NULL,
    reps_csv = NULL,
    n_train = 240L,
    n_cells = 10000L,
    n_vars = 6L,
    n_trees = 250L,
    n_scenarios = 6L,
    n_reps_slow = 5L,
    n_reps_fast = 10L,
    seed = 2026L
) {
  library(bivrfexact)
  stopifnot(
    requireNamespace("ranger", quietly = TRUE),
    requireNamespace("randomForest", quietly = TRUE)
  )

  # Standardized high-resolution multi-replicate timer
  # - warm = TRUE: runs 1 unmeasured warmup, then `n_reps` timed replicates.
  #   If a single evaluation is < 0.04s, each replicate averages `k_inner`
  #   repeated calls to eliminate OS clock quantization while still yielding
  #   `n_reps` distinct replicate measurements.
  # - warm = FALSE (cold): 0 warmup, `n_reps` independent cold evaluations.
  bench_reps <- function(fn, n_reps = 5L, warm = TRUE, min_rep_sec = 0.04, max_inner = 25L) {
    val <- NULL
    k_inner <- 1L
    if (isTRUE(warm)) {
      t0 <- proc.time()[["elapsed"]]
      val <- fn()
      dt0 <- proc.time()[["elapsed"]] - t0
      if (dt0 < min_rep_sec) {
        k_inner <- min(max_inner, max(2L, as.integer(ceiling(min_rep_sec / max(dt0, 0.002)))))
      }
    }
    times <- numeric(n_reps)
    for (r in seq_len(n_reps)) {
      t1 <- proc.time()[["elapsed"]]
      for (ii in seq_len(k_inner)) val <- fn()
      dt <- (proc.time()[["elapsed"]] - t1) / k_inner
      times[r] <- max(dt, 1e-5)
    }
    list(times = times, med = stats::median(times), iqr = stats::IQR(times),
         q25 = unname(stats::quantile(times, 0.25)),
         q75 = unname(stats::quantile(times, 0.75)),
         k_inner = k_inner, value = val)
  }

  set.seed(seed)
  var_names <- paste0("v", seq_len(n_vars))
  train_df <- as.data.frame(matrix(stats::rnorm(n_train * n_vars), nrow = n_train, ncol = n_vars))
  names(train_df) <- var_names
  lin <- 1.1 * train_df$v1 - 0.9 * train_df$v2 + 0.6 * train_df$v3 * train_df$v4 - 0.5 * train_df$v5^2
  prob <- stats::plogis(lin)
  train_df$y <- factor(ifelse(stats::rbinom(n_train, 1L, prob) == 1L, "1", "0"), levels = c("0", "1"))

  pairs <- utils::combn(var_names, 2L, simplify = FALSE)
  n_pairs <- length(pairs)
  weights <- rep(1 / n_pairs, n_pairs)

  # Build synthetic 6-scenario landscape (v5, v6 static; v1..v4 vary across scenarios)
  env_mats <- stats::setNames(vector("list", n_vars), var_names)
  for (v in var_names) {
    base_col <- stats::rnorm(n_cells)
    mat <- matrix(NA_real_, nrow = n_cells, ncol = n_scenarios)
    if (v %in% c("v5", "v6")) {
      for (s in seq_len(n_scenarios)) mat[, s] <- base_col
    } else {
      for (s in seq_len(n_scenarios)) mat[, s] <- base_col + (s - 1L) * 0.25 + stats::rnorm(n_cells, 0, 0.05)
    }
    env_mats[[v]] <- mat
  }
  env_1 <- lapply(env_mats, function(m) m[, 1L, drop = FALSE])

  # Fit identical 15 bivariate ranger & randomForest models
  rg_mods <- lapply(seq_along(pairs), function(k) {
    fml <- stats::as.formula(paste("y ~", paste(pairs[[k]], collapse = " + ")))
    ranger::ranger(fml, data = train_df, num.trees = n_trees, probability = TRUE,
                   num.threads = 1L, seed = seed + k)
  })
  rf_mods <- lapply(seq_along(pairs), function(k) {
    set.seed(seed + 100L + k)
    fml <- stats::as.formula(paste("y ~", paste(pairs[[k]], collapse = " + ")))
    randomForest::randomForest(fml, data = train_df, ntree = n_trees, nodesize = 10L)
  })
  rf_deep <- lapply(seq_along(pairs), function(k) {
    set.seed(seed + 100L + k)
    fml <- stats::as.formula(paste("y ~", paste(pairs[[k]], collapse = " + ")))
    randomForest::randomForest(fml, data = train_df, ntree = n_trees, nodesize = 1L)
  })

  # Native peer ensemble prediction helpers
  native_ranger_esm <- function(mods, n_scen, threads) {
    out <- matrix(0, nrow = n_cells, ncol = n_scen)
    for (s in seq_len(n_scen)) {
      df_s <- as.data.frame(lapply(env_mats, function(m) m[, s]))
      for (k in seq_along(mods)) {
        out[, s] <- out[, s] + weights[k] * stats::predict(mods[[k]], data = df_s, num.threads = threads)$predictions[, "1"]
      }
    }
    out
  }
  native_rf_esm <- function(mods, n_scen) {
    out <- matrix(0, nrow = n_cells, ncol = n_scen)
    for (s in seq_len(n_scen)) {
      df_s <- as.data.frame(lapply(env_mats, function(m) m[, s]))
      for (k in seq_along(mods)) {
        out[, s] <- out[, s] + weights[k] * stats::predict(mods[[k]], newdata = df_s, type = "prob")[, "1"]
      }
    }
    out
  }

  rows <- list()
  rep_rows <- list()

  record_reps <- function(task_id, task_label, method_role, method_label, threads, times) {
    rep_rows[[length(rep_rows) + 1L]] <<- data.frame(
      package      = "bivrfexact",
      task_id      = task_id,
      task         = task_label,
      method_role  = method_role,
      method_label = method_label,
      threads      = as.integer(threads),
      rep          = seq_along(times),
      elapsed_s    = as.numeric(times),
      stringsAsFactors = FALSE
    )
  }

  ratio_summary <- function(num_vec, den_vec) {
    ratios <- as.numeric(outer(num_vec, den_vec, `/`))
    c(
      med = stats::median(ratios),
      q25 = unname(stats::quantile(ratios, 0.25)),
      q75 = unname(stats::quantile(ratios, 0.75))
    )
  }

  add_row <- function(task_id, task, peer, peer_ver, b_peer1, b_peer8, b_our1, b_our8,
                      compile_med_s, has_8t, work_scope, parity_label, parity_val,
                      d18_exact, note) {
    r1  <- ratio_summary(b_peer1$times, b_our1$times)
    r8_1 <- if (isTRUE(has_8t)) ratio_summary(b_peer1$times, b_our8$times) else c(med = NA_real_, q25 = NA_real_, q75 = NA_real_)
    r8_8 <- if (isTRUE(has_8t) && !is.null(b_peer8)) ratio_summary(b_peer8$times, b_our8$times) else c(med = NA_real_, q25 = NA_real_, q75 = NA_real_)

    record_reps(task_id, task, "peer_1t", paste0(peer, " (1T)"), 1L, b_peer1$times)
    if (!is.null(b_peer8)) {
      record_reps(task_id, task, "peer_8t", paste0(peer, " (8T)"), 8L, b_peer8$times)
    }
    record_reps(task_id, task, "our_1t", "bivrfexact (1T)", 1L, b_our1$times)
    if (isTRUE(has_8t)) {
      record_reps(task_id, task, "our_8t", "bivrfexact (8T)", 8L, b_our8$times)
    }

    rows[[length(rows) + 1L]] <<- data.frame(
      package              = "bivrfexact",
      task_id              = task_id,
      task                 = task,
      peer                 = peer,
      peer_version         = peer_ver,
      n_reps               = length(b_peer1$times),
      has_8t               = isTRUE(has_8t),
      work_scope           = work_scope,
      status               = "OK",
      peer_1t_med_s        = b_peer1$med,
      peer_1t_iqr_s        = b_peer1$iqr,
      peer_8t_med_s        = if (!is.null(b_peer8)) b_peer8$med else NA_real_,
      peer_8t_iqr_s        = if (!is.null(b_peer8)) b_peer8$iqr else NA_real_,
      our_1t_med_s         = b_our1$med,
      our_1t_iqr_s         = b_our1$iqr,
      our_8t_med_s         = if (isTRUE(has_8t)) b_our8$med else NA_real_,
      our_8t_iqr_s         = if (isTRUE(has_8t)) b_our8$iqr else NA_real_,
      compile_med_s        = compile_med_s,
      speedup_1t_med       = unname(r1["med"]),
      speedup_1t_q25       = unname(r1["q25"]),
      speedup_1t_q75       = unname(r1["q75"]),
      speedup_8t_vs_p1_med = unname(r8_1["med"]),
      speedup_8t_vs_p1_q25 = unname(r8_1["q25"]),
      speedup_8t_vs_p1_q75 = unname(r8_1["q75"]),
      speedup_8t_vs_p8_med = unname(r8_8["med"]),
      speedup_8t_vs_p8_q25 = unname(r8_8["q25"]),
      speedup_8t_vs_p8_q75 = unname(r8_8["q75"]),
      parity_label         = parity_label,
      parity_val           = parity_val,
      d18_exact            = d18_exact,
      note                 = note,
      stringsAsFactors     = FALSE
    )
    # Preserve completed measurements if a later optional peer fails.
    if (!is.null(out_csv)) {
      dir.create(dirname(out_csv), recursive = TRUE, showWarnings = FALSE)
      utils::write.csv(do.call(rbind, rows), paste0(out_csv, ".partial"), row.names = FALSE)
    }
    if (!is.null(reps_csv)) {
      dir.create(dirname(reps_csv), recursive = TRUE, showWarnings = FALSE)
      utils::write.csv(do.call(rbind, rep_rows), paste0(reps_csv, ".partial"), row.names = FALSE)
    }
  }

  rg_ver <- as.character(utils::packageVersion("ranger"))
  rf_ver <- as.character(utils::packageVersion("randomForest"))

  cat("[bivrfexact] 1/6: 1-scenario ranger ESM (cold, incl. compile)...\n")
  b_rg1_1t <- bench_reps(function() native_ranger_esm(rg_mods, 1L, 1L), n_reps = n_reps_fast, warm = FALSE)
  b_rg1_8t <- bench_reps(function() native_ranger_esm(rg_mods, 1L, 8L), n_reps = n_reps_fast, warm = FALSE)
  b_comp_rg <- bench_reps(function() as_biv_esm_bundle(rg_mods, weights = weights, positive_class = "1"),
                          n_reps = n_reps_fast, warm = FALSE)
  b_biv1_1t <- bench_reps(function() {
    bun <- as_biv_esm_bundle(rg_mods, weights = weights, positive_class = "1")
    predict_biv_esm(bun, env_1, n_threads = 1L)
  }, n_reps = n_reps_fast, warm = FALSE)
  b_biv1_8t <- bench_reps(function() {
    bun <- as_biv_esm_bundle(rg_mods, weights = weights, positive_class = "1")
    predict_biv_esm(bun, env_1, n_threads = 8L)
  }, n_reps = n_reps_fast, warm = FALSE)
  err_rg1 <- max(abs(b_biv1_1t$value - b_rg1_1t$value))
  d18_rg1 <- max(abs(b_biv1_1t$value - b_biv1_8t$value))
  stopifnot(err_rg1 <= 1e-13, d18_rg1 == 0)

  add_row(
    task_id = "rg_1scen_cold",
    task = sprintf("1-scenario ranger ESM, cold incl. compile (%dk x %d x %dT)", n_cells / 1000L, n_pairs, n_trees),
    peer = "ranger", peer_ver = rg_ver,
    b_peer1 = b_rg1_1t, b_peer8 = b_rg1_8t, b_our1 = b_biv1_1t, b_our8 = b_biv1_8t,
    compile_med_s = b_comp_rg$med, has_8t = TRUE, work_scope = "equal_work",
    parity_label = "max|diff|", parity_val = sprintf("%.2e", err_rg1), d18_exact = (d18_rg1 == 0),
    note = sprintf("Fresh bundle compile (med %.3fs) every rep; 1T==8T bit-identical (0.00e+00)", b_comp_rg$med)
  )

  cat("[bivrfexact] 2/6 & 3/6: 6-scenario ranger ESM (cold & warm XPtr)...\n")
  b_rg6_1t_cold <- bench_reps(function() native_ranger_esm(rg_mods, n_scenarios, 1L), n_reps = n_reps_slow, warm = FALSE)
  b_rg6_8t_cold <- bench_reps(function() native_ranger_esm(rg_mods, n_scenarios, 8L), n_reps = n_reps_slow, warm = FALSE)
  b_biv6_1t_cold <- bench_reps(function() {
    bun <- as_biv_esm_bundle(rg_mods, weights = weights, positive_class = "1")
    predict_biv_esm(bun, env_mats, n_threads = 1L)
  }, n_reps = n_reps_slow, warm = FALSE)
  b_biv6_8t_cold <- bench_reps(function() {
    bun <- as_biv_esm_bundle(rg_mods, weights = weights, positive_class = "1")
    predict_biv_esm(bun, env_mats, n_threads = 8L)
  }, n_reps = n_reps_slow, warm = FALSE)
  err_rg6 <- max(abs(b_biv6_1t_cold$value - b_rg6_1t_cold$value))
  d18_rg6 <- max(abs(b_biv6_1t_cold$value - b_biv6_8t_cold$value))
  stopifnot(err_rg6 <= 1e-13, d18_rg6 == 0)

  add_row(
    task_id = "rg_6scen_cold",
    task = sprintf("6-scenario ranger ESM, cold incl. compile (%dk x %d x %dT)", n_cells / 1000L, n_pairs, n_trees),
    peer = "ranger", peer_ver = rg_ver,
    b_peer1 = b_rg6_1t_cold, b_peer8 = b_rg6_8t_cold, b_our1 = b_biv6_1t_cold, b_our8 = b_biv6_8t_cold,
    compile_med_s = b_comp_rg$med, has_8t = TRUE, work_scope = "equal_work",
    parity_label = "max|diff|", parity_val = sprintf("%.2e", err_rg6), d18_exact = (d18_rg6 == 0),
    note = "Fresh compile + lazy XPtr every rep; 1T==8T bit-identical (0.00e+00)"
  )

  # Warm cached XPtr (symmetric 1-warmup + n_reps_slow replicates for both peer & bivrfexact)
  bun_rg_warm <- as_biv_esm_bundle(rg_mods, weights = weights, positive_class = "1")
  b_rg6_1t_warm <- bench_reps(function() native_ranger_esm(rg_mods, n_scenarios, 1L), n_reps = n_reps_slow, warm = TRUE)
  b_rg6_8t_warm <- bench_reps(function() native_ranger_esm(rg_mods, n_scenarios, 8L), n_reps = n_reps_slow, warm = TRUE)
  b_biv6_1t_warm <- bench_reps(function() predict_biv_esm(bun_rg_warm, env_mats, n_threads = 1L), n_reps = n_reps_slow, warm = TRUE)
  b_biv6_8t_warm <- bench_reps(function() predict_biv_esm(bun_rg_warm, env_mats, n_threads = 8L), n_reps = n_reps_slow, warm = TRUE)
  stopifnot(max(abs(b_biv6_1t_warm$value - b_rg6_1t_warm$value)) <= 1e-13,
            max(abs(b_biv6_1t_warm$value - b_biv6_8t_warm$value)) == 0)

  add_row(
    task_id = "rg_6scen_warm",
    task = sprintf("6-scenario ranger ESM, warm cached XPtr (%dk x %d x %dT)", n_cells / 1000L, n_pairs, n_trees),
    peer = "ranger", peer_ver = rg_ver,
    b_peer1 = b_rg6_1t_warm, b_peer8 = b_rg6_8t_warm, b_our1 = b_biv6_1t_warm, b_our8 = b_biv6_8t_warm,
    compile_med_s = 0, has_8t = TRUE, work_scope = "equal_work",
    parity_label = "max|diff|", parity_val = sprintf("%.2e", err_rg6), d18_exact = TRUE,
    note = "Symmetric 1 warmup + repeated timed calls for both; 1T==8T bit-identical (0.00e+00)"
  )

  cat("[bivrfexact] 4/6 & 5/6: 6-scenario randomForest ESM (nodesize=10 cold & warm)...\n")
  b_rf6_1t_cold <- bench_reps(function() native_rf_esm(rf_mods, n_scenarios), n_reps = n_reps_slow, warm = FALSE)
  b_comp_rf <- bench_reps(function() as_biv_esm_bundle(rf_mods, weights = weights, positive_class = "1"),
                          n_reps = n_reps_slow, warm = FALSE)
  b_bivrf_1t_cold <- bench_reps(function() {
    bun <- as_biv_esm_bundle(rf_mods, weights = weights, positive_class = "1")
    predict_biv_esm(bun, env_mats, n_threads = 1L)
  }, n_reps = n_reps_slow, warm = FALSE)
  b_bivrf_8t_cold <- bench_reps(function() {
    bun <- as_biv_esm_bundle(rf_mods, weights = weights, positive_class = "1")
    predict_biv_esm(bun, env_mats, n_threads = 8L)
  }, n_reps = n_reps_slow, warm = FALSE)
  err_rf6 <- max(abs(b_bivrf_1t_cold$value - b_rf6_1t_cold$value))
  d18_rf6 <- max(abs(b_bivrf_1t_cold$value - b_bivrf_8t_cold$value))
  stopifnot(err_rf6 <= 1e-13, d18_rf6 == 0)

  add_row(
    task_id = "rf_6scen_cold",
    task = sprintf("6-scenario randomForest ESM, cold (nodesize=10; %dk)", n_cells / 1000L),
    peer = "randomForest", peer_ver = rf_ver,
    b_peer1 = b_rf6_1t_cold, b_peer8 = NULL, b_our1 = b_bivrf_1t_cold, b_our8 = b_bivrf_8t_cold,
    compile_med_s = b_comp_rf$med, has_8t = TRUE, work_scope = "equal_work",
    parity_label = "max|diff|", parity_val = sprintf("%.2e", err_rf6), d18_exact = (d18_rf6 == 0),
    note = "Fresh compile every rep; randomForest is 1T-only; 1T==8T bit-identical"
  )

  bun_rf_warm <- as_biv_esm_bundle(rf_mods, weights = weights, positive_class = "1")
  b_rf6_1t_warm <- bench_reps(function() native_rf_esm(rf_mods, n_scenarios), n_reps = n_reps_slow, warm = TRUE)
  b_bivrf_1t_warm <- bench_reps(function() predict_biv_esm(bun_rf_warm, env_mats, n_threads = 1L), n_reps = n_reps_slow, warm = TRUE)
  b_bivrf_8t_warm <- bench_reps(function() predict_biv_esm(bun_rf_warm, env_mats, n_threads = 8L), n_reps = n_reps_slow, warm = TRUE)
  stopifnot(max(abs(b_bivrf_1t_warm$value - b_rf6_1t_warm$value)) <= 1e-13,
            max(abs(b_bivrf_1t_warm$value - b_bivrf_8t_warm$value)) == 0)

  add_row(
    task_id = "rf_6scen_warm",
    task = sprintf("6-scenario randomForest ESM, warm (nodesize=10; %dk)", n_cells / 1000L),
    peer = "randomForest", peer_ver = rf_ver,
    b_peer1 = b_rf6_1t_warm, b_peer8 = NULL, b_our1 = b_bivrf_1t_warm, b_our8 = b_bivrf_8t_warm,
    compile_med_s = 0, has_8t = TRUE, work_scope = "equal_work",
    parity_label = "max|diff|", parity_val = sprintf("%.2e", err_rf6), d18_exact = TRUE,
    note = "Symmetric warmup + cached XPtr; randomForest is 1T-only; 1T==8T bit-identical"
  )

  cat("[bivrfexact] 6/6: 6-scenario deep trees (nodesize=1, n_train=", n_train, ")...\n", sep = "")
  b_rf_deep <- bench_reps(function() native_rf_esm(rf_deep, n_scenarios), n_reps = n_reps_slow, warm = FALSE)
  b_biv_deep_1t <- bench_reps(function() {
    bun <- as_biv_esm_bundle(rf_deep, weights = weights, positive_class = "1")
    predict_biv_esm(bun, env_mats, n_threads = 1L)
  }, n_reps = n_reps_slow, warm = FALSE)
  b_biv_deep_8t <- bench_reps(function() {
    bun <- as_biv_esm_bundle(rf_deep, weights = weights, positive_class = "1")
    predict_biv_esm(bun, env_mats, n_threads = 8L)
  }, n_reps = n_reps_slow, warm = FALSE)
  deep_stats <- predict_biv_esm(
    as_biv_esm_bundle(rf_deep, weights = weights, positive_class = "1"),
    env_mats, n_threads = 1L, return_stats = TRUE
  )$stats
  deep_eng <- paste(unique(deep_stats$engine_used), collapse = "/")
  err_deep <- max(abs(b_biv_deep_1t$value - b_rf_deep$value))
  d18_deep <- max(abs(b_biv_deep_1t$value - b_biv_deep_8t$value))
  stopifnot(err_deep <= 1e-13, d18_deep == 0)

  add_row(
    task_id = "rf_6scen_deep",
    task = sprintf("6-scenario unpruned deep trees (nodesize=1, cold; %dk)", n_cells / 1000L),
    peer = "randomForest", peer_ver = rf_ver,
    b_peer1 = b_rf_deep, b_peer8 = NULL, b_our1 = b_biv_deep_1t, b_our8 = b_biv_deep_8t,
    compile_med_s = 0, has_8t = TRUE, work_scope = "equal_work",
    parity_label = "max|diff|", parity_val = sprintf("%.2e", err_deep), d18_exact = (d18_deep == 0),
    note = sprintf("Unpruned deep trees (nodesize=1, n_train=%d, fresh cold compile); actual engine_used=%s (median grid=%.2e cells); see run_bivrfexact_regime_benchmark() for n_train >= 1000 direct fallback",
                   n_train, deep_eng, stats::median(deep_stats$cartesian_bound, na.rm = TRUE))
  )

  # Genuine biomod2-fitted forests, evaluated on exactly the same query cells.
  if (requireNamespace("biomod2", quietly = TRUE)) {
    # This upstream version resolves ModelsTable from its attached package.
    suppressPackageStartupMessages(library("biomod2", character.only = TRUE))
    format_data <- getExportedValue("biomod2", "BIOMOD_FormatingData")
    fit_model <- getExportedValue("biomod2", "BIOMOD_Modeling")
    biomod_root <- tempfile("bivrfexact_biomod_", tmpdir = tempdir())
    dir.create(biomod_root)
    stopifnot(identical(
      dirname(normalizePath(biomod_root, winslash = "/")),
      normalizePath(tempdir(), winslash = "/")
    ))
    on.exit(unlink(biomod_root, recursive = TRUE), add = TRUE)
    coordinates <- cbind(seq_len(n_train), seq_len(n_train))
    response <- as.integer(train_df$y == "1")
    full_data <- format_data(
      resp.name = "allPredictors", resp.var = response,
      resp.xy = coordinates, expl.var = train_df[, var_names, drop = FALSE],
      dir.name = biomod_root
    )
    modelling_options <- list(
      RF.binary.randomForest.randomForest = list(
        for_all_datasets = list(ntree = n_trees, mtry = 2L, nodesize = 10L)
      )
    )
    model_outputs <- vector("list", n_pairs)
    native_forests <- vector("list", n_pairs)
    model_weights <- numeric(n_pairs)
    for (pair_index in seq_along(pairs)) {
      formatted <- format_data(
        resp.name = paste0("pair", pair_index), resp.var = response,
        resp.xy = coordinates,
        expl.var = train_df[, pairs[[pair_index]], drop = FALSE],
        dir.name = biomod_root
      )
      model_outputs[[pair_index]] <- fit_model(
        formatted, modeling.id = "wave4", models = "RF",
        CV.strategy = "random", CV.nb.rep = 1L, CV.perc = 0.8,
        CV.do.full.models = TRUE, OPT.strategy = "user.defined",
        OPT.user.base = "default", OPT.user.val = modelling_options,
        metric.eval = "AUCroc", var.import = 0L, nb.cpu = 1L,
        seed.val = seed + 400L + pair_index, do.progress = FALSE
      )
      fitted <- model_outputs[[pair_index]]
      model_file <- file.path(
        biomod_root, fitted@sp.name, "models", fitted@modeling.id,
        paste0(fitted@sp.name, "_allData_allRun_RF")
      )
      model_environment <- new.env(parent = emptyenv())
      loaded_names <- load(model_file, envir = model_environment)
      native_forests[[pair_index]] <- methods::slot(
        model_environment[[loaded_names[1L]]], "model"
      )
      stopifnot(native_forests[[pair_index]]$ntree == n_trees)
      model_weights[pair_index] <- weights[pair_index]
      names(model_weights)[pair_index] <- paste0("RF.", fitted@sp.name)
    }
    biomod_bundle <- as_biv_esm_bundle_biomod(
      list(mymodels = model_outputs, data = full_data),
      list(weights = model_weights), biomod_root
    )
    native_timing <- bench_reps(
      function() native_rf_esm(native_forests, n_scenarios),
      n_reps = 5L, warm = TRUE
    )
    compiled_one <- bench_reps(
      function() predict_biv_esm(biomod_bundle, env_mats, n_threads = 1L),
      n_reps = 5L, warm = TRUE
    )
    compiled_eight <- bench_reps(
      function() predict_biv_esm(biomod_bundle, env_mats, n_threads = 8L),
      n_reps = 5L, warm = TRUE
    )
    parity <- max(abs(compiled_one$value - native_timing$value))
    thread_difference <- max(abs(compiled_one$value - compiled_eight$value))
    stopifnot(parity <= 1e-12, thread_difference == 0)
    add_row(
      task_id = "biomod_rf_6scen_warm",
      task = sprintf("biomod2 RF bundle (%dk cells x %d scenarios)",
                     n_cells / 1000L, n_scenarios),
      peer = "biomod2 RF", peer_ver = as.character(utils::packageVersion("biomod2")),
      b_peer1 = native_timing, b_peer8 = NULL,
      b_our1 = compiled_one, b_our8 = compiled_eight,
      compile_med_s = 0, has_8t = TRUE, work_scope = "equal_work",
      parity_label = "max|diff|", parity_val = sprintf("%.2e", parity),
      d18_exact = TRUE,
      note = paste0(
        "Identical ", n_pairs, " biomod2-fitted bivariate randomForest models; ",
        "native randomForest probability predictions versus compiled bundle; ",
        "fitting and compilation excluded from both timed paths; ",
        "one warmup and five replicates; no BIOMOD_Projection disk workflow"
      )
    )
  }

  # Closed-form interventional Shapley (symmetric multi-rep)
  cat("[bivrfexact] Bonus: closed-form interventional Shapley throughput...\n")
  bg_df <- as.data.frame(lapply(env_mats, function(m) m[seq_len(2000L), 1L]))
  q_df  <- as.data.frame(lapply(env_mats, function(m) m[, 1L]))
  b_sh_1t <- bench_reps(function() bivrf_shapley(bun_rg_warm, bg_df, q_df, return_interactions = TRUE, n_threads = 1L),
                        n_reps = n_reps_fast, warm = TRUE)
  b_sh_8t <- bench_reps(function() bivrf_shapley(bun_rg_warm, bg_df, q_df, return_interactions = TRUE, n_threads = 8L),
                        n_reps = n_reps_fast, warm = TRUE)
  eff_err <- max(abs(b_sh_1t$value$baseline + rowSums(b_sh_1t$value$shapley) - b_sh_1t$value$pred))
  d18_sh  <- max(abs(b_sh_1t$value$shapley - b_sh_8t$value$shapley))
  stopifnot(eff_err <= 1e-13, d18_sh == 0)
  cat(sprintf("bivrf_shapley (%dk x %d vars, bg=2k, interactions=TRUE): 1T med=%.4fs, 8T med=%.4fs, eff_err=%.2e, 1T==8T bit-identical\n",
              n_cells / 1000L, n_vars, b_sh_1t$med, b_sh_8t$med, eff_err))

  res <- do.call(rbind, rows)
  res$r_version       <- R.version.string
  res$pkg_version     <- as.character(utils::packageVersion("bivrfexact"))
  res$n_cells         <- as.integer(n_cells)
  res$n_trees         <- as.integer(n_trees)
  res$shapley_1t_med_s <- b_sh_1t$med
  res$shapley_8t_med_s <- b_sh_8t$med
  res$shapley_eff_err  <- eff_err

  reps_df <- do.call(rbind, rep_rows)

  if (!is.null(out_csv)) {
    dir.create(dirname(out_csv), recursive = TRUE, showWarnings = FALSE)
    utils::write.csv(res, out_csv, row.names = FALSE)
  }
  if (!is.null(reps_csv)) {
    dir.create(dirname(reps_csv), recursive = TRUE, showWarnings = FALSE)
    utils::write.csv(reps_df, reps_csv, row.names = FALSE)
  }

  print(res[, c("task_id", "peer", "n_reps", "peer_1t_med_s", "peer_8t_med_s",
                "our_1t_med_s", "our_8t_med_s", "speedup_1t_med", "speedup_8t_vs_p8_med", "parity_val")])
  invisible(list(summary = res, replicates = reps_df))
}

#' Training-Size Regime Decomposition Benchmark for `bivrfexact`
#'
#' Separates algorithmic 2D IMOS gains from compiled direct-walk and OpenMP
#' multi-thread gains across small-sample ESM (`n_train = 240`) and larger
#' calibration sizes (`n_train = 1000, 5000, 10000`) where `predict_biv_rf()`
#' selects among `exact_imos_lut`, `compressed_subgrid_imos`, `tiled_imos_lut`,
#' and `direct_t_outer` under the `imos_mem_mb` working-buffer cap.
run_bivrfexact_regime_benchmark <- function(
    out_csv = NULL,
    n_train_grid = c(240L, 1000L, 5000L, 10000L),
    n_queries = 60000L,
    n_trees = 250L,
    n_reps = 5L,
    seed = 2026L
) {
  library(bivrfexact)
  stopifnot(
    requireNamespace("ranger", quietly = TRUE),
    requireNamespace("randomForest", quietly = TRUE)
  )

  bench_med <- function(fn, n_reps = 5L, min_rep_sec = 0.04, max_inner = 25L) {
    t0 <- proc.time()[["elapsed"]]
    val <- fn()
    dt0 <- proc.time()[["elapsed"]] - t0
    k_inner <- if (dt0 < min_rep_sec) {
      min(max_inner, max(2L, as.integer(ceiling(min_rep_sec / max(dt0, 0.002)))))
    } else 1L
    times <- numeric(n_reps)
    for (r in seq_len(n_reps)) {
      t1 <- proc.time()[["elapsed"]]
      for (ii in seq_len(k_inner)) val <- fn()
      times[r] <- max((proc.time()[["elapsed"]] - t1) / k_inner, 1e-5)
    }
    list(med = stats::median(times), iqr = stats::IQR(times), value = val)
  }

  set.seed(seed)
  q_df <- data.frame(x1 = stats::rnorm(n_queries), x2 = stats::rnorm(n_queries))
  out_rows <- list()

  for (nt in n_train_grid) {
    set.seed(seed + nt)
    tr_df <- data.frame(x1 = stats::rnorm(nt), x2 = stats::rnorm(nt))
    pr <- stats::plogis(1.1 * tr_df$x1 - 0.9 * tr_df$x2 + 0.5 * tr_df$x1 * tr_df$x2)
    tr_df$y <- factor(ifelse(stats::rbinom(nt, 1L, pr) == 1L, "1", "0"), levels = c("0", "1"))

    specs <- list(
      list(
        label = "ranger (probability)",
        peer_name = "ranger",
        fit = function() ranger::ranger(y ~ x1 + x2, data = tr_df, num.trees = n_trees,
                                        probability = TRUE, num.threads = 1L, seed = seed + nt),
        pred_peer = function(m) stats::predict(m, data = q_df, num.threads = 1L)$predictions[, "1"]
      ),
      list(
        label = "randomForest (nodesize = 10)",
        peer_name = "randomForest",
        fit = function() {
          set.seed(seed + nt + 10L)
          randomForest::randomForest(y ~ x1 + x2, data = tr_df, ntree = n_trees, nodesize = 10L)
        },
        pred_peer = function(m) as.numeric(stats::predict(m, newdata = q_df, type = "prob")[, "1"])
      ),
      list(
        label = "randomForest (nodesize = 1)",
        peer_name = "randomForest",
        fit = function() {
          set.seed(seed + nt + 20L)
          randomForest::randomForest(y ~ x1 + x2, data = tr_df, ntree = n_trees, nodesize = 1L)
        },
        pred_peer = function(m) as.numeric(stats::predict(m, newdata = q_df, type = "prob")[, "1"])
      )
    )

    for (sp in specs) {
      cat(sprintf("[regime] n_train=%d | %s ...\n", nt, sp$label))
      mod <- sp$fit()
      cm  <- compile_biv_rf(mod)
      aud <- audit_biv_rf_splits(cm)
      st_auto <- predict_biv_rf(cm, q_df$x1, q_df$x2, positive_class = "1",
                                engine = "auto", n_threads = 1L, return_stats = TRUE)$stats

      b_peer <- bench_med(function() sp$pred_peer(mod), n_reps = n_reps)
      b_dir1 <- bench_med(function() predict_biv_rf(cm, q_df$x1, q_df$x2, positive_class = "1",
                                                    engine = "direct", n_threads = 1L), n_reps = n_reps)
      b_aut1 <- bench_med(function() predict_biv_rf(cm, q_df$x1, q_df$x2, positive_class = "1",
                                                    engine = "auto", n_threads = 1L), n_reps = n_reps)
      b_aut8 <- bench_med(function() predict_biv_rf(cm, q_df$x1, q_df$x2, positive_class = "1",
                                                    engine = "auto", n_threads = 8L), n_reps = n_reps)

      err_auto <- max(abs(b_aut1$value - b_peer$value))
      err_dir  <- max(abs(b_dir1$value - b_peer$value))
      d18      <- max(abs(b_aut1$value - b_aut8$value))
      stopifnot(err_auto <= 1e-13, err_dir <= 1e-13, d18 == 0)

      grid_cells <- (as.numeric(aud$n_splits_total_x1) + 1) * (as.numeric(aud$n_splits_total_x2) + 1)
      out_rows[[length(out_rows) + 1L]] <- data.frame(
        n_train          = as.integer(nt),
        model            = sp$label,
        peer             = sp$peer_name,
        n_queries        = as.integer(n_queries),
        n_trees          = as.integer(n_trees),
        splits_x1        = as.integer(aud$n_splits_total_x1),
        splits_x2        = as.integer(aud$n_splits_total_x2),
        cartesian_bound  = grid_cells,
        engine_used      = as.character(st_auto$engine_used),
        peer_1t_med_s    = b_peer$med,
        direct_1t_med_s  = b_dir1$med,
        auto_1t_med_s    = b_aut1$med,
        auto_8t_med_s    = b_aut8$med,
        speedup_direct_1t = b_peer$med / b_dir1$med,
        speedup_auto_1t   = b_peer$med / b_aut1$med,
        speedup_auto_8t   = b_peer$med / b_aut8$med,
        max_abs_diff     = err_auto,
        d18_exact        = (d18 == 0),
        stringsAsFactors = FALSE
      )
    }
  }

  reg_df <- do.call(rbind, out_rows)
  if (!is.null(out_csv)) {
    dir.create(dirname(out_csv), recursive = TRUE, showWarnings = FALSE)
    utils::write.csv(reg_df, out_csv, row.names = FALSE)
  }
  print(reg_df[, c("n_train", "model", "splits_x1", "splits_x2", "engine_used",
                   "peer_1t_med_s", "direct_1t_med_s", "auto_1t_med_s", "auto_8t_med_s",
                   "speedup_auto_1t", "speedup_auto_8t", "max_abs_diff")])
  invisible(reg_df)
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) >= 1L && identical(args[1L], "--regime")) {
    out_f <- if (length(args) >= 2L) args[2L] else NULL
    run_bivrfexact_regime_benchmark(out_csv = out_f)
  } else {
    out_f  <- if (length(args) >= 1L) args[1L] else NULL
    reps_f <- if (length(args) >= 2L) args[2L] else NULL
    run_bivrfexact_benchmark(out_csv = out_f, reps_csv = reps_f)
  }
}
