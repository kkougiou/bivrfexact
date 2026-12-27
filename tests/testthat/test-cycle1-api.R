test_that("the public API contains the historical API and the explicit seeded trainer", {
  expected <- c(
    "compile_biv_rf", "predict_biv_rf", "as_biv_esm_bundle",
    "as_biv_esm_bundle_biomod", "save_biv_bundle", "read_biv_bundle",
    "predict_biv_esm", "predict_biv_esm_raster", "bivrf_shapley",
    "bivrf_response_curve", "bivrf_ale", "bivrfexact_predict_batch", "bivrf_fit_exact"
  )
  expect_identical(sort(getNamespaceExports("bivrfexact")), sort(expected))
})

test_that("the biomod bridge filters weights and preserves weighted predictions", {
  skip_if_not_installed("randomForest")
  set.seed(120102L)

  # Synthetic S4 records reproduce the documented biomod storage interface.
  # Register temporary test classes outside the locked package namespace.
  fixture_env <- globalenv()
  fixture_names <- c("cycle1_biv_model_record", "cycle1_biv_model_file", "cycle1_biv_data_record")
  stopifnot(!any(vapply(fixture_names, methods::isClass, logical(1), where = fixture_env)))
  model_record <- methods::setClass(
    "cycle1_biv_model_record",
    slots = c(sp.name = "character", modeling.id = "character"), where = fixture_env
  )
  model_file <- methods::setClass("cycle1_biv_model_file", slots = c(model = "ANY"), where = fixture_env)
  data_record <- methods::setClass(
    "cycle1_biv_data_record", slots = c(data.env.var = "data.frame"), where = fixture_env
  )
  on.exit({
    methods::removeClass("cycle1_biv_model_record", where = fixture_env)
    methods::removeClass("cycle1_biv_model_file", where = fixture_env)
    methods::removeClass("cycle1_biv_data_record", where = fixture_env)
  }, add = TRUE)

  training <- data.frame(
    x1 = rnorm(80), x2 = rnorm(80), x3 = rnorm(80),
    response = factor(rep(c("0", "1"), 40))
  )
  models <- list(
    randomForest::randomForest(response ~ x1 + x2, training, ntree = 16L),
    randomForest::randomForest(response ~ x2 + x3, training, ntree = 16L)
  )
  weights <- c(0.75, 0, -0.5, NA_real_, NaN, Inf, -Inf, 0.25)
  identifiers <- paste0("synthetic_pair_", seq_along(weights))
  names(weights) <- paste0("RF.", identifiers)
  biomod_root <- tempfile("cycle1_biomod_")
  dir.create(biomod_root)
  on.exit(unlink(biomod_root, recursive = TRUE), add = TRUE)

  records <- lapply(identifiers, function(id) {
    model_record(sp.name = id, modeling.id = "seeded_run")
  })
  for (model_index in seq_along(models)) {
    record_index <- c(1L, 8L)[model_index]
    directory <- file.path(
      biomod_root, identifiers[record_index], "models", "seeded_run"
    )
    dir.create(directory, recursive = TRUE)
    stored_model <- model_file(model = models[[model_index]])
    save(stored_model, file = file.path(
      directory, paste0(identifiers[record_index], "_allData_allRun_RF")
    ))
  }
  modeling <- list(
    mymodels = records,
    data = data_record(data.env.var = training[c("x1", "x2", "x3")])
  )
  imported <- as_biv_esm_bundle_biomod(
    modeling, list(weights = weights), biomod_root
  )
  direct <- as_biv_esm_bundle(models, weights = c(0.75, 0.25))
  query <- training[c("x1", "x2", "x3")]
  expect_identical(imported$n_models, 2L)
  expect_identical(imported$weights, c(0.75, 0.25))
  expect_identical(predict_biv_esm(imported, query), predict_biv_esm(direct, query))

  native <- lapply(models, predict, newdata = query, type = "prob")
  expected <- unname(0.75 * native[[1L]][, "1"] + 0.25 * native[[2L]][, "1"])
  # Native prediction and the fused sum can differ by floating-point rounding.
  expect_equal(unname(predict_biv_esm(imported, query)), expected, tolerance = 1e-15)
  expect_error(
    as_biv_esm_bundle_biomod(modeling, list(weights = weights * 0), biomod_root),
    "No valid positively-weighted RF"
  )

  retained <- identifiers[c(1L, 8L)]
  manifest <- data.frame(
    run = "seeded_run", pair = retained, algorithm = "RF",
    file = file.path(retained, "models", "seeded_run", paste0(retained, "_allData_allRun_RF")),
    scale = 1, class = "1", weight = c(0.75, 0.25)
  )
  explicit <- as_biv_esm_bundle_biomod(
    modeling, list(weights = weights), biomod_root, manifest = manifest[2:1, ]
  )
  expect_identical(explicit$weights, imported$weights)
  expect_identical(predict_biv_esm(explicit, query), predict_biv_esm(imported, query))

  duplicate <- rbind(manifest, manifest[2L, ])
  expect_error(
    as_biv_esm_bundle_biomod(modeling, list(weights = weights), biomod_root, manifest = duplicate),
    "synthetic_pair_8.*exactly one manifest row"
  )
  wrong_class <- manifest
  wrong_class[["class"]][2L] <- "0"
  expect_error(
    as_biv_esm_bundle_biomod(modeling, list(weights = weights), biomod_root, manifest = wrong_class),
    "synthetic_pair_8.*positive class"
  )

  # Keep a CV fit next to the named run's missing full fit and a full fit in
  # another run. Neither may replace a positively weighted model.
  missing_full <- file.path(biomod_root, manifest$file[2L])
  fold_file <- sub("allRun_RF$", "RUN1_RF", missing_full)
  expect_true(file.rename(missing_full, fold_file))
  other_run <- file.path(biomod_root, retained[2L], "models", "other_run")
  dir.create(other_run)
  expect_true(file.copy(fold_file, file.path(other_run, basename(missing_full))))
  expect_error(
    as_biv_esm_bundle_biomod(modeling, list(weights = weights), biomod_root),
    "synthetic_pair_8.*full-run RF file"
  )
  expect_error(
    as_biv_esm_bundle_biomod(modeling, list(weights = weights), biomod_root, manifest = manifest),
    "synthetic_pair_8.*missing full-run RF file"
  )
  manifest$file[2L] <- sub("allRun_RF$", "RUN1_RF", manifest$file[2L])
  expect_error(
    as_biv_esm_bundle_biomod(modeling, list(weights = weights), biomod_root, manifest = manifest),
    "synthetic_pair_8.*full-run RF file"
  )
})

test_that("RF bundle predictions and Shapley values are identical across thread limits", {
  workers <- stress_threads(8L)
  skip_if_not_installed("randomForest")
  set.seed(120108L)
  training <- data.frame(
    x1 = rnorm(80), x2 = rnorm(80),
    response = factor(rep(c("0", "1"), 40))
  )
  forest <- randomForest::randomForest(response ~ x1 + x2, training, ntree = 16L)
  bundle <- as_biv_esm_bundle(list(forest), weights = 1)
  query <- training[c("x1", "x2")]
  for (engine in c("auto", "direct", "sparse")) {
    expect_identical(
      predict_biv_esm(bundle, query, engine = engine, n_threads = 1L),
      predict_biv_esm(bundle, query, engine = engine, n_threads = workers)
    )
  }
  one_thread <- bivrf_shapley(bundle, background = query, newdata = query, n_threads = 1L)
  parallel_result <- bivrf_shapley(bundle, background = query, newdata = query, n_threads = workers)
  expect_identical(one_thread$shapley, parallel_result$shapley)
})

# Synthetic constant stumps isolate median aggregation from model fitting.
cycle1_median_fixture <- function(n_queries = 32L) {
  values <- c(0.8, 0.1, 0.3, 0.6)
  weights <- c(0.1, 0.2, 0.3, 0.4)
  models <- lapply(values, function(value) {
    structure(list(
      backend = "synthetic", task = "regression", leaf_mode = 1L,
      var_names = c("x1", "x2"), is_cat = c(FALSE, FALSE),
      is_ord = c(FALSE, FALSE), ncat = c(1L, 1L),
      xlevels = list(x1 = NULL, x2 = NULL), classes = character(0),
      cutoff = NULL, ntree = 1L, tree_offset = c(0L, 3L),
      node_var = c(0L, -1L, -1L), node_left = c(1L, -1L, -1L),
      node_right = c(2L, 0L, 0L), node_split = c(0, 0, 0),
      leaf_val = c(0, value, value), leaf_probs = numeric(1),
      cache_env = new.env(parent = emptyenv())
    ), class = "biv_rf_compiled")
  })
  list(
    bundle = as_biv_esm_bundle(models, weights = weights),
    query = data.frame(x1 = seq(-1, 1, length.out = n_queries), x2 = 0),
    expected = 0.5 * (sort(values)[2L] + sort(values)[3L])
  )
}

test_that("REQ-006 median recognises a half-weight tie approached from below", {
  fixture <- cycle1_median_fixture()
  for (consistent in c(TRUE, FALSE)) {
    # Both the fused path and heterogeneous-schema fallback must honour the tie.
    fixture$bundle$schema$levels_consistent <- consistent
    for (engine in c("auto", "sparse", "direct")) {
      prediction <- predict_biv_esm(
        fixture$bundle, fixture$query, agg = "median",
        engine = engine, n_threads = 1L
      )
      expect_lte(max(abs(prediction - fixture$expected)), 1e-15)
    }
  }
})

test_that("REQ-006 median tie is identical across thread limits", {
  workers <- stress_threads(8L)
  fixture <- cycle1_median_fixture(4097L)
  for (consistent in c(TRUE, FALSE)) {
    fixture$bundle$schema$levels_consistent <- consistent
    for (engine in c("auto", "sparse", "direct")) {
      one_thread <- predict_biv_esm(
        fixture$bundle, fixture$query, agg = "median",
        engine = engine, n_threads = 1L
      )
      parallel_result <- predict_biv_esm(
        fixture$bundle, fixture$query, agg = "median",
        engine = engine, n_threads = workers
      )
      expect_identical(one_thread, parallel_result)
      expect_lte(max(abs(parallel_result - fixture$expected)), 1e-15)
    }
  }
})
