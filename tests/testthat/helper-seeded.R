# The Windows Rtools builds use libstdc++. Other STL implementations can
# consume the same random stream differently for integer sampling.
seeded_reference_supported <- function() {
  .Platform$OS.type == "windows" &&
    grepl("mingw", R.version$platform, fixed = TRUE) &&
    as.character(utils::packageVersion("ranger")) == "0.18.0"
}

expect_native_forest <- function(model, reference, labels) {
  expect_identical(class(model), "bivrf_native")
  expect_identical(class(model$forest), "bivrf_native_forest")
  expect_false(inherits(model, "ranger"))
  expect_false(inherits(model$forest, "ranger.forest"))
  if (seeded_reference_supported()) {
    expect_identical(unclass(model$forest), unclass(reference$forest))
    expect_identical(model$inbag.counts, reference$inbag.counts)
  } else {
    # Verify the full balanced bootstrap distribution even on libc++.
    draws <- min(table(labels))
    for (bag in model$inbag.counts) {
      expect_equal(sum(bag[labels == 0]), as.numeric(draws))
      expect_equal(sum(bag[labels == 1]), as.numeric(draws))
    }
    totals <- Reduce("+", model$inbag.counts)
    expect_true(all(totals >= 0) && stats::sd(totals) > 0)
  }
}

# Report the caller's request, the resolved limit and the runtime team separately.
expect_training_team <- function(model, requested) {
  cap <- bivrfexact:::.bivrf_resolve_threads(requested)
  expect_identical(model$requested_threads, requested)
  expect_identical(model$effective_threads, cap)
  expect_type(model$actual_threads, "integer")
  expect_length(model$actual_threads, 1L)
  expect_gte(model$actual_threads, 1L)
  expect_lte(model$actual_threads, cap)
  if (!bivrfexact:::bivrf_has_openmp()) {
    expect_identical(model$actual_threads, 1L)
  }
}

# Routine runs use at most two workers. Retain the larger maintainer stress cases
# when the environment provides that capacity, including for direct native calls.
stress_threads <- function(maximum) {
  if (!identical(Sys.getenv("NOT_CRAN"), "true")) {
    maximum <- min(maximum, 2L)
  }
  limit <- Sys.getenv("OMP_NUM_THREADS")
  if (grepl("^[1-9][0-9]*$", limit)) {
    maximum <- as.integer(min(maximum, as.double(limit)))
  }
  bivrfexact:::.bivrf_resolve_threads(maximum)
}
