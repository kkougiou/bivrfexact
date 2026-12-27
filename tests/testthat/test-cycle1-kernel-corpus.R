##============================================================================##
## Complete compiled-kernel corpus and thread identity ----
##============================================================================##
source(test_path("fixtures", "kernel-corpus.R"), local = TRUE)

test_that("the corpus covers every registered kernel and preserves 1T/2T identity", {
  registered <- sort(sub("^_bivrfexact_", "",
    names(getDLLRegisteredRoutines(getLoadedDLLs()[["bivrfexact"]])$.Call)))
  one <- cycle1_bivrfexact_kernels(1L)
  two <- cycle1_bivrfexact_kernels(2L)
  expect_identical(sort(names(one)), registered)
  expect_identical(one, two)
})

test_that("the complete corpus is bit-identical across thread limits", {
  workers <- stress_threads(8L)
  one <- cycle1_bivrfexact_kernels(1L)
  parallel_result <- cycle1_bivrfexact_kernels(workers)
  expect_identical(one, parallel_result)
})
