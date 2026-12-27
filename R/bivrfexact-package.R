#' @section Reproducibility evidence:
#' The recorded compiled-kernel fixture suite was verified on Windows
#' x86-64 with C++17 / OpenMP (GCC 14.3.0). Its numerical outputs are identical at
#' requested thread counts 1, 2 and 8 on those recorded fixture inputs.
#' Evidence for bit-identity is limited to this platform and compiler.
#' @keywords internal
"_PACKAGE"

#' @useDynLib bivrfexact, .registration = TRUE
#' @importFrom Rcpp evalCpp
NULL
