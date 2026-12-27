#' Fit a seeded bivariate probability forest
#'
#' Explicit opt-in for two finite numeric predictors. Each tree samples both
#' classes with replacement, using the same rounded minority-class draw count.
#' Exact tree-by-tree parity is verified against Windows/Rtools (`libstdc++`)
#' builds of `ranger` 0.18.0 on supported numeric probability-forest
#' configurations; other compilers, C++ standard libraries, or `ranger` releases
#' are outside the verified parity scope. This trainer reports impurity
#' importance only and does not compute OOB predictions or OOB error estimates.
#' The native model and its forest use the classes "bivrf_native" and
#' "bivrf_native_forest". Use stats::predict() for class probabilities or
#' [predict_biv_rf()] for a selected class. Lifecycle: experimental (added in
#' v1.1.0 / ESM-verse v2.4.0).
#' @param x Data frame with two numeric predictors.
#' @param y Numeric training labels coded 0 and 1, with both classes present.
#' @param seed Positive signed integer seed.
#' @param mtry Number of predictors tried per split, one or two.
#' @param min_node_size Stop at or below this bootstrap node size.
#' @param sample_fraction Optional minority multiplier between 0.05 and 1 inclusive.
#' @param num_trees Number of trees.
#' @param n_threads Requested number of training threads, from 1 to 12.
#' @param keep_inbag Retain each tree's bootstrap multiplicities.
#' @param order_cache Optional list with the identical training frame in
#'   `x` and its two integer order permutations in `ranks`.
#' @param newdata Optional finite numeric data frame with the same two columns
#'   as `x` in the same order. Predictions are probabilities for class 1.
#' @param prediction_only Return predictions and backend metadata without
#'   constructing an R forest. Requires `newdata` and `keep_inbag = FALSE`.
#' @return A native probability forest for [compile_biv_rf()],
#'   including the trainer, `requested_threads`, the resolved cap
#'   (`effective_threads`) and the observed team size (`actual_threads`).
#'   With `newdata`, the result
#'   includes `direct_probability`. In prediction-only mode it is a list of these
#'   probabilities and backend metadata.
#' @examples
#' train <- data.frame(a = 1:20, b = rep(1:5, 4))
#' model <- bivrf_fit_exact(train, rep(0:1, 10), 12L, num_trees = 5L)
#' probs <- predict_biv_rf(model, newdata = train, positive_class = "1")
#' round(head(probs), 3)
#' @export
bivrf_fit_exact <- function(x, y, seed, mtry = 1L, min_node_size = 5L, sample_fraction = NULL,
                            num_trees = 1L, n_threads = 1L, keep_inbag = FALSE, order_cache = NULL,
                            newdata = NULL, prediction_only = FALSE) {
  stopifnot(is.logical(prediction_only), length(prediction_only) == 1L, !is.na(prediction_only))
  if (prediction_only && (is.null(newdata) || keep_inbag)) {
    stop("Prediction-only mode requires newdata and keep_inbag = FALSE.")
  }
  if (!is.null(newdata)) {
    stopifnot(is.data.frame(newdata), identical(names(x), names(newdata)),
              all(vapply(newdata, is.numeric, TRUE)))
    newdata <- as.matrix(newdata)
  }
  stopifnot(is.data.frame(x),ncol(x)==2L,!anyDuplicated(names(x)),all(vapply(x,is.numeric,TRUE)),
            is.numeric(y),all(y %in% 0:1),length(unique(y))==2L,length(y)==nrow(x))
  for (v in list(seed,mtry,min_node_size,num_trees,n_threads)) stopifnot(is.numeric(v),length(v)==1L,
    is.finite(v),v>=1L,v<=.Machine$integer.max,v==as.integer(v))
  stopifnot(mtry<=2L)
  if (!is.null(sample_fraction)) stopifnot(is.numeric(sample_fraction),length(sample_fraction)==1L,
                   is.finite(sample_fraction),sample_fraction>=0.05,sample_fraction<=1)
  scale <- if (is.null(sample_fraction)) 1 else sample_fraction
  draws <- max(1L,round(min(sum(y==0),sum(y==1))*scale))
  stopifnot(is.logical(keep_inbag),length(keep_inbag)==1L,!is.na(keep_inbag),n_threads<=12L)
  # Resolve worker and runtime limits before allocating native training lanes.
  requested_threads <- as.integer(n_threads)
  effective_threads <- .bivrf_resolve_threads(requested_threads)
  ranks <- NULL
  if (!is.null(order_cache)) {
    if (!identical(order_cache$x,x)) stop("Pair values or row identities changed.")
    ranks <- order_cache$ranks
    if (!is.matrix(ranks) || !is.integer(ranks)) stop("Invalid cached ranks.")
  }
  result <- bivrf_fit_exact_cpp(as.matrix(x),as.integer(y),seed,draws,mtry,min_node_size,
                                 num_trees, effective_threads, keep_inbag, ranks, newdata, prediction_only)
  if (prediction_only) {
    return(list(direct_probability = result$direct_probability, actual = "bivrf_fit_exact_cpp",
                requested_threads = requested_threads,
                effective_threads = effective_threads,
                actual_threads = result$actual_threads))
  }
  extract <- function(key) lapply(result$trees,"[[",key)
  forest <- structure(list(num.trees=as.double(num_trees),child.nodeIDs=extract("children"),
      split.varIDs=extract("variable"),split.values=extract("cut"),is.ordered=c(TRUE,TRUE),
      class.values=as.double(unique(y)+1),terminal.class.counts=extract("terminal"),
      levels=c("0","1"),independent.variable.names=names(x),treetype="Probability estimation"),
      class="bivrf_native_forest")
  model <- structure(list(forest=forest,importance.mode="impurity",
                 variable.importance=stats::setNames(result$importance, names(x)),num.trees=as.double(num_trees),
                 treetype=forest$treetype,inbag.counts=if (keep_inbag) extract("inbag"),
                 requested="native",actual="bivrf_fit_exact_cpp",fallback_reason=NA_character_,
                 requested_threads = requested_threads,
                 effective_threads = effective_threads,
                 actual_threads = result$actual_threads),class="bivrf_native")
  if (!is.null(newdata)) model$direct_probability <- result$direct_probability
  attr(model,".fesm_sampling") <- list(method="stratified",mass=rep(draws,2L))
  model
}
#' @importFrom stats predict
#' @export
predict.bivrf_native <- function(object, newdata = NULL, ..., data = NULL, num.threads = 1L) {
  if (!is.null(newdata) && !is.null(data)) {
    stop("Supply only one of newdata and data.")
  }
  if (is.null(newdata)) newdata <- data
  if (is.null(newdata)) stop("Prediction requires new data.")
  probabilities <- predict_biv_rf(object, newdata = newdata, n_threads = num.threads, ...)
  list(predictions = probabilities)
}
