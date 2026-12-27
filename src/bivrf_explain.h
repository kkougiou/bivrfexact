#ifndef BIVRF_EXPLAIN_H
#define BIVRF_EXPLAIN_H
#include "explain_math.h"
#include <atomic>
#include <stdexcept>

namespace bivrf_explain_internal {

static inline double forest_value_walk(const bivrf_v03::CachedBivForest& forest,
                                       double first, double second) noexcept {
  double sum = 0.0;
  for (int tree = 0; tree < forest.ntree; ++tree) {
    const auto* nodes = forest.cnodes.data() + forest.tree_offset[tree];
    const int32_t leaf = forest.is_cat1 || forest.is_cat2
      ? bivrf_v03::walk_1x<true>(nodes, first, second)
      : bivrf_v03::walk_1x<false>(nodes, first, second);
    sum += nodes[leaf].val;
  }
  return sum / forest.ntree;
}

static inline double forest_value_bin(const bivrf_v03::CachedBivForest& forest,
                                      int32_t row, int32_t column,
                                      double first, double second) noexcept {
  if (row < 0 || column < 0) return NA_REAL;
  if (forest.lut_ready && forest.lut_allowed && forest.imos_safe) {
    return forest.lut_norm[static_cast<size_t>(column) * forest.lut_nb1 + static_cast<size_t>(row)];
  }
  return forest_value_walk(forest, first, second);
}

static inline double forest_value(const bivrf_v03::CachedBivForest& forest,
                                  double first, double second) noexcept {
  const int32_t row = bivrf_shap_internal::bin_val_safe(forest, false, first);
  const int32_t column = bivrf_shap_internal::bin_val_safe(forest, true, second);
  return forest_value_bin(forest, row, column, first, second);
}

struct ExpectationTable {
  std::vector<int32_t> query_index, background_index;
  std::vector<double> predictions;
  size_t query_bins = 0;

  struct AxisBins {
    std::vector<int32_t> index;
    std::vector<double> representatives;
  };

  static AxisBins group(const bivrf_v03::CachedBivForest& forest, bool second_axis,
                        const double* values, size_t count) {
    std::vector<std::pair<int32_t, size_t>> sorted;
    sorted.reserve(count);
    AxisBins result;
    result.index.assign(count, -1);
    for (size_t row = 0; row < count; ++row) {
      const int32_t bin = bivrf_shap_internal::bin_val_safe(forest, second_axis, values[row]);
      if (bin >= 0) sorted.emplace_back(bin, row);
    }
    std::sort(sorted.begin(), sorted.end());
    int32_t previous = -1;
    for (const auto& entry : sorted) {
      if (entry.first != previous) {
        result.representatives.push_back(values[entry.second]);
        previous = entry.first;
      }
      result.index[entry.second] = static_cast<int32_t>(result.representatives.size() - 1);
    }
    return result;
  }

  void build_with_ref(const bivrf_v03::CachedBivForest& forest, const double* queries,
                      size_t n_queries, const AxisBins& reference,
                      bool query_first, size_t maximum_cells) {
    auto query = group(forest, !query_first, queries, n_queries);
    query_bins = query.representatives.size();
    const size_t background_bins = reference.representatives.size();
    if (query_bins == 0 || background_bins == 0 || query_bins > maximum_cells / background_bins) return;
    query_index = std::move(query.index);
    background_index = reference.index;
    const size_t cells = query_bins * background_bins;
    std::vector<double> first(cells), second(cells);
    for (size_t column = 0; column < background_bins; ++column) {
      for (size_t row = 0; row < query_bins; ++row) {
        const size_t index = column * query_bins + row;
        first[index] = query_first ? query.representatives[row] : reference.representatives[column];
        second[index] = query_first ? reference.representatives[column] : query.representatives[row];
      }
    }
    std::vector<int32_t> mapping;
    std::vector<double> evaluated;
    bivrf_v03::PairEvalStats stats;
    // cache_dst = nullptr ensures forest stays strictly read-only when models build in parallel.
    const bool sparse = bivrf_v03::eval_cached_pair_core(
      forest, first.data(), second.data(),
      cells, true, 1, "auto", 0.65, 1, true, mapping, evaluated, stats, 64, nullptr);
    predictions.resize(cells);
    for (size_t index = 0; index < cells; ++index) {
      if (sparse) {
        const int32_t cid = mapping[index];
        predictions[index] = (cid >= 0 && static_cast<size_t>(cid) < evaluated.size())
          ? evaluated[static_cast<size_t>(cid)] : NA_REAL;
      } else {
        predictions[index] = (index < evaluated.size()) ? evaluated[index] : NA_REAL;
      }
    }
  }

  double at(size_t query, size_t observation) const {
    if (query >= query_index.size() || observation >= background_index.size() ||
        query_index[query] < 0 || background_index[observation] < 0 || query_bins == 0) {
      return NA_REAL;
    }
    const size_t row = static_cast<size_t>(query_index[query]);
    const size_t column = static_cast<size_t>(background_index[observation]);
    if (row >= query_bins || column >= predictions.size() / query_bins) return NA_REAL;
    return predictions[column * query_bins + row];
  }
};

struct ModelBackground {
  bivrf_explain_math::ConditionalAxis axis1, axis2;
  std::vector<int32_t> bg_bin1, bg_bin2;
  ExpectationTable::AxisBins bg_group1, bg_group2;
  std::vector<std::vector<double>> weights;
  std::vector<std::vector<double>> log_weights;
  std::vector<double> bandwidth1, bandwidth2, baseline;
};

struct ExtendedPrepared {
  bivrf_shap_internal::PreparedShapleyCache* point = nullptr;
  size_t n_background = 0;
  int n_boot = 0;
  std::vector<double> counts;
  std::vector<ModelBackground> models;
};

static SEXP extended_tag() { return Rf_install("bivrfexact_ExtendedShapley"); }

static ExtendedPrepared& checked(SEXP pointer) {
  if (TYPEOF(pointer) != EXTPTRSXP || R_ExternalPtrTag(pointer) != extended_tag() ||
      R_ExternalPtrAddr(pointer) == nullptr) stop("Invalid extended Shapley cache.");
  return *static_cast<ExtendedPrepared*>(R_ExternalPtrAddr(pointer));
}

static SEXP prepare(SEXP point_pointer, List background, NumericVector weights,
                    NumericMatrix counts, double bandwidth_multiplier,
                    int n_threads = 1) {
  if (TYPEOF(point_pointer) != EXTPTRSXP ||
      R_ExternalPtrTag(point_pointer) != bivrf_shap_internal::shap_prep_tag() ||
      R_ExternalPtrAddr(point_pointer) == nullptr) stop("Invalid point-estimate cache.");
  auto* point = static_cast<bivrf_shap_internal::PreparedShapleyCache*>(R_ExternalPtrAddr(point_pointer));
  const size_t size = static_cast<size_t>(weights.size());
  if (size == 0) stop("Extended background must be non-empty.");
  if (background.size() != point->n_vars || counts.nrow() != static_cast<int>(size)) {
    stop("Extended background dimensions do not match the point-estimate cache.");
  }
#ifdef _OPENMP
  const int eff_t = std::max(1, n_threads);
#else
  (void)n_threads;
#endif

  // Extract all R vector pointers & verify lengths strictly on the main thread (CL-20).
  std::vector<NumericVector> bg_keep;
  bg_keep.reserve(static_cast<size_t>(point->n_vars));
  std::vector<const double*> bg_ptrs(static_cast<size_t>(point->n_vars), nullptr);
  for (int v = 0; v < point->n_vars; ++v) {
    bg_keep.push_back(as<NumericVector>(background[v]));
    if (static_cast<size_t>(bg_keep.back().size()) != size) {
      stop("Background vector length mismatch.");
    }
    bg_ptrs[static_cast<size_t>(v)] = REAL(bg_keep.back());
  }

  std::vector<double> norm_weights;
  bivrf_shap_internal::normalize_positive_weights(REAL(weights), size, "background_weights", norm_weights);

  // Deduplicate unique forest pointers as a defensive audit (forests remain strictly const here;
  // CL-01 forbids calling ensure_imos_lut() from extended Shapley / ALE).
  std::vector<const bivrf_v03::CachedBivForest*> unique_forests;
  unique_forests.reserve(static_cast<size_t>(point->n_models));
  for (int model = 0; model < point->n_models; ++model) {
    const auto* fp = point->forest_ptrs[static_cast<size_t>(model)];
    if (std::find(unique_forests.begin(), unique_forests.end(), fp) == unique_forests.end()) {
      unique_forests.push_back(fp);
    }
  }
  (void)unique_forests;

  std::unique_ptr<ExtendedPrepared> result(new ExtendedPrepared());
  result->point = point;
  result->n_background = size;
  result->n_boot = counts.ncol();
  result->counts.assign(REAL(counts), REAL(counts) + static_cast<size_t>(counts.size()));
  result->models.resize(static_cast<size_t>(point->n_models));

  const double* counts_p = result->counts.data();
  const int n_boot = result->n_boot;
  std::exception_ptr omp_err = nullptr;
  std::atomic<bool> has_error{false};

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(eff_t) if(eff_t > 1 && point->n_models > 1)
#endif
  for (int model = 0; model < point->n_models; ++model) {
    if (has_error.load(std::memory_order_relaxed)) continue;
    try {
      auto& output = result->models[static_cast<size_t>(model)];
      const auto& forest = *point->forest_ptrs[static_cast<size_t>(model)];
      const double* first = bg_ptrs[static_cast<size_t>(point->v1_i[static_cast<size_t>(model)])];
      const double* second = bg_ptrs[static_cast<size_t>(point->v2_i[static_cast<size_t>(model)])];

      output.axis1 = bivrf_explain_math::ConditionalAxis(
        std::vector<double>(first, first + size), forest.is_cat1);
      output.axis2 = bivrf_explain_math::ConditionalAxis(
        std::vector<double>(second, second + size), forest.is_cat2);
      output.bg_bin1.resize(size);
      output.bg_bin2.resize(size);
      for (size_t row = 0; row < size; ++row) {
        output.bg_bin1[row] = bivrf_shap_internal::bin_val_safe(forest, false, first[row]);
        output.bg_bin2[row] = bivrf_shap_internal::bin_val_safe(forest, true, second[row]);
      }
      output.bg_group1 = ExpectationTable::group(forest, false, first, size);
      output.bg_group2 = ExpectationTable::group(forest, true, second, size);

      // Evaluate background predictions with a lazy flat tree-walk memo when !lut_ready (0.0 ULP).
      std::vector<double> predictions(size);
      const bool use_lut = forest.lut_ready && forest.lut_allowed && forest.imos_safe;
      const size_t nb1 = static_cast<size_t>(forest.lut_nb1);
      const size_t nb2 = static_cast<size_t>(forest.lut_nb2);
      const bool use_flat_memo = !use_lut && (nb1 > 0 && nb2 <= 262144ULL / nb1);
      std::vector<double> flat_memo;
      std::vector<uint8_t> flat_seen;
      if (use_flat_memo) {
        flat_memo.resize(nb1 * nb2, NA_REAL);
        flat_seen.assign(nb1 * nb2, 0u);
      }
      for (size_t row = 0; row < size; ++row) {
        const int32_t b1 = output.bg_bin1[row];
        const int32_t b2 = output.bg_bin2[row];
        if (b1 < 0 || b2 < 0) {
          predictions[row] = NA_REAL;
        } else if (use_lut) {
          predictions[row] = forest.lut_norm[static_cast<size_t>(b2) * nb1 + static_cast<size_t>(b1)];
        } else if (use_flat_memo) {
          const size_t slot = static_cast<size_t>(b2) * nb1 + static_cast<size_t>(b1);
          if (!flat_seen[slot]) {
            flat_memo[slot] = forest_value_walk(forest, first[row], second[row]);
            flat_seen[slot] = 1u;
          }
          predictions[row] = flat_memo[slot];
        } else {
          predictions[row] = forest_value_walk(forest, first[row], second[row]);
        }
      }

      output.weights.resize(static_cast<size_t>(n_boot) + 1);
      output.log_weights.resize(static_cast<size_t>(n_boot) + 1);
      output.bandwidth1.resize(static_cast<size_t>(n_boot) + 1);
      output.bandwidth2.resize(static_cast<size_t>(n_boot) + 1);
      output.baseline.resize(static_cast<size_t>(n_boot) + 1);
      for (int replicate = 0; replicate <= n_boot; ++replicate) {
        auto& current = output.weights[static_cast<size_t>(replicate)];
        auto& current_log = output.log_weights[static_cast<size_t>(replicate)];
        current.resize(size);
        current_log.resize(size);
        double mass = 0.0;
        const double* rep_counts = (replicate == 0) ? nullptr
          : (counts_p + static_cast<size_t>(replicate - 1) * size);
        for (size_t row = 0; row < size; ++row) {
          current[row] = std::isfinite(predictions[row])
            ? (replicate == 0 ? norm_weights[row] : rep_counts[row]) : 0.0;
          mass += current[row];
        }
        if (!(mass > 0.0)) {
          throw std::runtime_error("A bootstrap replicate has no valid background rows for a model.");
        }
        const size_t sample_size = replicate == 0 ? size
          : static_cast<size_t>(std::max<long long>(1LL, std::llround(mass)));
        double baseline = 0.0;
        for (size_t row = 0; row < size; ++row) {
          current[row] /= mass;
          if (current[row] > 0.0) {
            baseline += current[row] * predictions[row];
            current_log[row] = std::log(current[row]);
          } else {
            current_log[row] = -INFINITY;
          }
        }
        output.baseline[static_cast<size_t>(replicate)] = replicate == 0
          ? point->phi0[static_cast<size_t>(model)] : baseline;
        output.bandwidth1[static_cast<size_t>(replicate)] =
          output.axis1.bandwidth(current, bandwidth_multiplier, replicate > 0, sample_size);
        output.bandwidth2[static_cast<size_t>(replicate)] =
          output.axis2.bandwidth(current, bandwidth_multiplier, replicate > 0, sample_size);
      }
    } catch (...) {
      has_error.store(true, std::memory_order_relaxed);
#ifdef _OPENMP
#pragma omp critical
#endif
      { if (!omp_err) omp_err = std::current_exception(); }
    }
  }
  if (omp_err) std::rethrow_exception(omp_err);

  // Keep the source cache rooted until the new pointer owns its R reference.
  RObject point_cache(point_pointer);
  XPtr<ExtendedPrepared> pointer(result.release(), true, extended_tag());
  pointer.attr("point_cache") = point_cache;
  return pointer;
}

static List query(SEXP pointer, List query_values, List point_result,
                  bool conditional, bool knn, int k_min, int k_nn, int n_threads) {
  auto& cache = checked(pointer);
  const auto& point = *cache.point;
  if (n_threads < 1 || k_min < 1 || k_nn < 1) {
    stop("Thread and neighbour counts must be positive.");
  }
  if (!point_result.containsElementNamed("pred") ||
      !point_result.containsElementNamed("pair_predictions") ||
      !point_result.containsElementNamed("shapley") ||
      !point_result.containsElementNamed("baseline")) {
    stop("`point_result` must contain `pred`, `pair_predictions`, `shapley`, and `baseline`.");
  }
  NumericVector point_predictions = point_result["pred"];
  NumericMatrix pair_predictions = point_result["pair_predictions"];
  const size_t n_queries = static_cast<size_t>(point_predictions.size());
  const size_t n_background = cache.n_background;
  const int n_vars = point.n_vars;
  if (n_queries > static_cast<size_t>(std::numeric_limits<int>::max())) {
    stop("Extended query exceeds supported matrix dimensions.");
  }
  if (query_values.size() != n_vars || pair_predictions.nrow() != static_cast<int>(n_queries) ||
      pair_predictions.ncol() != point.n_models) stop("Extended query dimensions do not match.");
  NumericMatrix point_shapley = as<NumericMatrix>(point_result["shapley"]);
  if (point_shapley.nrow() != static_cast<int>(n_queries) || point_shapley.ncol() != n_vars) {
    stop("Point Shapley dimensions do not match the query and cache.");
  }
  const bool interactions_requested = point_result.containsElementNamed("interactions");
  NumericMatrix point_interactions = interactions_requested
    ? as<NumericMatrix>(point_result["interactions"]) : NumericMatrix(0, 0);
  if (interactions_requested && (point_interactions.nrow() != static_cast<int>(n_queries) ||
      point_interactions.ncol() != point.n_models)) {
    stop("Point interaction dimensions do not match the query and cache.");
  }
  const long double bootstrap_cells = static_cast<long double>(n_queries) * n_vars * cache.n_boot;
  if (bootstrap_cells > static_cast<long double>(R_XLEN_T_MAX)) {
    stop("Bootstrap Shapley output exceeds the supported R vector size.");
  }
  std::vector<NumericVector> query_keep;
  query_keep.reserve(static_cast<size_t>(n_vars));
  std::vector<const double*> query_pointers(static_cast<size_t>(n_vars));
  for (int variable = 0; variable < n_vars; ++variable) {
    query_keep.push_back(as<NumericVector>(query_values[variable]));
    if (query_keep.back().size() != static_cast<R_xlen_t>(n_queries)) stop("Query vector length mismatch.");
    query_pointers[static_cast<size_t>(variable)] = REAL(query_keep.back());
  }

  // Both directional tables share a 64 MiB retained-value budget across models.
  // For exact integer-vote forests (leaf_mode == 0) with a ready LUT, direct lut_norm
  // indexing is provably 0.0-ULP identical and needs 0 bytes of ExpectationTable RAM.
  const size_t cells_per_table = (64ULL * 1024 * 1024) /
    (2 * sizeof(double) * static_cast<size_t>(std::max(1, point.n_models)));
  std::vector<ExpectationTable> first_tables(static_cast<size_t>(point.n_models));
  std::vector<ExpectationTable> second_tables(static_cast<size_t>(point.n_models));
  std::vector<uint8_t> use_direct_lut(static_cast<size_t>(point.n_models), 0u);

#ifdef _OPENMP
  const int eff_t = std::max(1, n_threads);
#else
  (void)n_threads;
#endif
  std::exception_ptr tab_err = nullptr;
  std::atomic<bool> tab_has_err{false};
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(eff_t) if(eff_t > 1 && point.n_models > 1)
#endif
  for (int model = 0; model < point.n_models; ++model) {
    if (tab_has_err.load(std::memory_order_relaxed)) continue;
    try {
      const auto& forest = *point.forest_ptrs[static_cast<size_t>(model)];
      if (forest.leaf_mode == 0 && forest.lut_ready && forest.lut_allowed && forest.imos_safe) {
        use_direct_lut[static_cast<size_t>(model)] = 1u;
        continue;
      }
      first_tables[static_cast<size_t>(model)].build_with_ref(
        forest, query_pointers[static_cast<size_t>(point.v1_i[static_cast<size_t>(model)])],
        n_queries, cache.models[static_cast<size_t>(model)].bg_group2, true, cells_per_table);
      second_tables[static_cast<size_t>(model)].build_with_ref(
        forest, query_pointers[static_cast<size_t>(point.v2_i[static_cast<size_t>(model)])],
        n_queries, cache.models[static_cast<size_t>(model)].bg_group1, false, cells_per_table);
    } catch (...) {
      tab_has_err.store(true, std::memory_order_relaxed);
#ifdef _OPENMP
#pragma omp critical
#endif
      { if (!tab_err) tab_err = std::current_exception(); }
    }
  }
  if (tab_err) std::rethrow_exception(tab_err);

  NumericMatrix shapley = clone(point_shapley);
  NumericMatrix interactions = interactions_requested
    ? clone(point_interactions) : NumericMatrix(0, 0);
  NumericMatrix ess(static_cast<int>(n_queries), n_vars);
  std::fill(ess.begin(), ess.end(), INFINITY);
  NumericMatrix bw_ratio(static_cast<int>(n_queries), n_vars);
  std::fill(bw_ratio.begin(), bw_ratio.end(), -INFINITY);
  NumericMatrix log_dens(static_cast<int>(n_queries), n_vars);
  std::fill(log_dens.begin(), log_dens.end(), INFINITY);
  NumericVector bootstrap(static_cast<R_xlen_t>(bootstrap_cells));
  bootstrap.attr("dim") = IntegerVector::create(static_cast<int>(n_queries), n_vars, cache.n_boot);
  double* out = REAL(shapley);
  double* boot = REAL(bootstrap);
  double* ess_out = REAL(ess);
  double* interaction_out = interactions_requested ? REAL(interactions) : nullptr;
  double* bw_ratio_out = REAL(bw_ratio);
  double* log_dens_out = REAL(log_dens);
  const double* model_pred = REAL(pair_predictions);
  const double* predictions = REAL(point_predictions);

#ifdef _OPENMP
  const int use_q_threads = (eff_t > 1 && n_queries > 1) ? eff_t : 1;
#endif
  std::exception_ptr error = nullptr;
  std::atomic<bool> has_error{false};
#ifdef _OPENMP
#pragma omp parallel num_threads(use_q_threads) if(use_q_threads > 1)
#endif
  {
    std::vector<std::pair<size_t, double>> first_weights, second_weights;
    std::vector<std::pair<size_t, int>> selected_scratch;
    std::vector<double> val_cache1, val_cache2;
    std::vector<uint32_t> stamp1, stamp2;
    uint32_t gen = 0u;
    bool scratch_ready = false;

    try {
      if (cache.n_boot > 0) {
        val_cache1.resize(n_background, NA_REAL);
        val_cache2.resize(n_background, NA_REAL);
        stamp1.assign(n_background, 0u);
        stamp2.assign(n_background, 0u);
      }
      scratch_ready = true;
    } catch (...) {
      has_error.store(true, std::memory_order_relaxed);
#ifdef _OPENMP
#pragma omp critical
#endif
      { if (!error) error = std::current_exception(); }
    }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t query_index = 0; query_index < static_cast<int64_t>(n_queries); ++query_index) {
      if (!scratch_ready || has_error.load(std::memory_order_relaxed)) continue;
      try {
        const size_t row = static_cast<size_t>(query_index);
        if (!std::isfinite(predictions[row])) {
          for (int variable = 0; variable < n_vars; ++variable) {
            ess_out[static_cast<size_t>(variable) * n_queries + row] = NA_REAL;
            bw_ratio_out[static_cast<size_t>(variable) * n_queries + row] = NA_REAL;
            log_dens_out[static_cast<size_t>(variable) * n_queries + row] = NA_REAL;
            for (int replicate = 0; replicate < cache.n_boot; ++replicate) {
              boot[(static_cast<size_t>(replicate) * n_vars + variable) * n_queries + row] = NA_REAL;
            }
          }
          continue;
        }
        if (conditional) {
          for (int variable = 0; variable < n_vars; ++variable) {
            out[static_cast<size_t>(variable) * n_queries + row] = 0.0;
          }
        }
        for (int model = 0; model < point.n_models; ++model) {
          const auto& background = cache.models[static_cast<size_t>(model)];
          const auto& forest = *point.forest_ptrs[static_cast<size_t>(model)];
          const int first = point.v1_i[static_cast<size_t>(model)];
          const int second = point.v2_i[static_cast<size_t>(model)];
          const double x1 = query_pointers[static_cast<size_t>(first)][row];
          const double x2 = query_pointers[static_cast<size_t>(second)][row];
          const double prediction = model_pred[static_cast<size_t>(model) * n_queries + row];
          const double model_weight = point.w_m_n[static_cast<size_t>(model)] * point.scale;

          const bool direct_lut = use_direct_lut[static_cast<size_t>(model)] != 0u;
          const auto& tab1 = first_tables[static_cast<size_t>(model)];
          const auto& tab2 = second_tables[static_cast<size_t>(model)];
          const bool need_qbin = direct_lut || tab1.predictions.empty() || tab2.predictions.empty();
          const int32_t q_bin1 = need_qbin ? bivrf_shap_internal::bin_val_safe(forest, false, x1) : -1;
          const int32_t q_bin2 = need_qbin ? bivrf_shap_internal::bin_val_safe(forest, true, x2) : -1;
          const size_t nb1 = static_cast<size_t>(forest.lut_nb1);

          if (cache.n_boot > 0 && !direct_lut && (tab1.predictions.empty() || tab2.predictions.empty())) {
            ++gen;
            if (gen == 0u) {
              std::fill(stamp1.begin(), stamp1.end(), 0u);
              std::fill(stamp2.begin(), stamp2.end(), 0u);
              gen = 1u;
            }
          }

          const auto mixed_value = [&](size_t observation, bool first_axis) noexcept -> double {
            if (direct_lut) {
              const int32_t r = first_axis ? q_bin1 : background.bg_bin1[observation];
              const int32_t c = first_axis ? background.bg_bin2[observation] : q_bin2;
              if (r < 0 || c < 0) return NA_REAL;
              return forest.lut_norm[static_cast<size_t>(c) * nb1 + static_cast<size_t>(r)];
            }
            const auto& table = first_axis ? tab1 : tab2;
            if (!table.predictions.empty()) return table.at(row, observation);
            if (cache.n_boot > 0) {
              auto& st = first_axis ? stamp1 : stamp2;
              auto& vc = first_axis ? val_cache1 : val_cache2;
              if (st[observation] == gen) return vc[observation];
              const double value = first_axis
                ? forest_value_bin(forest, q_bin1, background.bg_bin2[observation], x1, background.axis2.values[observation])
                : forest_value_bin(forest, background.bg_bin1[observation], q_bin2, background.axis1.values[observation], x2);
              st[observation] = gen;
              vc[observation] = value;
              return value;
            }
            return first_axis
              ? forest_value_bin(forest, q_bin1, background.bg_bin2[observation], x1, background.axis2.values[observation])
              : forest_value_bin(forest, background.bg_bin1[observation], q_bin2, background.axis1.values[observation], x2);
          };

          for (int replicate = conditional ? 0 : 1; replicate <= cache.n_boot; ++replicate) {
            const auto& weights = background.weights[static_cast<size_t>(replicate)];
            const double* log_w = background.log_weights[static_cast<size_t>(replicate)].data();
            const double* counts = replicate == 0 ? nullptr : cache.counts.data() + static_cast<size_t>(replicate - 1) * n_background;
            if (conditional) {
              bivrf_explain_math::KernelDiagnostics diag1, diag2;
              const double ess1 = background.axis1.kernel(
                x1, weights, counts, background.bandwidth1[static_cast<size_t>(replicate)],
                k_min, k_nn, knn, first_weights, replicate == 0 ? &diag1 : nullptr,
                log_w, &selected_scratch);
              const double ess2 = background.axis2.kernel(
                x2, weights, counts, background.bandwidth2[static_cast<size_t>(replicate)],
                k_min, k_nn, knn, second_weights, replicate == 0 ? &diag2 : nullptr,
                log_w, &selected_scratch);
              if (replicate == 0) {
                ess_out[static_cast<size_t>(first) * n_queries + row] = std::min(ess_out[static_cast<size_t>(first) * n_queries + row], ess1);
                ess_out[static_cast<size_t>(second) * n_queries + row] = std::min(ess_out[static_cast<size_t>(second) * n_queries + row], ess2);
                bw_ratio_out[static_cast<size_t>(first) * n_queries + row] = std::max(bw_ratio_out[static_cast<size_t>(first) * n_queries + row], diag1.bandwidth_ratio);
                bw_ratio_out[static_cast<size_t>(second) * n_queries + row] = std::max(bw_ratio_out[static_cast<size_t>(second) * n_queries + row], diag2.bandwidth_ratio);
                log_dens_out[static_cast<size_t>(first) * n_queries + row] = std::min(log_dens_out[static_cast<size_t>(first) * n_queries + row], diag1.log_density);
                log_dens_out[static_cast<size_t>(second) * n_queries + row] = std::min(log_dens_out[static_cast<size_t>(second) * n_queries + row], diag2.log_density);
              }
            }
            double mean1 = 0.0, mean2 = 0.0;
            if (conditional) {
              for (const auto& entry : first_weights) mean1 += entry.second * mixed_value(entry.first, true);
              for (const auto& entry : second_weights) mean2 += entry.second * mixed_value(entry.first, false);
            } else {
              for (size_t observation = 0; observation < n_background; ++observation) {
                if (weights[observation] > 0.0) {
                  mean1 += weights[observation] * mixed_value(observation, true);
                  mean2 += weights[observation] * mixed_value(observation, false);
                }
              }
            }
            const double baseline = background.baseline[static_cast<size_t>(replicate)];
            const double phi1 = 0.5 * ((mean1 - baseline) + (prediction - mean2));
            const double phi2 = 0.5 * ((mean2 - baseline) + (prediction - mean1));
            if (replicate == 0) {
              out[static_cast<size_t>(first) * n_queries + row] += model_weight * phi1;
              out[static_cast<size_t>(second) * n_queries + row] += model_weight * phi2;
              if (interactions_requested) {
                interaction_out[static_cast<size_t>(model) * n_queries + row] =
                  model_weight * (prediction - mean1 - mean2 + baseline);
              }
            } else {
              const size_t offset = static_cast<size_t>(replicate - 1) * n_vars * n_queries;
              boot[offset + static_cast<size_t>(first) * n_queries + row] += model_weight * phi1;
              boot[offset + static_cast<size_t>(second) * n_queries + row] += model_weight * phi2;
            }
          }
        }
      } catch (...) {
        has_error.store(true, std::memory_order_relaxed);
#ifdef _OPENMP
#pragma omp critical
#endif
        { if (!error) error = std::current_exception(); }
      }
    }
  }
  if (error) std::rethrow_exception(error);

  bivrf_v03::NamedResult result(3 + interactions_requested + 3 * conditional + (cache.n_boot > 0));
  result.add("shapley", shapley);
  result.add("baseline", point_result["baseline"]);
  result.add("pred", point_predictions);
  if (interactions_requested) result.add("interactions", interactions);
  if (conditional) {
    for (double& value : ess) if (std::isinf(value)) value = NA_REAL;
    for (double& value : bw_ratio) if (value == -INFINITY) value = NA_REAL;
    for (double& value : log_dens) if (value == INFINITY) value = NA_REAL;
    result.add("ess", ess);
    result.add("cond_bandwidth_ratio", bw_ratio);
    result.add("cond_log_density", log_dens);
  }
  if (cache.n_boot > 0) result.add("bootstrap_shapley", bootstrap);
  return result.finish();
}

} // namespace bivrf_explain_internal
#endif
