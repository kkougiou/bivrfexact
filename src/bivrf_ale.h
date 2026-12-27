#ifndef BIVRF_ALE_H
#define BIVRF_ALE_H

namespace bivrf_ale_internal {

static void check_edges(const NumericVector& edges) {
  if (edges.size() < 2) stop("ALE bin edges need at least two distinct values.");
  for (R_xlen_t index = 0; index < edges.size(); ++index) {
    if (!std::isfinite(edges[index]) || (index > 0 && edges[index] <= edges[index - 1])) {
      stop("ALE bin edges must be finite and strictly increasing.");
    }
  }
}

static int bin(double value, const double* edges, int n_edges) noexcept {
  const int b = static_cast<int>(std::lower_bound(edges + 1, edges + n_edges, value) - edges - 1);
  return std::max(0, std::min(n_edges - 2, b));
}

static List evaluate(SEXP pointer, NumericVector first, NumericVector second,
                     NumericVector weights, NumericVector edges1, NumericVector edges2,
                     int order, int axis, int threads, bool reverse_axes) {
  const auto& forest = *bivrf_v03::get_checked_cf(pointer);
  const R_xlen_t count = first.size();
  if (count == 0 || second.size() != count || weights.size() != count) stop("ALE background dimensions do not match.");
  if (order != 1 && order != 2) stop("ALE order must be one or two.");
  if (axis < 0 || axis > 1 || threads < 1) stop("Invalid ALE axis or thread count.");
  check_edges(edges1); check_edges(edges2);
  if (static_cast<double>(edges1.size()) * edges2.size() > INT_MAX) stop("ALE grid is too large; reduce n_bins.");
  const double* p_first  = REAL(first);
  const double* p_second = REAL(second);
  const double* p_edges1 = REAL(edges1);
  const double* p_edges2 = REAL(edges2);
  const int n_edges1 = static_cast<int>(edges1.size());
  const int n_edges2 = static_cast<int>(edges2.size());
  std::vector<double> normalised;
  bivrf_shap_internal::normalize_positive_weights(REAL(weights), static_cast<size_t>(count), "background_weights", normalised);
  for (R_xlen_t row = 0; row < count; ++row) {
    if (!std::isfinite(p_first[row]) || !std::isfinite(p_second[row])) stop("ALE background must be complete and finite.");
    if ((order == 2 || axis == 0) && (p_first[row] < p_edges1[0] || p_first[row] > p_edges1[n_edges1 - 1])) stop("ALE edges do not cover the background.");
    if ((order == 2 || axis == 1) && (p_second[row] < p_edges2[0] || p_second[row] > p_edges2[n_edges2 - 1])) stop("ALE edges do not cover the background.");
  }

  // CL-01 / A04: Never call ensure_imos_lut() here. If a LUT is already ready, index it in O(1);
  // otherwise deduplicate split-cell evaluations via a lazy flat tree-walk memo (0.0 ULP exact).
  const bool use_existing_lut = forest.lut_ready && forest.lut_allowed && forest.imos_safe;
  const size_t nb1 = static_cast<size_t>(forest.lut_nb1);
  const size_t nb2 = static_cast<size_t>(forest.lut_nb2);

  if (order == 1) {
    const NumericVector edges = axis == 0 ? edges1 : edges2;
    const double* p_edges = axis == 0 ? p_edges1 : p_edges2;
    const int n_edges = axis == 0 ? n_edges1 : n_edges2;
    const int bins = n_edges - 1;
    NumericVector local(bins), mass(bins), accumulated(bins + 1);
    IntegerVector observations(bins);
    std::vector<double> difference(static_cast<size_t>(count));
    std::vector<int> membership(static_cast<size_t>(count));
    double* p_diff = difference.data();
    int* p_mem = membership.data();

    std::vector<int32_t> edge_bins(static_cast<size_t>(n_edges));
    for (int e = 0; e < n_edges; ++e) {
      edge_bins[static_cast<size_t>(e)] = bivrf_shap_internal::bin_val_safe(forest, axis == 1, p_edges[e]);
    }

    if (use_existing_lut) {
      const double* lut = forest.lut_norm.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
#endif
      for (R_xlen_t row = 0; row < count; ++row) {
        const int current = bin(axis == 0 ? p_first[row] : p_second[row], p_edges, n_edges);
        p_mem[row] = current;
        const int32_t o_bin = bivrf_shap_internal::bin_val_safe(
          forest, axis == 0, axis == 0 ? p_second[row] : p_first[row]);
        const int32_t e_lo = edge_bins[static_cast<size_t>(current)];
        const int32_t e_hi = edge_bins[static_cast<size_t>(current + 1)];
        const double lower = (e_lo < 0 || o_bin < 0) ? NA_REAL
          : (axis == 0 ? lut[static_cast<size_t>(o_bin) * nb1 + static_cast<size_t>(e_lo)]
                       : lut[static_cast<size_t>(e_lo) * nb1 + static_cast<size_t>(o_bin)]);
        const double upper = (e_hi < 0 || o_bin < 0) ? NA_REAL
          : (axis == 0 ? lut[static_cast<size_t>(o_bin) * nb1 + static_cast<size_t>(e_hi)]
                       : lut[static_cast<size_t>(e_hi) * nb1 + static_cast<size_t>(o_bin)]);
        p_diff[row] = upper - lower;
      }
    } else {
      // Lazy flat tree-walk memo over (row_bin, col_bin) cells touched by this 1D ALE call.
      std::vector<int32_t> lo_id(static_cast<size_t>(count), -1);
      std::vector<int32_t> hi_id(static_cast<size_t>(count), -1);
      std::vector<double> rep_x1, rep_x2;
      const size_t flat_cells = (nb1 > 0 && nb2 <= 262144ULL / nb1) ? (nb1 * nb2) : 0ULL;
      if (flat_cells > 0ULL) {
        std::vector<int32_t> cell_memo(flat_cells, -1);
        rep_x1.reserve(std::min<size_t>(flat_cells, static_cast<size_t>(count) * 2));
        rep_x2.reserve(rep_x1.capacity());
        auto reg_pt = [&](int32_t r, int32_t c, double x1v, double x2v) -> int32_t {
          if (r < 0 || c < 0) return -1;
          const size_t slot = static_cast<size_t>(c) * nb1 + static_cast<size_t>(r);
          int32_t cid = cell_memo[slot];
          if (cid < 0) {
            cid = static_cast<int32_t>(rep_x1.size());
            cell_memo[slot] = cid;
            rep_x1.push_back(x1v);
            rep_x2.push_back(x2v);
          }
          return cid;
        };
        for (R_xlen_t row = 0; row < count; ++row) {
          const int current = bin(axis == 0 ? p_first[row] : p_second[row], p_edges, n_edges);
          p_mem[row] = current;
          const int32_t o_bin = bivrf_shap_internal::bin_val_safe(
            forest, axis == 0, axis == 0 ? p_second[row] : p_first[row]);
          const int32_t e_lo = edge_bins[static_cast<size_t>(current)];
          const int32_t e_hi = edge_bins[static_cast<size_t>(current + 1)];
          if (axis == 0) {
            lo_id[static_cast<size_t>(row)] = reg_pt(e_lo, o_bin, p_edges[current], p_second[row]);
            hi_id[static_cast<size_t>(row)] = reg_pt(e_hi, o_bin, p_edges[current + 1], p_second[row]);
          } else {
            lo_id[static_cast<size_t>(row)] = reg_pt(o_bin, e_lo, p_first[row], p_edges[current]);
            hi_id[static_cast<size_t>(row)] = reg_pt(o_bin, e_hi, p_first[row], p_edges[current + 1]);
          }
        }
      } else {
        bivrf_v03::FlatCellMapV3 cmap;
        cmap.init(std::min<size_t>(static_cast<size_t>(count) * 2, 16384ULL));
        rep_x1.reserve(std::min<size_t>(static_cast<size_t>(count) * 2, 16384ULL));
        rep_x2.reserve(rep_x1.capacity());
        auto reg_pt = [&](int32_t r, int32_t c, double x1v, double x2v) -> int32_t {
          if (r < 0 || c < 0) return -1;
          const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(r)) << 32) |
                               static_cast<uint64_t>(static_cast<uint32_t>(c));
          bool inserted = false;
          const int32_t cid = cmap.find_or_insert(key, static_cast<int32_t>(rep_x1.size()), inserted);
          if (inserted) {
            rep_x1.push_back(x1v);
            rep_x2.push_back(x2v);
          }
          return cid;
        };
        for (R_xlen_t row = 0; row < count; ++row) {
          const int current = bin(axis == 0 ? p_first[row] : p_second[row], p_edges, n_edges);
          p_mem[row] = current;
          const int32_t o_bin = bivrf_shap_internal::bin_val_safe(
            forest, axis == 0, axis == 0 ? p_second[row] : p_first[row]);
          const int32_t e_lo = edge_bins[static_cast<size_t>(current)];
          const int32_t e_hi = edge_bins[static_cast<size_t>(current + 1)];
          if (axis == 0) {
            lo_id[static_cast<size_t>(row)] = reg_pt(e_lo, o_bin, p_edges[current], p_second[row]);
            hi_id[static_cast<size_t>(row)] = reg_pt(e_hi, o_bin, p_edges[current + 1], p_second[row]);
          } else {
            lo_id[static_cast<size_t>(row)] = reg_pt(o_bin, e_lo, p_first[row], p_edges[current]);
            hi_id[static_cast<size_t>(row)] = reg_pt(o_bin, e_hi, p_first[row], p_edges[current + 1]);
          }
        }
      }

      const size_t n_uniq = rep_x1.size();
      std::vector<double> u_vals(n_uniq, NA_REAL);
      const double* rx1 = rep_x1.data();
      const double* rx2 = rep_x2.data();
      double* uv = u_vals.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1 && n_uniq > 1)
#endif
      for (int64_t ui = 0; ui < static_cast<int64_t>(n_uniq); ++ui) {
        uv[static_cast<size_t>(ui)] = bivrf_explain_internal::forest_value_walk(
          forest, rx1[static_cast<size_t>(ui)], rx2[static_cast<size_t>(ui)]);
      }

      for (R_xlen_t row = 0; row < count; ++row) {
        const int32_t lid = lo_id[static_cast<size_t>(row)];
        const int32_t hid = hi_id[static_cast<size_t>(row)];
        const double lower = (lid < 0) ? NA_REAL : uv[static_cast<size_t>(lid)];
        const double upper = (hid < 0) ? NA_REAL : uv[static_cast<size_t>(hid)];
        p_diff[row] = upper - lower;
      }
    }

    for (R_xlen_t row = 0; row < count; ++row) {
      const int current = membership[static_cast<size_t>(row)];
      local[current] += normalised[static_cast<size_t>(row)] * difference[static_cast<size_t>(row)];
      mass[current] += normalised[static_cast<size_t>(row)];
      if (normalised[static_cast<size_t>(row)] > 0) ++observations[current];
    }
    double centre = 0, total = 0;
    for (int current = 0; current < bins; ++current) {
      if (!(mass[current] > 0)) stop("Each one-dimensional ALE bin needs positive background mass.");
      local[current] /= mass[current];
      accumulated[current + 1] = accumulated[current] + local[current];
      centre += mass[current] * (accumulated[current] + accumulated[current + 1]) / 2;
      total += mass[current];
    }
    for (double& value : accumulated) value -= centre / total;
    return List::create(_["x"] = edges, _["ale"] = accumulated,
      _["local_effect"] = local, _["bin_weight"] = mass,
      _["bin_count"] = observations, _["imputed"] = LogicalVector(bins, false));
  }

  const int rows = n_edges1 - 1, columns = n_edges2 - 1;
  NumericMatrix mass(rows, columns), local(rows, columns), accumulated(rows + 1, columns + 1);
  IntegerMatrix observations(rows, columns), source(rows, columns);
  LogicalMatrix imputed(rows, columns);
  for (R_xlen_t index = 0; index < count; ++index) {
    const int row = bin(p_first[index], p_edges1, n_edges1);
    const int column = bin(p_second[index], p_edges2, n_edges2);
    mass(row, column) += normalised[static_cast<size_t>(index)];
    if (normalised[static_cast<size_t>(index)] > 0) ++observations(row, column);
  }
  const int cells = rows * columns;
  const double* p_mass = REAL(mass);
  double* p_local = REAL(local);

  // Deduplicate 2D ALE grid corners: each interior corner was previously evaluated 4x.
  const size_t n_corners = static_cast<size_t>(n_edges1) * static_cast<size_t>(n_edges2);
  std::vector<uint8_t> corner_needed(n_corners, 0u);
  for (int cell = 0; cell < cells; ++cell) {
    if (!(p_mass[cell] > 0)) continue;
    const int row = cell % rows, column = cell / rows;
    corner_needed[static_cast<size_t>(column) * n_edges1 + static_cast<size_t>(row)] = 1u;
    corner_needed[static_cast<size_t>(column) * n_edges1 + static_cast<size_t>(row + 1)] = 1u;
    corner_needed[static_cast<size_t>(column + 1) * n_edges1 + static_cast<size_t>(row)] = 1u;
    corner_needed[static_cast<size_t>(column + 1) * n_edges1 + static_cast<size_t>(row + 1)] = 1u;
  }
  std::vector<int32_t> e1_bins(static_cast<size_t>(n_edges1)), e2_bins(static_cast<size_t>(n_edges2));
  for (int i = 0; i < n_edges1; ++i) e1_bins[static_cast<size_t>(i)] = bivrf_shap_internal::bin_val_safe(forest, false, p_edges1[i]);
  for (int j = 0; j < n_edges2; ++j) e2_bins[static_cast<size_t>(j)] = bivrf_shap_internal::bin_val_safe(forest, true, p_edges2[j]);

  std::vector<double> corner_vals(n_corners, NA_REAL);
  if (use_existing_lut) {
    const double* lut = forest.lut_norm.data();
    for (int col = 0; col < n_edges2; ++col) {
      for (int row = 0; row < n_edges1; ++row) {
        const size_t cidx = static_cast<size_t>(col) * n_edges1 + static_cast<size_t>(row);
        if (!corner_needed[cidx]) continue;
        const int32_t r = e1_bins[static_cast<size_t>(row)];
        const int32_t c = e2_bins[static_cast<size_t>(col)];
        corner_vals[cidx] = (r < 0 || c < 0) ? NA_REAL
          : lut[static_cast<size_t>(c) * nb1 + static_cast<size_t>(r)];
      }
    }
  } else {
    // Deduplicate needed corners by forest split cell (r, c) into unique tree-walk tasks.
    std::vector<int32_t> corner_to_u(n_corners, -1);
    std::vector<double> rep_x1, rep_x2;
    bivrf_v03::FlatCellMapV3 cmap;
    cmap.init(std::min<size_t>(n_corners, 4096ULL));
    for (int col = 0; col < n_edges2; ++col) {
      for (int row = 0; row < n_edges1; ++row) {
        const size_t cidx = static_cast<size_t>(col) * n_edges1 + static_cast<size_t>(row);
        if (!corner_needed[cidx]) continue;
        const int32_t r = e1_bins[static_cast<size_t>(row)];
        const int32_t c = e2_bins[static_cast<size_t>(col)];
        if (r < 0 || c < 0) continue;
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(r)) << 32) |
                             static_cast<uint64_t>(static_cast<uint32_t>(c));
        bool inserted = false;
        const int32_t cid = cmap.find_or_insert(key, static_cast<int32_t>(rep_x1.size()), inserted);
        if (inserted) {
          rep_x1.push_back(p_edges1[row]);
          rep_x2.push_back(p_edges2[col]);
        }
        corner_to_u[cidx] = cid;
      }
    }
    const size_t n_uniq = rep_x1.size();
    std::vector<double> u_vals(n_uniq, NA_REAL);
    const double* rx1 = rep_x1.data();
    const double* rx2 = rep_x2.data();
    double* uv = u_vals.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1 && n_uniq > 1)
#endif
    for (int64_t ui = 0; ui < static_cast<int64_t>(n_uniq); ++ui) {
      uv[static_cast<size_t>(ui)] = bivrf_explain_internal::forest_value_walk(
        forest, rx1[static_cast<size_t>(ui)], rx2[static_cast<size_t>(ui)]);
    }
    for (size_t cidx = 0; cidx < n_corners; ++cidx) {
      const int32_t cid = corner_to_u[cidx];
      if (cid >= 0) corner_vals[cidx] = uv[static_cast<size_t>(cid)];
    }
  }

  for (int cell = 0; cell < cells; ++cell) {
    if (!(p_mass[cell] > 0)) continue;
    const int row = cell % rows, column = cell / rows;
    const double upper_right = corner_vals[static_cast<size_t>(column + 1) * n_edges1 + static_cast<size_t>(row + 1)];
    const double lower_right = corner_vals[static_cast<size_t>(column + 1) * n_edges1 + static_cast<size_t>(row)];
    const double upper_left  = corner_vals[static_cast<size_t>(column) * n_edges1 + static_cast<size_t>(row + 1)];
    const double lower_left  = corner_vals[static_cast<size_t>(column) * n_edges1 + static_cast<size_t>(row)];
    p_local[cell] = (upper_right - lower_right) - (upper_left - lower_left);
  }

  std::vector<int> occupied;
  for (int cell = 0; cell < cells; ++cell) if (p_mass[cell] > 0) occupied.push_back(cell);
  if (occupied.empty()) stop("No occupied two-dimensional ALE bins remain.");
  const double range1 = edges1[rows] - edges1[0], range2 = edges2[columns] - edges2[0];
  for (int cell = 0; cell < cells; ++cell) {
    source[cell] = cell + 1;
    if (mass[cell] > 0) continue;
    imputed[cell] = true;
    const int row = cell % rows, column = cell / rows;
    const double x = (edges1[row] + edges1[row + 1]) / 2;
    const double y = (edges2[column] + edges2[column + 1]) / 2;
    double closest = INFINITY;
    int selected = occupied.front();
    for (int candidate : occupied) {
      const int candidate_row = candidate % rows, candidate_column = candidate / rows;
      const double dx = (x - (edges1[candidate_row] + edges1[candidate_row + 1]) / 2) / range1;
      const double dy = (y - (edges2[candidate_column] + edges2[candidate_column + 1]) / 2) / range2;
      const double distance = dx * dx + dy * dy;
      const int candidate_order = reverse_axes ? candidate_column + candidate_row * columns : candidate;
      const int selected_order = reverse_axes ? selected / rows + (selected % rows) * columns : selected;
      // Resolve ties in the displayed pair orientation, also for reversed models.
      if (distance < closest || (distance == closest && candidate_order < selected_order)) {
        closest = distance;
        selected = candidate;
      }
    }
    local[cell] = local[selected];
    source[cell] = selected + 1;
  }
  for (int column = 1; column <= columns; ++column) {
    double sum = 0;
    for (int row = 1; row <= rows; ++row) {
      sum += local(row - 1, column - 1);
      accumulated(row, column) = sum + accumulated(row, column - 1);
    }
  }
  std::vector<double> remove_first(rows + 1, 0), remove_second(columns + 1, 0);
  for (int row = 0; row < rows; ++row) {
    double difference = 0, row_mass = 0;
    for (int column = 0; column < columns; ++column) {
      difference += mass(row, column) * ((accumulated(row + 1, column) - accumulated(row, column)) +
        (accumulated(row + 1, column + 1) - accumulated(row, column + 1))) / 2;
      row_mass += mass(row, column);
    }
    if (!(row_mass > 0)) stop("Each ALE axis bin needs positive background mass.");
    remove_first[static_cast<size_t>(row + 1)] = remove_first[static_cast<size_t>(row)] + difference / row_mass;
  }
  for (int column = 0; column < columns; ++column) {
    double difference = 0, column_mass = 0;
    for (int row = 0; row < rows; ++row) {
      difference += mass(row, column) * ((accumulated(row, column + 1) - accumulated(row, column)) +
        (accumulated(row + 1, column + 1) - accumulated(row + 1, column))) / 2;
      column_mass += mass(row, column);
    }
    if (!(column_mass > 0)) stop("Each ALE axis bin needs positive background mass.");
    remove_second[static_cast<size_t>(column + 1)] = remove_second[static_cast<size_t>(column)] + difference / column_mass;
  }
  for (int column = 0; column <= columns; ++column) {
    for (int row = 0; row <= rows; ++row) {
      accumulated(row, column) -= remove_first[static_cast<size_t>(row)] + remove_second[static_cast<size_t>(column)];
    }
  }
  double centre = 0, total = 0;
  for (int column = 0; column < columns; ++column) {
    for (int row = 0; row < rows; ++row) {
      centre += mass(row, column) * (accumulated(row, column) + accumulated(row + 1, column) +
        accumulated(row, column + 1) + accumulated(row + 1, column + 1)) / 4;
      total += mass(row, column);
    }
  }
  for (double& value : accumulated) value -= centre / total;
  return List::create(_["x"] = List::create(edges1, edges2), _["ale"] = accumulated,
    _["local_effect"] = local, _["bin_weight"] = mass, _["bin_count"] = observations,
    _["imputed"] = imputed, _["imputation_source"] = source);
}

} // namespace bivrf_ale_internal
#endif
