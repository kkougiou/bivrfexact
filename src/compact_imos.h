#ifndef BIVRF_COMPACT_IMOS_H
#define BIVRF_COMPACT_IMOS_H

// Included inside bivrf_v03 after the forest and tree-walk definitions.
struct CompactImosFrame {
  int32_t node, r1, r2, c1, c2;
  uint64_t mask1, mask2;
};

template <typename DiffT>
struct CompactImosTileT {
  size_t row, column, width, height, offset;
  DiffT base_sum;
};

// 4-way lockstep tree-outer batched cold-tile evaluator preserving exact 128-bit
// integer accumulation (CARB-025a: 0.0-ULP parity between hot and cold tiles).
template <bool HasCat>
static void eval_cold_exact_4x(const CachedBivForest& forest,
                               const double* px1,
                               const double* px2,
                               size_t n_pts,
                               bool normalise,
                               double scale,
                               int n_threads,
                               double* out) {
  if (n_pts == 0) return;
  const size_t n_blocks = (n_pts + EVAL_BLOCK_SIZE - 1) / EVAL_BLOCK_SIZE;
  const int use_threads = (n_threads > 1 && n_blocks > 1) ? n_threads : 1;
  const uint32_t denom = normalise ? static_cast<uint32_t>(forest.ntree) : 1u;
  const int exp_scale = forest.compact_exponent;
  const CompactNode* nodes = forest.cnodes.data();
  const int32_t* tree_offset = forest.tree_offset.data();
  const int ntree = forest.ntree;

  std::vector<ExactInt128> all_acc(static_cast<size_t>(use_threads) * EVAL_BLOCK_SIZE);
#ifndef _OPENMP
  (void)use_threads;
#endif

#ifdef _OPENMP
#pragma omp parallel num_threads(use_threads) if(use_threads > 1)
#endif
  {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    ExactInt128* acc = all_acc.data() + static_cast<size_t>(tid) * EVAL_BLOCK_SIZE;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t b = 0; b < static_cast<int64_t>(n_blocks); ++b) {
      const size_t start = static_cast<size_t>(b) * EVAL_BLOCK_SIZE;
      const size_t end   = std::min(start + EVAL_BLOCK_SIZE, n_pts);
      const size_t len   = end - start;
      const size_t n4    = len & ~static_cast<size_t>(3);
      for (size_t i = 0; i < len; ++i) acc[i] = ExactInt128{};

      for (int t = 0; t < ntree; ++t) {
        const CompactNode* tree = nodes + tree_offset[t];
        for (size_t i = 0; i < n4; i += 4) {
          const size_t idx = start + i;
          const double a0 = px1[idx],     a1 = px1[idx + 1], a2 = px1[idx + 2], a3 = px1[idx + 3];
          const double b0 = px2[idx],     b1 = px2[idx + 1], b2 = px2[idx + 2], b3 = px2[idx + 3];
          int32_t k0 = 0, k1 = 0, k2 = 0, k3 = 0;
          for (;;) {
            const int32_t l0 = tree[k0].left;
            const int32_t l1 = tree[k1].left;
            const int32_t l2 = tree[k2].left;
            const int32_t l3 = tree[k3].left;
            if ((l0 & l1 & l2 & l3) < 0) break;
            if (l0 >= 0) k0 = step_node<HasCat>(tree[k0], l0, a0, b0);
            if (l1 >= 0) k1 = step_node<HasCat>(tree[k1], l1, a1, b1);
            if (l2 >= 0) k2 = step_node<HasCat>(tree[k2], l2, a2, b2);
            if (l3 >= 0) k3 = step_node<HasCat>(tree[k3], l3, a3, b3);
          }
          acc[i]     += ExactInt128::encode(tree[k0].val, exp_scale, false);
          acc[i + 1] += ExactInt128::encode(tree[k1].val, exp_scale, false);
          acc[i + 2] += ExactInt128::encode(tree[k2].val, exp_scale, false);
          acc[i + 3] += ExactInt128::encode(tree[k3].val, exp_scale, false);
        }
        for (size_t i = n4; i < len; ++i) {
          const int32_t leaf = walk_1x<HasCat>(tree, px1[start + i], px2[start + i]);
          acc[i] += ExactInt128::encode(tree[leaf].val, exp_scale, false);
        }
      }

      for (size_t i = 0; i < len; ++i) {
        out[start + i] = acc[i].mean(denom, exp_scale) * scale;
      }
    }
  }
}

template <typename DiffT>
struct CompactImosDiffOps;

template <>
struct CompactImosDiffOps<ExactInt128> {
  static inline ExactInt128 encode(double val, int exp_scale) noexcept {
    return ExactInt128::encode(val, exp_scale, false);
  }
  static inline bool is_zero(const ExactInt128& v) noexcept {
    return v.hi == 0 && v.lo == 0;
  }
  static inline double to_unscaled(const ExactInt128& v, uint32_t denom, int exp_scale) noexcept {
    return v.mean(denom, exp_scale);
  }
};

template <>
struct CompactImosDiffOps<uint32_t> {
  // Unsigned 32-bit modular arithmetic is wrap-safe (no signed-overflow UB) and exact
  // for binary/multiclass vote counts in [0, ntree] < 2^31.
  static inline uint32_t encode(double val, int) noexcept {
    return (val > 0.5) ? 1u : 0u;
  }
  static inline bool is_zero(uint32_t v) noexcept {
    return v == 0u;
  }
  static inline double to_unscaled(uint32_t v, uint32_t denom, int) noexcept {
    return (denom == 1u) ? static_cast<double>(v)
                         : (static_cast<double>(v) / static_cast<double>(denom));
  }
};

// Sweep only large, sparse, numeric grids that would otherwise use tiled IMOS.
// Coordinates are compressed split bins. Keep each leaf's exact encoded value
// on its half-open y interval, adding at x0 and subtracting before x1 queries.
template <typename DiffT>
static bool compact_fenwick_predict(const CachedBivForest& forest, size_t count,
                                    bool normalise, double scale, size_t budget,
                                    size_t bytes, size_t rows, size_t columns,
                                    const std::vector<uint32_t>& rank1,
                                    const std::vector<uint32_t>& rank2,
                                    const std::vector<uint32_t>& query1,
                                    const std::vector<uint32_t>& query2,
                                    std::vector<double>& predictions,
                                    PairEvalStats& stats) {
  struct Event { DiffT value; uint32_t y0, y1, next; };
  // Each ordinary binary tree has (nodes + 1)/2 leaves. A shared subtree
  // can exceed this bound, so abandon this path before growing the vectors.
  const uint64_t cap = static_cast<uint64_t>(forest.cnodes.size()) + forest.ntree;
  if (cap >= UINT32_MAX || count >= UINT32_MAX || rows > INT32_MAX ||
      columns > INT32_MAX || bytes > budget) return false;
  const uint64_t extra = cap * sizeof(Event) +
    (2ULL * rows + count) * sizeof(uint32_t) + (columns + 1ULL) * sizeof(DiffT);
  if (extra > budget - bytes) return false;
  std::vector<Event> events;
  events.reserve(static_cast<size_t>(cap));
  std::vector<uint32_t> heads(rows, UINT32_MAX);
  std::vector<CompactImosFrame> stack;
  stack.reserve(forest.compact_stack_size);
  for (int tree = 0; tree < forest.ntree; ++tree) {
    const size_t offset = forest.tree_offset[tree];
    stack.push_back({0, 0, static_cast<int32_t>(rows),
                     0, static_cast<int32_t>(columns), 0, 0});
    while (!stack.empty()) {
      const auto frame = stack.back();
      stack.pop_back();
      const size_t i = offset + frame.node;
      const auto& node = forest.cnodes[i];
      if (node.left < 0) {
        const auto v = CompactImosDiffOps<DiffT>::encode(node.val, forest.compact_exponent);
        if (CompactImosDiffOps<DiffT>::is_zero(v)) continue;
        if (events.size() + 2ULL > cap) return false;
        const auto y0 = static_cast<uint32_t>(frame.c1);
        const auto y1 = static_cast<uint32_t>(frame.c2);
        events.push_back({v, y0, y1, heads[frame.r1]});
        heads[frame.r1] = static_cast<uint32_t>(events.size() - 1);
        if (static_cast<size_t>(frame.r2) < rows) {
          DiffT minus{};
          minus -= v;
          events.push_back({minus, y0, y1, heads[frame.r2]});
          heads[frame.r2] = static_cast<uint32_t>(events.size() - 1);
        }
        continue;
      }
      const bool second = (node.left & VAR_BIT) != 0;
      const auto& ranks = second ? rank2 : rank1;
      const size_t split = static_cast<size_t>(forest.split_bin[i]);
      if ((node.left & CAT_BIT) || split >= ranks.size() - 1) return false;
      const auto edge = static_cast<int32_t>(ranks[split + 1]);
      auto left = frame, right = frame;
      left.node = node.left & CHILD_MASK;
      right.node = node.right;
      if (second) {
        left.c2 = std::min(left.c2, edge);
        right.c1 = std::max(right.c1, edge);
      } else {
        left.r2 = std::min(left.r2, edge);
        right.r1 = std::max(right.r1, edge);
      }
      if (left.r1 < left.r2 && left.c1 < left.c2) stack.push_back(left);
      if (right.r1 < right.r2 && right.c1 < right.c2) stack.push_back(right);
    }
  }
  std::vector<uint32_t> queries(rows, UINT32_MAX), next(count);
  size_t valid = 0;
  for (size_t j = 0; j < count; ++j) {
    if (query1[j] == UINT32_MAX) continue;
    ++valid;
    next[j] = queries[query1[j]];
    queries[query1[j]] = static_cast<uint32_t>(j);
  }
  predictions.assign(count, NA_REAL);
  const uint32_t denom = normalise ? static_cast<uint32_t>(forest.ntree) : 1u;
  std::vector<DiffT> bit(columns + 1, DiffT{});
  for (size_t x = 0; x < rows; ++x) {
    for (auto e = heads[x]; e != UINT32_MAX; e = events[e].next) {
      const auto& event = events[e];
      for (size_t k = event.y0 + 1u; k <= columns; k += k & -k) bit[k] += event.value;
      for (size_t k = event.y1 + 1u; k <= columns; k += k & -k) bit[k] -= event.value;
    }
    for (auto j = queries[x]; j != UINT32_MAX; j = next[j]) {
      DiffT total{};
      for (size_t k = query2[j] + 1u; k; k &= k - 1) total += bit[k];
      predictions[j] = CompactImosDiffOps<DiffT>::to_unscaled(
          total, denom, forest.compact_exponent) * scale;
    }
  }
  stats.n_queries = count;
  stats.n_valid = valid;
  stats.n_splits_x1 = static_cast<int>(forest.all_s1.size());
  stats.n_splits_x2 = static_cast<int>(forest.all_s2.size());
  stats.cartesian_bound = static_cast<double>(forest.lut_nb1) * forest.lut_nb2;
  stats.n_occupied_known = false;
  stats.imos_bytes_used = bytes + static_cast<size_t>(extra);
  stats.imos_cold_queries = 0;
  stats.imos_cold_workspace_bytes = 0;
  stats.engine_used = "fenwick_imos";
  stats.fallback_triggered = false;
  return true;
}

template <typename DiffT>
static bool compact_imos_build_and_query(const CachedBivForest& forest,
                                         CachedBivForest* cache_dst,
                                         const double* x1, const double* x2, size_t count,
                                         bool normalise, double scale,
                                         size_t budget, size_t bytes,
                                         size_t full_rows, size_t full_columns,
                                         size_t rows, size_t columns,
                                         bool compressed, bool tiled,
                                         const std::vector<uint32_t>& rank1,
                                         const std::vector<uint32_t>& rank2,
                                         const std::vector<uint32_t>& query1,
                                         const std::vector<uint32_t>& query2,
                                         int threads, bool use_simd,
                                         std::vector<double>& predictions,
                                         PairEvalStats& stats) {
  if (tiled && compressed && !forest.is_cat1 && !forest.is_cat2 &&
      count >= 32768 && forest.ntree >= 32 &&
      static_cast<double>(rows) * columns >= 128.0 * count &&
      forest.cnodes.size() <= static_cast<double>(count) * forest.ntree / 10.0 &&
      compact_fenwick_predict<DiffT>(forest, count, normalise, scale, budget, bytes,
        rows, columns, rank1, rank2, query1, query2, predictions, stats)) return true;

  const auto valid = [&](double a, double b) noexcept {
    return !std::isnan(a) && !std::isnan(b) &&
      (!forest.is_cat1 || valid_cat_code(a, forest.ncat1)) &&
      (!forest.is_cat2 || valid_cat_code(b, forest.ncat2));
  };
  const auto bin1 = [&](double value) noexcept {
    return forest.is_cat1 ? static_cast<uint32_t>(value - 1)
      : lb_branchless(forest.all_s1.data(), forest.all_s1.size(), value);
  };
  const auto bin2 = [&](double value) noexcept {
    return forest.is_cat2 ? static_cast<uint32_t>(value - 1)
      : lb_branchless(forest.all_s2.data(), forest.all_s2.size(), value);
  };

  const size_t tile_rows = (rows + 63) / 64, tile_columns = (columns + 63) / 64;
  std::vector<uint32_t> tile_counts, tile_prefix;
  std::vector<int32_t> tile_lookup;
  std::vector<size_t> candidates;
  std::vector<CompactImosTileT<DiffT>> tiles;
  std::vector<DiffT> tile_base_diff;
  size_t cells = 0;

  if (tiled) {
    const double bookkeeping = static_cast<double>(tile_rows) * tile_columns *
      (sizeof(uint32_t) + sizeof(int32_t) + sizeof(size_t)) +
      static_cast<double>(tile_rows + 1) * (tile_columns + 1) *
      (sizeof(uint32_t) + sizeof(DiffT));
    if (bookkeeping >= static_cast<double>(budget - bytes)) return false;
    bytes += static_cast<size_t>(bookkeeping);
    const size_t n_tiles = tile_rows * tile_columns;
    tile_counts.assign(n_tiles, 0);
    tile_lookup.assign(n_tiles, -1);
    tile_prefix.assign((tile_rows + 1) * (tile_columns + 1), 0);
    tile_base_diff.assign((tile_rows + 1) * (tile_columns + 1), DiffT{});
    candidates.reserve(n_tiles);
    for (size_t index = 0; index < count; ++index) {
      if (query1[index] != UINT32_MAX) {
        ++tile_counts[(query2[index] / 64) * tile_rows + query1[index] / 64];
      }
    }
    for (size_t index = 0; index < n_tiles; ++index) {
      if (tile_counts[index] >= 4) candidates.push_back(index);
    }
    std::sort(candidates.begin(), candidates.end(), [&](size_t left, size_t right) {
      return tile_counts[left] != tile_counts[right]
        ? tile_counts[left] > tile_counts[right] : left < right;
    });
    size_t selected = 0;
    for (size_t index : candidates) {
      const size_t row = (index % tile_rows) * 64, column = (index / tile_rows) * 64;
      const size_t width = std::min(size_t(64), rows - row);
      const size_t height = std::min(size_t(64), columns - column);
      const size_t allocation = width * height * (sizeof(DiffT) + sizeof(double)) +
        sizeof(CompactImosTileT<DiffT>);
      if (allocation <= budget - bytes) {
        bytes += allocation;
        candidates[selected++] = index;
      }
    }
    if (selected == 0) return false;
    tiles.reserve(selected);
    for (size_t number = 0; number < selected; ++number) {
      const size_t index = candidates[number];
      const size_t row = (index % tile_rows) * 64, column = (index / tile_rows) * 64;
      const size_t width = std::min(size_t(64), rows - row);
      const size_t height = std::min(size_t(64), columns - column);
      tile_lookup[index] = static_cast<int32_t>(number);
      tiles.push_back({row, column, width, height, cells, DiffT{}});
      cells += width * height;
      tile_prefix[((column / 64) + 1) * (tile_rows + 1) + row / 64 + 1] = 1;
    }
    for (size_t column = 1; column <= tile_columns; ++column) {
      for (size_t row = 1; row <= tile_rows; ++row) {
        const size_t index = column * (tile_rows + 1) + row;
        tile_prefix[index] += tile_prefix[index - 1] + tile_prefix[index - tile_rows - 1] -
          tile_prefix[index - tile_rows - 2];
      }
    }
  } else {
    cells = rows * columns;
    const size_t cell_bytes = cells * (sizeof(DiffT) + sizeof(double));
    if (cell_bytes > budget - bytes || sizeof(CompactImosTileT<DiffT>) > budget - bytes - cell_bytes) {
      return false;
    }
    bytes += cell_bytes + sizeof(CompactImosTileT<DiffT>);
    tiles.push_back({0, 0, rows, columns, 0, DiffT{}});
  }

  const bool cache_unscaled = (cache_dst != nullptr) && !compressed && !tiled && forest.lut_allowed;

  std::vector<DiffT> difference(cells, DiffT{});
  std::vector<double> local_lookup;
  double* lookup_ptr = nullptr;
  if (cache_unscaled) {
    cache_dst->exact_lut_unscaled.resize(cells);
    lookup_ptr = cache_dst->exact_lut_unscaled.data();
  } else {
    local_lookup.resize(cells);
    lookup_ptr = local_lookup.data();
  }

  std::vector<CompactImosFrame> stack;
  stack.reserve(forest.compact_stack_size);

  const auto active_box = [&](size_t r1, size_t r2, size_t c1, size_t c2) noexcept {
    if (!tiled) return true;
    const size_t left = r1 / 64, right = r2 / 64 + 1;
    const size_t bottom = c1 / 64, top = c2 / 64 + 1;
    const size_t stride = tile_rows + 1;
    return tile_prefix[top * stride + right] + tile_prefix[bottom * stride + left] >
      tile_prefix[top * stride + left] + tile_prefix[bottom * stride + right];
  };

  const auto update_single_tile = [&](size_t tr, size_t tc,
                                      size_t r1, size_t r2, size_t c1, size_t c2,
                                      const DiffT& value) noexcept {
    const int32_t number = tiled ? tile_lookup[tc * tile_rows + tr] : 0;
    if (number < 0) return;
    CompactImosTileT<DiffT>& tile = tiles[static_cast<size_t>(number)];
    const size_t left = std::max(r1, tile.row) - tile.row;
    const size_t right = std::min(r2 + 1, tile.row + tile.width) - tile.row;
    const size_t bottom = std::max(c1, tile.column) - tile.column;
    const size_t top = std::min(c2 + 1, tile.column + tile.height) - tile.column;
    if (left == 0 && bottom == 0 && right == tile.width && top == tile.height) {
      tile.base_sum += value;
      return;
    }
    DiffT* buffer = difference.data() + tile.offset;
    buffer[bottom * tile.width + left] += value;
    if (right < tile.width) buffer[bottom * tile.width + right] -= value;
    if (top < tile.height) buffer[top * tile.width + left] -= value;
    if (right < tile.width && top < tile.height) buffer[top * tile.width + right] += value;
  };

  const auto update_box = [&](size_t r1, size_t r2, size_t c1, size_t c2,
                              const DiffT& value) noexcept {
    if (!tiled) {
      update_single_tile(0, 0, r1, r2, c1, c2, value);
      return;
    }
    const size_t tr1 = r1 / 64, tr2 = r2 / 64;
    const size_t tc1 = c1 / 64, tc2 = c2 / 64;
    // Exact interior whole-tile bounds accounting for partial edge tiles (width/height < 64).
    const size_t itr1 = ((r1 & 63u) == 0u) ? tr1 : (tr1 + 1);
    const size_t tr2_end = std::min((tr2 + 1) * 64, rows) - 1;
    const size_t itr2_p1 = (r2 == tr2_end) ? (tr2 + 1) : tr2;
    const size_t itc1 = ((c1 & 63u) == 0u) ? tc1 : (tc1 + 1);
    const size_t tc2_end = std::min((tc2 + 1) * 64, columns) - 1;
    const size_t itc2_p1 = (c2 == tc2_end) ? (tc2 + 1) : tc2;

    if (itr1 < itr2_p1 && itc1 < itc2_p1) {
      // O(1) 4-corner coarse update for all completely covered interior tiles.
      const size_t cs = tile_rows + 1;
      tile_base_diff[itc1 * cs + itr1]       += value;
      tile_base_diff[itc1 * cs + itr2_p1]    -= value;
      tile_base_diff[itc2_p1 * cs + itr1]    -= value;
      tile_base_diff[itc2_p1 * cs + itr2_p1] += value;

      // Disjoint fine fringe strips around the interior tile rectangle.
      if (tc1 < itc1) {
        for (size_t tr = tr1; tr <= tr2; ++tr) update_single_tile(tr, tc1, r1, r2, c1, c2, value);
      }
      if (itc2_p1 <= tc2) {
        for (size_t tr = tr1; tr <= tr2; ++tr) update_single_tile(tr, tc2, r1, r2, c1, c2, value);
      }
      if (tr1 < itr1) {
        for (size_t tc = itc1; tc < itc2_p1; ++tc) update_single_tile(tr1, tc, r1, r2, c1, c2, value);
      }
      if (itr2_p1 <= tr2) {
        for (size_t tc = itc1; tc < itc2_p1; ++tc) update_single_tile(tr2, tc, r1, r2, c1, c2, value);
      }
      return;
    }

    for (size_t tc = tc1; tc <= tc2; ++tc) {
      for (size_t tr = tr1; tr <= tr2; ++tr) {
        update_single_tile(tr, tc, r1, r2, c1, c2, value);
      }
    }
  };

  const uint64_t mask1 = forest.is_cat1
    ? ((forest.ncat1 >= 64) ? ~uint64_t(0) : ((uint64_t(1) << forest.ncat1) - 1)) : 0;
  const uint64_t mask2 = forest.is_cat2
    ? ((forest.ncat2 >= 64) ? ~uint64_t(0) : ((uint64_t(1) << forest.ncat2) - 1)) : 0;

  for (int tree = 0; tree < forest.ntree; ++tree) {
    stack.clear();
    stack.push_back({0, 0, static_cast<int32_t>(full_rows - 1),
                     0, static_cast<int32_t>(full_columns - 1), mask1, mask2});
    const size_t offset = forest.tree_offset[tree];
    while (!stack.empty()) {
      const CompactImosFrame frame = stack.back();
      stack.pop_back();
      const size_t r1 = compressed ? rank1[frame.r1] : static_cast<size_t>(frame.r1);
      const size_t r_end = compressed ? rank1[frame.r2 + 1] : static_cast<size_t>(frame.r2 + 1);
      const size_t c1 = compressed ? rank2[frame.c1] : static_cast<size_t>(frame.c1);
      const size_t c_end = compressed ? rank2[frame.c2 + 1] : static_cast<size_t>(frame.c2 + 1);
      if (r1 >= r_end || c1 >= c_end || !active_box(r1, r_end - 1, c1, c_end - 1)) continue;
      const CompactNode& node = forest.cnodes[offset + frame.node];
      if (node.left < 0) {
        const DiffT value = CompactImosDiffOps<DiffT>::encode(node.val, forest.compact_exponent);
        if (CompactImosDiffOps<DiffT>::is_zero(value)) continue;
        uint64_t remaining1 = frame.mask1;
        do {
          size_t low1 = r1, high1 = r_end - 1;
          if (forest.is_cat1) {
            const size_t level = static_cast<size_t>(ctz64_portable(remaining1));
            remaining1 &= remaining1 - 1;
            low1 = compressed ? rank1[level] : level;
            if (compressed && rank1[level + 1] == low1) continue;
            high1 = low1;
          }
          uint64_t remaining2 = frame.mask2;
          do {
            size_t low2 = c1, high2 = c_end - 1;
            if (forest.is_cat2) {
              const size_t level = static_cast<size_t>(ctz64_portable(remaining2));
              remaining2 &= remaining2 - 1;
              low2 = compressed ? rank2[level] : level;
              if (compressed && rank2[level + 1] == low2) continue;
              high2 = low2;
            }
            update_box(low1, high1, low2, high2, value);
          } while (remaining2);
        } while (remaining1);
        continue;
      }
      CompactImosFrame left = frame, right = frame;
      left.node = node.left & CHILD_MASK;
      right.node = node.right;
      const bool second = (node.left & VAR_BIT) != 0;
      if (node.left & CAT_BIT) {
        uint64_t& left_mask = second ? left.mask2 : left.mask1;
        uint64_t& right_mask = second ? right.mask2 : right.mask1;
        left_mask &= static_cast<uint64_t>(node.val);
        right_mask &= ~static_cast<uint64_t>(node.val);
        if (left_mask) stack.push_back(left);
        if (right_mask) stack.push_back(right);
      } else {
        const int32_t split = forest.split_bin[offset + frame.node];
        if (second) {
          left.c2 = std::min(left.c2, split);
          right.c1 = std::max(right.c1, split + 1);
        } else {
          left.r2 = std::min(left.r2, split);
          right.r1 = std::max(right.r1, split + 1);
        }
        if (left.r1 <= left.r2 && left.c1 <= left.c2) stack.push_back(left);
        if (right.r1 <= right.r2 && right.c1 <= right.c2) stack.push_back(right);
      }
    }
  }

  // Prefix-sum coarse tile_base_diff into selected tiles' base_sum
  if (tiled) {
    const size_t cs = tile_rows + 1;
    for (size_t tc = 0; tc < tile_columns; ++tc) {
      DiffT* row_p = tile_base_diff.data() + tc * cs;
      DiffT acc{};
      for (size_t tr = 0; tr < tile_rows; ++tr) {
        acc += row_p[tr];
        row_p[tr] = acc;
      }
    }
    for (size_t tc = 1; tc < tile_columns; ++tc) {
      DiffT* cur_p = tile_base_diff.data() + tc * cs;
      const DiffT* prev_p = tile_base_diff.data() + (tc - 1) * cs;
      for (size_t tr = 0; tr < tile_rows; ++tr) cur_p[tr] += prev_p[tr];
    }
    for (auto& tile : tiles) {
      tile.base_sum += tile_base_diff[(tile.column / 64) * cs + (tile.row / 64)];
    }
  }

  const uint32_t denom = normalise ? static_cast<uint32_t>(forest.ntree) : 1u;
  const int exp_scale = forest.compact_exponent;
  const double out_mult = cache_unscaled ? 1.0 : scale;

  if (tiles.size() == 1 && threads > 1 && tiles[0].width * tiles[0].height >= 16384) {
    // 2-pass OpenMP 2D prefix sum (associative exact integer addition -> 0.0 ULP bit-identical).
    // Pass 1: parallel row-axis prefix sum across columns.
    const CompactImosTileT<DiffT>& tile = tiles[0];
    DiffT* buffer = difference.data() + tile.offset;
    const size_t W = tile.width;
    const size_t H = tile.height;
    const DiffT base_s = tile.base_sum;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int64_t col = 0; col < static_cast<int64_t>(H); ++col) {
      DiffT* col_buf = buffer + static_cast<size_t>(col) * W;
      DiffT row_sum{};
      for (size_t r = 0; r < W; ++r) {
        row_sum += col_buf[r];
        col_buf[r] = row_sum;
      }
    }

    // Pass 2 (CL-42): cache-friendly 8-row-blocked column-axis prefix sum + exact mean().
    const size_t n_rblocks = (W + 7) / 8;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int64_t rb = 0; rb < static_cast<int64_t>(n_rblocks); ++rb) {
      const size_t r0 = static_cast<size_t>(rb) * 8;
      const size_t r1 = std::min(r0 + 8, W);
      DiffT col_acc[8] = {};
      for (size_t col = 0; col < H; ++col) {
        const size_t base = col * W;
        for (size_t r = r0; r < r1; ++r) {
          col_acc[r - r0] += buffer[base + r];
          DiffT value = col_acc[r - r0];
          value += base_s;
          const double u = CompactImosDiffOps<DiffT>::to_unscaled(value, denom, exp_scale);
          lookup_ptr[base + r] = cache_unscaled ? u : (u * out_mult);
        }
      }
    }
  } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1 && tiles.size() > 1)
#endif
    for (int64_t number = 0; number < static_cast<int64_t>(tiles.size()); ++number) {
      const CompactImosTileT<DiffT>& tile = tiles[static_cast<size_t>(number)];
      DiffT* buffer = difference.data() + tile.offset;
      for (size_t column = 0; column < tile.height; ++column) {
        DiffT row_sum{};
        for (size_t row = 0; row < tile.width; ++row) {
          const size_t index = column * tile.width + row;
          row_sum += buffer[index];
          buffer[index] = row_sum;
          if (column) buffer[index] += buffer[index - tile.width];
          DiffT value = buffer[index];
          value += tile.base_sum;
          const double u = CompactImosDiffOps<DiffT>::to_unscaled(value, denom, exp_scale);
          lookup_ptr[tile.offset + index] = cache_unscaled ? u : (u * out_mult);
        }
      }
    }
  }

  if (cache_unscaled) {
    cache_dst->exact_lut_normalise = normalise;
    cache_dst->exact_lut_ready = true;
  }

  predictions.assign(count, NA_REAL);
  size_t n_valid = 0, n_cold = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+:n_valid,n_cold) if(threads > 1 && count >= 8192)
#endif
  for (int64_t index = 0; index < static_cast<int64_t>(count); ++index) {
    const size_t idx = static_cast<size_t>(index);
    if (!valid(x1[idx], x2[idx])) continue;
    ++n_valid;
    const size_t row = compressed ? query1[idx] : bin1(x1[idx]);
    const size_t column = compressed ? query2[idx] : bin2(x2[idx]);
    const int32_t number = tiled ? tile_lookup[(column / 64) * tile_rows + row / 64] : 0;
    if (number >= 0) {
      const CompactImosTileT<DiffT>& tile = tiles[static_cast<size_t>(number)];
      const double v = lookup_ptr[tile.offset + (column - tile.column) * tile.width + row - tile.row];
      predictions[idx] = cache_unscaled ? (v * scale) : v;
    } else {
      ++n_cold;
    }
  }

  // Batched 4-way lockstep cold-tile fallback (0.0-ULP identical to hot tiles).
  if (n_cold > 0) {
    constexpr size_t cold_batch_limit = 65536;
    const size_t cold_capacity = std::min(n_cold, cold_batch_limit);
    std::vector<size_t> cold_idx;
    std::vector<double> cold_x1, cold_x2, cold_pred(cold_capacity);
    cold_idx.reserve(cold_capacity);
    cold_x1.reserve(cold_capacity);
    cold_x2.reserve(cold_capacity);
    stats.imos_cold_queries = n_cold;
    stats.imos_cold_workspace_bytes = cold_idx.capacity() * sizeof(size_t) +
      (cold_x1.capacity() + cold_x2.capacity() + cold_pred.capacity()) * sizeof(double);
    const bool has_cat = forest.is_cat1 || forest.is_cat2;
    const auto evaluate_batch = [&]() {
      if (forest.leaf_mode == 0 && forest.compact_exponent == 0) {
        if (has_cat) {
          eval_scalar_4x<true>(forest.cnodes.data(), forest.tree_offset.data(), forest.ntree,
                               cold_x1.data(), cold_x2.data(), cold_idx.size(),
                               normalise, scale, threads, use_simd, cold_pred.data());
        } else {
          eval_scalar_4x<false>(forest.cnodes.data(), forest.tree_offset.data(), forest.ntree,
                                cold_x1.data(), cold_x2.data(), cold_idx.size(),
                                normalise, scale, threads, use_simd, cold_pred.data());
        }
      } else if (has_cat) {
        eval_cold_exact_4x<true>(forest, cold_x1.data(), cold_x2.data(), cold_idx.size(),
                                 normalise, scale, threads, cold_pred.data());
      } else {
        eval_cold_exact_4x<false>(forest, cold_x1.data(), cold_x2.data(), cold_idx.size(),
                                  normalise, scale, threads, cold_pred.data());
      }
      for (size_t j = 0; j < cold_idx.size(); ++j) {
        predictions[cold_idx[j]] = cold_pred[j];
      }
      cold_idx.clear();
      cold_x1.clear();
      cold_x2.clear();
    };
    for (size_t idx = 0; idx < count; ++idx) {
      if (!valid(x1[idx], x2[idx])) continue;
      const size_t row = compressed ? query1[idx] : bin1(x1[idx]);
      const size_t column = compressed ? query2[idx] : bin2(x2[idx]);
      if (tile_lookup[(column / 64) * tile_rows + row / 64] < 0) {
        cold_idx.push_back(idx);
        cold_x1.push_back(x1[idx]);
        cold_x2.push_back(x2[idx]);
        if (cold_idx.size() == cold_capacity) evaluate_batch();
      }
    }
    if (!cold_idx.empty()) evaluate_batch();
  }

  stats.n_queries = count;
  stats.n_valid = n_valid;
  stats.n_splits_x1 = forest.is_cat1 ? 0 : static_cast<int>(forest.all_s1.size());
  stats.n_splits_x2 = forest.is_cat2 ? 0 : static_cast<int>(forest.all_s2.size());
  stats.cartesian_bound = static_cast<double>(full_rows) * full_columns;
  stats.n_occupied_known = false;
  stats.imos_bytes_used = bytes;
  stats.engine_used = tiled ? "tiled_imos_lut" :
    (compressed ? "compressed_subgrid_imos" : "exact_imos_lut");
  stats.fallback_triggered = n_cold > 0;
  return true;
}

static bool compact_imos_predict(const CachedBivForest& forest,
                                 const double* x1, const double* x2, size_t count,
                                 bool normalise, double scale, double memory_mb,
                                 int threads, bool use_simd,
                                 std::vector<double>& predictions,
                                 PairEvalStats& stats,
                                 CachedBivForest* cache_dst = nullptr) {
  if (!forest.compact_safe || memory_mb == 0 || count < 1024) return false;
  const double max_bytes = static_cast<double>(std::numeric_limits<size_t>::max());
  const size_t budget = memory_mb >= max_bytes / 1048576.0
    ? std::numeric_limits<size_t>::max() : static_cast<size_t>(memory_mb * 1048576.0);
  const size_t full_rows = forest.lut_nb1, full_columns = forest.lut_nb2;
  const size_t stack_bytes = forest.compact_stack_size * sizeof(CompactImosFrame);
  if (stack_bytes >= budget) return false;
  const auto fits_grid = [](size_t rows, size_t columns, size_t available) {
    return rows != 0 && columns <= available / (24 * rows);
  };

  size_t rows = full_rows, columns = full_columns;
  size_t bytes = stack_bytes;
  const bool compressed = !fits_grid(rows, columns, budget - bytes) ||
    static_cast<double>(rows) * columns > static_cast<double>(count) * forest.ntree;

  const auto valid = [&](double a, double b) noexcept {
    return !std::isnan(a) && !std::isnan(b) &&
      (!forest.is_cat1 || valid_cat_code(a, forest.ncat1)) &&
      (!forest.is_cat2 || valid_cat_code(b, forest.ncat2));
  };
  const auto bin1 = [&](double value) noexcept {
    return forest.is_cat1 ? static_cast<uint32_t>(value - 1)
      : lb_branchless(forest.all_s1.data(), forest.all_s1.size(), value);
  };
  const auto bin2 = [&](double value) noexcept {
    return forest.is_cat2 ? static_cast<uint32_t>(value - 1)
      : lb_branchless(forest.all_s2.data(), forest.all_s2.size(), value);
  };

  // Fast-path cache hit on separate unscaled compact-IMOS table (CL-02: never touches cf.lut_norm!)
  if (!compressed && forest.lut_allowed && forest.exact_lut_ready &&
      forest.exact_lut_normalise == normalise &&
      forest.exact_lut_unscaled.size() == full_rows * full_columns) {
    const size_t cache_bytes = forest.exact_lut_unscaled.size() * sizeof(double);
    if (cache_bytes <= budget) {
      predictions.assign(count, NA_REAL);
      size_t n_valid = 0;
      const double* lut = forest.exact_lut_unscaled.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+:n_valid) if(threads > 1 && count >= 8192)
#endif
      for (int64_t index = 0; index < static_cast<int64_t>(count); ++index) {
        const size_t idx = static_cast<size_t>(index);
        if (!valid(x1[idx], x2[idx])) continue;
        ++n_valid;
        const size_t r = bin1(x1[idx]);
        const size_t c = bin2(x2[idx]);
        predictions[idx] = lut[c * full_rows + r] * scale;
      }
      stats.n_queries = count;
      stats.n_valid = n_valid;
      stats.n_splits_x1 = forest.is_cat1 ? 0 : static_cast<int>(forest.all_s1.size());
      stats.n_splits_x2 = forest.is_cat2 ? 0 : static_cast<int>(forest.all_s2.size());
      stats.cartesian_bound = static_cast<double>(full_rows) * full_columns;
      stats.n_occupied_known = false;
      stats.imos_bytes_used = cache_bytes;
      stats.engine_used = "exact_imos_lut";
      stats.fallback_triggered = false;
      return true;
    }
  }

  std::vector<uint32_t> rank1, rank2, query1, query2;
  if (compressed) {
    const double rank_bytes = 4.0 * (static_cast<double>(full_rows) + full_columns +
                                     2.0 + 2.0 * count);
    if (rank_bytes > static_cast<double>(budget - bytes)) return false;
    bytes += static_cast<size_t>(rank_bytes);
    rank1.assign(full_rows + 1, 0);
    rank2.assign(full_columns + 1, 0);
    query1.assign(count, UINT32_MAX);
    query2.assign(count, UINT32_MAX);

    if (threads > 1 && count >= 16384) {
      // CL-26: Race-free 2-phase parallel rank-binning via per-thread bitmaps.
      const size_t nw1 = (full_rows + 63) / 64;
      const size_t nw2 = (full_columns + 63) / 64;
      const bool use_bitmaps = (nw1 + nw2) <= (131072u / static_cast<size_t>(threads));
      if (use_bitmaps) {
        std::vector<uint64_t> tbits1(static_cast<size_t>(threads) * nw1, 0ULL);
        std::vector<uint64_t> tbits2(static_cast<size_t>(threads) * nw2, 0ULL);
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
        {
          int tid = 0;
#ifdef _OPENMP
          tid = omp_get_thread_num();
#endif
          uint64_t* b1 = tbits1.data() + static_cast<size_t>(tid) * nw1;
          uint64_t* b2 = tbits2.data() + static_cast<size_t>(tid) * nw2;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
          for (int64_t index = 0; index < static_cast<int64_t>(count); ++index) {
            const size_t idx = static_cast<size_t>(index);
            if (!valid(x1[idx], x2[idx])) continue;
            const uint32_t q1 = bin1(x1[idx]);
            const uint32_t q2 = bin2(x2[idx]);
            query1[idx] = q1;
            query2[idx] = q2;
            b1[q1 >> 6] |= (1ULL << (q1 & 63u));
            b2[q2 >> 6] |= (1ULL << (q2 & 63u));
          }
        }
        for (size_t w = 0; w < nw1; ++w) {
          uint64_t m = 0ULL;
          for (int t = 0; t < threads; ++t) m |= tbits1[static_cast<size_t>(t) * nw1 + w];
          while (m) {
            const size_t bit = static_cast<size_t>(ctz64_portable(m));
            m &= m - 1ULL;
            const size_t pos = (w << 6) + bit;
            if (pos < full_rows) rank1[pos + 1] = 1u;
          }
        }
        for (size_t w = 0; w < nw2; ++w) {
          uint64_t m = 0ULL;
          for (int t = 0; t < threads; ++t) m |= tbits2[static_cast<size_t>(t) * nw2 + w];
          while (m) {
            const size_t bit = static_cast<size_t>(ctz64_portable(m));
            m &= m - 1ULL;
            const size_t pos = (w << 6) + bit;
            if (pos < full_columns) rank2[pos + 1] = 1u;
          }
        }
      } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (int64_t index = 0; index < static_cast<int64_t>(count); ++index) {
          const size_t idx = static_cast<size_t>(index);
          if (!valid(x1[idx], x2[idx])) continue;
          query1[idx] = bin1(x1[idx]);
          query2[idx] = bin2(x2[idx]);
        }
        for (size_t idx = 0; idx < count; ++idx) {
          if (query1[idx] == UINT32_MAX) continue;
          rank1[query1[idx] + 1] = 1u;
          rank2[query2[idx] + 1] = 1u;
        }
      }
      for (size_t index = 1; index <= full_rows; ++index) rank1[index] += rank1[index - 1];
      for (size_t index = 1; index <= full_columns; ++index) rank2[index] += rank2[index - 1];
      rows = rank1.back();
      columns = rank2.back();
      if (rows == 0 || columns == 0) return false;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
      for (int64_t index = 0; index < static_cast<int64_t>(count); ++index) {
        const size_t idx = static_cast<size_t>(index);
        if (query1[idx] == UINT32_MAX) continue;
        query1[idx] = rank1[query1[idx]];
        query2[idx] = rank2[query2[idx]];
      }
    } else {
      for (size_t index = 0; index < count; ++index) {
        if (!valid(x1[index], x2[index])) continue;
        query1[index] = bin1(x1[index]);
        query2[index] = bin2(x2[index]);
        rank1[query1[index] + 1] = 1u;
        rank2[query2[index] + 1] = 1u;
      }
      for (size_t index = 1; index <= full_rows; ++index) rank1[index] += rank1[index - 1];
      for (size_t index = 1; index <= full_columns; ++index) rank2[index] += rank2[index - 1];
      rows = rank1.back();
      columns = rank2.back();
      if (rows == 0 || columns == 0) return false;
      for (size_t index = 0; index < count; ++index) {
        if (query1[index] == UINT32_MAX) continue;
        query1[index] = rank1[query1[index]];
        query2[index] = rank2[query2[index]];
      }
    }
  }

  const bool tiled = !fits_grid(rows, columns, budget - bytes);
  if (forest.leaf_mode == 0 && forest.compact_exponent == 0) {
    return compact_imos_build_and_query<uint32_t>(
      forest, cache_dst, x1, x2, count, normalise, scale, budget, bytes,
      full_rows, full_columns, rows, columns, compressed, tiled,
      rank1, rank2, query1, query2, threads, use_simd,
      predictions, stats
    );
  }
  return compact_imos_build_and_query<ExactInt128>(
    forest, cache_dst, x1, x2, count, normalise, scale, budget, bytes,
    full_rows, full_columns, rows, columns, compressed, tiled,
    rank1, rank2, query1, query2, threads, use_simd,
    predictions, stats
  );
}

#endif
