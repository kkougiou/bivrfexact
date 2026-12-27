#include <Rcpp.h>
#include "bivrf_blob.h"
#include "scaled_moments.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace Rcpp;

namespace {

using bivrf_blob::VAR_BIT;
using bivrf_blob::CAT_BIT;
using bivrf_blob::CHILD_MASK;
using bivrf_blob::CompactNode;
static constexpr uint64_t DIRECT_TABLE_MAX = 262144ULL; // 1 MB of int32_t
static constexpr size_t EVAL_BLOCK_SIZE   = 2048ULL;

// Contiguous flat open-addressed power-of-2 hash table: uint64_t key -> int32_t cell_id
struct FlatCellMap {
  static constexpr uint64_t EMPTY = std::numeric_limits<uint64_t>::max();
  std::vector<uint64_t> keys;
  std::vector<int32_t> vals;
  size_t mask  = 0;
  size_t count = 0;

  // SplitMix64 mixer, Sebastiano Vigna's public-domain splitmix64.c.
  static inline uint64_t hash64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  void init(size_t expected) {
    size_t cap = 64;
    size_t target = expected * 2;
    if (target < expected) target = expected;
    while (cap < target) cap <<= 1;
    keys.assign(cap, EMPTY);
    vals.assign(cap, -1);
    mask = cap - 1;
    count = 0;
  }

  void grow() {
    size_t new_cap = keys.size() << 1;
    size_t new_mask = new_cap - 1;
    std::vector<uint64_t> nkeys(new_cap, EMPTY);
    std::vector<int32_t> nvals(new_cap, -1);
    for (size_t i = 0; i < keys.size(); ++i) {
      uint64_t k = keys[i];
      if (k != EMPTY) {
        size_t pos = static_cast<size_t>(hash64(k)) & new_mask;
        while (nkeys[pos] != EMPTY) pos = (pos + 1) & new_mask;
        nkeys[pos] = k;
        nvals[pos] = vals[i];
      }
    }
    keys.swap(nkeys);
    vals.swap(nvals);
    mask = new_mask;
  }

  // Returns existing cell_id, or inserts next_id and returns next_id (setting inserted = true)
  inline int32_t find_or_insert(uint64_t key, int32_t next_id, bool& inserted) {
    if ((count + 1) * 2 > keys.size()) grow();
    size_t pos = static_cast<size_t>(hash64(key)) & mask;
    while (true) {
      uint64_t k = keys[pos];
      if (k == EMPTY) {
        keys[pos] = key;
        vals[pos] = next_id;
        ++count;
        inserted = true;
        return next_id;
      }
      if (k == key) {
        inserted = false;
        return vals[pos];
      }
      pos = (pos + 1) & mask;
    }
  }
};

static inline bool valid_cat_code_eng(double x, int ncat) noexcept {
  return std::isfinite(x) && x >= 1.0 && x <= static_cast<double>(ncat) && std::floor(x) == x;
}

template <bool HasCat>
inline int32_t walk_tree(const CompactNode* tree, double x1, double x2) noexcept {
  int32_t k = 0;
  while (true) {
    const CompactNode& nd = tree[k];
    int32_t l = nd.left;
    if (l < 0) return k;
    double xv = (l & VAR_BIT) ? x2 : x1;
    if constexpr (HasCat) {
      if (l & CAT_BIT) {
        const uint64_t bmask = (std::isfinite(nd.val) && nd.val >= 0.0 && nd.val < 9007199254740992.0)
          ? static_cast<uint64_t>(nd.val) : 0ULL;
        bool go_left = false;
        if (std::isfinite(xv) && xv >= 1.0 && xv <= 53.0 && std::floor(xv) == xv) {
          int lvl = static_cast<int>(xv);
          go_left = ((bmask & (1ULL << (lvl - 1))) != 0ULL);
        }
        k = go_left ? (l & CHILD_MASK) : nd.right;
      } else {
        k = (xv <= nd.val) ? (l & CHILD_MASK) : nd.right;
      }
    } else {
      k = (xv <= nd.val) ? (l & CHILD_MASK) : nd.right;
    }
  }
}

template <bool HasCat>
void eval_scalar_blocked(const CompactNode* nodes,
                         const int32_t* tree_offset,
                         int ntree,
                         const double* px1,
                         const double* px2,
                         size_t n_pts,
                         bool norm_votes,
                         double scale,
                         int n_threads,
                         double* out) {
  if (n_pts == 0) return;
  size_t n_blocks = (n_pts + EVAL_BLOCK_SIZE - 1) / EVAL_BLOCK_SIZE;
  int use_threads = (n_threads > 1 && n_blocks > 1) ? n_threads : 1;
  const double d_ntree = static_cast<double>(ntree);
#ifndef _OPENMP
  (void)use_threads;
#endif

  #ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(use_threads) if(use_threads > 1)
  #endif
  for (int64_t b = 0; b < static_cast<int64_t>(n_blocks); ++b) {
    size_t start = static_cast<size_t>(b) * EVAL_BLOCK_SIZE;
    size_t end   = std::min(start + EVAL_BLOCK_SIZE, n_pts);
    std::fill(out + start, out + end, 0.0);
    for (int t = 0; t < ntree; ++t) {
      const CompactNode* tree = nodes + tree_offset[t];
      for (size_t i = start; i < end; ++i) {
        int32_t leaf = walk_tree<HasCat>(tree, px1[i], px2[i]);
        out[i] += tree[leaf].val;
      }
    }
    if (norm_votes) {
      for (size_t i = start; i < end; ++i) out[i] /= d_ntree;
    }
    if (scale != 1.0) {
      for (size_t i = start; i < end; ++i) out[i] *= scale;
    }
  }
}

// Multiclass blocked evaluator: writes row-major [n_pts x n_class] into out
// leaf_mode == 0: vote classification (tree[leaf].right is 0-based class index)
// leaf_mode == 2: ranger probability (tree[leaf].right is leaf_id into leaf_probs)
template <bool HasCat, int LeafMode>
void eval_multi_blocked(const CompactNode* nodes,
                        const int32_t* tree_offset,
                        int ntree,
                        const double* leaf_probs,
                        int n_class,
                        const double* px1,
                        const double* px2,
                        size_t n_pts,
                        bool norm_votes,
                        double scale,
                        int n_threads,
                        double* out) {
  if (n_pts == 0) return;
  size_t n_blocks = (n_pts + EVAL_BLOCK_SIZE - 1) / EVAL_BLOCK_SIZE;
  int use_threads = (n_threads > 1 && n_blocks > 1) ? n_threads : 1;
  size_t nc = static_cast<size_t>(n_class);
  const double d_ntree = static_cast<double>(ntree);
#ifndef _OPENMP
  (void)use_threads;
#endif

  #ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(use_threads) if(use_threads > 1)
  #endif
  for (int64_t b = 0; b < static_cast<int64_t>(n_blocks); ++b) {
    size_t start = static_cast<size_t>(b) * EVAL_BLOCK_SIZE;
    size_t end   = std::min(start + EVAL_BLOCK_SIZE, n_pts);
    std::fill(out + start * nc, out + end * nc, 0.0);
    for (int t = 0; t < ntree; ++t) {
      const CompactNode* tree = nodes + tree_offset[t];
      for (size_t i = start; i < end; ++i) {
        int32_t leaf = walk_tree<HasCat>(tree, px1[i], px2[i]);
        double* row = out + i * nc;
        if constexpr (LeafMode == 0) {
          int32_t cls = tree[leaf].right;
          if (cls >= 0 && cls < n_class) row[cls] += 1.0;
        } else {
          size_t lp_off = static_cast<size_t>(tree[leaf].right) * nc;
          for (size_t c = 0; c < nc; ++c) row[c] += leaf_probs[lp_off + c];
        }
      }
    }
    double* p_start = out + start * nc;
    double* p_end   = out + end * nc;
    if (norm_votes) {
      for (double* p = p_start; p < p_end; ++p) (*p) /= d_ntree;
    }
    if (scale != 1.0) {
      for (double* p = p_start; p < p_end; ++p) (*p) *= scale;
    }
  }
}

void build_compact_nodes(const int32_t* tree_offset,
                         int ntree,
                         const int32_t* node_var,
                         const int32_t* node_left,
                         const int32_t* node_right,
                         const double* node_split,
                         const double* leaf_val,
                         const double* leaf_probs,
                         size_t leaf_probs_len,
                         size_t total_nodes,
                         bool is_cat1,
                         bool is_cat2,
                         int leaf_mode,
                         int n_class,
                         int pos_class_0,
                         bool scalar_output,
                         std::vector<CompactNode>& out_nodes) {
  out_nodes.resize(total_nodes);
  std::vector<uint8_t> visit_state;
  std::vector<std::pair<int32_t, uint8_t>> dfs_stk;

  for (int t = 0; t < ntree; ++t) {
    const int32_t off = tree_offset[t];
    const int32_t tlen = tree_offset[t + 1] - off;
    if (tlen <= 0 || tlen > CHILD_MASK) {
      stop("Invalid tree node count while compiling bivariate forest.");
    }
    for (int32_t k = 0; k < tlen; ++k) {
      const size_t i = static_cast<size_t>(off + k);
      CompactNode& nd = out_nodes[i];
      int32_t v = node_var[i];
      if (v < 0) {
        nd.left = -1;
        if (leaf_mode == 0) {
          int32_t cls = node_right[i];
          if (cls < 0 || cls >= n_class) {
            stop("Out-of-range leaf class index while compiling bivariate forest.");
          }
          nd.right = cls;
          nd.val   = (scalar_output && cls == pos_class_0) ? 1.0 : 0.0;
        } else if (leaf_mode == 1) {
          nd.right = 0;
          nd.val   = leaf_val[i];
        } else {
          int32_t lid = node_left[i];
          if (lid < 0) stop("Negative probability leaf index while compiling bivariate forest.");
          const size_t nc = static_cast<size_t>(n_class);
          if (static_cast<size_t>(lid) >= leaf_probs_len / nc ||
              (static_cast<size_t>(lid) + 1) * nc > leaf_probs_len) {
            stop("Out-of-range probability leaf index while compiling bivariate forest.");
          }
          nd.right = lid;
          nd.val   = scalar_output ? leaf_probs[static_cast<size_t>(lid) * nc + static_cast<size_t>(pos_class_0)] : 0.0;
        }
      } else {
        if (v != 0 && v != 1) {
          stop("Invalid split variable index (expected 0 or 1) in bivariate forest.");
        }
        int32_t lc = node_left[i];
        int32_t rc = node_right[i];
        if (lc < 0 || lc >= tlen || lc > CHILD_MASK || rc < 0 || rc >= tlen) {
          stop("Invalid tree child index while compiling bivariate forest.");
        }
        bool is_c = (v == 0) ? is_cat1 : is_cat2;
        if (!is_c && ISNAN(node_split[i])) {
          stop("NaN split threshold in compiled forest.");
        }
        if (is_c && (!std::isfinite(node_split[i]) || node_split[i] < 0.0 || node_split[i] >= 9007199254740992.0)) {
          stop("Invalid categorical split bitmask in compiled forest.");
        }
        nd.left  = (v ? VAR_BIT : 0) | (is_c ? CAT_BIT : 0) | lc;
        nd.right = rc;
        nd.val   = node_split[i];
      }
    }

    // Verify acyclicity from root (node 0) using iterative 3-color DFS
    visit_state.assign(static_cast<size_t>(tlen), 0u);
    dfs_stk.clear();
    dfs_stk.emplace_back(0, 0u);
    while (!dfs_stk.empty()) {
      auto cur = dfs_stk.back();
      dfs_stk.pop_back();
      int32_t u = cur.first;
      if (cur.second == 1u) {
        visit_state[static_cast<size_t>(u)] = 2u;
        continue;
      }
      uint8_t st = visit_state[static_cast<size_t>(u)];
      if (st == 2u) continue;
      if (st == 1u) stop("Cycle detected in compiled bivariate forest tree.");
      visit_state[static_cast<size_t>(u)] = 1u;
      dfs_stk.emplace_back(u, 1u);
      const CompactNode& nd = out_nodes[static_cast<size_t>(off + u)];
      if (nd.left >= 0) {
        int32_t lc = nd.left & CHILD_MASK;
        int32_t rc = nd.right;
        if (visit_state[static_cast<size_t>(lc)] == 1u || visit_state[static_cast<size_t>(rc)] == 1u) {
          stop("Cycle detected in compiled bivariate forest tree.");
        }
        if (visit_state[static_cast<size_t>(rc)] == 0u) dfs_stk.emplace_back(rc, 0u);
        if (visit_state[static_cast<size_t>(lc)] == 0u) dfs_stk.emplace_back(lc, 0u);
      }
    }
  }
}

} // namespace

// [[Rcpp::export(rng = false)]]
bool has_openmp_cpp() {
#ifdef _OPENMP
  return true;
#else
  return false;
#endif
}

// [[Rcpp::export(rng = false)]]
List flatten_rf_forest_cpp(IntegerVector ndbigtree,
                           IntegerMatrix nodestatus,
                           IntegerMatrix bestvar,
                           NumericMatrix xbestsplit,
                           Nullable<IntegerVector> treemap,
                           Nullable<IntegerMatrix> leftDaughter,
                           Nullable<IntegerMatrix> rightDaughter,
                           SEXP nodepred,
                           bool is_regression) {
  int nrnodes = bestvar.nrow();
  int ntree   = bestvar.ncol();
  if (nrnodes <= 0 || ntree <= 0) stop("randomForest tree matrices must be non-empty.");
  if (ndbigtree.size() != ntree) stop("ndbigtree length does not match ntree.");
  if (nodestatus.nrow() != nrnodes || nodestatus.ncol() != ntree ||
      xbestsplit.nrow() != nrnodes || xbestsplit.ncol() != ntree) {
    stop("nodestatus, bestvar, and xbestsplit must have identical dimensions.");
  }

  const int* p_ndb = INTEGER(ndbigtree);
  const int* p_ns  = INTEGER(nodestatus);
  const int* p_bv  = INTEGER(bestvar);
  const double* p_sp = REAL(xbestsplit);
  const R_xlen_t mat_cells = static_cast<R_xlen_t>(nrnodes) * static_cast<R_xlen_t>(ntree);

  IntegerVector tm_v;
  IntegerMatrix ld_m, rd_m;
  const int* p_tm = nullptr;
  const int* p_ld = nullptr;
  const int* p_rd = nullptr;
  if (!is_regression) {
    if (treemap.isNull()) stop("treemap is required for classification randomForest.");
    tm_v = IntegerVector(treemap.get());
    if (tm_v.size() < 2 * mat_cells) stop("treemap length is insufficient for classification randomForest.");
    p_tm = INTEGER(tm_v);
    if (TYPEOF(nodepred) != INTSXP || Rf_xlength(nodepred) < mat_cells) {
      stop("Classification randomForest requires an integer nodepred array matching bestvar dimensions.");
    }
  } else {
    if (leftDaughter.isNull() || rightDaughter.isNull()) {
      stop("leftDaughter and rightDaughter are required for regression randomForest.");
    }
    ld_m = IntegerMatrix(leftDaughter.get());
    rd_m = IntegerMatrix(rightDaughter.get());
    if (ld_m.nrow() != nrnodes || ld_m.ncol() != ntree ||
        rd_m.nrow() != nrnodes || rd_m.ncol() != ntree) {
      stop("leftDaughter and rightDaughter dimensions must match bestvar.");
    }
    p_ld = INTEGER(ld_m);
    p_rd = INTEGER(rd_m);
    if (TYPEOF(nodepred) != REALSXP || Rf_xlength(nodepred) < mat_cells) {
      stop("Regression randomForest requires a numeric nodepred array matching bestvar dimensions.");
    }
  }

  const int* p_np_int    = is_regression ? nullptr : INTEGER(nodepred);
  const double* p_np_dbl = is_regression ? REAL(nodepred) : nullptr;

  IntegerVector tree_offset(ntree + 1);
  size_t total = 0;
  const size_t max_int_sz = static_cast<size_t>(std::numeric_limits<int>::max());
  for (int t = 0; t < ntree; ++t) {
    tree_offset[t] = static_cast<int>(total);
    int nt_n = p_ndb[t];
    if (nt_n <= 0 || nt_n > nrnodes) stop("Invalid ndbigtree count in randomForest object.");
    if (total > max_int_sz - static_cast<size_t>(nt_n)) {
      stop("Total forest node count exceeds signed 32-bit R integer limit.");
    }
    total += static_cast<size_t>(nt_n);
  }
  tree_offset[ntree] = static_cast<int>(total);

  IntegerVector node_var(total);
  IntegerVector node_left(total);
  IntegerVector node_right(total);
  NumericVector node_split(total);
  NumericVector leaf_val(is_regression ? total : 1);

  int* o_var   = INTEGER(node_var);
  int* o_left  = INTEGER(node_left);
  int* o_right = INTEGER(node_right);
  double* o_sp = REAL(node_split);
  double* o_lv = REAL(leaf_val);

  size_t ptr = 0;
  for (int t = 0; t < ntree; ++t) {
    int nt_n  = p_ndb[t];
    size_t off = static_cast<size_t>(t) * nrnodes;
    size_t tm_l = static_cast<size_t>(2 * t) * nrnodes;
    size_t tm_r = static_cast<size_t>(2 * t + 1) * nrnodes;
    for (int k = 0; k < nt_n; ++k) {
      int st = p_ns[off + k];
      if (st == -1) {
        o_var[ptr]   = -1;
        o_left[ptr]  = -1;
        o_sp[ptr]    = 0.0;
        if (is_regression) {
          o_right[ptr] = 0;
          o_lv[ptr]    = p_np_dbl[off + k];
        } else {
          int cls_1 = p_np_int[off + k];
          if (cls_1 == NA_INTEGER || cls_1 < 1) {
            stop("Invalid terminal class index in classification randomForest.");
          }
          o_right[ptr] = cls_1 - 1;
        }
      } else {
        int bv = p_bv[off + k];
        if (bv != 1 && bv != 2) stop("Bivariate forest expects bestvar in {1, 2}.");
        int lc = is_regression ? (p_ld[off + k] - 1) : (p_tm[tm_l + k] - 1);
        int rc = is_regression ? (p_rd[off + k] - 1) : (p_tm[tm_r + k] - 1);
        if (lc < 0 || lc >= nt_n || rc < 0 || rc >= nt_n) {
          stop("Out-of-bounds child node index in randomForest object.");
        }
        o_var[ptr]   = bv - 1;
        o_left[ptr]  = lc;
        o_right[ptr] = rc;
        o_sp[ptr]    = p_sp[off + k];
        if (is_regression) o_lv[ptr] = 0.0;
      }
      ++ptr;
    }
  }

  return List::create(
    _["tree_offset"] = tree_offset,
    _["node_var"]    = node_var,
    _["node_left"]   = node_left,
    _["node_right"]  = node_right,
    _["node_split"]  = node_split,
    _["leaf_val"]    = leaf_val
  );
}

// [[Rcpp::export(rng = false)]]
List flatten_ranger_forest_cpp(List child_nodeIDs,
                               List split_varIDs,
                               List split_values,
                               Nullable<List> terminal_class_counts,
                               LogicalVector is_ordered,
                               int task_code,
                               int n_class,
                               NumericVector class_vals_map,
                               IntegerVector prob_perm) {
  int ntree = child_nodeIDs.size();
  if (ntree <= 0) stop("ranger forest contains zero trees.");
  if (split_varIDs.size() != ntree || split_values.size() != ntree) {
    stop("Inconsistent tree list lengths in ranger forest.");
  }
  if (is_ordered.size() != 2) stop("`is_ordered` must have length 2 in ranger forest.");
  if (task_code < 0 || task_code > 2) stop("Invalid `task_code` in ranger forest.");
  if (task_code != 1 && n_class < 1) stop("`n_class` must be >= 1 for classification/probability ranger forest.");
  bool ord0 = (is_ordered[0] != 0);
  bool ord1 = (is_ordered[1] != 0);

  IntegerVector tree_offset(ntree + 1);
  size_t total_nodes = 0;
  size_t total_leaves = 0;
  const size_t max_int_sz = static_cast<size_t>(std::numeric_limits<int>::max());

  for (int t = 0; t < ntree; ++t) {
    tree_offset[t] = static_cast<int>(total_nodes);
    List ch = child_nodeIDs[t];
    if (ch.size() < 2) stop("Invalid child.nodeIDs entry in ranger forest.");
    IntegerVector lc = ch[0];
    IntegerVector rc = ch[1];
    int m = lc.size();
    if (m <= 0 || rc.size() != m) stop("Invalid child.nodeIDs length in ranger forest.");
    if (total_nodes > max_int_sz - static_cast<size_t>(m)) {
      stop("Total ranger forest node count exceeds signed 32-bit R integer limit.");
    }
    total_nodes += static_cast<size_t>(m);
    if (task_code == 2) {
      const int* plc = INTEGER(lc);
      const int* prc = INTEGER(rc);
      for (int k = 0; k < m; ++k) {
        if (plc[k] == 0 && prc[k] == 0) ++total_leaves;
      }
    }
  }
  if (task_code == 2 && n_class > 0 && total_leaves > max_int_sz / static_cast<size_t>(n_class)) {
    stop("Total ranger leaf probability count exceeds supported size.");
  }
  tree_offset[ntree] = static_cast<int>(total_nodes);

  IntegerVector node_var(total_nodes);
  IntegerVector node_left(total_nodes);
  IntegerVector node_right(total_nodes);
  NumericVector node_split(total_nodes);
  NumericVector leaf_val(task_code == 1 ? total_nodes : 1);
  NumericVector leaf_probs(task_code == 2 ? (total_leaves * static_cast<size_t>(n_class)) : 1);

  int* o_var   = INTEGER(node_var);
  int* o_left  = INTEGER(node_left);
  int* o_right = INTEGER(node_right);
  double* o_sp = REAL(node_split);
  double* o_lv = REAL(leaf_val);
  double* o_lp = REAL(leaf_probs);

  List tcc_all;
  if (task_code == 2) {
    if (terminal_class_counts.isNull()) stop("terminal.class.counts required for ranger probability forest.");
    tcc_all = terminal_class_counts.get();
    if (tcc_all.size() != ntree) stop("terminal.class.counts length does not match ntree.");
    if (prob_perm.size() != n_class) stop("prob_perm length must equal n_class.");
    const int* p_perm_chk = INTEGER(prob_perm);
    for (int c = 0; c < n_class; ++c) {
      if (p_perm_chk[c] == NA_INTEGER || p_perm_chk[c] < 0 || p_perm_chk[c] >= n_class) {
        stop("Out-of-range index in `prob_perm` for ranger probability forest.");
      }
    }
  }

  const double* p_cvm = REAL(class_vals_map);
  int cvm_len = class_vals_map.size();
  const int* p_perm = INTEGER(prob_perm);

  size_t ptr = 0;
  size_t leaf_id = 0;
  for (int t = 0; t < ntree; ++t) {
    List ch = child_nodeIDs[t];
    IntegerVector lc = ch[0];
    IntegerVector rc = ch[1];
    IntegerVector sv = split_varIDs[t];
    NumericVector sp = split_values[t];
    int m = lc.size();
    if (sv.size() != m || sp.size() != m) {
      stop("split.varIDs / split.values length mismatch in ranger forest.");
    }
    const int* plc = INTEGER(lc);
    const int* prc = INTEGER(rc);
    const int* psv = INTEGER(sv);
    const double* psp = REAL(sp);

    List tcc_t;
    if (task_code == 2) {
      tcc_t = tcc_all[t];
      if (tcc_t.size() != m) stop("terminal.class.counts tree length mismatch in ranger forest.");
    }

    for (int k = 0; k < m; ++k) {
      if (plc[k] == 0 && prc[k] == 0) {
        o_var[ptr] = -1;
        o_sp[ptr]  = 0.0;
        if (task_code == 1) {
          o_left[ptr]  = -1;
          o_right[ptr] = 0;
          o_lv[ptr]    = psp[k];
        } else if (task_code == 0) {
          int cls0 = -1;
          for (int j = 0; j < cvm_len; ++j) {
            if (psp[k] == p_cvm[j]) { cls0 = j; break; }
          }
          if (cls0 < 0 || cls0 >= n_class) stop("Unexpected terminal class value in ranger classification forest.");
          o_left[ptr]  = -1;
          o_right[ptr] = cls0;
        } else {
          NumericVector probs = tcc_t[k];
          if (probs.size() != n_class) stop("Terminal probability vector length mismatch in ranger forest.");
          o_left[ptr]  = static_cast<int>(leaf_id);
          o_right[ptr] = 0;
          size_t lp_off = leaf_id * static_cast<size_t>(n_class);
          for (int c = 0; c < n_class; ++c) {
            o_lp[lp_off + static_cast<size_t>(c)] = probs[p_perm[c]];
          }
          ++leaf_id;
        }
      } else {
        int v = psv[k];
        if (v != 0 && v != 1) stop("Bivariate ranger forest expects split.varIDs in {0, 1}.");
        if (plc[k] < 0 || plc[k] >= m || prc[k] < 0 || prc[k] >= m) {
          stop("Out-of-bounds child node index in ranger forest.");
        }
        bool is_ord = (v == 0) ? ord0 : ord1;
        o_var[ptr] = v;
        if (is_ord) {
          o_left[ptr]  = plc[k];
          o_right[ptr] = prc[k];
        } else {
          o_left[ptr]  = prc[k];
          o_right[ptr] = plc[k];
        }
        o_sp[ptr] = psp[k];
        if (task_code == 1) o_lv[ptr] = 0.0;
      }
      ++ptr;
    }
  }

  return List::create(
    _["tree_offset"] = tree_offset,
    _["node_var"]    = node_var,
    _["node_left"]   = node_left,
    _["node_right"]  = node_right,
    _["node_split"]  = node_split,
    _["leaf_val"]    = leaf_val,
    _["leaf_probs"]  = leaf_probs
  );
}

// [[Rcpp::export(rng = false)]]
List audit_splits_cpp(IntegerVector node_var,
                      NumericVector node_split,
                      bool is_cat1,
                      bool is_cat2,
                      double mn1,
                      double mx1,
                      double mn2,
                      double mx2,
                      bool has_bounds) {
  if (node_var.size() != node_split.size()) {
    stop("`node_var` and `node_split` must have equal length in `audit_splits_cpp`.");
  }
  size_t m = static_cast<size_t>(node_var.size());
  const int* p_var = INTEGER(node_var);
  const double* p_sp = REAL(node_split);

  std::vector<double> s1_all, s2_all, s1_act, s2_act, s1_cls, s2_cls;
  s1_all.reserve(512);
  s2_all.reserve(512);

  for (size_t i = 0; i < m; ++i) {
    int v = p_var[i];
    if (v == 0 && !is_cat1) {
      double s = p_sp[i];
      if (ISNAN(s)) continue;
      s1_all.push_back(s);
      if (has_bounds) {
        if (s >= mn1 && s < mx1)  s1_act.push_back(s);
        if (s >= mn1 && s <= mx1) s1_cls.push_back(s);
      }
    } else if (v == 1 && !is_cat2) {
      double s = p_sp[i];
      if (ISNAN(s)) continue;
      s2_all.push_back(s);
      if (has_bounds) {
        if (s >= mn2 && s < mx2)  s2_act.push_back(s);
        if (s >= mn2 && s <= mx2) s2_cls.push_back(s);
      }
    }
  }

  auto dedup = [](std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
  };
  dedup(s1_all); dedup(s2_all);
  dedup(s1_act); dedup(s2_act);
  dedup(s1_cls); dedup(s2_cls);

  return List::create(
    _["n_splits_total_x1"]  = static_cast<int>(s1_all.size()),
    _["n_splits_total_x2"]  = static_cast<int>(s2_all.size()),
    _["n_splits_active_x1"] = has_bounds ? static_cast<int>(s1_act.size()) : NA_INTEGER,
    _["n_splits_active_x2"] = has_bounds ? static_cast<int>(s2_act.size()) : NA_INTEGER,
    _["n_splits_closed_x1"] = has_bounds ? static_cast<int>(s1_cls.size()) : NA_INTEGER,
    _["n_splits_closed_x2"] = has_bounds ? static_cast<int>(s2_cls.size()) : NA_INTEGER
  );
}

// [[Rcpp::export(rng = false)]]
List audit_splits_blob_cpp(SEXP blob,
                           double mn1,
                           double mx1,
                           double mn2,
                           double mx2,
                           bool has_bounds) {
  if (TYPEOF(blob) != RAWSXP) stop("`compact_blob` must be a raw vector.");
  const unsigned char* raw = reinterpret_cast<const unsigned char*>(RAW_RO(blob));
  const uint64_t blob_len = static_cast<uint64_t>(XLENGTH(blob));
  bivrf_blob::BlobHeader h;
  try {
    h = bivrf_blob::parse_and_validate_header(raw, blob_len);
  } catch (const std::exception& e) {
    stop(e.what());
  }
  std::vector<double> s1(static_cast<size_t>(h.n_s1));
  std::vector<double> s2(static_cast<size_t>(h.n_s2));
  bivrf_blob::read_le_f64_array(s1.data(), raw + h.off_all_s1, s1.size());
  bivrf_blob::read_le_f64_array(s2.data(), raw + h.off_all_s2, s2.size());

  int act1 = 0, cls1 = 0, act2 = 0, cls2 = 0;
  if (has_bounds) {
    if (!h.is_cat1()) {
      for (double s : s1) {
        if (s >= mn1 && s < mx1)  ++act1;
        if (s >= mn1 && s <= mx1) ++cls1;
      }
    }
    if (!h.is_cat2()) {
      for (double s : s2) {
        if (s >= mn2 && s < mx2)  ++act2;
        if (s >= mn2 && s <= mx2) ++cls2;
      }
    }
  }
  return List::create(
    _["n_splits_total_x1"]  = static_cast<int>(s1.size()),
    _["n_splits_total_x2"]  = static_cast<int>(s2.size()),
    _["n_splits_active_x1"] = has_bounds ? act1 : NA_INTEGER,
    _["n_splits_active_x2"] = has_bounds ? act2 : NA_INTEGER,
    _["n_splits_closed_x1"] = has_bounds ? cls1 : NA_INTEGER,
    _["n_splits_closed_x2"] = has_bounds ? cls2 : NA_INTEGER
  );
}

// [[Rcpp::export(rng = false)]]
List predict_biv_forest_cpp(NumericMatrix X1,
                            NumericMatrix X2,
                            IntegerVector tree_offset,
                            IntegerVector node_var,
                            IntegerVector node_left,
                            IntegerVector node_right,
                            NumericVector node_split,
                            NumericVector leaf_val,
                            NumericVector leaf_probs,
                            bool is_cat1,
                            bool is_cat2,
                            int ncat1,
                            int ncat2,
                            int leaf_mode,
                            int n_class,
                            int pos_class_0,
                            bool scalar_output,
                            bool norm_votes,
                            double scale,
                            std::string engine,
                            double fallback_ratio,
                            int n_threads) {
  const R_xlen_t n   = X1.nrow();
  const R_xlen_t nsc = X1.ncol();
  if (X2.nrow() != n || X2.ncol() != nsc) {
    stop("X1 and X2 must have identical dimensions.");
  }
  if (tree_offset.size() < 2) stop("`tree_offset` must have length >= 2.");
  const size_t tot = static_cast<size_t>(n) * static_cast<size_t>(nsc);
  const int ntree  = tree_offset.size() - 1;
  if (ntree <= 0) stop("Compiled forest contains zero trees.");
  const size_t total_nodes = static_cast<size_t>(node_var.size());
  if (total_nodes == 0) stop("Compiled forest has zero nodes.");
  if (static_cast<size_t>(node_left.size()) != total_nodes ||
      static_cast<size_t>(node_right.size()) != total_nodes ||
      static_cast<size_t>(node_split.size()) != total_nodes) {
    stop("Compiled forest node arrays have mismatched lengths.");
  }
  if (leaf_mode < 0 || leaf_mode > 2) stop("Invalid `leaf_mode`; expected 0, 1, or 2.");
  if (leaf_mode == 1 && static_cast<size_t>(leaf_val.size()) != total_nodes) {
    stop("`leaf_val` length must match total node count for regression forest.");
  }
  if (leaf_mode != 1 && (n_class < 1 || (scalar_output && (pos_class_0 < 0 || pos_class_0 >= n_class)))) {
    stop("Invalid `n_class` or `pos_class_0` in compiled forest.");
  }
  if (!scalar_output && leaf_mode == 1) {
    stop("Non-scalar multiclass output is not applicable to regression forests.");
  }
  if ((is_cat1 && (ncat1 < 1 || ncat1 > 53)) || (is_cat2 && (ncat2 < 1 || ncat2 > 53))) {
    stop("Categorical `ncat` must be in 1..53.");
  }
  if (!std::isfinite(scale)) stop("`scale` must be finite.");
  if (!std::isfinite(fallback_ratio) || fallback_ratio <= 0.0 || fallback_ratio > 1.0) {
    stop("`fallback_ratio` must be a finite numeric value in (0, 1].");
  }
  if (engine != "auto" && engine != "sparse" && engine != "direct") {
    stop("`engine` must be one of 'auto', 'sparse', or 'direct'.");
  }

  const double* pX1 = REAL(X1);
  const double* pX2 = REAL(X2);
  const int32_t* p_toff = INTEGER(tree_offset);
  if (p_toff[0] != 0) stop("`tree_offset[1]` must be 0.");
  for (int t = 0; t < ntree; ++t) {
    if (p_toff[t] < 0 || p_toff[t + 1] <= p_toff[t] || static_cast<size_t>(p_toff[t + 1]) > total_nodes) {
      stop("Invalid non-monotonic or out-of-range `tree_offset` in compiled forest.");
    }
  }
  if (static_cast<size_t>(p_toff[ntree]) != total_nodes) {
    stop("`tree_offset[ntree + 1]` must equal total node count.");
  }
  const int32_t* p_nvar = INTEGER(node_var);
  const int32_t* p_nl   = INTEGER(node_left);
  const int32_t* p_nr   = INTEGER(node_right);
  const double*  p_nsp  = REAL(node_split);
  const double*  p_lv   = REAL(leaf_val);
  const double*  p_lp   = REAL(leaf_probs);
  const size_t   lp_len = static_cast<size_t>(leaf_probs.size());

  const int n_out = scalar_output ? 1 : n_class;
  int eff_threads = (n_threads < 1) ? 1 : n_threads;
#ifndef _OPENMP
  eff_threads = 1;
#endif

  NumericMatrix out_scalar;
  NumericMatrix out_multi;
  double* pout = nullptr;
  if (scalar_output) {
    out_scalar = NumericMatrix(static_cast<int>(n), static_cast<int>(nsc));
    pout = REAL(out_scalar);
  } else {
    if (tot > static_cast<size_t>(std::numeric_limits<int>::max())) {
      stop("Multiclass output exceeds 32-bit matrix row limit; chunk queries or pass positive_class.");
    }
    out_multi = NumericMatrix(static_cast<int>(tot), n_out);
    pout = REAL(out_multi);
  }

  size_t n_valid = 0;
  double mn1 = std::numeric_limits<double>::infinity();
  double mx1 = -std::numeric_limits<double>::infinity();
  double mn2 = std::numeric_limits<double>::infinity();
  double mx2 = -std::numeric_limits<double>::infinity();

  for (size_t idx = 0; idx < tot; ++idx) {
    double a = pX1[idx];
    double b = pX2[idx];
    if (!ISNAN(a) && !ISNAN(b) &&
        (!is_cat1 || valid_cat_code_eng(a, ncat1)) &&
        (!is_cat2 || valid_cat_code_eng(b, ncat2))) {
      ++n_valid;
      if (!is_cat1) {
        if (a < mn1) mn1 = a;
        if (a > mx1) mx1 = a;
      }
      if (!is_cat2) {
        if (b < mn2) mn2 = b;
        if (b > mx2) mx2 = b;
      }
    }
  }

  if (n_valid == 0) {
    std::fill(pout, pout + tot * static_cast<size_t>(n_out), NA_REAL);
    List stats = List::create(
      _["n_queries"]          = static_cast<double>(tot),
      _["n_valid"]            = 0.0,
      _["n_splits_x1"]        = 0,
      _["n_splits_x2"]        = 0,
      _["cartesian_bound"]    = 0.0,
      _["n_occupied"]         = 0.0,
      _["occupancy_ratio"]    = NA_REAL,
      _["engine_used"]        = "empty",
      _["fallback_triggered"] = false,
      _["n_threads"]          = eff_threads
    );
    return List::create(_["pred"] = scalar_output ? out_scalar : out_multi, _["stats"] = stats);
  }

  std::vector<CompactNode> cnodes;
  build_compact_nodes(p_toff, ntree, p_nvar, p_nl, p_nr, p_nsp, p_lv, p_lp, lp_len,
                      total_nodes, is_cat1, is_cat2, leaf_mode,
                      n_class, pos_class_0, scalar_output, cnodes);

  const bool has_cat       = is_cat1 || is_cat2;
  const bool engine_auto   = (engine == "auto");
  const bool engine_direct = (engine == "direct");

  auto run_eval = [&](const std::vector<double>& vx1,
                      const std::vector<double>& vx2,
                      std::vector<double>& vout) {
    size_t np = vx1.size();
    vout.resize(np * static_cast<size_t>(n_out));
    if (scalar_output) {
      if (has_cat) {
        eval_scalar_blocked<true>(cnodes.data(), p_toff, ntree, vx1.data(), vx2.data(), np, norm_votes, scale, eff_threads, vout.data());
      } else {
        eval_scalar_blocked<false>(cnodes.data(), p_toff, ntree, vx1.data(), vx2.data(), np, norm_votes, scale, eff_threads, vout.data());
      }
    } else {
      if (leaf_mode == 0) {
        if (has_cat) {
          eval_multi_blocked<true, 0>(cnodes.data(), p_toff, ntree, p_lp, n_class, vx1.data(), vx2.data(), np, norm_votes, scale, eff_threads, vout.data());
        } else {
          eval_multi_blocked<false, 0>(cnodes.data(), p_toff, ntree, p_lp, n_class, vx1.data(), vx2.data(), np, norm_votes, scale, eff_threads, vout.data());
        }
      } else {
        if (has_cat) {
          eval_multi_blocked<true, 2>(cnodes.data(), p_toff, ntree, p_lp, n_class, vx1.data(), vx2.data(), np, norm_votes, scale, eff_threads, vout.data());
        } else {
          eval_multi_blocked<false, 2>(cnodes.data(), p_toff, ntree, p_lp, n_class, vx1.data(), vx2.data(), np, norm_votes, scale, eff_threads, vout.data());
        }
      }
    }
  };

  std::vector<double> s1, s2;
  uint64_t n_bins1 = 1, n_bins2 = 1;
  if (!engine_direct) {
    if (!is_cat1) {
      s1.reserve(512);
      for (size_t i = 0; i < total_nodes; ++i) {
        if (p_nvar[i] == 0) {
          double v = p_nsp[i];
          if (v >= mn1 && v < mx1) s1.push_back(v);
        }
      }
      std::sort(s1.begin(), s1.end());
      s1.erase(std::unique(s1.begin(), s1.end()), s1.end());
      n_bins1 = static_cast<uint64_t>(s1.size()) + 1ULL;
    } else {
      n_bins1 = static_cast<uint64_t>(std::max(1, ncat1));
    }

    if (!is_cat2) {
      s2.reserve(512);
      for (size_t i = 0; i < total_nodes; ++i) {
        if (p_nvar[i] == 1) {
          double v = p_nsp[i];
          if (v >= mn2 && v < mx2) s2.push_back(v);
        }
      }
      std::sort(s2.begin(), s2.end());
      s2.erase(std::unique(s2.begin(), s2.end()), s2.end());
      n_bins2 = static_cast<uint64_t>(s2.size()) + 1ULL;
    } else {
      n_bins2 = static_cast<uint64_t>(std::max(1, ncat2));
    }
  }

  uint64_t G = 0;
  bool g_overflow = false;
  if (!engine_direct) {
    if (n_bins1 > 0 && n_bins2 > (std::numeric_limits<uint64_t>::max() / n_bins1)) {
      g_overflow = true;
      G = std::numeric_limits<uint64_t>::max();
    } else {
      G = n_bins1 * n_bins2;
    }
  }

  bool fallback_triggered = false;
  bool use_direct = engine_direct;
  if (engine_auto) {
    size_t u_cap_pre = static_cast<size_t>(std::floor(fallback_ratio * static_cast<double>(n_valid)));
    if (n_valid <= 16 || u_cap_pre < 1) {
      use_direct = true;
      fallback_triggered = true;
    }
  }

  std::string engine_used = "direct_t_outer";
  size_t n_occupied = 0;

  if (!use_direct) {
    const size_t u_cap = engine_auto
      ? static_cast<size_t>(std::floor(fallback_ratio * static_cast<double>(n_valid)))
      : n_valid;
    const bool can_abort = engine_auto && (g_overflow || G > static_cast<uint64_t>(u_cap));
    const double* ps1 = s1.data();
    const size_t sz1  = s1.size();
    const double* ps2 = s2.data();
    const size_t sz2  = s2.size();

    std::vector<int32_t> q_cell(tot, -1);
    std::vector<double> rep_x1, rep_x2;
    size_t reserve_u = std::min<size_t>(n_valid, (!g_overflow && G < 65536ULL) ? static_cast<size_t>(G) : 65536ULL);
    rep_x1.reserve(reserve_u);
    rep_x2.reserve(reserve_u);

    bool aborted = false;

    if (!g_overflow && G <= DIRECT_TABLE_MAX) {
      engine_used = "sparse_direct_idx";
      std::vector<int32_t> cell_map(static_cast<size_t>(G), -1);
      const size_t nb1 = static_cast<size_t>(n_bins1);

      for (size_t idx = 0; idx < tot; ++idx) {
        double a = pX1[idx];
        double b = pX2[idx];
        if (ISNAN(a) || ISNAN(b) ||
            (is_cat1 && !valid_cat_code_eng(a, ncat1)) ||
            (is_cat2 && !valid_cat_code_eng(b, ncat2))) continue;

        uint32_t i1 = is_cat1
          ? static_cast<uint32_t>(static_cast<int>(a) - 1)
          : static_cast<uint32_t>(std::lower_bound(ps1, ps1 + sz1, a) - ps1);
        uint32_t i2 = is_cat2
          ? static_cast<uint32_t>(static_cast<int>(b) - 1)
          : static_cast<uint32_t>(std::lower_bound(ps2, ps2 + sz2, b) - ps2);

        size_t slot = static_cast<size_t>(i2) * nb1 + static_cast<size_t>(i1);
        int32_t cid = cell_map[slot];
        if (cid < 0) {
          cid = static_cast<int32_t>(rep_x1.size());
          if (can_abort && static_cast<size_t>(cid) >= u_cap) {
            aborted = true;
            break;
          }
          cell_map[slot] = cid;
          rep_x1.push_back(a);
          rep_x2.push_back(b);
        }
        q_cell[idx] = cid;
      }
    } else {
      engine_used = "sparse_hash";
      FlatCellMap cmap;
      cmap.init(std::min<size_t>(n_valid, 8192ULL));

      for (size_t idx = 0; idx < tot; ++idx) {
        double a = pX1[idx];
        double b = pX2[idx];
        if (ISNAN(a) || ISNAN(b) ||
            (is_cat1 && !valid_cat_code_eng(a, ncat1)) ||
            (is_cat2 && !valid_cat_code_eng(b, ncat2))) continue;

        uint32_t i1 = is_cat1
          ? static_cast<uint32_t>(static_cast<int>(a) - 1)
          : static_cast<uint32_t>(std::lower_bound(ps1, ps1 + sz1, a) - ps1);
        uint32_t i2 = is_cat2
          ? static_cast<uint32_t>(static_cast<int>(b) - 1)
          : static_cast<uint32_t>(std::lower_bound(ps2, ps2 + sz2, b) - ps2);

        uint64_t key = (static_cast<uint64_t>(i1) << 32) | static_cast<uint64_t>(i2);
        bool inserted = false;
        int32_t next_id = static_cast<int32_t>(rep_x1.size());
        int32_t cid = cmap.find_or_insert(key, next_id, inserted);
        if (inserted) {
          if (can_abort && static_cast<size_t>(cid) >= u_cap) {
            aborted = true;
            break;
          }
          rep_x1.push_back(a);
          rep_x2.push_back(b);
        }
        q_cell[idx] = cid;
      }
    }

    if (aborted) {
      use_direct = true;
      fallback_triggered = true;
      engine_used = "direct_t_outer";
    } else {
      n_occupied = rep_x1.size();
      std::vector<double> u_pred;
      run_eval(rep_x1, rep_x2, u_pred);

      if (scalar_output) {
        for (size_t idx = 0; idx < tot; ++idx) {
          int32_t cid = q_cell[idx];
          pout[idx] = (cid < 0) ? NA_REAL : u_pred[static_cast<size_t>(cid)];
        }
      } else {
        size_t nc = static_cast<size_t>(n_out);
        for (size_t c = 0; c < nc; ++c) {
          double* col_out = pout + c * tot;
          for (size_t idx = 0; idx < tot; ++idx) {
            int32_t cid = q_cell[idx];
            col_out[idx] = (cid < 0) ? NA_REAL : u_pred[static_cast<size_t>(cid) * nc + c];
          }
        }
      }
    }
  }

  if (use_direct) {
    engine_used = "direct_t_outer";
    std::vector<size_t> valid_idx;
    std::vector<double> vx1, vx2;
    valid_idx.reserve(n_valid);
    vx1.reserve(n_valid);
    vx2.reserve(n_valid);

    for (size_t idx = 0; idx < tot; ++idx) {
      double a = pX1[idx];
      double b = pX2[idx];
      if (!ISNAN(a) && !ISNAN(b) &&
          (!is_cat1 || valid_cat_code_eng(a, ncat1)) &&
          (!is_cat2 || valid_cat_code_eng(b, ncat2))) {
        valid_idx.push_back(idx);
        vx1.push_back(a);
        vx2.push_back(b);
      }
    }

    std::vector<double> v_pred;
    run_eval(vx1, vx2, v_pred);

    std::fill(pout, pout + tot * static_cast<size_t>(n_out), NA_REAL);
    if (scalar_output) {
      for (size_t j = 0; j < n_valid; ++j) {
        pout[valid_idx[j]] = v_pred[j];
      }
    } else {
      size_t nc = static_cast<size_t>(n_out);
      for (size_t c = 0; c < nc; ++c) {
        double* col_out = pout + c * tot;
        for (size_t j = 0; j < n_valid; ++j) {
          col_out[valid_idx[j]] = v_pred[j * nc + c];
        }
      }
    }
    n_occupied = n_valid;
  }

  List stats = List::create(
    _["n_queries"]          = static_cast<double>(tot),
    _["n_valid"]            = static_cast<double>(n_valid),
    _["n_splits_x1"]        = engine_direct ? NA_INTEGER : static_cast<int>(s1.size()),
    _["n_splits_x2"]        = engine_direct ? NA_INTEGER : static_cast<int>(s2.size()),
    _["cartesian_bound"]    = engine_direct ? NA_REAL : static_cast<double>(G),
    _["n_occupied"]         = static_cast<double>(n_occupied),
    _["occupancy_ratio"]    = static_cast<double>(n_occupied) / static_cast<double>(n_valid),
    _["engine_used"]        = engine_used,
    _["fallback_triggered"] = fallback_triggered,
    _["n_threads"]          = eff_threads
  );

  return List::create(
    _["pred"]  = scalar_output ? out_scalar : out_multi,
    _["stats"] = stats
  );
}

// Non-scalar (multiclass prob / vote / response) prediction directly from portable compact_blob.
// Retains ALL n_class leaf probabilities (CL-03 / A03: never reconstructs 1 - p_pos).
// [[Rcpp::export(rng = false)]]
List predict_biv_blob_cpp(NumericMatrix X1,
                          NumericMatrix X2,
                          SEXP blob,
                          int pos_class_0,
                          bool scalar_output,
                          bool norm_votes,
                          double scale,
                          std::string engine,
                          double fallback_ratio,
                          int n_threads) {
  if (TYPEOF(blob) != RAWSXP) stop("`compact_blob` must be a raw vector.");
  const R_xlen_t n   = X1.nrow();
  const R_xlen_t nsc = X1.ncol();
  if (X2.nrow() != n || X2.ncol() != nsc) {
    stop("X1 and X2 must have identical dimensions.");
  }
  if (!std::isfinite(scale)) stop("`scale` must be finite.");
  if (!std::isfinite(fallback_ratio) || fallback_ratio <= 0.0 || fallback_ratio > 1.0) {
    stop("`fallback_ratio` must be a finite numeric value in (0, 1].");
  }
  if (engine != "auto" && engine != "sparse" && engine != "direct") {
    stop("`engine` must be one of 'auto', 'sparse', or 'direct'.");
  }

  const unsigned char* raw = reinterpret_cast<const unsigned char*>(RAW_RO(blob));
  const uint64_t blob_len = static_cast<uint64_t>(XLENGTH(blob));
  bivrf_blob::BlobHeader h;
  try {
    h = bivrf_blob::parse_and_validate_header(raw, blob_len);
  } catch (const std::exception& e) {
    stop(e.what());
  }

  const int ntree = h.ntree;
  const size_t total_nodes = static_cast<size_t>(h.total_nodes);
  const int leaf_mode = h.leaf_mode;
  const int n_class = h.n_class;
  const bool is_cat1 = h.is_cat1();
  const bool is_cat2 = h.is_cat2();
  const int ncat1 = h.ncat1;
  const int ncat2 = h.ncat2;

  if (leaf_mode != 1 && scalar_output && (pos_class_0 < 0 || pos_class_0 >= n_class)) {
    stop("Invalid `pos_class_0` for `compact_blob`.");
  }
  if (!scalar_output && leaf_mode == 1) {
    stop("Non-scalar multiclass output is not applicable to regression forests.");
  }

  const size_t tot = static_cast<size_t>(n) * static_cast<size_t>(nsc);
  const int n_out = scalar_output ? 1 : n_class;
  int eff_threads = (n_threads < 1) ? 1 : n_threads;
#ifndef _OPENMP
  eff_threads = 1;
#endif

  NumericMatrix out_scalar;
  NumericMatrix out_multi;
  double* pout = nullptr;
  if (scalar_output) {
    out_scalar = NumericMatrix(static_cast<int>(n), static_cast<int>(nsc));
    pout = REAL(out_scalar);
  } else {
    if (tot > static_cast<size_t>(std::numeric_limits<int>::max())) {
      stop("Multiclass output exceeds 32-bit matrix row limit; chunk queries or pass positive_class.");
    }
    out_multi = NumericMatrix(static_cast<int>(tot), n_out);
    pout = REAL(out_multi);
  }

  const double* pX1 = REAL(X1);
  const double* pX2 = REAL(X2);
  size_t n_valid = 0;
  double mn1 = std::numeric_limits<double>::infinity();
  double mx1 = -std::numeric_limits<double>::infinity();
  double mn2 = std::numeric_limits<double>::infinity();
  double mx2 = -std::numeric_limits<double>::infinity();

  for (size_t idx = 0; idx < tot; ++idx) {
    const double a = pX1[idx];
    const double b = pX2[idx];
    if (!ISNAN(a) && !ISNAN(b) &&
        (!is_cat1 || valid_cat_code_eng(a, ncat1)) &&
        (!is_cat2 || valid_cat_code_eng(b, ncat2))) {
      ++n_valid;
      if (!is_cat1) { if (a < mn1) mn1 = a; if (a > mx1) mx1 = a; }
      if (!is_cat2) { if (b < mn2) mn2 = b; if (b > mx2) mx2 = b; }
    }
  }

  if (n_valid == 0) {
    std::fill(pout, pout + tot * static_cast<size_t>(n_out), NA_REAL);
    List stats = List::create(
      _["n_queries"]          = static_cast<double>(tot),
      _["n_valid"]            = 0.0,
      _["n_splits_x1"]        = 0,
      _["n_splits_x2"]        = 0,
      _["cartesian_bound"]    = 0.0,
      _["n_occupied"]         = 0.0,
      _["occupancy_ratio"]    = NA_REAL,
      _["engine_used"]        = "empty",
      _["fallback_triggered"] = false,
      _["n_threads"]          = eff_threads
    );
    return List::create(_["pred"] = scalar_output ? out_scalar : out_multi, _["stats"] = stats);
  }

  // Unpack into properly aligned owned C++ heap buffers via std::memcpy (zero reinterpret_cast!).
  std::vector<CompactNode> cnodes(total_nodes);
  std::vector<int32_t> tree_offset(static_cast<size_t>(ntree) + 1u);
  std::vector<double> all_s1(static_cast<size_t>(h.n_s1));
  std::vector<double> all_s2(static_cast<size_t>(h.n_s2));
  std::vector<double> leaf_probs(static_cast<size_t>(h.n_leaf_probs));

  bivrf_blob::read_le_nodes_array(cnodes.data(), raw + h.off_cnodes, total_nodes);
  bivrf_blob::read_le_i32_array(tree_offset.data(), raw + h.off_tree_offset, tree_offset.size());
  bivrf_blob::read_le_f64_array(all_s1.data(), raw + h.off_all_s1, all_s1.size());
  bivrf_blob::read_le_f64_array(all_s2.data(), raw + h.off_all_s2, all_s2.size());
  bivrf_blob::read_le_f64_array(leaf_probs.data(), raw + h.off_leaf_probs, leaf_probs.size());

  // Validate tree offsets, node topology, bounds, acyclicity, and populate scalar leaf values if needed.
  if (tree_offset[0] != 0 || static_cast<size_t>(tree_offset[ntree]) != total_nodes) {
    stop("Invalid `tree_offset` bounds in `compact_blob`.");
  }
  const size_t nc_sz = static_cast<size_t>(n_class);
  const size_t lp_len = leaf_probs.size();
  std::vector<uint8_t> visit_state;
  std::vector<std::pair<int32_t, uint8_t>> dfs_stk;
  for (int t = 0; t < ntree; ++t) {
    const int32_t off = tree_offset[static_cast<size_t>(t)];
    const int32_t tlen = tree_offset[static_cast<size_t>(t + 1)] - off;
    if (off < 0 || tlen <= 0 || tlen > CHILD_MASK || static_cast<size_t>(off + tlen) > total_nodes) {
      stop("Invalid tree bounds in `compact_blob`.");
    }
    for (int32_t k = 0; k < tlen; ++k) {
      CompactNode& nd = cnodes[static_cast<size_t>(off + k)];
      if (nd.left < 0) {
        if (nd.left != -1) stop("Invalid leaf marker in `compact_blob`.");
        if (leaf_mode == 0) {
          if (nd.right < 0 || nd.right >= n_class) stop("Out-of-range leaf class index in `compact_blob`.");
          nd.val = (scalar_output && nd.right == pos_class_0) ? 1.0 : 0.0;
        } else if (leaf_mode == 2) {
          if (nd.right < 0 || static_cast<size_t>(nd.right) >= lp_len / nc_sz ||
              (static_cast<size_t>(nd.right) + 1u) * nc_sz > lp_len) {
            stop("Out-of-range probability leaf index in `compact_blob`.");
          }
          nd.val = scalar_output
            ? leaf_probs[static_cast<size_t>(nd.right) * nc_sz + static_cast<size_t>(pos_class_0)]
            : 0.0;
        }
      } else {
        const int32_t lc = nd.left & CHILD_MASK;
        const int32_t rc = nd.right;
        if (lc < 0 || lc >= tlen || rc < 0 || rc >= tlen) {
          stop("Invalid child index in `compact_blob`.");
        }
        const bool is_c = (nd.left & CAT_BIT) != 0;
        const bool exp_c = (nd.left & VAR_BIT) ? is_cat2 : is_cat1;
        if (is_c != exp_c) stop("Mismatched categorical flag in `compact_blob`.");
        if (!is_c && ISNAN(nd.val)) stop("NaN split threshold in `compact_blob`.");
        if (is_c && (!std::isfinite(nd.val) || nd.val < 0.0 || nd.val >= 9007199254740992.0)) {
          stop("Invalid categorical bitmask in `compact_blob`.");
        }
      }
    }
    try {
      bivrf_blob::verify_tree_acyclicity(cnodes.data(), off, tlen, visit_state, dfs_stk);
    } catch (const std::exception& e) {
      stop(e.what());
    }
  }

  const bool has_cat       = is_cat1 || is_cat2;
  const bool engine_auto   = (engine == "auto");
  const bool engine_direct = (engine == "direct");

  auto run_eval = [&](const std::vector<double>& vx1,
                      const std::vector<double>& vx2,
                      std::vector<double>& vout) {
    const size_t np = vx1.size();
    vout.resize(np * static_cast<size_t>(n_out));
    if (scalar_output) {
      if (has_cat) {
        eval_scalar_blocked<true>(cnodes.data(), tree_offset.data(), ntree, vx1.data(), vx2.data(), np, norm_votes, scale, eff_threads, vout.data());
      } else {
        eval_scalar_blocked<false>(cnodes.data(), tree_offset.data(), ntree, vx1.data(), vx2.data(), np, norm_votes, scale, eff_threads, vout.data());
      }
    } else if (leaf_mode == 0) {
      if (has_cat) {
        eval_multi_blocked<true, 0>(cnodes.data(), tree_offset.data(), ntree, leaf_probs.data(), n_class, vx1.data(), vx2.data(), np, norm_votes, scale, eff_threads, vout.data());
      } else {
        eval_multi_blocked<false, 0>(cnodes.data(), tree_offset.data(), ntree, leaf_probs.data(), n_class, vx1.data(), vx2.data(), np, norm_votes, scale, eff_threads, vout.data());
      }
    } else {
      if (has_cat) {
        eval_multi_blocked<true, 2>(cnodes.data(), tree_offset.data(), ntree, leaf_probs.data(), n_class, vx1.data(), vx2.data(), np, norm_votes, scale, eff_threads, vout.data());
      } else {
        eval_multi_blocked<false, 2>(cnodes.data(), tree_offset.data(), ntree, leaf_probs.data(), n_class, vx1.data(), vx2.data(), np, norm_votes, scale, eff_threads, vout.data());
      }
    }
  };

  const double* ps1 = nullptr; size_t sz1 = 0; uint64_t n_bins1 = 1;
  const double* ps2 = nullptr; size_t sz2 = 0; uint64_t n_bins2 = 1;
  if (!engine_direct) {
    if (!is_cat1) {
      auto lo = std::lower_bound(all_s1.begin(), all_s1.end(), mn1);
      auto hi = std::lower_bound(lo, all_s1.end(), mx1);
      ps1 = (lo < hi) ? &(*lo) : nullptr;
      sz1 = static_cast<size_t>(hi - lo);
      n_bins1 = static_cast<uint64_t>(sz1) + 1ULL;
    } else {
      n_bins1 = static_cast<uint64_t>(std::max(1, ncat1));
    }
    if (!is_cat2) {
      auto lo = std::lower_bound(all_s2.begin(), all_s2.end(), mn2);
      auto hi = std::lower_bound(lo, all_s2.end(), mx2);
      ps2 = (lo < hi) ? &(*lo) : nullptr;
      sz2 = static_cast<size_t>(hi - lo);
      n_bins2 = static_cast<uint64_t>(sz2) + 1ULL;
    } else {
      n_bins2 = static_cast<uint64_t>(std::max(1, ncat2));
    }
  }

  uint64_t G = 0;
  bool g_overflow = false;
  if (!engine_direct) {
    if (n_bins1 > 0 && n_bins2 > (std::numeric_limits<uint64_t>::max() / n_bins1)) {
      g_overflow = true;
      G = std::numeric_limits<uint64_t>::max();
    } else {
      G = n_bins1 * n_bins2;
    }
  }

  bool fallback_triggered = false;
  bool use_direct = engine_direct;
  if (engine_auto) {
    const size_t u_cap_pre = static_cast<size_t>(std::floor(fallback_ratio * static_cast<double>(n_valid)));
    if (n_valid <= 16 || u_cap_pre < 1) {
      use_direct = true;
      fallback_triggered = true;
    }
  }

  std::string engine_used = "direct_t_outer";
  size_t n_occupied = 0;

  if (!use_direct) {
    const size_t u_cap = engine_auto
      ? static_cast<size_t>(std::floor(fallback_ratio * static_cast<double>(n_valid)))
      : n_valid;
    const bool can_abort = engine_auto && (g_overflow || G > static_cast<uint64_t>(u_cap));

    std::vector<int32_t> q_cell(tot, -1);
    std::vector<double> rep_x1, rep_x2;
    const size_t reserve_u = std::min<size_t>(n_valid, (!g_overflow && G < 65536ULL) ? static_cast<size_t>(G) : 65536ULL);
    rep_x1.reserve(reserve_u);
    rep_x2.reserve(reserve_u);
    bool aborted = false;

    if (!g_overflow && G <= DIRECT_TABLE_MAX) {
      engine_used = "sparse_direct_idx";
      std::vector<int32_t> cell_map(static_cast<size_t>(G), -1);
      const size_t nb1 = static_cast<size_t>(n_bins1);
      for (size_t idx = 0; idx < tot; ++idx) {
        const double a = pX1[idx], b = pX2[idx];
        if (ISNAN(a) || ISNAN(b) ||
            (is_cat1 && !valid_cat_code_eng(a, ncat1)) ||
            (is_cat2 && !valid_cat_code_eng(b, ncat2))) continue;
        const uint32_t i1 = is_cat1
          ? static_cast<uint32_t>(static_cast<int>(a) - 1)
          : static_cast<uint32_t>(std::lower_bound(ps1, ps1 + sz1, a) - ps1);
        const uint32_t i2 = is_cat2
          ? static_cast<uint32_t>(static_cast<int>(b) - 1)
          : static_cast<uint32_t>(std::lower_bound(ps2, ps2 + sz2, b) - ps2);
        const size_t slot = static_cast<size_t>(i2) * nb1 + static_cast<size_t>(i1);
        int32_t cid = cell_map[slot];
        if (cid < 0) {
          cid = static_cast<int32_t>(rep_x1.size());
          if (can_abort && static_cast<size_t>(cid) >= u_cap) { aborted = true; break; }
          cell_map[slot] = cid;
          rep_x1.push_back(a);
          rep_x2.push_back(b);
        }
        q_cell[idx] = cid;
      }
    } else {
      engine_used = "sparse_hash";
      FlatCellMap cmap;
      cmap.init(std::min<size_t>(n_valid, 8192ULL));
      for (size_t idx = 0; idx < tot; ++idx) {
        const double a = pX1[idx], b = pX2[idx];
        if (ISNAN(a) || ISNAN(b) ||
            (is_cat1 && !valid_cat_code_eng(a, ncat1)) ||
            (is_cat2 && !valid_cat_code_eng(b, ncat2))) continue;
        const uint32_t i1 = is_cat1
          ? static_cast<uint32_t>(static_cast<int>(a) - 1)
          : static_cast<uint32_t>(std::lower_bound(ps1, ps1 + sz1, a) - ps1);
        const uint32_t i2 = is_cat2
          ? static_cast<uint32_t>(static_cast<int>(b) - 1)
          : static_cast<uint32_t>(std::lower_bound(ps2, ps2 + sz2, b) - ps2);
        const uint64_t key = (static_cast<uint64_t>(i1) << 32) | static_cast<uint64_t>(i2);
        bool inserted = false;
        const int32_t cid = cmap.find_or_insert(key, static_cast<int32_t>(rep_x1.size()), inserted);
        if (inserted) {
          if (can_abort && static_cast<size_t>(cid) >= u_cap) { aborted = true; break; }
          rep_x1.push_back(a);
          rep_x2.push_back(b);
        }
        q_cell[idx] = cid;
      }
    }

    if (aborted) {
      use_direct = true;
      fallback_triggered = true;
      engine_used = "direct_t_outer";
    } else {
      n_occupied = rep_x1.size();
      std::vector<double> u_pred;
      run_eval(rep_x1, rep_x2, u_pred);
      if (scalar_output) {
        for (size_t idx = 0; idx < tot; ++idx) {
          const int32_t cid = q_cell[idx];
          pout[idx] = (cid < 0) ? NA_REAL : u_pred[static_cast<size_t>(cid)];
        }
      } else {
        const size_t nc = static_cast<size_t>(n_out);
        for (size_t c = 0; c < nc; ++c) {
          double* col_out = pout + c * tot;
          for (size_t idx = 0; idx < tot; ++idx) {
            const int32_t cid = q_cell[idx];
            col_out[idx] = (cid < 0) ? NA_REAL : u_pred[static_cast<size_t>(cid) * nc + c];
          }
        }
      }
    }
  }

  if (use_direct) {
    engine_used = "direct_t_outer";
    std::vector<size_t> valid_idx;
    std::vector<double> vx1, vx2;
    valid_idx.reserve(n_valid); vx1.reserve(n_valid); vx2.reserve(n_valid);
    for (size_t idx = 0; idx < tot; ++idx) {
      const double a = pX1[idx], b = pX2[idx];
      if (!ISNAN(a) && !ISNAN(b) &&
          (!is_cat1 || valid_cat_code_eng(a, ncat1)) &&
          (!is_cat2 || valid_cat_code_eng(b, ncat2))) {
        valid_idx.push_back(idx); vx1.push_back(a); vx2.push_back(b);
      }
    }
    std::vector<double> v_pred;
    run_eval(vx1, vx2, v_pred);
    std::fill(pout, pout + tot * static_cast<size_t>(n_out), NA_REAL);
    if (scalar_output) {
      for (size_t j = 0; j < n_valid; ++j) pout[valid_idx[j]] = v_pred[j];
    } else {
      const size_t nc = static_cast<size_t>(n_out);
      for (size_t c = 0; c < nc; ++c) {
        double* col_out = pout + c * tot;
        for (size_t j = 0; j < n_valid; ++j) col_out[valid_idx[j]] = v_pred[j * nc + c];
      }
    }
    n_occupied = n_valid;
  }

  List stats = List::create(
    _["n_queries"]          = static_cast<double>(tot),
    _["n_valid"]            = static_cast<double>(n_valid),
    _["n_splits_x1"]        = engine_direct ? NA_INTEGER : static_cast<int>(sz1),
    _["n_splits_x2"]        = engine_direct ? NA_INTEGER : static_cast<int>(sz2),
    _["cartesian_bound"]    = engine_direct ? NA_REAL : static_cast<double>(G),
    _["n_occupied"]         = static_cast<double>(n_occupied),
    _["occupancy_ratio"]    = static_cast<double>(n_occupied) / static_cast<double>(n_valid),
    _["engine_used"]        = engine_used,
    _["fallback_triggered"] = fallback_triggered,
    _["n_threads"]          = eff_threads
  );

  return List::create(
    _["pred"]  = scalar_output ? out_scalar : out_multi,
    _["stats"] = stats
  );
}


// Overflow-safe midpoint handling finite and infinite operands
static inline double bivrf_safe_midpoint(double a, double b) noexcept {
  if (std::isinf(a) && !std::isinf(b)) return a;
  if (!std::isinf(a) && std::isinf(b)) return b;
  if ((a <= 0.0 && b >= 0.0) || (a >= 0.0 && b <= 0.0)) {
    return 0.5 * a + 0.5 * b;
  }
  return a + 0.5 * (b - a);
}

// [[Rcpp::export(rng = false)]]
void bivrf_welford_update_cpp(NumericMatrix mean_mat,
                              NumericMatrix m2_mat,
                              NumericMatrix wsum_mat,
                              NumericMatrix p_unique,
                              IntegerVector map_col_1based,
                              double weight,
                              bool committee_mode,
                              double pair_thr,
                              int n_threads = 1,
                              Nullable<NumericMatrix> sc_mat = R_NilValue) {
  int nr = mean_mat.nrow();
  int nc = mean_mat.ncol();
  if (p_unique.nrow() != nr) stop("Row mismatch in `bivrf_welford_update_cpp`.");
  if (wsum_mat.nrow() != nr || wsum_mat.ncol() != nc) {
    stop("`wsum_mat` dimensions must match `mean_mat` in `bivrf_welford_update_cpp`.");
  }
  bool track_var = false;
  if (m2_mat.size() > 0) {
    if (m2_mat.nrow() != nr || m2_mat.ncol() != nc) {
      stop("`m2_mat` must be empty or match `mean_mat` dimensions in `bivrf_welford_update_cpp`.");
    }
    track_var = true;
  }
  bool use_scale = false;
  NumericMatrix sc_m;
  double* psc = nullptr;
  if (track_var && sc_mat.isNotNull()) {
    sc_m = NumericMatrix(sc_mat.get());
    if (sc_m.size() > 0) {
      if (sc_m.nrow() != nr || sc_m.ncol() != nc) {
        stop("`sc_mat` must be empty or match `mean_mat` dimensions in `bivrf_welford_update_cpp`.");
      }
      use_scale = true;
      psc = REAL(sc_m);
    }
  }
  bool use_map = false;
  if (map_col_1based.size() == nc && nc > 0) {
    use_map = true;
    const int* mc_chk = INTEGER(map_col_1based);
    int n_pu = p_unique.ncol();
    for (int j = 0; j < nc; ++j) {
      if (mc_chk[j] == NA_INTEGER || mc_chk[j] < 1 || mc_chk[j] > n_pu) {
        stop("Out-of-range index in `map_col_1based` in `bivrf_welford_update_cpp`.");
      }
    }
  } else if (map_col_1based.size() == 0) {
    if (p_unique.ncol() != nc) {
      stop("`p_unique` column count must match `mean_mat` when `map_col_1based` is empty.");
    }
  } else {
    stop("`map_col_1based` length must be 0 or match `ncol(mean_mat)`.");
  }

  double* pm  = REAL(mean_mat);
  double* pm2 = track_var ? REAL(m2_mat) : nullptr;
  double* pw  = REAL(wsum_mat);
  const double* pu = REAL(p_unique);
  const int* mc = use_map ? INTEGER(map_col_1based) : nullptr;
  if (committee_mode && ISNAN(pair_thr)) {
    stop("`pair_thr` must not be NaN/NA in committee mode.");
  }
  if (!std::isfinite(weight) || weight <= 0.0) return;

#ifdef _OPENMP
  const int nt = std::max(1, n_threads);
#else
  (void)n_threads;
#endif

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1 && nc > 1)
#endif
  for (int j = 0; j < nc; ++j) {
    int src_j = use_map ? (mc[j] - 1) : j;
    const double* src = pu + static_cast<size_t>(src_j) * static_cast<size_t>(nr);
    double* dst_m  = pm  + static_cast<size_t>(j) * static_cast<size_t>(nr);
    double* dst_w  = pw  + static_cast<size_t>(j) * static_cast<size_t>(nr);
    double* dst_m2 = track_var ? (pm2 + static_cast<size_t>(j) * static_cast<size_t>(nr)) : nullptr;
    double* dst_sc = use_scale ? (psc + static_cast<size_t>(j) * static_cast<size_t>(nr)) : nullptr;

    for (int i = 0; i < nr; ++i) {
      double x = src[i];
      if (std::isnan(x)) continue;
      if (committee_mode) x = (x >= pair_thr) ? 1.0 : 0.0;
      long double w_old = static_cast<long double>(dst_w[i]);
      long double w_ld  = static_cast<long double>(weight);
      long double w_new = w_old + w_ld;
      long double m_old = static_cast<long double>(dst_m[i]);
      long double x_ld  = static_cast<long double>(x);
      long double alpha = w_ld / w_new;
      long double m_new = (1.0L - alpha) * m_old + alpha * x_ld;
      if (track_var) {
        if (use_scale) {
          long double ax = std::abs(x_ld);
          long double am = std::abs(m_old);
          long double sc_old = static_cast<long double>(dst_sc[i]);
          long double sc_new = std::max(sc_old, std::max(ax, am));
          if (sc_new > 0.0L) {
            long double m2_scaled = static_cast<long double>(dst_m2[i]);
            if (sc_old > 0.0L && sc_new > sc_old) {
              long double r = sc_old / sc_new;
              m2_scaled *= (r * r);
            }
            m2_scaled += bivrf_moments::scaled_increment(x_ld, m_old, m_new, w_ld, sc_new);
            dst_m2[i] = static_cast<double>(m2_scaled);
            dst_sc[i] = static_cast<double>(sc_new);
          }
        } else {
          long double delta  = x_ld - m_old;
          long double delta2 = x_ld - m_new;
          long double m2_new = static_cast<long double>(dst_m2[i]) + w_ld * delta * delta2;
          dst_m2[i] = static_cast<double>(m2_new);
        }
      }
      dst_m[i] = static_cast<double>(m_new);
      dst_w[i] = static_cast<double>(w_new);
    }
  }
}

// [[Rcpp::export(rng = false)]]
List bivrf_weighted_median_cpp(NumericMatrix vals_by_model,
                               NumericVector weights,
                               bool compute_sd,
                               int n_threads = 1) {
  // vals_by_model: [n_queries x n_models]
  size_t nq = static_cast<size_t>(vals_by_model.nrow());
  int nm = vals_by_model.ncol();
  if (weights.size() != nm) stop("`weights` length must match `ncol(vals_by_model)`.");

  const double* vm = REAL(vals_by_model);
  const double* wv = REAL(weights);

  NumericVector med_out(static_cast<R_xlen_t>(nq), NA_REAL);
  NumericVector sd_out(compute_sd ? static_cast<R_xlen_t>(nq) : 0, NA_REAL);
  if (nq == 0 || nm == 0) {
    return List::create(_["median"] = med_out, _["sd"] = sd_out);
  }
  double* mp = REAL(med_out);
  double* sp = compute_sd ? REAL(sd_out) : nullptr;

  int nt = (n_threads < 1) ? 1 : n_threads;
#ifndef _OPENMP
  nt = 1;
#endif
  const int eff_nt = (nt > 1 && nq > 1)
    ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nt), nq)) : 1;
  if (static_cast<size_t>(eff_nt) > std::numeric_limits<size_t>::max() / static_cast<size_t>(nm)) {
    stop("Weighted median per-thread workspace exceeds supported memory size.");
  }
  std::vector<std::pair<double, double>> all_buf(static_cast<size_t>(eff_nt) * static_cast<size_t>(nm));

#ifdef _OPENMP
#pragma omp parallel num_threads(eff_nt) if(eff_nt > 1)
#endif
  {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    std::pair<double, double>* buf = all_buf.data() + static_cast<size_t>(tid) * static_cast<size_t>(nm);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t qi = 0; qi < static_cast<int64_t>(nq); ++qi) {
      size_t q = static_cast<size_t>(qi);
      size_t len = 0;
      double w_max = 0.0;
      double v_max = 0.0;
      for (int m = 0; m < nm; ++m) {
        double v = vm[static_cast<size_t>(m) * nq + q];
        double w = wv[m];
        if (!std::isnan(v) && std::isfinite(w) && w > 0.0) {
          buf[len++] = std::make_pair(v, w);
          if (w > w_max) w_max = w;
          if (std::isfinite(v)) {
            double av = std::abs(v);
            if (av > v_max) v_max = av;
          }
        }
      }
      if (len == 0 || !(w_max > 0.0)) continue;

      long double wtot = 0.0L;
      for (size_t k = 0; k < len; ++k) {
        wtot += static_cast<long double>(buf[k].second) / static_cast<long double>(w_max);
      }
      if (!(wtot > 0.0L)) continue;

      std::sort(buf, buf + len,
                [](const std::pair<double, double>& a, const std::pair<double, double>& b) {
                  return a.first < b.first;
                });
      long double half = 0.5L * wtot;
      const long double tie_tol = 1e-14L * wtot;
      long double acc = 0.0L;
      double med = buf[len - 1].first;
      for (size_t k = 0; k < len; ++k) {
        acc += static_cast<long double>(buf[k].second) / static_cast<long double>(w_max);
        if (acc >= half - tie_tol) {
          if (std::abs(acc - half) <= tie_tol && k + 1 < len) {
            med = bivrf_safe_midpoint(buf[k].first, buf[k + 1].first);
          } else {
            med = buf[k].first;
          }
          break;
        }
      }
      mp[q] = med;

      if (compute_sd) {
        if (v_max == 0.0) {
          bool all_fin = true;
          for (size_t k = 0; k < len; ++k) {
            if (!std::isfinite(buf[k].first)) { all_fin = false; break; }
          }
          sp[q] = all_fin ? 0.0 : NA_REAL;
        } else {
          // Divide directly by v_max so 64-bit long double platforms (e.g., Apple Silicon)
          // avoid subnormal reciprocals near 1e308 and FMA contraction on constant vectors.
          const long double v_scale = static_cast<long double>(v_max);
          long double wmean_s = 0.0L;
          for (size_t k = 0; k < len; ++k) {
            long double wn = (static_cast<long double>(buf[k].second) / static_cast<long double>(w_max)) / wtot;
            wmean_s += wn * (static_cast<long double>(buf[k].first) / v_scale);
          }
          long double var_s = 0.0L;
          for (size_t k = 0; k < len; ++k) {
            long double wn = (static_cast<long double>(buf[k].second) / static_cast<long double>(w_max)) / wtot;
            long double ds = (static_cast<long double>(buf[k].first) / v_scale) - wmean_s;
            var_s += wn * ds * ds;
          }
          sp[q] = static_cast<double>(std::sqrt(std::max(0.0L, var_s)) * v_scale);
        }
      }
    }
  }

  return List::create(_["median"] = med_out, _["sd"] = sd_out);
}
