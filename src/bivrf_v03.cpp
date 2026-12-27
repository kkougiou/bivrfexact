#include <Rcpp.h>
#include "bivrf_blob.h"
#include "scaled_moments.h"
#include "exact_int128.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

using namespace Rcpp;

// Require optimization (__OPTIMIZE__) for runtime AVX2 bodies so Win64 debug (-O0) builds never
// emit aligned 32-byte %ymm stack spills; optimized builds (-O1/-O2/-O3/-Os) stay in registers with
// explicit unaligned loads/stores and zero aligned %ymm memory instructions.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__aarch64__) && \
    (defined(__GNUC__) || defined(__clang__)) && defined(__OPTIMIZE__)
#define BIVRF_HAS_RUNTIME_SIMD 1
#if defined(__MINGW32__)
#define BIVRF_TARGET_AVX2 __attribute__((target("avx2"), force_align_arg_pointer))
#else
#define BIVRF_TARGET_AVX2 __attribute__((target("avx2")))
#endif
#include <immintrin.h>
#else
#define BIVRF_HAS_RUNTIME_SIMD 0
#define BIVRF_TARGET_AVX2
#endif

namespace bivrf_v03 {

using bivrf_blob::VAR_BIT;
using bivrf_blob::CAT_BIT;
using bivrf_blob::CHILD_MASK;
using bivrf_blob::CompactNode;
static constexpr uint64_t DIRECT_TABLE_MAX = 262144ULL;
static constexpr uint64_t IMOS_MAX_CELLS   = 2097152ULL;
static constexpr size_t   EVAL_BLOCK_SIZE  = 2048ULL;

struct CachedBivForest {
  static constexpr uint64_t XPTR_MAGIC = 0x4249565246303431ULL;
  uint64_t magic = XPTR_MAGIC;
  std::vector<CompactNode> cnodes;
  std::vector<int32_t>     split_bin;
  std::vector<int32_t>     tree_offset;
  std::vector<double>      all_s1;
  std::vector<double>      all_s2;
  int  ntree       = 0;
  int  leaf_mode   = 0;
  int  n_class     = 1;
  int  pos_class_0 = 0;
  bool is_cat1     = false;
  bool is_cat2     = false;
  int  ncat1       = 1;
  int  ncat2       = 1;

  // Numerical stability & lazy cached exact 2D IMOS lookup table (Shapley/explain only)
  bool     imos_safe   = true;
  bool     lut_allowed = false;
  bool     lut_ready   = false;
  uint32_t lut_nb1     = 1;
  uint32_t lut_nb2     = 1;
  std::vector<double>  lut_norm;
  std::vector<int32_t> lut_votes; // populated when leaf_mode == 0 for exact raw integer votes

  // Separate prediction-only unscaled compact-IMOS cache (CL-02: never touches lut_norm / lut_ready!)
  bool exact_lut_ready     = false;
  bool exact_lut_normalise = true;
  std::vector<double> exact_lut_unscaled;

  // Prediction-only fixed-point contract; the legacy Shapley cache is unchanged.
  bool compact_safe = true;
  int compact_exponent = 0;
  size_t compact_stack_size = 1;
};

static inline SEXP bivrf_xptr_tag() {
  return Rf_install("bivrfexact_CachedBivForest");
}

static inline CachedBivForest* get_checked_cf(SEXP xp) {
  if (TYPEOF(xp) != EXTPTRSXP) {
    stop("Invalid cached bivariate forest pointer (expected externalptr).");
  }
  if (R_ExternalPtrTag(xp) != bivrf_xptr_tag()) {
    stop("External pointer tag mismatch: not a valid `bivrfexact` compiled forest.");
  }
  auto* ptr = reinterpret_cast<CachedBivForest*>(R_ExternalPtrAddr(xp));
  if (ptr == nullptr || ptr->magic != CachedBivForest::XPTR_MAGIC) {
    stop("Null or corrupted `bivrfexact` cached forest pointer.");
  }
  return ptr;
}

struct FlatCellMapV3 {
  static constexpr uint64_t EMPTY = std::numeric_limits<uint64_t>::max();
  std::vector<uint64_t> keys;
  std::vector<int32_t>  vals;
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
    mask  = cap - 1;
    count = 0;
  }

  void grow() {
    size_t new_cap  = keys.size() << 1;
    size_t new_mask = new_cap - 1;
    std::vector<uint64_t> nkeys(new_cap, EMPTY);
    std::vector<int32_t>  nvals(new_cap, -1);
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

  inline int32_t find_or_insert(uint64_t key, int32_t next_id, bool& inserted) {
    if ((count + 1) * 2 > keys.size()) grow();
    size_t pos = static_cast<size_t>(hash64(key)) & mask;
    for (;;) {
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

static inline bool cpu_supports_avx2() noexcept {
#if BIVRF_HAS_RUNTIME_SIMD
  static const bool supported = []() {
#if !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return supported;
#else
  return false;
#endif
}

// Proven branchless lower_bound: exact match to std::lower_bound(arr, arr + n, x) - arr
static inline uint32_t lb_branchless(const double* arr, size_t n, double x) noexcept {
  if (n == 0) return 0u;
  const double* base = arr;
  size_t len = n;
  while (len > 1) {
    size_t half = len >> 1;
    base += (base[half - 1] < x) ? half : 0;
    len  -= half;
  }
  return static_cast<uint32_t>((base - arr) + ((*base < x) ? 1 : 0));
}

static inline int ctz64_portable(uint64_t v) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(v);
#else
  int c = 0;
  while ((v & 1ULL) == 0ULL) { v >>= 1; ++c; }
  return c;
#endif
}

// Build exact 2D IMOS rectangle-prefix-sum lookup table for the entire bivariate split grid!
// Exact for cont x cont, cat x cont, cont x cat, and cat x cat:
//   - leaf_mode == 0 (binary votes): exact int64_t arithmetic -> 0.0 ULP bit-exact!
//   - leaf_mode == 1 / 2 (regression / probability): portable IEEE-754 double-double
//     (~106-bit) accumulation -> identical precision across x86-64, ARM64, and MSVC!
static void ensure_imos_lut(CachedBivForest& cf) {
  if (cf.lut_ready || !cf.lut_allowed) return;

  const size_t nb1 = static_cast<size_t>(cf.lut_nb1);
  const size_t nb2 = static_cast<size_t>(cf.lut_nb2);
  const double d_ntree = static_cast<double>(cf.ntree);
  cf.lut_norm.resize(nb1 * nb2);
  if (cf.leaf_mode == 0) cf.lut_votes.resize(nb1 * nb2);

  if (!cf.is_cat1 && !cf.is_cat2) {
    struct BoxFrame { int32_t node, r1, r2, c1, c2; };
    std::vector<BoxFrame> stk;
    stk.reserve(128);
    const size_t str = nb1 + 1;

    if (cf.leaf_mode == 0) {
      std::vector<int64_t> diff((nb2 + 1) * str, 0);
      for (int t = 0; t < cf.ntree; ++t) {
        const int32_t off = cf.tree_offset[t];
        stk.clear();
        stk.push_back({0, 0, static_cast<int32_t>(nb1) - 1, 0, static_cast<int32_t>(nb2) - 1});
        while (!stk.empty()) {
          BoxFrame f = stk.back();
          stk.pop_back();
          const CompactNode& nd = cf.cnodes[static_cast<size_t>(off + f.node)];
          if (nd.left < 0) {
            if (nd.val > 0.5) {
              diff[static_cast<size_t>(f.c1) * str + static_cast<size_t>(f.r1)]         += 1;
              diff[static_cast<size_t>(f.c1) * str + static_cast<size_t>(f.r2 + 1)]     -= 1;
              diff[static_cast<size_t>(f.c2 + 1) * str + static_cast<size_t>(f.r1)]     -= 1;
              diff[static_cast<size_t>(f.c2 + 1) * str + static_cast<size_t>(f.r2 + 1)] += 1;
            }
          } else {
            int32_t lc = nd.left & CHILD_MASK;
            int32_t rc = nd.right;
            int32_t b  = cf.split_bin[static_cast<size_t>(off + f.node)];
            if ((nd.left & VAR_BIT) == 0) {
              int32_t lr2 = std::min(f.r2, b);
              if (f.r1 <= lr2) stk.push_back({lc, f.r1, lr2, f.c1, f.c2});
              int32_t rr1 = std::max(f.r1, b + 1);
              if (rr1 <= f.r2) stk.push_back({rc, rr1, f.r2, f.c1, f.c2});
            } else {
              int32_t lc2 = std::min(f.c2, b);
              if (f.c1 <= lc2) stk.push_back({lc, f.r1, f.r2, f.c1, lc2});
              int32_t rc1 = std::max(f.c1, b + 1);
              if (rc1 <= f.c2) stk.push_back({rc, f.r1, f.r2, rc1, f.c2});
            }
          }
        }
      }
      for (size_t c = 0; c < nb2; ++c) {
        int64_t* row = diff.data() + c * str;
        int64_t acc = 0;
        for (size_t r = 0; r < nb1; ++r) { acc += row[r]; row[r] = acc; }
      }
      for (size_t c = 0; c < nb2; ++c) {
        int64_t* row = diff.data() + c * str;
        double* dst = cf.lut_norm.data() + c * nb1;
        int32_t* vdst = cf.lut_votes.data() + c * nb1;
        if (c == 0) {
          for (size_t r = 0; r < nb1; ++r) {
            vdst[r] = static_cast<int32_t>(row[r]);
            dst[r]  = static_cast<double>(row[r]) / d_ntree;
          }
        } else {
          const int64_t* prev = diff.data() + (c - 1) * str;
          for (size_t r = 0; r < nb1; ++r) {
            row[r] += prev[r];
            vdst[r] = static_cast<int32_t>(row[r]);
            dst[r]  = static_cast<double>(row[r]) / d_ntree;
          }
        }
      }
    } else {
      std::vector<DoubleDouble> diff((nb2 + 1) * str);
      for (int t = 0; t < cf.ntree; ++t) {
        const int32_t off = cf.tree_offset[t];
        stk.clear();
        stk.push_back({0, 0, static_cast<int32_t>(nb1) - 1, 0, static_cast<int32_t>(nb2) - 1});
        while (!stk.empty()) {
          BoxFrame f = stk.back();
          stk.pop_back();
          const CompactNode& nd = cf.cnodes[static_cast<size_t>(off + f.node)];
          if (nd.left < 0) {
            const double v = nd.val;
            if (v != 0.0) {
              diff[static_cast<size_t>(f.c1) * str + static_cast<size_t>(f.r1)]         += v;
              diff[static_cast<size_t>(f.c1) * str + static_cast<size_t>(f.r2 + 1)]     -= v;
              diff[static_cast<size_t>(f.c2 + 1) * str + static_cast<size_t>(f.r1)]     -= v;
              diff[static_cast<size_t>(f.c2 + 1) * str + static_cast<size_t>(f.r2 + 1)] += v;
            }
          } else {
            int32_t lc = nd.left & CHILD_MASK;
            int32_t rc = nd.right;
            int32_t b  = cf.split_bin[static_cast<size_t>(off + f.node)];
            if ((nd.left & VAR_BIT) == 0) {
              int32_t lr2 = std::min(f.r2, b);
              if (f.r1 <= lr2) stk.push_back({lc, f.r1, lr2, f.c1, f.c2});
              int32_t rr1 = std::max(f.r1, b + 1);
              if (rr1 <= f.r2) stk.push_back({rc, rr1, f.r2, f.c1, f.c2});
            } else {
              int32_t lc2 = std::min(f.c2, b);
              if (f.c1 <= lc2) stk.push_back({lc, f.r1, f.r2, f.c1, lc2});
              int32_t rc1 = std::max(f.c1, b + 1);
              if (rc1 <= f.c2) stk.push_back({rc, f.r1, f.r2, rc1, f.c2});
            }
          }
        }
      }
      for (size_t c = 0; c < nb2; ++c) {
        DoubleDouble* row = diff.data() + c * str;
        DoubleDouble acc;
        for (size_t r = 0; r < nb1; ++r) { acc += row[r]; row[r] = acc; }
      }
      for (size_t c = 0; c < nb2; ++c) {
        DoubleDouble* row = diff.data() + c * str;
        double* dst = cf.lut_norm.data() + c * nb1;
        if (c == 0) {
          for (size_t r = 0; r < nb1; ++r) dst[r] = row[r].div_double(d_ntree);
        } else {
          const DoubleDouble* prev = diff.data() + (c - 1) * str;
          for (size_t r = 0; r < nb1; ++r) {
            row[r] += prev[r];
            dst[r] = row[r].div_double(d_ntree);
          }
        }
      }
    }
  } else {
    // At least one categorical axis (ncat <= 53)
    struct CatFrame {
      int32_t node;
      uint64_t m1; int32_t r1, r2;
      uint64_t m2; int32_t c1, c2;
    };
    std::vector<CatFrame> stk;
    stk.reserve(128);
    const uint64_t init_m1 = cf.is_cat1 ? ((cf.ncat1 >= 64) ? ~0ULL : ((1ULL << cf.ncat1) - 1ULL)) : 0ULL;
    const uint64_t init_m2 = cf.is_cat2 ? ((cf.ncat2 >= 64) ? ~0ULL : ((1ULL << cf.ncat2) - 1ULL)) : 0ULL;

    const size_t str_r = cf.is_cat1 ? nb1 : (nb1 + 1);
    const size_t str_c = cf.is_cat2 ? nb2 : (nb2 + 1);
    std::vector<DoubleDouble> diff(str_c * str_r);

    for (int t = 0; t < cf.ntree; ++t) {
      const int32_t off = cf.tree_offset[t];
      stk.clear();
      stk.push_back({0, init_m1, 0, static_cast<int32_t>(nb1) - 1,
                        init_m2, 0, static_cast<int32_t>(nb2) - 1});
      while (!stk.empty()) {
        CatFrame f = stk.back();
        stk.pop_back();
        const CompactNode& nd = cf.cnodes[static_cast<size_t>(off + f.node)];
        if (nd.left < 0) {
          const double v = nd.val;
          if (v == 0.0) continue;
          if (cf.is_cat1 && !cf.is_cat2) {
            uint64_t mm = f.m1;
            while (mm) {
              int b1 = ctz64_portable(mm);
              mm &= (mm - 1ULL);
              diff[static_cast<size_t>(f.c1) * str_r + static_cast<size_t>(b1)]     += v;
              diff[static_cast<size_t>(f.c2 + 1) * str_r + static_cast<size_t>(b1)] -= v;
            }
          } else if (!cf.is_cat1 && cf.is_cat2) {
            uint64_t mm = f.m2;
            while (mm) {
              int b2 = ctz64_portable(mm);
              mm &= (mm - 1ULL);
              diff[static_cast<size_t>(b2) * str_r + static_cast<size_t>(f.r1)]     += v;
              diff[static_cast<size_t>(b2) * str_r + static_cast<size_t>(f.r2 + 1)] -= v;
            }
          } else {
            uint64_t mm2 = f.m2;
            while (mm2) {
              int b2 = ctz64_portable(mm2);
              mm2 &= (mm2 - 1ULL);
              uint64_t mm1 = f.m1;
              while (mm1) {
                int b1 = ctz64_portable(mm1);
                mm1 &= (mm1 - 1ULL);
                diff[static_cast<size_t>(b2) * str_r + static_cast<size_t>(b1)] += v;
              }
            }
          }
        } else {
          int32_t lc = nd.left & CHILD_MASK;
          int32_t rc = nd.right;
          if ((nd.left & VAR_BIT) == 0) {
            if (nd.left & CAT_BIT) {
              uint64_t bm = static_cast<uint64_t>(nd.val);
              uint64_t lm = f.m1 & bm;
              uint64_t rm = f.m1 & (~bm);
              if (lm) stk.push_back({lc, lm, f.r1, f.r2, f.m2, f.c1, f.c2});
              if (rm) stk.push_back({rc, rm, f.r1, f.r2, f.m2, f.c1, f.c2});
            } else {
              int32_t b = cf.split_bin[static_cast<size_t>(off + f.node)];
              int32_t lr2 = std::min(f.r2, b);
              if (f.r1 <= lr2) stk.push_back({lc, f.m1, f.r1, lr2, f.m2, f.c1, f.c2});
              int32_t rr1 = std::max(f.r1, b + 1);
              if (rr1 <= f.r2) stk.push_back({rc, f.m1, rr1, f.r2, f.m2, f.c1, f.c2});
            }
          } else {
            if (nd.left & CAT_BIT) {
              uint64_t bm = static_cast<uint64_t>(nd.val);
              uint64_t lm = f.m2 & bm;
              uint64_t rm = f.m2 & (~bm);
              if (lm) stk.push_back({lc, f.m1, f.r1, f.r2, lm, f.c1, f.c2});
              if (rm) stk.push_back({rc, f.m1, f.r1, f.r2, rm, f.c1, f.c2});
            } else {
              int32_t b = cf.split_bin[static_cast<size_t>(off + f.node)];
              int32_t lc2 = std::min(f.c2, b);
              if (f.c1 <= lc2) stk.push_back({lc, f.m1, f.r1, f.r2, f.m2, f.c1, lc2});
              int32_t rc1 = std::max(f.c1, b + 1);
              if (rc1 <= f.c2) stk.push_back({rc, f.m1, f.r1, f.r2, f.m2, rc1, f.c2});
            }
          }
        }
      }
    }

    if (cf.is_cat1 && !cf.is_cat2) {
      for (size_t c = 0; c < nb2; ++c) {
        DoubleDouble* row = diff.data() + c * str_r;
        double* dst = cf.lut_norm.data() + c * nb1;
        int32_t* vdst = (cf.leaf_mode == 0) ? (cf.lut_votes.data() + c * nb1) : nullptr;
        if (c == 0) {
          for (size_t b1 = 0; b1 < nb1; ++b1) {
            if (vdst) vdst[b1] = static_cast<int32_t>(std::llround(row[b1].to_double()));
            dst[b1] = row[b1].div_double(d_ntree);
          }
        } else {
          const DoubleDouble* prev = diff.data() + (c - 1) * str_r;
          for (size_t b1 = 0; b1 < nb1; ++b1) {
            row[b1] += prev[b1];
            if (vdst) vdst[b1] = static_cast<int32_t>(std::llround(row[b1].to_double()));
            dst[b1] = row[b1].div_double(d_ntree);
          }
        }
      }
    } else if (!cf.is_cat1 && cf.is_cat2) {
      for (size_t b2 = 0; b2 < nb2; ++b2) {
        DoubleDouble* row = diff.data() + b2 * str_r;
        double* dst = cf.lut_norm.data() + b2 * nb1;
        int32_t* vdst = (cf.leaf_mode == 0) ? (cf.lut_votes.data() + b2 * nb1) : nullptr;
        DoubleDouble acc;
        for (size_t r = 0; r < nb1; ++r) {
          acc += row[r];
          if (vdst) vdst[r] = static_cast<int32_t>(std::llround(acc.to_double()));
          dst[r] = acc.div_double(d_ntree);
        }
      }
    } else {
      for (size_t b2 = 0; b2 < nb2; ++b2) {
        const DoubleDouble* row = diff.data() + b2 * str_r;
        double* dst = cf.lut_norm.data() + b2 * nb1;
        int32_t* vdst = (cf.leaf_mode == 0) ? (cf.lut_votes.data() + b2 * nb1) : nullptr;
        for (size_t b1 = 0; b1 < nb1; ++b1) {
          if (vdst) vdst[b1] = static_cast<int32_t>(std::llround(row[b1].to_double()));
          dst[b1] = row[b1].div_double(d_ntree);
        }
      }
    }
  }

  cf.lut_ready = true;
}

static inline bool valid_cat_code(double x, int ncat) noexcept {
  return std::isfinite(x) && x >= 1.0 && x <= static_cast<double>(ncat) && std::floor(x) == x;
}

template <bool HasCat>
static inline int32_t step_node(const CompactNode& nd, int32_t l, double x1, double x2) noexcept {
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
      return go_left ? (l & CHILD_MASK) : nd.right;
    }
  }
  return (xv <= nd.val) ? (l & CHILD_MASK) : nd.right;
}

template <bool HasCat>
static inline int32_t walk_1x(const CompactNode* tree, double x1, double x2) noexcept {
  int32_t k = 0;
  for (;;) {
    const CompactNode& nd = tree[k];
    int32_t l = nd.left;
    if (l < 0) return k;
    k = step_node<HasCat>(nd, l, x1, x2);
  }
}

template <bool HasCat>
static void eval_block_scalar(const CompactNode* nodes,
                              const int32_t* tree_offset,
                              int ntree,
                              const double* px1,
                              const double* px2,
                              size_t start,
                              size_t end,
                              bool norm_votes,
                              double scale,
                              double* out) noexcept {
  std::fill(out + start, out + end, 0.0);
  const size_t n4_end = start + ((end - start) & ~static_cast<size_t>(3));

  for (int t = 0; t < ntree; ++t) {
    const CompactNode* tree = nodes + tree_offset[t];
    for (size_t i = start; i < n4_end; i += 4) {
      const double a0 = px1[i],     a1 = px1[i + 1], a2 = px1[i + 2], a3 = px1[i + 3];
      const double b0 = px2[i],     b1 = px2[i + 1], b2 = px2[i + 2], b3 = px2[i + 3];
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
      out[i]     += tree[k0].val;
      out[i + 1] += tree[k1].val;
      out[i + 2] += tree[k2].val;
      out[i + 3] += tree[k3].val;
    }
    for (size_t i = n4_end; i < end; ++i) {
      int32_t leaf = walk_1x<HasCat>(tree, px1[i], px2[i]);
      out[i] += tree[leaf].val;
    }
  }
  const double d_ntree = static_cast<double>(ntree);
  if (norm_votes) {
    for (size_t i = start; i < end; ++i) out[i] /= d_ntree;
  }
  if (scale != 1.0) {
    for (size_t i = start; i < end; ++i) out[i] *= scale;
  }
}

#if BIVRF_HAS_RUNTIME_SIMD
template <bool HasCat>
BIVRF_TARGET_AVX2
static void eval_block_avx2(const CompactNode* nodes,
                            const int32_t* tree_offset,
                            int ntree,
                            const double* px1,
                            const double* px2,
                            size_t start,
                            size_t end,
                            bool norm_votes,
                            double scale,
                            double* out) noexcept {
  std::fill(out + start, out + end, 0.0);
  const size_t n4_end = start + ((end - start) & ~static_cast<size_t>(3));

  if constexpr (!HasCat) {
    const __m128i v_child_mask = _mm_set1_epi32(CHILD_MASK);
    for (int t = 0; t < ntree; ++t) {
      // Per-tree base pointer guarantees 0 <= k < tlen <= CHILD_MASK < 2^29 -> 2*k < 2^30 (A28).
      const CompactNode* tree = nodes + tree_offset[t];
      const double* val_base = &tree[0].val;
      const long long* lr_base = reinterpret_cast<const long long*>(
        reinterpret_cast<const char*>(tree) + 8);

      for (size_t i = start; i < n4_end; i += 4) {
        const __m256d va = _mm256_loadu_pd(px1 + i);
        const __m256d vb = _mm256_loadu_pd(px2 + i);
        __m128i vk = _mm_setzero_si128();
        for (;;) {
          const __m128i idx2 = _mm_slli_epi32(vk, 1);
          const __m256i v_lr = _mm256_i32gather_epi64(lr_base, idx2, 8);
          const __m256 v_lr_ps = _mm256_castsi256_ps(v_lr);
          const __m128 lo128 = _mm256_castps256_ps128(v_lr_ps);
          const __m128 hi128 = _mm256_extractf128_ps(v_lr_ps, 1);
          const __m128i v_left  = _mm_castps_si128(_mm_shuffle_ps(lo128, hi128, _MM_SHUFFLE(2, 0, 2, 0)));
          if (_mm_movemask_ps(_mm_castsi128_ps(v_left)) == 0xF) break;
          const __m128i v_right = _mm_castps_si128(_mm_shuffle_ps(lo128, hi128, _MM_SHUFFLE(3, 1, 3, 1)));

          const __m128i v_var32 = _mm_slli_epi32(v_left, 1);
          const __m256i v_var64 = _mm256_cvtepi32_epi64(v_var32);
          const __m256d vx = _mm256_blendv_pd(va, vb, _mm256_castsi256_pd(v_var64));
          const __m256d v_thr = _mm256_i32gather_pd(val_base, idx2, 8);
          const __m256d v_cmp64 = _mm256_cmp_pd(vx, v_thr, _CMP_LE_OQ);
          const __m256 cmp_ps = _mm256_castpd_ps(v_cmp64);
          const __m128i v_go_left = _mm_castps_si128(
            _mm_shuffle_ps(_mm256_castps256_ps128(cmp_ps),
                           _mm256_extractf128_ps(cmp_ps, 1),
                           _MM_SHUFFLE(2, 0, 2, 0)));
          const __m128i v_lc = _mm_and_si128(v_left, v_child_mask);
          const __m128i v_next = _mm_castps_si128(
            _mm_blendv_ps(_mm_castsi128_ps(v_right), _mm_castsi128_ps(v_lc), _mm_castsi128_ps(v_go_left)));
          vk = _mm_castps_si128(
            _mm_blendv_ps(_mm_castsi128_ps(v_next), _mm_castsi128_ps(vk), _mm_castsi128_ps(v_left)));
        }
        const __m256d v_leaf = _mm256_i32gather_pd(val_base, _mm_slli_epi32(vk, 1), 8);
        const __m256d v_acc  = _mm256_loadu_pd(out + i);
        _mm256_storeu_pd(out + i, _mm256_add_pd(v_acc, v_leaf));
      }
      for (size_t i = n4_end; i < end; ++i) {
        const int32_t leaf = walk_1x<false>(tree, px1[i], px2[i]);
        out[i] += tree[leaf].val;
      }
    }
  } else {
    for (int t = 0; t < ntree; ++t) {
      const CompactNode* tree = nodes + tree_offset[t];
      for (size_t i = start; i < n4_end; i += 4) {
        const double a0 = px1[i],     a1 = px1[i + 1], a2 = px1[i + 2], a3 = px1[i + 3];
        const double b0 = px2[i],     b1 = px2[i + 1], b2 = px2[i + 2], b3 = px2[i + 3];
        int32_t k0 = 0, k1 = 0, k2 = 0, k3 = 0;
        for (;;) {
          const int32_t l0 = tree[k0].left;
          const int32_t l1 = tree[k1].left;
          const int32_t l2 = tree[k2].left;
          const int32_t l3 = tree[k3].left;
          if ((l0 & l1 & l2 & l3) < 0) break;
          if (l0 >= 0) k0 = step_node<true>(tree[k0], l0, a0, b0);
          if (l1 >= 0) k1 = step_node<true>(tree[k1], l1, a1, b1);
          if (l2 >= 0) k2 = step_node<true>(tree[k2], l2, a2, b2);
          if (l3 >= 0) k3 = step_node<true>(tree[k3], l3, a3, b3);
        }
        out[i]     += tree[k0].val;
        out[i + 1] += tree[k1].val;
        out[i + 2] += tree[k2].val;
        out[i + 3] += tree[k3].val;
      }
      for (size_t i = n4_end; i < end; ++i) {
        const int32_t leaf = walk_1x<true>(tree, px1[i], px2[i]);
        out[i] += tree[leaf].val;
      }
    }
  }

  const double d_ntree = static_cast<double>(ntree);
  if (norm_votes) {
    const __m256d v_nt = _mm256_set1_pd(d_ntree);
    for (size_t i = start; i < n4_end; i += 4) {
      _mm256_storeu_pd(out + i, _mm256_div_pd(_mm256_loadu_pd(out + i), v_nt));
    }
    for (size_t i = n4_end; i < end; ++i) out[i] /= d_ntree;
  }
  if (scale != 1.0) {
    const __m256d v_sc = _mm256_set1_pd(scale);
    for (size_t i = start; i < n4_end; i += 4) {
      _mm256_storeu_pd(out + i, _mm256_mul_pd(_mm256_loadu_pd(out + i), v_sc));
    }
    for (size_t i = n4_end; i < end; ++i) out[i] *= scale;
  }
}

#endif

template <bool HasCat>
static void eval_scalar_4x(const CompactNode* nodes,
                           const int32_t* tree_offset,
                           int ntree,
                           const double* px1,
                           const double* px2,
                           size_t n_pts,
                           bool norm_votes,
                           double scale,
                           int n_threads,
                           bool use_simd,
                           double* out) {
  if (n_pts == 0) return;
  size_t n_blocks = (n_pts + EVAL_BLOCK_SIZE - 1) / EVAL_BLOCK_SIZE;
  int use_threads = (n_threads > 1 && n_blocks > 1) ? n_threads : 1;
#ifndef _OPENMP
  (void)use_threads;
#endif
  const bool run_avx2 = use_simd && cpu_supports_avx2();
#if !BIVRF_HAS_RUNTIME_SIMD
  (void)run_avx2;
#endif

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(use_threads) if(use_threads > 1)
#endif
  for (int64_t b = 0; b < static_cast<int64_t>(n_blocks); ++b) {
    size_t start = static_cast<size_t>(b) * EVAL_BLOCK_SIZE;
    size_t end   = std::min(start + EVAL_BLOCK_SIZE, n_pts);
#if BIVRF_HAS_RUNTIME_SIMD
    if (run_avx2) {
      eval_block_avx2<HasCat>(nodes, tree_offset, ntree, px1, px2, start, end, norm_votes, scale, out);
    } else {
      eval_block_scalar<HasCat>(nodes, tree_offset, ntree, px1, px2, start, end, norm_votes, scale, out);
    }
#else
    eval_block_scalar<HasCat>(nodes, tree_offset, ntree, px1, px2, start, end, norm_votes, scale, out);
#endif
  }
}

struct PairEvalStats {
  size_t n_queries = 0;
  size_t n_valid = 0;
  int n_splits_x1 = 0;
  int n_splits_x2 = 0;
  double cartesian_bound = 0.0;
  size_t n_occupied = 0;
  bool n_occupied_known = true;
  double occupancy_ratio = NA_REAL;
  std::string engine_used = "empty";
  bool fallback_triggered = false;
  size_t imos_bytes_used = 0;
  size_t imos_cold_queries = 0;
  size_t imos_cold_workspace_bytes = 0;

  double imos_peak_workspace_bytes() const {
    return static_cast<double>(imos_bytes_used) + static_cast<double>(imos_cold_workspace_bytes);
  }
};

#include "compact_imos.h"

// Core cached single-model evaluator producing compact (q_cell, u_pred) OR direct u_pred
static bool eval_cached_pair_core(const CachedBivForest& cf,
                                  const double* pX1,
                                  const double* pX2,
                                  size_t tot,
                                  bool norm_votes,
                                  double scale,
                                  const std::string& engine,
                                  double fallback_ratio,
                                  int eff_threads,
                                  bool use_simd,
                                  std::vector<int32_t>& q_cell,
                                  std::vector<double>& u_pred,
                                  PairEvalStats& st,
                                  double imos_mem_mb = 64,
                                  CachedBivForest* cache_dst = nullptr) {
  if (!std::isfinite(fallback_ratio) || fallback_ratio <= 0.0 || fallback_ratio > 1.0) {
    throw std::runtime_error("`fallback_ratio` must be a finite numeric value in (0, 1].");
  }
  st.n_queries = tot;

  if (!std::isfinite(imos_mem_mb) || imos_mem_mb < 0) {
    throw std::runtime_error("`imos_mem_mb` must be a single finite non-negative numeric value.");
  }
  if (engine == "auto" && compact_imos_predict(
        cf, pX1, pX2, tot, norm_votes, scale, imos_mem_mb,
        eff_threads, use_simd, u_pred, st, cache_dst)) return false;

  size_t n_valid = 0;
  double mn1 = std::numeric_limits<double>::infinity();
  double mx1 = -std::numeric_limits<double>::infinity();
  double mn2 = std::numeric_limits<double>::infinity();
  double mx2 = -std::numeric_limits<double>::infinity();

  if (eff_threads > 1 && tot >= 32768) {
#ifdef _OPENMP
#pragma omp parallel num_threads(eff_threads)
#endif
    {
      size_t loc_v = 0;
      double lmn1 = std::numeric_limits<double>::infinity(), lmx1 = -std::numeric_limits<double>::infinity();
      double lmn2 = std::numeric_limits<double>::infinity(), lmx2 = -std::numeric_limits<double>::infinity();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int64_t ii = 0; ii < static_cast<int64_t>(tot); ++ii) {
        double a = pX1[static_cast<size_t>(ii)];
        double b = pX2[static_cast<size_t>(ii)];
        if (!std::isnan(a) && !std::isnan(b) &&
            (!cf.is_cat1 || valid_cat_code(a, cf.ncat1)) &&
            (!cf.is_cat2 || valid_cat_code(b, cf.ncat2))) {
          ++loc_v;
          if (!cf.is_cat1) { if (a < lmn1) lmn1 = a; if (a > lmx1) lmx1 = a; }
          if (!cf.is_cat2) { if (b < lmn2) lmn2 = b; if (b > lmx2) lmx2 = b; }
        }
      }
#ifdef _OPENMP
#pragma omp critical
#endif
      {
        n_valid += loc_v;
        if (lmn1 < mn1) mn1 = lmn1;
        if (lmx1 > mx1) mx1 = lmx1;
        if (lmn2 < mn2) mn2 = lmn2;
        if (lmx2 > mx2) mx2 = lmx2;
      }
    }
  } else {
    for (size_t idx = 0; idx < tot; ++idx) {
      double a = pX1[idx], b = pX2[idx];
      if (!std::isnan(a) && !std::isnan(b) &&
          (!cf.is_cat1 || valid_cat_code(a, cf.ncat1)) &&
          (!cf.is_cat2 || valid_cat_code(b, cf.ncat2))) {
        ++n_valid;
        if (!cf.is_cat1) { if (a < mn1) mn1 = a; if (a > mx1) mx1 = a; }
        if (!cf.is_cat2) { if (b < mn2) mn2 = b; if (b > mx2) mx2 = b; }
      }
    }
  }

  st.n_valid = n_valid;
  if (n_valid == 0) {
    st.engine_used = "empty";
    u_pred.assign(tot, NA_REAL);
    return false;
  }

  const bool has_cat       = cf.is_cat1 || cf.is_cat2;
  const bool engine_auto   = (engine == "auto");
  const bool engine_direct = (engine == "direct");

  auto run_eval_vec = [&](const std::vector<double>& vx1, const std::vector<double>& vx2, std::vector<double>& vo) {
    vo.resize(vx1.size());
    if (has_cat) {
      eval_scalar_4x<true>(cf.cnodes.data(), cf.tree_offset.data(), cf.ntree,
                           vx1.data(), vx2.data(), vx1.size(), norm_votes, scale, eff_threads, use_simd, vo.data());
    } else {
      eval_scalar_4x<false>(cf.cnodes.data(), cf.tree_offset.data(), cf.ntree,
                            vx1.data(), vx2.data(), vx1.size(), norm_votes, scale, eff_threads, use_simd, vo.data());
    }
  };

  const double* ps1 = nullptr; size_t sz1 = 0; uint64_t n_bins1 = 1;
  const double* ps2 = nullptr; size_t sz2 = 0; uint64_t n_bins2 = 1;
  if (!engine_direct) {
    if (!cf.is_cat1) {
      auto lo = std::lower_bound(cf.all_s1.begin(), cf.all_s1.end(), mn1);
      auto hi = std::lower_bound(lo, cf.all_s1.end(), mx1);
      ps1 = (lo < hi) ? &(*lo) : nullptr;
      sz1 = static_cast<size_t>(hi - lo);
      n_bins1 = static_cast<uint64_t>(sz1) + 1ULL;
    } else {
      n_bins1 = static_cast<uint64_t>(std::max(1, cf.ncat1));
    }
    if (!cf.is_cat2) {
      auto lo = std::lower_bound(cf.all_s2.begin(), cf.all_s2.end(), mn2);
      auto hi = std::lower_bound(lo, cf.all_s2.end(), mx2);
      ps2 = (lo < hi) ? &(*lo) : nullptr;
      sz2 = static_cast<size_t>(hi - lo);
      n_bins2 = static_cast<uint64_t>(sz2) + 1ULL;
    } else {
      n_bins2 = static_cast<uint64_t>(std::max(1, cf.ncat2));
    }
  }

  uint64_t G = 0;
  bool g_overflow = false;
  if (!engine_direct) {
    if (n_bins1 > 0 && n_bins2 > (std::numeric_limits<uint64_t>::max() / n_bins1)) {
      g_overflow = true; G = std::numeric_limits<uint64_t>::max();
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

  if (!use_direct) {
    const size_t u_cap = engine_auto
      ? static_cast<size_t>(std::floor(fallback_ratio * static_cast<double>(n_valid)))
      : n_valid;
    const bool can_abort = engine_auto && (g_overflow || G > static_cast<uint64_t>(u_cap));

    std::vector<uint32_t> bin1(tot, std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t> bin2(tot, 0u);
    const bool cat1 = cf.is_cat1, cat2 = cf.is_cat2;
    const int nc1 = cf.ncat1, nc2 = cf.ncat2;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_threads) if(eff_threads > 1 && tot >= 16384)
#endif
    for (int64_t ii = 0; ii < static_cast<int64_t>(tot); ++ii) {
      size_t idx = static_cast<size_t>(ii);
      double a = pX1[idx], b = pX2[idx];
      if (std::isnan(a) || std::isnan(b) || (cat1 && !valid_cat_code(a, nc1)) || (cat2 && !valid_cat_code(b, nc2))) continue;
      bin1[idx] = cat1
        ? static_cast<uint32_t>(static_cast<int>(a) - 1)
        : lb_branchless(ps1, sz1, a);
      bin2[idx] = cat2
        ? static_cast<uint32_t>(static_cast<int>(b) - 1)
        : lb_branchless(ps2, sz2, b);
    }

    q_cell.assign(tot, -1);
    std::vector<double> rep_x1, rep_x2;
    size_t reserve_u = std::min<size_t>(n_valid, (!g_overflow && G < 65536ULL) ? static_cast<size_t>(G) : 65536ULL);
    rep_x1.reserve(reserve_u);
    rep_x2.reserve(reserve_u);
    bool aborted = false;

    if (!g_overflow && G <= DIRECT_TABLE_MAX) {
      st.engine_used = "sparse_direct_idx";
      std::vector<int32_t> cell_map(static_cast<size_t>(G), -1);
      const size_t nb1 = static_cast<size_t>(n_bins1);
      const uint32_t SENT = std::numeric_limits<uint32_t>::max();
      for (size_t idx = 0; idx < tot; ++idx) {
        uint32_t i1 = bin1[idx];
        if (i1 == SENT) continue;
        size_t slot = static_cast<size_t>(bin2[idx]) * nb1 + static_cast<size_t>(i1);
        int32_t cid = cell_map[slot];
        if (cid < 0) {
          if (rep_x1.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error("Occupied cell count exceeds 32-bit index capacity.");
          }
          cid = static_cast<int32_t>(rep_x1.size());
          if (can_abort && static_cast<size_t>(cid) >= u_cap) { aborted = true; break; }
          cell_map[slot] = cid;
          rep_x1.push_back(pX1[idx]);
          rep_x2.push_back(pX2[idx]);
        }
        q_cell[idx] = cid;
      }
    } else {
      st.engine_used = "sparse_hash";
      FlatCellMapV3 cmap;
      cmap.init(std::min<size_t>(n_valid, 8192ULL));
      const uint32_t SENT = std::numeric_limits<uint32_t>::max();
      for (size_t idx = 0; idx < tot; ++idx) {
        uint32_t i1 = bin1[idx];
        if (i1 == SENT) continue;
        uint64_t key = (static_cast<uint64_t>(i1) << 32) | static_cast<uint64_t>(bin2[idx]);
        bool inserted = false;
        if (rep_x1.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
          throw std::runtime_error("Occupied cell count exceeds 32-bit index capacity.");
        }
        int32_t next_id = static_cast<int32_t>(rep_x1.size());
        int32_t cid = cmap.find_or_insert(key, next_id, inserted);
        if (inserted) {
          if (can_abort && static_cast<size_t>(cid) >= u_cap) { aborted = true; break; }
          rep_x1.push_back(pX1[idx]);
          rep_x2.push_back(pX2[idx]);
        }
        q_cell[idx] = cid;
      }
    }

    if (aborted) {
      use_direct = true;
      fallback_triggered = true;
    } else {
      run_eval_vec(rep_x1, rep_x2, u_pred);
      st.n_splits_x1        = static_cast<int>(sz1);
      st.n_splits_x2        = static_cast<int>(sz2);
      st.cartesian_bound    = static_cast<double>(G);
      st.n_occupied         = rep_x1.size();
      st.occupancy_ratio    = static_cast<double>(st.n_occupied) / static_cast<double>(n_valid);
      st.fallback_triggered = false;
      return true;
    }
  }

  st.engine_used = "direct_t_outer";
  std::vector<size_t> valid_idx;
  std::vector<double> vx1, vx2;
  valid_idx.reserve(n_valid); vx1.reserve(n_valid); vx2.reserve(n_valid);
  for (size_t idx = 0; idx < tot; ++idx) {
    double a = pX1[idx], b = pX2[idx];
    if (!std::isnan(a) && !std::isnan(b) &&
        (!cf.is_cat1 || valid_cat_code(a, cf.ncat1)) &&
        (!cf.is_cat2 || valid_cat_code(b, cf.ncat2))) {
      valid_idx.push_back(idx); vx1.push_back(a); vx2.push_back(b);
    }
  }
  std::vector<double> v_pred;
  run_eval_vec(vx1, vx2, v_pred);
  u_pred.assign(tot, NA_REAL);
  for (size_t j = 0; j < n_valid; ++j) u_pred[valid_idx[j]] = v_pred[j];

  st.n_splits_x1        = engine_direct ? NA_INTEGER : static_cast<int>(sz1);
  st.n_splits_x2        = engine_direct ? NA_INTEGER : static_cast<int>(sz2);
  st.cartesian_bound    = engine_direct ? NA_REAL : static_cast<double>(G);
  st.n_occupied         = n_valid;
  st.occupancy_ratio    = 1.0;
  st.fallback_triggered = fallback_triggered;
  return false;
}

// Pure-C++17 forest finalizer, legacy builder, and portable compact_blob unpacker
// (Zero R API calls -> safe for parallel OpenMP batch hydration per CL-20).
static void finalize_forest_guards(CachedBivForest& cf,
                                   double max_leaf_abs,
                                   double min_pos_leaf_abs,
                                   const DoubleDouble& sum_leaf_abs,
                                   uint64_t total_leaves,
                                   bool has_nonfinite_leaf,
                                   bool probability_outside_unit_interval) noexcept {
  const uint64_t nb1 = cf.is_cat1 ? static_cast<uint64_t>(std::max(1, cf.ncat1)) : (cf.all_s1.size() + 1ULL);
  const uint64_t nb2 = cf.is_cat2 ? static_cast<uint64_t>(std::max(1, cf.ncat2)) : (cf.all_s2.size() + 1ULL);

  bool imos_safe = true;
  if (cf.leaf_mode != 0) {
    const double sum_abs_d = sum_leaf_abs.to_double();
    if (has_nonfinite_leaf) {
      imos_safe = false;
    } else if (sum_abs_d > 0.0) {
      const double u_dd = std::ldexp(1.0, -106);
      const double n_steps = 4.0 * static_cast<double>(total_leaves) +
                             static_cast<double>(nb1 + nb2) + 8.0;
      const double nu = n_steps * u_dd;
      if (nu >= 0.5) {
        imos_safe = false;
      } else {
        const double gamma_n = nu / (1.0 - nu);
        const double err_mean = 4.0 * gamma_n * (sum_abs_d / static_cast<double>(std::max(1, cf.ntree)));
        const double rel_cap = (std::isfinite(min_pos_leaf_abs) && min_pos_leaf_abs > 0.0)
          ? (1e-13 * min_pos_leaf_abs) : 1e-13;
        if (!std::isfinite(err_mean) || err_mean > 1e-13 || err_mean > rel_cap) {
          imos_safe = false;
        }
      }
    }
  }
  cf.imos_safe = imos_safe;

  cf.compact_safe = !has_nonfinite_leaf && !probability_outside_unit_interval;
  cf.compact_exponent = 0;
  if ((cf.leaf_mode == 1 || cf.leaf_mode == 2) && max_leaf_abs > 0.0) {
    cf.compact_safe = cf.compact_safe &&
      std::isfinite(min_pos_leaf_abs) && min_pos_leaf_abs > 0.0 &&
      max_leaf_abs <= std::ldexp(min_pos_leaf_abs, 40);
    if (cf.compact_safe) {
      int smallest_exponent = 0;
      std::frexp(min_pos_leaf_abs, &smallest_exponent);
      cf.compact_exponent = 53 - smallest_exponent;
      int largest_exponent = 0;
      std::frexp(max_leaf_abs, &largest_exponent);
      int leaf_count_bits = 0;
      for (uint64_t leaves = total_leaves; leaves; leaves >>= 1) ++leaf_count_bits;
      cf.compact_safe = cf.compact_safe &&
        largest_exponent + cf.compact_exponent + leaf_count_bits + 2 < 127;
    }
  }

  const bool cat_ok = (!cf.is_cat1 || cf.ncat1 <= 53) && (!cf.is_cat2 || cf.ncat2 <= 53);
  cf.lut_nb1 = static_cast<uint32_t>(nb1);
  cf.lut_nb2 = static_cast<uint32_t>(nb2);
  cf.lut_allowed = imos_safe && cat_ok && (nb1 > 0ULL) && (nb2 <= IMOS_MAX_CELLS / nb1);
}

static std::unique_ptr<CachedBivForest> build_forest_from_legacy_raw(
    const int32_t* toff, size_t toff_len,
    const int32_t* nv, const int32_t* nl, const int32_t* nr,
    const double* ns, size_t total_nodes,
    const double* lv, size_t lv_len,
    const double* lp, size_t lp_len,
    bool is_cat1, bool is_cat2, int ncat1, int ncat2,
    int leaf_mode, int n_class, int pos_class_0) {
  if (toff_len < 2) throw std::runtime_error("`tree_offset` must have length >= 2.");
  const int ntree = static_cast<int>(toff_len - 1);
  if (total_nodes == 0) throw std::runtime_error("Compiled forest has zero nodes.");
  if (leaf_mode < 0 || leaf_mode > 2) throw std::runtime_error("Invalid `leaf_mode`; expected 0, 1, or 2.");
  if (leaf_mode == 1 && lv_len != total_nodes) {
    throw std::runtime_error("`leaf_val` length must match total node count for regression forest.");
  }
  if (leaf_mode != 1 && (n_class < 1 || pos_class_0 < 0 || pos_class_0 >= n_class)) {
    throw std::runtime_error("Invalid `n_class` or `pos_class_0` in compiled forest.");
  }
  if ((is_cat1 && (ncat1 < 1 || ncat1 > 53)) || (is_cat2 && (ncat2 < 1 || ncat2 > 53))) {
    throw std::runtime_error("Categorical `ncat` must be in 1..53.");
  }
  if (toff[0] != 0) throw std::runtime_error("`tree_offset[1]` must be 0.");
  for (int t = 0; t < ntree; ++t) {
    if (toff[t] < 0 || toff[t + 1] <= toff[t] || static_cast<size_t>(toff[t + 1]) > total_nodes) {
      throw std::runtime_error("Invalid non-monotonic or out-of-range `tree_offset` in compiled forest.");
    }
  }
  if (static_cast<size_t>(toff[ntree]) != total_nodes) {
    throw std::runtime_error("`tree_offset[ntree + 1]` must equal total node count.");
  }

  std::unique_ptr<CachedBivForest> cf(new CachedBivForest());
  cf->ntree       = ntree;
  cf->leaf_mode   = leaf_mode;
  cf->n_class     = n_class;
  cf->pos_class_0 = pos_class_0;
  cf->is_cat1     = is_cat1;
  cf->is_cat2     = is_cat2;
  cf->ncat1       = ncat1;
  cf->ncat2       = ncat2;

  cf->tree_offset.assign(toff, toff + toff_len);
  cf->cnodes.resize(total_nodes);
  cf->split_bin.assign(total_nodes, -1);

  if (!is_cat1) cf->all_s1.reserve(512);
  if (!is_cat2) cf->all_s2.reserve(512);

  double max_leaf_abs = 0.0;
  double min_pos_leaf_abs = std::numeric_limits<double>::infinity();
  DoubleDouble sum_leaf_abs;
  uint64_t total_leaves = 0ULL;
  bool has_nonfinite_leaf = false;
  bool probability_outside_unit_interval = false;

  std::vector<uint8_t> visit_state;
  std::vector<std::pair<int32_t, uint8_t>> dfs_stk;

  for (int t = 0; t < ntree; ++t) {
    const int32_t off = toff[t];
    const int32_t tlen = toff[t + 1] - off;
    cf->compact_stack_size = std::max(cf->compact_stack_size, static_cast<size_t>(tlen) + 1);
    if (tlen > CHILD_MASK) throw std::runtime_error("Tree node count exceeds compact child index limit.");

    for (int32_t k = 0; k < tlen; ++k) {
      const size_t i = static_cast<size_t>(off + k);
      CompactNode& nd = cf->cnodes[i];
      const int32_t v = nv[i];
      if (v < 0) {
        nd.left = -1;
        if (leaf_mode == 0) {
          const int32_t cls = nr[i];
          if (cls < 0 || cls >= n_class) throw std::runtime_error("Out-of-range leaf class index in compiled forest.");
          nd.right = cls;
          nd.val   = (cls == pos_class_0) ? 1.0 : 0.0;
        } else if (leaf_mode == 1) {
          nd.right = 0;
          nd.val   = lv[i];
        } else {
          const int32_t lid = nl[i];
          if (lid < 0) throw std::runtime_error("Negative probability leaf index in compiled forest.");
          const size_t lp_idx = static_cast<size_t>(lid) * static_cast<size_t>(n_class) + static_cast<size_t>(pos_class_0);
          if (lp_idx >= lp_len) throw std::runtime_error("Out-of-range probability leaf index in compiled forest.");
          nd.right = lid;
          nd.val   = lp[lp_idx];
        }
        if (leaf_mode != 0) {
          if (leaf_mode == 2 && (nd.val < 0 || nd.val > 1)) probability_outside_unit_interval = true;
          ++total_leaves;
          if (!std::isfinite(nd.val)) {
            has_nonfinite_leaf = true;
          } else {
            const double av = std::abs(nd.val);
            sum_leaf_abs += av;
            if (av > max_leaf_abs) max_leaf_abs = av;
            if (av > 0.0 && av < min_pos_leaf_abs) min_pos_leaf_abs = av;
          }
        }
      } else {
        if (v != 0 && v != 1) throw std::runtime_error("Invalid split variable index (expected 0 or 1) in bivariate forest.");
        const int32_t lc = nl[i];
        const int32_t rc = nr[i];
        if (lc < 0 || lc >= tlen || rc < 0 || rc >= tlen) {
          throw std::runtime_error("Out-of-tree child index while building cached bivariate forest.");
        }
        const bool is_c = (v == 0) ? is_cat1 : is_cat2;
        if (!is_c && std::isnan(ns[i])) throw std::runtime_error("NaN split threshold in compiled forest.");
        if (is_c && (!std::isfinite(ns[i]) || ns[i] < 0.0 || ns[i] >= 9007199254740992.0)) {
          throw std::runtime_error("Invalid categorical split bitmask in compiled forest.");
        }
        nd.left  = (v ? VAR_BIT : 0) | (is_c ? CAT_BIT : 0) | lc;
        nd.right = rc;
        nd.val   = ns[i];
        if (v == 0 && !is_cat1) cf->all_s1.push_back(ns[i]);
        if (v == 1 && !is_cat2) cf->all_s2.push_back(ns[i]);
      }
    }
    bivrf_blob::verify_tree_acyclicity(cf->cnodes.data(), off, tlen, visit_state, dfs_stk);
  }

  if (!is_cat1 && !cf->all_s1.empty()) {
    std::sort(cf->all_s1.begin(), cf->all_s1.end());
    cf->all_s1.erase(std::unique(cf->all_s1.begin(), cf->all_s1.end()), cf->all_s1.end());
  }
  if (!is_cat2 && !cf->all_s2.empty()) {
    std::sort(cf->all_s2.begin(), cf->all_s2.end());
    cf->all_s2.erase(std::unique(cf->all_s2.begin(), cf->all_s2.end()), cf->all_s2.end());
  }

  for (size_t i = 0; i < total_nodes; ++i) {
    const int32_t v = nv[i];
    if (v == 0 && !is_cat1) {
      cf->split_bin[i] = static_cast<int32_t>(
        std::lower_bound(cf->all_s1.begin(), cf->all_s1.end(), ns[i]) - cf->all_s1.begin());
    } else if (v == 1 && !is_cat2) {
      cf->split_bin[i] = static_cast<int32_t>(
        std::lower_bound(cf->all_s2.begin(), cf->all_s2.end(), ns[i]) - cf->all_s2.begin());
    }
  }

  finalize_forest_guards(*cf, max_leaf_abs, min_pos_leaf_abs, sum_leaf_abs,
                         total_leaves, has_nonfinite_leaf, probability_outside_unit_interval);
  return cf;
}

static std::unique_ptr<CachedBivForest> unpack_forest_from_blob_raw(
    const unsigned char* raw, uint64_t blob_len, int pos_class_0) {
  const bivrf_blob::BlobHeader h = bivrf_blob::parse_and_validate_header(raw, blob_len);
  const int leaf_mode = h.leaf_mode;
  const int n_class = h.n_class;
  if (leaf_mode != 1 && (pos_class_0 < 0 || pos_class_0 >= n_class)) {
    throw std::runtime_error("Invalid `pos_class_0` while unpacking `compact_blob`.");
  }
  const size_t total_nodes = static_cast<size_t>(h.total_nodes);
  const int ntree = h.ntree;
  const bool is_cat1 = h.is_cat1();
  const bool is_cat2 = h.is_cat2();

  std::unique_ptr<CachedBivForest> cf(new CachedBivForest());
  cf->ntree       = ntree;
  cf->leaf_mode   = leaf_mode;
  cf->n_class     = n_class;
  cf->pos_class_0 = (leaf_mode == 1) ? 0 : pos_class_0;
  cf->is_cat1     = is_cat1;
  cf->is_cat2     = is_cat2;
  cf->ncat1       = h.ncat1;
  cf->ncat2       = h.ncat2;

  // Unpack into properly aligned owned C++ heap buffers via std::memcpy (zero reinterpret_cast!).
  cf->cnodes.resize(total_nodes);
  cf->split_bin.resize(total_nodes);
  cf->tree_offset.resize(static_cast<size_t>(ntree) + 1u);
  cf->all_s1.resize(static_cast<size_t>(h.n_s1));
  cf->all_s2.resize(static_cast<size_t>(h.n_s2));

  bivrf_blob::read_le_nodes_array(cf->cnodes.data(), raw + h.off_cnodes, total_nodes);
  bivrf_blob::read_le_i32_array(cf->split_bin.data(), raw + h.off_split_bin, total_nodes);
  bivrf_blob::read_le_i32_array(cf->tree_offset.data(), raw + h.off_tree_offset, cf->tree_offset.size());
  bivrf_blob::read_le_f64_array(cf->all_s1.data(), raw + h.off_all_s1, cf->all_s1.size());
  bivrf_blob::read_le_f64_array(cf->all_s2.data(), raw + h.off_all_s2, cf->all_s2.size());

  if (cf->tree_offset[0] != 0 || static_cast<size_t>(cf->tree_offset[static_cast<size_t>(ntree)]) != total_nodes) {
    throw std::runtime_error("Invalid `tree_offset` bounds in `compact_blob`.");
  }
  for (size_t i = 0; i < cf->all_s1.size(); ++i) {
    if (std::isnan(cf->all_s1[i]) || (i > 0 && !(cf->all_s1[i] > cf->all_s1[i - 1]))) {
      throw std::runtime_error("Non-monotonic or NaN split vector `all_s1` in `compact_blob`.");
    }
  }
  for (size_t i = 0; i < cf->all_s2.size(); ++i) {
    if (std::isnan(cf->all_s2[i]) || (i > 0 && !(cf->all_s2[i] > cf->all_s2[i - 1]))) {
      throw std::runtime_error("Non-monotonic or NaN split vector `all_s2` in `compact_blob`.");
    }
  }

  const unsigned char* lp_raw = raw + h.off_leaf_probs;
  const size_t lp_count = static_cast<size_t>(h.n_leaf_probs);
  const size_t nc_sz = static_cast<size_t>(n_class);
  const size_t pos_sz = static_cast<size_t>(cf->pos_class_0);

  double max_leaf_abs = 0.0;
  double min_pos_leaf_abs = std::numeric_limits<double>::infinity();
  DoubleDouble sum_leaf_abs;
  uint64_t total_leaves = 0ULL;
  bool has_nonfinite_leaf = false;
  bool probability_outside_unit_interval = false;

  std::vector<uint8_t> visit_state;
  std::vector<std::pair<int32_t, uint8_t>> dfs_stk;

  for (int t = 0; t < ntree; ++t) {
    const int32_t off = cf->tree_offset[static_cast<size_t>(t)];
    const int32_t tlen = cf->tree_offset[static_cast<size_t>(t + 1)] - off;
    if (off < 0 || tlen <= 0 || tlen > CHILD_MASK || static_cast<size_t>(off + tlen) > total_nodes) {
      throw std::runtime_error("Invalid tree bounds in `compact_blob`.");
    }
    cf->compact_stack_size = std::max(cf->compact_stack_size, static_cast<size_t>(tlen) + 1u);

    for (int32_t k = 0; k < tlen; ++k) {
      const size_t i = static_cast<size_t>(off + k);
      CompactNode& nd = cf->cnodes[i];
      if (nd.left < 0) {
        if (nd.left != -1) throw std::runtime_error("Invalid leaf marker in `compact_blob`.");
        if (leaf_mode == 0) {
          if (nd.right < 0 || nd.right >= n_class) {
            throw std::runtime_error("Out-of-range leaf class index in `compact_blob`.");
          }
          nd.val = (nd.right == cf->pos_class_0) ? 1.0 : 0.0;
        } else if (leaf_mode == 2) {
          if (nd.right < 0 || static_cast<size_t>(nd.right) >= lp_count / nc_sz ||
              (static_cast<size_t>(nd.right) + 1u) * nc_sz > lp_count) {
            throw std::runtime_error("Out-of-range probability leaf index in `compact_blob`.");
          }
          const size_t lp_idx = static_cast<size_t>(nd.right) * nc_sz + pos_sz;
          nd.val = bivrf_blob::read_le_f64(lp_raw + lp_idx * 8u);
        }
        if (leaf_mode != 0) {
          if (leaf_mode == 2 && (nd.val < 0.0 || nd.val > 1.0)) probability_outside_unit_interval = true;
          ++total_leaves;
          if (!std::isfinite(nd.val)) {
            has_nonfinite_leaf = true;
          } else {
            const double av = std::abs(nd.val);
            sum_leaf_abs += av;
            if (av > max_leaf_abs) max_leaf_abs = av;
            if (av > 0.0 && av < min_pos_leaf_abs) min_pos_leaf_abs = av;
          }
        }
      } else {
        const int32_t lc = nd.left & CHILD_MASK;
        const int32_t rc = nd.right;
        if (lc < 0 || lc >= tlen || rc < 0 || rc >= tlen) {
          throw std::runtime_error("Out-of-tree child index in `compact_blob`.");
        }
        const bool second = (nd.left & VAR_BIT) != 0;
        const bool is_c = (nd.left & CAT_BIT) != 0;
        const bool exp_c = second ? is_cat2 : is_cat1;
        if (is_c != exp_c) throw std::runtime_error("Mismatched categorical flag in `compact_blob`.");
        if (!is_c) {
          if (std::isnan(nd.val)) throw std::runtime_error("NaN split threshold in `compact_blob`.");
          const int32_t sb = cf->split_bin[i];
          const auto& svec = second ? cf->all_s2 : cf->all_s1;
          if (sb < 0 || static_cast<size_t>(sb) >= svec.size() || svec[static_cast<size_t>(sb)] != nd.val) {
            throw std::runtime_error("Inconsistent `split_bin` index in `compact_blob`.");
          }
        } else {
          if (!std::isfinite(nd.val) || nd.val < 0.0 || nd.val >= 9007199254740992.0) {
            throw std::runtime_error("Invalid categorical bitmask in `compact_blob`.");
          }
        }
      }
    }
    bivrf_blob::verify_tree_acyclicity(cf->cnodes.data(), off, tlen, visit_state, dfs_stk);
  }

  finalize_forest_guards(*cf, max_leaf_abs, min_pos_leaf_abs, sum_leaf_abs,
                         total_leaves, has_nonfinite_leaf, probability_outside_unit_interval);
  return cf;
}

// Allocate values and names together. Appending by name can leave a borrowed
// names attribute live across an allocation in Rcpp's list growth path.
class NamedResult {
  List values;
  CharacterVector names;
  R_xlen_t next = 0;

public:
  explicit NamedResult(int count) : values(count), names(count) {}

  template <typename T>
  void add(const char* name, const T& value) {
    if (next >= values.size()) stop("Unexpected result field '%s'.", name);
    values[next] = value;
    names[next] = name;
    ++next;
  }

  List finish() {
    if (next != values.size()) stop("Missing result field.");
    values.attr("names") = names;
    return values;
  }
};

} // namespace bivrf_v03

// [[Rcpp::export(rng = false)]]
LogicalVector bivrf_simd_info_cpp() {
  bool has_omp = false;
#ifdef _OPENMP
  has_omp = true;
#endif
  bool a = false, f = false, p = false, b = false;
#if BIVRF_HAS_RUNTIME_SIMD
#if !defined(__clang__)
  __builtin_cpu_init();
#endif
  a = __builtin_cpu_supports("avx2") != 0;
  f = __builtin_cpu_supports("fma") != 0;
  p = __builtin_cpu_supports("popcnt") != 0;
  b = __builtin_cpu_supports("bmi2") != 0;
#endif
  return LogicalVector::create(
    _["openmp"]        = has_omp,
    _["avx2"]          = a,
    _["fma"]           = f,
    _["popcnt"]        = p,
    _["bmi2"]          = b,
    _["simd_dispatch"] = bivrf_v03::cpu_supports_avx2()
  );
}

// [[Rcpp::export(rng = false)]]
RawVector pack_biv_blob_cpp(IntegerVector tree_offset,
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
                            int n_class) {
  const size_t total_nodes = static_cast<size_t>(node_var.size());
  if (static_cast<size_t>(node_left.size()) != total_nodes ||
      static_cast<size_t>(node_right.size()) != total_nodes ||
      static_cast<size_t>(node_split.size()) != total_nodes) {
    stop("Compiled forest node arrays have mismatched lengths.");
  }
  const int eff_n_class = (leaf_mode == 1) ? 1 : n_class;
  std::unique_ptr<bivrf_v03::CachedBivForest> cf;
  try {
    cf = bivrf_v03::build_forest_from_legacy_raw(
      INTEGER(tree_offset), static_cast<size_t>(tree_offset.size()),
      INTEGER(node_var), INTEGER(node_left), INTEGER(node_right),
      REAL(node_split), total_nodes,
      REAL(leaf_val), static_cast<size_t>(leaf_val.size()),
      REAL(leaf_probs), static_cast<size_t>(leaf_probs.size()),
      is_cat1, is_cat2, ncat1, ncat2, leaf_mode, eff_n_class, 0);
  } catch (const std::exception& e) {
    stop(e.what());
  }

  // Keep compact_blob class-selection independent: zero out leaf val for modes 0 and 2,
  // while storing ALL n_class leaf probabilities verbatim in the leaf_probs section (A03/CL-03).
  if (leaf_mode == 0 || leaf_mode == 2) {
    for (auto& nd : cf->cnodes) {
      if (nd.left < 0) nd.val = 0.0;
    }
  }

  const size_t n_lp = (leaf_mode == 2) ? static_cast<size_t>(leaf_probs.size()) : 0u;
  if (leaf_mode == 2 && eff_n_class > 0 && (n_lp % static_cast<size_t>(eff_n_class)) != 0u) {
    stop("`leaf_probs` length must be divisible by `n_class`.");
  }
  if (n_lp > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      cf->all_s1.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      cf->all_s2.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    stop("Forest section exceeds 32-bit count limit.");
  }

  bivrf_blob::BlobHeader h;
  h.version          = bivrf_blob::FORMAT_VERSION;
  h.endian_tag       = bivrf_blob::ENDIAN_TAG;
  h.prefix_bytes     = static_cast<uint32_t>(bivrf_blob::PREFIX_BYTES);
  h.flags            = (is_cat1 ? bivrf_blob::FLAG_CAT1 : 0u) |
                       (is_cat2 ? bivrf_blob::FLAG_CAT2 : 0u);
  h.ntree            = cf->ntree;
  h.total_nodes      = static_cast<int32_t>(total_nodes);
  h.leaf_mode        = leaf_mode;
  h.n_class          = eff_n_class;
  h.ncat1            = ncat1;
  h.ncat2            = ncat2;
  h.n_s1             = static_cast<int32_t>(cf->all_s1.size());
  h.n_s2             = static_cast<int32_t>(cf->all_s2.size());
  h.n_leaf_probs     = static_cast<int32_t>(n_lp);
  h.node_record_size = bivrf_blob::NODE_WIRE_BYTES;
  h.reserved         = 0ULL;

  uint64_t cur = bivrf_blob::PREFIX_BYTES;
  uint64_t sz = 0ULL;
  auto place = [&](uint64_t count, uint64_t elem_sz, uint64_t& off_out) {
    off_out = bivrf_blob::align8(cur);
    if (!bivrf_blob::checked_mul_u64(count, elem_sz, sz) ||
        !bivrf_blob::checked_add_u64(off_out, sz, cur)) {
      stop("`compact_blob` byte size overflow.");
    }
  };
  place(total_nodes, bivrf_blob::NODE_WIRE_BYTES, h.off_cnodes);
  place(total_nodes, 4ULL, h.off_split_bin);
  place(static_cast<uint64_t>(cf->ntree) + 1ULL, 4ULL, h.off_tree_offset);
  place(cf->all_s1.size(), 8ULL, h.off_all_s1);
  place(cf->all_s2.size(), 8ULL, h.off_all_s2);
  place(n_lp, 8ULL, h.off_leaf_probs);
  h.total_bytes = bivrf_blob::align8(cur);
  if (h.total_bytes > static_cast<uint64_t>(R_XLEN_T_MAX)) {
    stop("`compact_blob` exceeds R raw vector length limit.");
  }

  RawVector blob(static_cast<R_xlen_t>(h.total_bytes));
  unsigned char* dst = reinterpret_cast<unsigned char*>(RAW(blob));
  std::memset(dst, 0, static_cast<size_t>(h.total_bytes));
  bivrf_blob::write_header(dst, h);
  bivrf_blob::write_le_nodes_array(dst + h.off_cnodes, cf->cnodes.data(), total_nodes);
  bivrf_blob::write_le_i32_array(dst + h.off_split_bin, cf->split_bin.data(), total_nodes);
  bivrf_blob::write_le_i32_array(dst + h.off_tree_offset, cf->tree_offset.data(), cf->tree_offset.size());
  bivrf_blob::write_le_f64_array(dst + h.off_all_s1, cf->all_s1.data(), cf->all_s1.size());
  bivrf_blob::write_le_f64_array(dst + h.off_all_s2, cf->all_s2.data(), cf->all_s2.size());
  if (n_lp > 0u) {
    bivrf_blob::write_le_f64_array(dst + h.off_leaf_probs, REAL(leaf_probs), n_lp);
  }
  return blob;
}

// [[Rcpp::export(rng = false)]]
bool validate_biv_blob_header_cpp(SEXP blob) {
  if (TYPEOF(blob) != RAWSXP) stop("`compact_blob` must be a raw vector.");
  const unsigned char* raw = reinterpret_cast<const unsigned char*>(RAW_RO(blob));
  const uint64_t blob_len = static_cast<uint64_t>(XLENGTH(blob));
  try {
    (void)bivrf_blob::parse_and_validate_header(raw, blob_len);
  } catch (const std::exception& e) {
    stop(e.what());
  }
  return true;
}

// [[Rcpp::export(rng = false)]]
SEXP build_biv_xptr_from_blob_cpp(SEXP blob, int pos_class_0) {
  if (TYPEOF(blob) != RAWSXP) stop("`compact_blob` must be a raw vector.");
  const unsigned char* raw = reinterpret_cast<const unsigned char*>(RAW_RO(blob));
  const uint64_t blob_len = static_cast<uint64_t>(XLENGTH(blob));
  std::unique_ptr<bivrf_v03::CachedBivForest> cf;
  try {
    cf = bivrf_v03::unpack_forest_from_blob_raw(raw, blob_len, pos_class_0);
  } catch (const std::exception& e) {
    stop(e.what());
  }
  // Anchor backing blob in R_ExternalPtrProtected for GC lifetime & identity verification (CL-16/A02).
  return XPtr<bivrf_v03::CachedBivForest>(cf.release(), true, bivrf_v03::bivrf_xptr_tag(), blob);
}

// [[Rcpp::export(rng = false)]]
SEXP build_biv_xptr_cpp(IntegerVector tree_offset,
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
                        int pos_class_0) {
  const size_t total_nodes = static_cast<size_t>(node_var.size());
  if (static_cast<size_t>(node_left.size()) != total_nodes ||
      static_cast<size_t>(node_right.size()) != total_nodes ||
      static_cast<size_t>(node_split.size()) != total_nodes) {
    stop("Compiled forest node arrays have mismatched lengths.");
  }
  std::unique_ptr<bivrf_v03::CachedBivForest> cf;
  try {
    cf = bivrf_v03::build_forest_from_legacy_raw(
      INTEGER(tree_offset), static_cast<size_t>(tree_offset.size()),
      INTEGER(node_var), INTEGER(node_left), INTEGER(node_right),
      REAL(node_split), total_nodes,
      REAL(leaf_val), static_cast<size_t>(leaf_val.size()),
      REAL(leaf_probs), static_cast<size_t>(leaf_probs.size()),
      is_cat1, is_cat2, ncat1, ncat2, leaf_mode, n_class, pos_class_0);
  } catch (const std::exception& e) {
    stop(e.what());
  }
  return XPtr<bivrf_v03::CachedBivForest>(cf.release(), true, bivrf_v03::bivrf_xptr_tag());
}

// [[Rcpp::export(rng = false)]]
bool biv_xptr_valid_cpp(SEXP xp, int expected_pos_class_0, SEXP expected_prot = R_NilValue) {
  if (TYPEOF(xp) != EXTPTRSXP) return false;
  if (R_ExternalPtrTag(xp) != bivrf_v03::bivrf_xptr_tag()) return false;
  auto* ptr = reinterpret_cast<bivrf_v03::CachedBivForest*>(R_ExternalPtrAddr(xp));
  if (ptr == nullptr || ptr->magic != bivrf_v03::CachedBivForest::XPTR_MAGIC) return false;
  if (ptr->pos_class_0 != expected_pos_class_0) return false;
  if (expected_prot != R_NilValue && R_ExternalPtrProtected(xp) != expected_prot) return false;
  return true;
}

// Parallel batch hydration for K compiled models (both format=2 compact_blob and legacy 1.0.0 7-vector).
// CL-20: Extract/validate ALL R SEXPs and raw pointers strictly on the main thread; run pure C++
// unpack/build in parallel OpenMP; wrap XPtrs serially on the main thread.
// [[Rcpp::export(rng = false)]]
List hydrate_biv_xptrs_batch_cpp(List models, IntegerVector pos_class_0, int n_threads = 1) {
  const int K = models.size();
  if (pos_class_0.size() != K) stop("`pos_class_0` length must match `models` length.");
#ifdef _OPENMP
  const int eff_t = std::max(1, n_threads);
#else
  (void)n_threads;
#endif

  struct Task {
    bool is_blob = false;
    SEXP blob_sexp = R_NilValue;
    const unsigned char* blob_raw = nullptr;
    uint64_t blob_len = 0ULL;
    // Legacy 7-vector pointers (kept rooted via List models on main thread)
    const int32_t* toff = nullptr; size_t toff_len = 0;
    const int32_t* nv = nullptr; const int32_t* nl = nullptr; const int32_t* nr = nullptr;
    const double* ns = nullptr; size_t total_nodes = 0;
    const double* lv = nullptr; size_t lv_len = 0;
    const double* lp = nullptr; size_t lp_len = 0;
    bool is_cat1 = false; bool is_cat2 = false;
    int ncat1 = 1; int ncat2 = 1;
    int leaf_mode = 0; int n_class = 1;
    int pos0 = 0;
  };

  std::vector<Task> tasks(static_cast<size_t>(K));
  for (int i = 0; i < K; ++i) {
    List cm = models[i];
    Task& tk = tasks[static_cast<size_t>(i)];
    tk.pos0 = pos_class_0[i];
    if (cm.containsElementNamed("compact_blob") && !Rf_isNull(cm["compact_blob"])) {
      SEXP b = cm["compact_blob"];
      if (TYPEOF(b) != RAWSXP) stop("`compact_blob` must be a raw vector.");
      tk.is_blob = true;
      tk.blob_sexp = b;
      tk.blob_raw = reinterpret_cast<const unsigned char*>(RAW_RO(b));
      tk.blob_len = static_cast<uint64_t>(XLENGTH(b));
    } else {
      SEXP s_toff = cm["tree_offset"];
      SEXP s_nv   = cm["node_var"];
      SEXP s_nl   = cm["node_left"];
      SEXP s_nr   = cm["node_right"];
      SEXP s_ns   = cm["node_split"];
      SEXP s_lv   = cm["leaf_val"];
      SEXP s_lp   = cm["leaf_probs"];
      if (TYPEOF(s_toff) != INTSXP || TYPEOF(s_nv) != INTSXP ||
          TYPEOF(s_nl) != INTSXP || TYPEOF(s_nr) != INTSXP ||
          TYPEOF(s_ns) != REALSXP || TYPEOF(s_lv) != REALSXP || TYPEOF(s_lp) != REALSXP) {
        stop("Legacy `biv_rf_compiled` has invalid vector storage types.");
      }
      tk.total_nodes = static_cast<size_t>(XLENGTH(s_nv));
      if (static_cast<size_t>(XLENGTH(s_nl)) != tk.total_nodes ||
          static_cast<size_t>(XLENGTH(s_nr)) != tk.total_nodes ||
          static_cast<size_t>(XLENGTH(s_ns)) != tk.total_nodes) {
        stop("Compiled forest node arrays have mismatched lengths.");
      }
      tk.toff = INTEGER(s_toff); tk.toff_len = static_cast<size_t>(XLENGTH(s_toff));
      tk.nv = INTEGER(s_nv); tk.nl = INTEGER(s_nl); tk.nr = INTEGER(s_nr);
      tk.ns = REAL(s_ns);
      tk.lv = REAL(s_lv); tk.lv_len = static_cast<size_t>(XLENGTH(s_lv));
      tk.lp = REAL(s_lp); tk.lp_len = static_cast<size_t>(XLENGTH(s_lp));
      LogicalVector ic = cm["is_cat"];
      IntegerVector nc = cm["ncat"];
      tk.is_cat1 = (ic[0] != 0);
      tk.is_cat2 = (ic[1] != 0);
      tk.ncat1 = nc[0];
      tk.ncat2 = nc[1];
      tk.leaf_mode = as<int>(cm["leaf_mode"]);
      if (tk.leaf_mode == 1) {
        tk.n_class = 1;
      } else {
        CharacterVector cls = cm["classes"];
        tk.n_class = static_cast<int>(cls.size());
      }
    }
  }

  std::vector<std::unique_ptr<bivrf_v03::CachedBivForest>> built(static_cast<size_t>(K));
  std::exception_ptr omp_err = nullptr;
  std::atomic<bool> has_err{false};

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(eff_t) if(eff_t > 1 && K > 1)
#endif
  for (int i = 0; i < K; ++i) {
    if (has_err.load(std::memory_order_relaxed)) continue;
    try {
      const Task& tk = tasks[static_cast<size_t>(i)];
      if (tk.is_blob) {
        built[static_cast<size_t>(i)] = bivrf_v03::unpack_forest_from_blob_raw(
          tk.blob_raw, tk.blob_len, tk.pos0);
      } else {
        built[static_cast<size_t>(i)] = bivrf_v03::build_forest_from_legacy_raw(
          tk.toff, tk.toff_len, tk.nv, tk.nl, tk.nr, tk.ns, tk.total_nodes,
          tk.lv, tk.lv_len, tk.lp, tk.lp_len,
          tk.is_cat1, tk.is_cat2, tk.ncat1, tk.ncat2,
          tk.leaf_mode, tk.n_class, tk.pos0);
      }
    } catch (...) {
      has_err.store(true, std::memory_order_relaxed);
#ifdef _OPENMP
#pragma omp critical
#endif
      { if (!omp_err) omp_err = std::current_exception(); }
    }
  }
  if (omp_err) std::rethrow_exception(omp_err);

  List out(K);
  for (int i = 0; i < K; ++i) {
    const Task& tk = tasks[static_cast<size_t>(i)];
    out[i] = XPtr<bivrf_v03::CachedBivForest>(
      built[static_cast<size_t>(i)].release(), true, bivrf_v03::bivrf_xptr_tag(), tk.blob_sexp);
  }
  return out;
}

// [[Rcpp::export(rng = false)]]
List bivrf_blob_splits_cpp(SEXP blob) {
  if (TYPEOF(blob) != RAWSXP) stop("`compact_blob` must be a raw vector.");
  const unsigned char* raw = reinterpret_cast<const unsigned char*>(RAW_RO(blob));
  const uint64_t blob_len = static_cast<uint64_t>(XLENGTH(blob));
  bivrf_blob::BlobHeader h;
  try {
    h = bivrf_blob::parse_and_validate_header(raw, blob_len);
  } catch (const std::exception& e) {
    stop(e.what());
  }
  NumericVector s1(h.n_s1), s2(h.n_s2);
  bivrf_blob::read_le_f64_array(REAL(s1), raw + h.off_all_s1, static_cast<size_t>(h.n_s1));
  bivrf_blob::read_le_f64_array(REAL(s2), raw + h.off_all_s2, static_cast<size_t>(h.n_s2));
  return List::create(
    _["all_s1"]  = s1,
    _["all_s2"]  = s2,
    _["is_cat1"] = h.is_cat1(),
    _["is_cat2"] = h.is_cat2()
  );
}

// Unit-test seam comparing native unsigned __int128 division against portable 4-word uint32_t division.
// [[Rcpp::export(rng = false)]]
List test_exact_int128_parity_cpp(NumericVector hi_vals,
                                  NumericVector lo_vals,
                                  IntegerVector denoms,
                                  IntegerVector scale_exps) {
  const R_xlen_t n = hi_vals.size();
  if (lo_vals.size() != n || denoms.size() != n || scale_exps.size() != n) {
    stop("Input length mismatch in `test_exact_int128_parity_cpp`.");
  }
  NumericVector out_portable(n), out_u128(n);
  bool has_native_u128 = false;
#ifdef __SIZEOF_INT128__
  has_native_u128 = true;
#endif
  for (R_xlen_t i = 0; i < n; ++i) {
    bivrf_v03::ExactInt128 v;
    v.hi = static_cast<int64_t>(hi_vals[i]);
    v.lo = static_cast<uint64_t>(lo_vals[i]);
    const uint32_t d = static_cast<uint32_t>(denoms[i]);
    const int se = scale_exps[i];
    out_portable[i] = v.mean_portable(d, se);
#ifdef __SIZEOF_INT128__
    out_u128[i] = v.mean_u128(d, se);
#else
    out_u128[i] = out_portable[i];
#endif
  }
  return List::create(
    _["has_u128"] = has_native_u128,
    _["portable"] = out_portable,
    _["u128"]     = out_u128
  );
}

// Single-model scalar prediction using cached XPtr + exact IMOS LUT / 4x lockstep / parallel binning
// [[Rcpp::export(rng = false)]]
List predict_biv_cached_scalar_cpp(SEXP xp,
                                   NumericMatrix X1,
                                   NumericMatrix X2,
                                   bool norm_votes,
                                   double scale,
                                   std::string engine,
                                   double fallback_ratio,
                                   int n_threads = 1,
                                   bool force_scalar = false,
                                   double imos_mem_mb = 64) {
  bivrf_v03::CachedBivForest* cf = bivrf_v03::get_checked_cf(xp);
  if (X1.nrow() != X2.nrow() || X1.ncol() != X2.ncol()) {
    stop("`X1` and `X2` must have identical dimensions.");
  }
  if (!std::isfinite(scale)) stop("`scale` must be finite.");
  if (engine != "auto" && engine != "sparse" && engine != "direct") {
    stop("`engine` must be one of 'auto', 'sparse', or 'direct'.");
  }
  if (!std::isfinite(fallback_ratio) || fallback_ratio <= 0.0 || fallback_ratio > 1.0) {
    stop("`fallback_ratio` must be a finite numeric value in (0, 1].");
  }
  if (!std::isfinite(imos_mem_mb) || imos_mem_mb < 0.0) {
    stop("`imos_mem_mb` must be a single finite non-negative numeric value.");
  }
  size_t nr  = static_cast<size_t>(X1.nrow());
  size_t nc  = static_cast<size_t>(X1.ncol());
  size_t tot = nr * nc;
  int eff_t = std::max(1, n_threads);
#ifndef _OPENMP
  eff_t = 1;
#endif

  if (tot == 0) {
    NumericMatrix out_empty(static_cast<int>(nr), static_cast<int>(nc));
    List stats = List::create(
      _["n_queries"]          = 0.0,
      _["n_valid"]            = 0.0,
      _["n_splits_x1"]        = 0,
      _["n_splits_x2"]        = 0,
      _["cartesian_bound"]    = 0.0,
      _["n_occupied"]         = 0.0,
      _["occupancy_ratio"]    = NA_REAL,
      _["engine_used"]        = "empty",
      _["imos_bytes_used"]    = 0.0,
      _["imos_cold_queries"]  = 0.0,
      _["imos_cold_workspace_bytes"] = 0.0,
      _["imos_peak_workspace_bytes"] = 0.0,
      _["fallback_triggered"] = false,
      _["n_threads"]          = eff_t
    );
    return List::create(_["pred"] = out_empty, _["stats"] = stats);
  }

  std::vector<int32_t> q_cell;
  std::vector<double> u_pred;
  bivrf_v03::PairEvalStats st;

  bool is_sparse = bivrf_v03::eval_cached_pair_core(
    *cf, REAL(X1), REAL(X2), tot, norm_votes, scale, engine, fallback_ratio,
    eff_t, !force_scalar, q_cell, u_pred, st, imos_mem_mb, cf
  );

  NumericMatrix out(static_cast<int>(nr), static_cast<int>(nc));
  double* pout = REAL(out);
  if (is_sparse) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_t) if(eff_t > 1 && tot >= 16384)
#endif
    for (int64_t ii = 0; ii < static_cast<int64_t>(tot); ++ii) {
      int32_t cid = q_cell[static_cast<size_t>(ii)];
      pout[static_cast<size_t>(ii)] = (cid < 0) ? NA_REAL : u_pred[static_cast<size_t>(cid)];
    }
  } else {
    std::copy(u_pred.begin(), u_pred.end(), pout);
  }

  List stats = List::create(
    _["n_queries"]          = static_cast<double>(st.n_queries),
    _["n_valid"]            = static_cast<double>(st.n_valid),
    _["n_splits_x1"]        = st.n_splits_x1,
    _["n_splits_x2"]        = st.n_splits_x2,
    _["cartesian_bound"]    = st.cartesian_bound,
    _["n_occupied"]         = st.n_occupied_known ? static_cast<double>(st.n_occupied) : NA_REAL,
    _["occupancy_ratio"]    = st.occupancy_ratio,
    _["engine_used"]        = st.engine_used,
    _["imos_bytes_used"]    = static_cast<double>(st.imos_bytes_used),
    _["imos_cold_queries"]  = static_cast<double>(st.imos_cold_queries),
    _["imos_cold_workspace_bytes"] = static_cast<double>(st.imos_cold_workspace_bytes),
    _["imos_peak_workspace_bytes"] = st.imos_peak_workspace_bytes(),
    _["fallback_triggered"] = st.fallback_triggered,
    _["n_threads"]          = eff_t
  );
  return List::create(_["pred"] = out, _["stats"] = stats);
}

// Single-call C++17 multi-pair ESM prediction with fused zero-allocation IMOS LUT evaluation!
// agg_mode: 0 = mean, 1 = committee, 2 = median
// [[Rcpp::export(rng = false)]]
List predict_biv_esm_fused_cpp(List xptrs,
                               List var_mats,
                               IntegerVector var1_idx0,
                               IntegerVector var2_idx0,
                               List rep_cols_0,
                               List map_cols_0,
                               NumericVector weights,
                               NumericVector pair_thresholds,
                               int agg_mode,
                               bool return_sd,
                               double scale,
                               std::string engine,
                               double fallback_ratio,
                               int n_threads = 1,
                               bool force_scalar = false,
                               bool return_stats = false,
                               double imos_mem_mb = 64) {
  int n_models = xptrs.size();
  int n_vars   = var_mats.size();
  if (n_models == 0 || n_vars == 0) stop("Empty models or predictors in `predict_biv_esm_fused_cpp`.");
  if (var1_idx0.size() != n_models || var2_idx0.size() != n_models ||
      rep_cols_0.size() != n_models || map_cols_0.size() != n_models ||
      weights.size() != n_models || pair_thresholds.size() != n_models) {
    stop("Model-level argument length mismatch in `predict_biv_esm_fused_cpp`.");
  }
  if (agg_mode < 0 || agg_mode > 2) stop("`agg_mode` must be 0 (mean), 1 (committee), or 2 (median).");
  if (engine != "auto" && engine != "sparse" && engine != "direct") {
    stop("`engine` must be one of 'auto', 'sparse', or 'direct'.");
  }
  if (!std::isfinite(fallback_ratio) || fallback_ratio <= 0.0 || fallback_ratio > 1.0) {
    stop("`fallback_ratio` must be a finite numeric value in (0, 1].");
  }
  if (!std::isfinite(scale)) stop("`scale` must be finite.");
  if (!std::isfinite(imos_mem_mb) || imos_mem_mb < 0) {
    stop("`imos_mem_mb` must be a single finite non-negative numeric value.");
  }

  NumericMatrix m0 = var_mats[0];
  size_t nr = static_cast<size_t>(m0.nrow());
  size_t nc = static_cast<size_t>(m0.ncol());
  size_t tot = nr * nc;

  int eff_t = std::max(1, n_threads);
#ifndef _OPENMP
  eff_t = 1;
#endif

  std::vector<NumericMatrix> var_mat_keep;
  var_mat_keep.reserve(static_cast<size_t>(n_vars));
  std::vector<const double*> vptrs(static_cast<size_t>(n_vars));
  for (int v = 0; v < n_vars; ++v) {
    var_mat_keep.push_back(as<NumericMatrix>(var_mats[v]));
    const NumericMatrix& mv = var_mat_keep.back();
    if (static_cast<size_t>(mv.nrow()) != nr || static_cast<size_t>(mv.ncol()) != nc) {
      stop("Predictor matrix dimension mismatch in `predict_biv_esm_fused_cpp`.");
    }
    vptrs[static_cast<size_t>(v)] = REAL(mv);
  }

  // Handle zero-row or zero-column scenario matrices safely before indexing columns
  if (nr == 0 || nc == 0) {
    NumericMatrix pred_empty(static_cast<int>(nr), static_cast<int>(nc));
    bivrf_v03::NamedResult out(1 + return_sd + return_stats);
    out.add("predictions", pred_empty);
    if (return_sd) out.add("sd", NumericMatrix(static_cast<int>(nr), static_cast<int>(nc)));
    if (return_stats) {
      out.add("stats", DataFrame::create(
        _["n_unique_scenarios"] = IntegerVector(n_models, 0),
        _["n_queries"]          = NumericVector(n_models, 0.0),
        _["n_valid"]            = NumericVector(n_models, 0.0),
        _["n_splits_x1"]        = IntegerVector(n_models, 0),
        _["n_splits_x2"]        = IntegerVector(n_models, 0),
        _["cartesian_bound"]    = NumericVector(n_models, 0.0),
        _["n_occupied"]         = NumericVector(n_models, 0.0),
        _["occupancy_ratio"]    = NumericVector(n_models, NA_REAL),
        _["engine_used"]        = CharacterVector(n_models, "empty"),
        _["imos_bytes_used"]    = NumericVector(n_models, 0.0),
        _["imos_cold_queries"]  = NumericVector(n_models, 0.0),
        _["imos_cold_workspace_bytes"] = NumericVector(n_models, 0.0),
        _["imos_peak_workspace_bytes"] = NumericVector(n_models, 0.0),
        _["fallback_triggered"] = LogicalVector(n_models, false),
        _["stringsAsFactors"]   = false
      ));
    }
    return out.finish();
  }

  // Validate predictor indices, rep/map indices, pointers, and scale positive weights safely
  double max_w = 0.0;
  for (int pi = 0; pi < n_models; ++pi) {
    double wi = weights[pi];
    if (std::isfinite(wi) && wi > max_w) max_w = wi;
  }
  std::vector<double> w_scaled(static_cast<size_t>(n_models), 0.0);
  double total_w_sum = 0.0;
  if (max_w > 0.0) {
    for (int pi = 0; pi < n_models; ++pi) {
      double wi = weights[pi];
      if (std::isfinite(wi) && wi > 0.0) {
        w_scaled[static_cast<size_t>(pi)] = wi / max_w;
        total_w_sum += w_scaled[static_cast<size_t>(pi)];
      }
    }
  }

  std::vector<bivrf_v03::CachedBivForest*> cf_ptrs(static_cast<size_t>(n_models));
  std::vector<size_t> pair_nu(static_cast<size_t>(n_models), nc);
  for (int pi = 0; pi < n_models; ++pi) {
    if (var1_idx0[pi] < 0 || var1_idx0[pi] >= n_vars || var2_idx0[pi] < 0 || var2_idx0[pi] >= n_vars) {
      stop("Predictor index out of range in `predict_biv_esm_fused_cpp`.");
    }
    cf_ptrs[static_cast<size_t>(pi)] = bivrf_v03::get_checked_cf(xptrs[pi]);
    IntegerVector rc = rep_cols_0[pi];
    IntegerVector mc = map_cols_0[pi];
    const size_t n_u = static_cast<size_t>(rc.size());
    if (n_u == 0) stop("Empty `rep_cols_0` for non-empty scenario matrix.");
    const int* rcp = INTEGER(rc);
    for (size_t j = 0; j < n_u; ++j) {
      if (rcp[j] < 0 || static_cast<size_t>(rcp[j]) >= nc) {
        stop("Out-of-range representative scenario index in `rep_cols_0`.");
      }
    }
    if (mc.size() == static_cast<R_xlen_t>(nc)) {
      const int* mcp = INTEGER(mc);
      for (size_t j = 0; j < nc; ++j) {
        if (mcp[j] < 0 || static_cast<size_t>(mcp[j]) >= n_u) {
          stop("Out-of-range scenario mapping index in `map_cols_0`.");
        }
      }
    } else if (mc.size() == 0) {
      if (n_u != nc) {
        stop("Empty `map_cols_0` requires `rep_cols_0` to contain all scenario columns.");
      }
    } else {
      stop("`map_cols_0` length must match scenario count or be 0.");
    }
    pair_nu[static_cast<size_t>(pi)] = n_u;
  }

  std::vector<int> var_ncat(static_cast<size_t>(n_vars), 0);
  for (int pi = 0; pi < n_models; ++pi) {
    const bivrf_v03::CachedBivForest& cf = *cf_ptrs[static_cast<size_t>(pi)];
    if (cf.is_cat1) {
      int v1 = var1_idx0[pi];
      int cur = var_ncat[static_cast<size_t>(v1)];
      var_ncat[static_cast<size_t>(v1)] = (cur == 0) ? cf.ncat1 : std::min(cur, cf.ncat1);
    }
    if (cf.is_cat2) {
      int v2 = var2_idx0[pi];
      int cur = var_ncat[static_cast<size_t>(v2)];
      var_ncat[static_cast<size_t>(v2)] = (cur == 0) ? cf.ncat2 : std::min(cur, cf.ncat2);
    }
  }

  std::vector<uint8_t> na_mask(tot, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_t) if(eff_t > 1 && tot >= 16384)
#endif
  for (int64_t ii = 0; ii < static_cast<int64_t>(tot); ++ii) {
    size_t idx = static_cast<size_t>(ii);
    for (int v = 0; v < n_vars; ++v) {
      double val = vptrs[static_cast<size_t>(v)][idx];
      int ncat = var_ncat[static_cast<size_t>(v)];
      if (std::isnan(val) || (ncat > 0 && !bivrf_v03::valid_cat_code(val, ncat))) {
        na_mask[idx] = 1;
        break;
      }
    }
  }

  const bool use_median = (agg_mode == 2);
  const bool use_comm   = (agg_mode == 1);
  const bool use_welf   = (!use_median) && (return_sd || use_comm);
  const bool use_simd   = !force_scalar;

  NumericMatrix pred_mat(static_cast<int>(nr), static_cast<int>(nc));
  double* p_pred = REAL(pred_mat);
  std::fill(p_pred, p_pred + tot, 0.0);

  NumericMatrix sd_mat = return_sd ? NumericMatrix(static_cast<int>(nr), static_cast<int>(nc)) : NumericMatrix(0, 0);
  double* p_sd = return_sd ? REAL(sd_mat) : nullptr;
  if (return_sd) std::fill(p_sd, p_sd + tot, 0.0);

  std::vector<double> wsum_buf(use_welf ? tot : 0ULL, 0.0);
  std::vector<double> m2_buf((use_welf && return_sd) ? tot : 0ULL, 0.0);
  std::vector<double> sc_buf((use_welf && return_sd) ? tot : 0ULL, 0.0);
  if (use_median && tot > std::numeric_limits<size_t>::max() / static_cast<size_t>(n_models)) {
    stop("Median workspace exceeds supported memory size.");
  }
  std::vector<double> med_buf(use_median ? (tot * static_cast<size_t>(n_models)) : 0ULL, NA_REAL);

  auto safe_mid_v03 = [](double a, double b) noexcept -> double {
    if (std::isinf(a) && !std::isinf(b)) return a;
    if (!std::isinf(a) && std::isinf(b)) return b;
    if ((a <= 0.0 && b >= 0.0) || (a >= 0.0 && b <= 0.0)) return 0.5 * a + 0.5 * b;
    return a + 0.5 * (b - a);
  };
  auto scaled_west_step = [](double& mean_ref, double& m2_ref, double& sc_ref,
                             double& w_ref, double x, double wi, bool do_sd) noexcept {
    long double w_old = static_cast<long double>(w_ref);
    long double w_ld  = static_cast<long double>(wi);
    long double w_new = w_old + w_ld;
    long double m_old = static_cast<long double>(mean_ref);
    long double x_ld  = static_cast<long double>(x);
    long double alpha = w_ld / w_new;
    long double m_new = (1.0L - alpha) * m_old + alpha * x_ld;
    if (do_sd) {
      long double ax = std::abs(x_ld);
      long double am = std::abs(m_old);
      long double sc_old = static_cast<long double>(sc_ref);
      long double sc_new = std::max(sc_old, std::max(ax, am));
      if (sc_new > 0.0L) {
        long double m2_scaled = static_cast<long double>(m2_ref);
        if (sc_old > 0.0L && sc_new > sc_old) {
          long double r = sc_old / sc_new;
          m2_scaled *= (r * r);
        }
        m2_scaled += bivrf_moments::scaled_increment(x_ld, m_old, m_new, w_ld, sc_new);
        m2_ref = static_cast<double>(m2_scaled);
        sc_ref = static_cast<double>(sc_new);
      }
    }
    mean_ref = static_cast<double>(m_new);
    w_ref    = static_cast<double>(w_new);
  };

  NumericVector st_nq(return_stats ? n_models : 0), st_nv(return_stats ? n_models : 0);
  IntegerVector st_s1(return_stats ? n_models : 0), st_s2(return_stats ? n_models : 0);
  NumericVector st_gb(return_stats ? n_models : 0), st_no(return_stats ? n_models : 0), st_or(return_stats ? n_models : 0);
  CharacterVector st_eng(return_stats ? n_models : 0);
  NumericVector st_bytes(return_stats ? n_models : 0);
  NumericVector st_cold_queries(return_stats ? n_models : 0);
  NumericVector st_cold_bytes(return_stats ? n_models : 0);
  NumericVector st_peak_bytes(return_stats ? n_models : 0);
  LogicalVector st_fb(return_stats ? n_models : 0);
  IntegerVector st_nu(return_stats ? n_models : 0);

  std::vector<double> x1_sub_buf, x2_sub_buf;
  std::vector<int32_t> q_cell;
  std::vector<double>  u_pred;

  for (int pi = 0; pi < n_models; ++pi) {
    bivrf_v03::CachedBivForest& cf = *cf_ptrs[static_cast<size_t>(pi)];
    const double wi  = w_scaled[static_cast<size_t>(pi)];
    // CL-37 / CL-29: Skip zero-weight evaluation when stats are not requested;
    // var_ncat & na_mask already validated across ALL models above.
    if (!return_stats && wi <= 0.0) continue;
    const double thr = pair_thresholds[pi];
    const double* mat1 = vptrs[static_cast<size_t>(var1_idx0[pi])];
    const double* mat2 = vptrs[static_cast<size_t>(var2_idx0[pi])];

    IntegerVector rc = rep_cols_0[pi];
    IntegerVector mc = map_cols_0[pi];
    size_t n_u = static_cast<size_t>(rc.size());
    bool full_cols = (n_u == nc);
    if (full_cols) {
      for (size_t j = 0; j < nc; ++j) {
        if (rc[static_cast<R_xlen_t>(j)] != static_cast<int>(j)) { full_cols = false; break; }
      }
    }

    // Evaluate each pair under the same peak-memory cap, pooling its scenarios.
    const double* pX1_eval = mat1;
    const double* pX2_eval = mat2;
    size_t tot_u = nr * n_u;
    if (!full_cols) {
      x1_sub_buf.resize(tot_u);
      x2_sub_buf.resize(tot_u);
      const int* rcp = INTEGER(rc);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_t) if(eff_t > 1 && tot_u >= 16384)
#endif
      for (int64_t jj = 0; jj < static_cast<int64_t>(n_u); ++jj) {
        size_t j = static_cast<size_t>(jj);
        size_t src_c = static_cast<size_t>(rcp[j]);
        std::copy(mat1 + src_c * nr, mat1 + (src_c + 1) * nr, x1_sub_buf.data() + j * nr);
        std::copy(mat2 + src_c * nr, mat2 + (src_c + 1) * nr, x2_sub_buf.data() + j * nr);
      }
      pX1_eval = x1_sub_buf.data();
      pX2_eval = x2_sub_buf.data();
    }

    bivrf_v03::PairEvalStats st;
    bool is_sparse = bivrf_v03::eval_cached_pair_core(
      cf, pX1_eval, pX2_eval, tot_u, true, scale, engine, fallback_ratio,
      eff_t, use_simd, q_cell, u_pred, st, imos_mem_mb, &cf
    );

    if (return_stats) {
      st_nu[pi]  = static_cast<int>(n_u);
      st_nq[pi]  = static_cast<double>(st.n_queries);
      st_nv[pi]  = static_cast<double>(st.n_valid);
      st_s1[pi]  = st.n_splits_x1;
      st_s2[pi]  = st.n_splits_x2;
      st_gb[pi]  = st.cartesian_bound;
      st_no[pi]  = st.n_occupied_known ? static_cast<double>(st.n_occupied) : NA_REAL;
      st_or[pi]  = st.occupancy_ratio;
      st_eng[pi] = st.engine_used;
      st_bytes[pi] = static_cast<double>(st.imos_bytes_used);
      st_cold_queries[pi] = static_cast<double>(st.imos_cold_queries);
      st_cold_bytes[pi] = static_cast<double>(st.imos_cold_workspace_bytes);
      st_peak_bytes[pi] = st.imos_peak_workspace_bytes();
      st_fb[pi]  = st.fallback_triggered;
    }

    if (wi <= 0.0) continue;

    const int* mcp = (mc.size() == static_cast<R_xlen_t>(nc)) ? INTEGER(mc) : nullptr;
    const double* up_p = u_pred.data();
    const int32_t* qc_p = is_sparse ? q_cell.data() : nullptr;

    if (use_median) {
      double* col_m = med_buf.data() + static_cast<size_t>(pi) * tot;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_t) if(eff_t > 1 && tot >= 16384)
#endif
      for (int64_t jj = 0; jj < static_cast<int64_t>(nc); ++jj) {
        size_t j = static_cast<size_t>(jj);
        size_t src_j = mcp ? static_cast<size_t>(mcp[j]) : j;
        size_t dst_off = j * nr, src_off = src_j * nr;
        if (is_sparse) {
          for (size_t i = 0; i < nr; ++i) {
            int32_t cid = qc_p[src_off + i];
            col_m[dst_off + i] = (cid < 0) ? NA_REAL : up_p[static_cast<size_t>(cid)];
          }
        } else {
          std::copy(up_p + src_off, up_p + src_off + nr, col_m + dst_off);
        }
      }
    } else if (use_welf) {
      double* ws_p = wsum_buf.data();
      double* m2_p = return_sd ? m2_buf.data() : nullptr;
      double* sc_p = return_sd ? sc_buf.data() : nullptr;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_t) if(eff_t > 1 && tot >= 16384)
#endif
      for (int64_t jj = 0; jj < static_cast<int64_t>(nc); ++jj) {
        size_t j = static_cast<size_t>(jj);
        size_t src_j = mcp ? static_cast<size_t>(mcp[j]) : j;
        size_t dst_off = j * nr, src_off = src_j * nr;
        for (size_t i = 0; i < nr; ++i) {
          size_t di = dst_off + i;
          if (na_mask[di]) continue;
          double x;
          if (is_sparse) {
            int32_t cid = qc_p[src_off + i];
            if (cid < 0) continue;
            x = up_p[static_cast<size_t>(cid)];
          } else {
            x = up_p[src_off + i];
            if (std::isnan(x)) continue;
          }
          if (use_comm) x = (x >= thr) ? 1.0 : 0.0;
          double dummy_m2 = 0.0, dummy_sc = 0.0;
          scaled_west_step(p_pred[di],
                           return_sd ? m2_p[di] : dummy_m2,
                           return_sd ? sc_p[di] : dummy_sc,
                           ws_p[di], x, wi, return_sd);
        }
      }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_t) if(eff_t > 1 && tot >= 16384)
#endif
      for (int64_t jj = 0; jj < static_cast<int64_t>(nc); ++jj) {
        size_t j = static_cast<size_t>(jj);
        size_t src_j = mcp ? static_cast<size_t>(mcp[j]) : j;
        size_t dst_off = j * nr, src_off = src_j * nr;
        if (is_sparse) {
          for (size_t i = 0; i < nr; ++i) {
            size_t di = dst_off + i;
            if (na_mask[di]) continue;
            int32_t cid = qc_p[src_off + i];
            if (cid >= 0) p_pred[di] += wi * up_p[static_cast<size_t>(cid)];
          }
        } else {
          for (size_t i = 0; i < nr; ++i) {
            size_t di = dst_off + i;
            if (na_mask[di]) continue;
            double x = up_p[src_off + i];
            if (!std::isnan(x)) p_pred[di] += wi * x;
          }
        }
      }
    }
  }

  // Finalize outputs & apply exact multi-predictor NA mask
  if (use_median) {
    const double* wv = w_scaled.data();
    const int med_t = (eff_t > 1 && tot >= 4096) ? eff_t : 1;
    if (static_cast<size_t>(med_t) > std::numeric_limits<size_t>::max() / static_cast<size_t>(n_models)) {
      stop("Median per-thread workspace exceeds supported memory size.");
    }
    std::vector<std::pair<double, double>> all_buf(static_cast<size_t>(med_t) * static_cast<size_t>(n_models));
#ifdef _OPENMP
#pragma omp parallel num_threads(med_t) if(med_t > 1)
#endif
    {
      int tid = 0;
#ifdef _OPENMP
      tid = omp_get_thread_num();
#endif
      std::pair<double, double>* buf = all_buf.data() + static_cast<size_t>(tid) * static_cast<size_t>(n_models);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int64_t qi = 0; qi < static_cast<int64_t>(tot); ++qi) {
        size_t q = static_cast<size_t>(qi);
        if (na_mask[q]) {
          p_pred[q] = NA_REAL;
          if (return_sd) p_sd[q] = NA_REAL;
          continue;
        }
        size_t len = 0;
        long double wtot = 0.0L;
        double v_max = 0.0;
        for (int m = 0; m < n_models; ++m) {
          double v = med_buf[static_cast<size_t>(m) * tot + q];
          double w = wv[m];
          if (!std::isnan(v) && w > 0.0) {
            buf[len++] = std::make_pair(v, w);
            wtot += static_cast<long double>(w);
            if (std::isfinite(v)) {
              double av = std::abs(v);
              if (av > v_max) v_max = av;
            }
          }
        }
        if (len == 0 || !(wtot > 0.0L)) {
          p_pred[q] = NA_REAL;
          if (return_sd) p_sd[q] = NA_REAL;
          continue;
        }
        std::sort(buf, buf + len,
                  [](const std::pair<double, double>& a, const std::pair<double, double>& b) { return a.first < b.first; });
        long double half = 0.5L * wtot, acc = 0.0L;
        const long double tie_tol = 1e-14L * wtot;
        double med = buf[len - 1].first;
        for (size_t k = 0; k < len; ++k) {
          acc += static_cast<long double>(buf[k].second);
          if (acc >= half - tie_tol) {
            med = (std::abs(acc - half) <= tie_tol && k + 1 < len)
              ? safe_mid_v03(buf[k].first, buf[k + 1].first)
              : buf[k].first;
            break;
          }
        }
        p_pred[q] = med;
        if (return_sd) {
          if (v_max == 0.0) {
            bool all_fin = true;
            for (size_t k = 0; k < len; ++k) {
              if (!std::isfinite(buf[k].first)) { all_fin = false; break; }
            }
            p_sd[q] = all_fin ? 0.0 : NA_REAL;
          } else {
            // Divide directly by v_max so 64-bit long double platforms avoid subnormal
            // reciprocals near 1e308 and FMA contraction on constant vectors.
            const long double v_scale = static_cast<long double>(v_max);
            long double wmean_s = 0.0L;
            for (size_t k = 0; k < len; ++k) {
              wmean_s += (static_cast<long double>(buf[k].second) / wtot) * (static_cast<long double>(buf[k].first) / v_scale);
            }
            long double var_s = 0.0L;
            for (size_t k = 0; k < len; ++k) {
              long double ds = (static_cast<long double>(buf[k].first) / v_scale) - wmean_s;
              var_s += (static_cast<long double>(buf[k].second) / wtot) * ds * ds;
            }
            p_sd[q] = static_cast<double>(std::sqrt(std::max(0.0L, var_s)) * v_scale);
          }
        }
      }
    }
  } else if (use_welf) {
    const double mult = (use_comm && scale != 1.0) ? scale : 1.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_t) if(eff_t > 1 && tot >= 16384)
#endif
    for (int64_t ii = 0; ii < static_cast<int64_t>(tot); ++ii) {
      size_t i = static_cast<size_t>(ii);
      if (na_mask[i] || wsum_buf[i] <= 0.0) {
        p_pred[i] = NA_REAL;
        if (return_sd) p_sd[i] = NA_REAL;
      } else {
        p_pred[i] *= mult;
        if (return_sd) {
          long double sd_val = std::sqrt(std::max(0.0L, static_cast<long double>(m2_buf[i]) / static_cast<long double>(wsum_buf[i]))) *
                               static_cast<long double>(sc_buf[i]) * static_cast<long double>(mult);
          p_sd[i] = static_cast<double>(sd_val);
        }
      }
    }
  } else {
    if (total_w_sum <= 0.0) {
      std::fill(p_pred, p_pred + tot, NA_REAL);
    } else {
      const double inv_w = 1.0 / total_w_sum;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_t) if(eff_t > 1 && tot >= 16384)
#endif
      for (int64_t ii = 0; ii < static_cast<int64_t>(tot); ++ii) {
        size_t i = static_cast<size_t>(ii);
        p_pred[i] = na_mask[i] ? NA_REAL : (p_pred[i] * inv_w);
      }
    }
  }

  bivrf_v03::NamedResult out(1 + return_sd + return_stats);
  out.add("predictions", pred_mat);
  if (return_sd) out.add("sd", sd_mat);
  if (return_stats) {
    out.add("stats", DataFrame::create(
      _["n_unique_scenarios"] = st_nu,
      _["n_queries"]          = st_nq,
      _["n_valid"]            = st_nv,
      _["n_splits_x1"]        = st_s1,
      _["n_splits_x2"]        = st_s2,
      _["cartesian_bound"]    = st_gb,
      _["n_occupied"]         = st_no,
      _["occupancy_ratio"]    = st_or,
      _["engine_used"]        = st_eng,
      _["imos_bytes_used"]    = st_bytes,
      _["imos_cold_queries"]  = st_cold_queries,
      _["imos_cold_workspace_bytes"] = st_cold_bytes,
      _["imos_peak_workspace_bytes"] = st_peak_bytes,
      _["fallback_triggered"] = st_fb,
      _["stringsAsFactors"]   = false
    ));
  }
  return out.finish();
}

// ============================================================================
// v0.4.1: Reusable Prepared Marginal Cache + Exact Closed-Form Shapley Engine
// ============================================================================
namespace bivrf_shap_internal {

struct PreparedShapleyCache {
  static constexpr uint64_t MAGIC = 0x5348415030343155ULL;
  uint64_t magic = MAGIC;
  int n_models = 0;
  int n_vars   = 0;
  double ens_phi0 = 0.0;
  double scale    = 1.0;
  std::vector<const bivrf_v03::CachedBivForest*> forest_ptrs;
  std::vector<double> w_m_n;
  std::vector<int> v1_i;
  std::vector<int> v2_i;
  std::vector<uint8_t> use_imos;
  std::vector<double> phi0;
  std::vector<std::vector<double>> v1;
  std::vector<std::vector<double>> v2;
};

// Subtraction-free iterative segment tree for non-negative range mass queries: O(n) build, O(log n) query.
struct SegSumDD {
  size_t n = 0;
  std::vector<bivrf_v03::DoubleDouble> tree;
  void build(const std::vector<bivrf_v03::DoubleDouble>& vals) {
    n = vals.size();
    tree.assign(2 * n, bivrf_v03::DoubleDouble());
    for (size_t i = 0; i < n; ++i) tree[n + i] = vals[i];
    for (size_t i = n; i-- > 1;) {
      bivrf_v03::DoubleDouble s = tree[i << 1];
      s += tree[(i << 1) | 1];
      tree[i] = s;
    }
  }
  bivrf_v03::DoubleDouble query(int32_t l_in, int32_t r_in) const noexcept {
    bivrf_v03::DoubleDouble res;
    if (n == 0 || l_in > r_in) return res;
    size_t l = static_cast<size_t>(l_in) + n;
    size_t r = static_cast<size_t>(r_in) + n;
    while (l <= r) {
      if (l & 1ULL) res += tree[l++];
      if (!(r & 1ULL)) {
        res += tree[r];
        if (r == 0) break;
        --r;
      }
      l >>= 1;
      r >>= 1;
    }
    return res;
  }
};

static inline SEXP shap_prep_tag() {
  return Rf_install("bivrfexact_PreparedShapleyCache");
}

static inline int32_t bin_val_safe(const bivrf_v03::CachedBivForest& cf, bool is_ax2, double x) noexcept {
  if (std::isnan(x)) return -1;
  if (!is_ax2) {
    if (cf.is_cat1) {
      if (!bivrf_v03::valid_cat_code(x, cf.ncat1)) return -1;
      return static_cast<int32_t>(static_cast<int>(x) - 1);
    }
    return static_cast<int32_t>(bivrf_v03::lb_branchless(cf.all_s1.data(), cf.all_s1.size(), x));
  } else {
    if (cf.is_cat2) {
      if (!bivrf_v03::valid_cat_code(x, cf.ncat2)) return -1;
      return static_cast<int32_t>(static_cast<int>(x) - 1);
    }
    return static_cast<int32_t>(bivrf_v03::lb_branchless(cf.all_s2.data(), cf.all_s2.size(), x));
  }
}

static void normalize_positive_weights(const double* w, size_t n, const char* label, std::vector<double>& out) {
  double max_w = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(w[i]) || w[i] < 0.0) {
      stop(std::string("`") + label + "` must contain only finite non-negative numbers.");
    }
    if (w[i] > max_w) max_w = w[i];
  }
  if (!(max_w > 0.0)) {
    stop(std::string("Sum of `") + label + "` must be positive.");
  }
  out.resize(n);
  bivrf_v03::DoubleDouble s;
  for (size_t i = 0; i < n; ++i) {
    const double sc = w[i] / max_w;
    out[i] = sc;
    s += sc;
  }
  const double s_d = s.to_double();
  if (!(s_d > 0.0)) stop(std::string("Sum of `") + label + "` must be positive.");
  for (size_t i = 0; i < n; ++i) {
    out[i] = bivrf_v03::DoubleDouble::div_dd(bivrf_v03::DoubleDouble(out[i]), s).to_double();
  }
}

} // namespace bivrf_shap_internal

// [[Rcpp::export(rng = false)]]
SEXP bivrf_shapley_prepare_cpp(List xptrs,
                               List bg_vecs,
                               NumericVector bg_weights,
                               IntegerVector var1_idx0,
                               IntegerVector var2_idx0,
                               NumericVector model_weights,
                               double scale = 1.0,
                               int n_threads = 1) {
  const int n_models = xptrs.size();
  const int n_vars   = bg_vecs.size();
  if (n_models == 0 || n_vars == 0) stop("Empty models or predictors in `bivrf_shapley_prepare_cpp`.");
  if (var1_idx0.size() != n_models || var2_idx0.size() != n_models || model_weights.size() != n_models) {
    stop("Model-level argument length mismatch in `bivrf_shapley_prepare_cpp`.");
  }
  if (!std::isfinite(scale) || scale <= 0.0) stop("`scale` must be positive finite.");

  NumericVector bg0 = bg_vecs[0];
  const size_t n_bg = static_cast<size_t>(bg0.size());
  if (n_bg == 0) stop("At least one valid background row is required for `bivrf_shapley()`.");
  if (static_cast<size_t>(bg_weights.size()) != n_bg) stop("`bg_weights` length must match background rows.");

#ifdef _OPENMP
  const int eff_t = std::max(1, n_threads);
#else
  (void)n_threads;
#endif

  std::vector<NumericVector> bg_keep;
  bg_keep.reserve(static_cast<size_t>(n_vars));
  std::vector<const double*> bg_p(static_cast<size_t>(n_vars));
  for (int v = 0; v < n_vars; ++v) {
    bg_keep.push_back(as<NumericVector>(bg_vecs[v]));
    if (static_cast<size_t>(bg_keep.back().size()) != n_bg) stop("Background vector length mismatch.");
    bg_p[static_cast<size_t>(v)] = REAL(bg_keep.back());
  }

  std::vector<double> w_bg_n, w_m_n;
  bivrf_shap_internal::normalize_positive_weights(REAL(bg_weights), n_bg, "background_weights", w_bg_n);
  bivrf_shap_internal::normalize_positive_weights(REAL(model_weights), static_cast<size_t>(n_models), "model_weights", w_m_n);

  std::vector<bivrf_v03::CachedBivForest*> cf_ptrs(static_cast<size_t>(n_models));
  for (int pi = 0; pi < n_models; ++pi) {
    if (var1_idx0[pi] < 0 || var1_idx0[pi] >= n_vars || var2_idx0[pi] < 0 || var2_idx0[pi] >= n_vars) {
      stop("Predictor index out of range in `bivrf_shapley_prepare_cpp`.");
    }
    cf_ptrs[static_cast<size_t>(pi)] = bivrf_v03::get_checked_cf(xptrs[pi]);
  }

  // Deduplicate pointers before parallel IMOS LUT build
  std::vector<bivrf_v03::CachedBivForest*> uniq_lut_cf;
  uniq_lut_cf.reserve(static_cast<size_t>(n_models));
  for (int pi = 0; pi < n_models; ++pi) {
    bivrf_v03::CachedBivForest* p = cf_ptrs[static_cast<size_t>(pi)];
    if (p->lut_allowed && p->imos_safe && !p->lut_ready &&
        std::find(uniq_lut_cf.begin(), uniq_lut_cf.end(), p) == uniq_lut_cf.end()) {
      uniq_lut_cf.push_back(p);
    }
  }
  std::exception_ptr omp_err = nullptr;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(eff_t) if(eff_t > 1 && uniq_lut_cf.size() > 1)
#endif
  for (int64_t ui = 0; ui < static_cast<int64_t>(uniq_lut_cf.size()); ++ui) {
    try {
      bivrf_v03::ensure_imos_lut(*uniq_lut_cf[static_cast<size_t>(ui)]);
    } catch (...) {
#ifdef _OPENMP
#pragma omp critical
#endif
      {
        if (!omp_err) omp_err = std::current_exception();
      }
    }
  }
  if (omp_err) std::rethrow_exception(omp_err);

  std::unique_ptr<bivrf_shap_internal::PreparedShapleyCache> prep(new bivrf_shap_internal::PreparedShapleyCache());
  prep->n_models = n_models;
  prep->n_vars   = n_vars;
  prep->scale    = scale;
  prep->forest_ptrs.assign(cf_ptrs.begin(), cf_ptrs.end());
  prep->w_m_n    = w_m_n;
  prep->v1_i.assign(INTEGER(var1_idx0), INTEGER(var1_idx0) + n_models);
  prep->v2_i.assign(INTEGER(var2_idx0), INTEGER(var2_idx0) + n_models);
  prep->use_imos.assign(static_cast<size_t>(n_models), 0u);
  prep->phi0.assign(static_cast<size_t>(n_models), 0.0);
  prep->v1.resize(static_cast<size_t>(n_models));
  prep->v2.resize(static_cast<size_t>(n_models));

  // Report missing background support from the calling thread after the barrier.
  bool empty_background = false;
  omp_err = nullptr;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(eff_t) if(eff_t > 1 && n_models > 1) reduction(||:empty_background)
#endif
  for (int pi = 0; pi < n_models; ++pi) {
    try {
      bivrf_v03::CachedBivForest& cf = *cf_ptrs[static_cast<size_t>(pi)];
      const double* b1 = bg_p[static_cast<size_t>(prep->v1_i[static_cast<size_t>(pi)])];
      const double* b2 = bg_p[static_cast<size_t>(prep->v2_i[static_cast<size_t>(pi)])];

      const bool u_imos = cf.lut_allowed && cf.imos_safe && cf.lut_ready;
      prep->use_imos[static_cast<size_t>(pi)] = u_imos ? 1u : 0u;
      const size_t nb1 = static_cast<size_t>(cf.lut_nb1);
      const size_t nb2 = static_cast<size_t>(cf.lut_nb2);

      std::vector<bivrf_v03::DoubleDouble> p1(nb1), p2(nb2);
      bivrf_v03::DoubleDouble w_valid;
      bivrf_v03::DoubleDouble phi0_loc;
      if (u_imos) {
        const double* lut = cf.lut_norm.data();
        for (size_t m = 0; m < n_bg; ++m) {
          int32_t r = bivrf_shap_internal::bin_val_safe(cf, false, b1[m]);
          int32_t c = bivrf_shap_internal::bin_val_safe(cf, true,  b2[m]);
          if (r < 0 || c < 0) continue;
          const double wm = w_bg_n[m];
          p1[static_cast<size_t>(r)] += wm;
          p2[static_cast<size_t>(c)] += wm;
          phi0_loc += bivrf_v03::DoubleDouble::mul_double(
            bivrf_v03::DoubleDouble(lut[static_cast<size_t>(c) * nb1 + static_cast<size_t>(r)]), wm);
          w_valid += wm;
        }
      } else {
        std::vector<int32_t> qc;
        std::vector<double> up;
        bivrf_v03::PairEvalStats st;
        // Keep Cycle 1 Shapley arithmetic independent of prediction-only IMOS.
        bool sp_bg = bivrf_v03::eval_cached_pair_core(cf, b1, b2, n_bg, true, 1.0, "auto", 0.65, 1, true, qc, up, st, 0);
        for (size_t m = 0; m < n_bg; ++m) {
          int32_t r = bivrf_shap_internal::bin_val_safe(cf, false, b1[m]);
          int32_t c = bivrf_shap_internal::bin_val_safe(cf, true,  b2[m]);
          if (r < 0 || c < 0) continue;
          double v = sp_bg ? ((qc[m] < 0) ? NA_REAL : up[static_cast<size_t>(qc[m])]) : up[m];
          if (std::isnan(v)) continue;
          const double wm = w_bg_n[m];
          p1[static_cast<size_t>(r)] += wm;
          p2[static_cast<size_t>(c)] += wm;
          phi0_loc += bivrf_v03::DoubleDouble::mul_double(bivrf_v03::DoubleDouble(v), wm);
          w_valid += wm;
        }
      }

      if (!(w_valid.to_double() > 0.0)) {
        empty_background = true;
        continue;
      }
      {
        phi0_loc = bivrf_v03::DoubleDouble::div_dd(phi0_loc, w_valid);
        for (size_t r = 0; r < nb1; ++r) p1[r] = bivrf_v03::DoubleDouble::div_dd(p1[r], w_valid);
        for (size_t c = 0; c < nb2; ++c) p2[c] = bivrf_v03::DoubleDouble::div_dd(p2[c], w_valid);
      }
      prep->phi0[static_cast<size_t>(pi)] = phi0_loc.to_double();

      bivrf_shap_internal::SegSumDD seg1, seg2;
      if (!cf.is_cat1) seg1.build(p1);
      if (!cf.is_cat2) seg2.build(p2);

      // Use subtraction-free direct interval summation when !cf.imos_safe to eliminate cancellation!
      const bool safe_diff = cf.imos_safe;
      std::vector<bivrf_v03::DoubleDouble> acc1(nb1 + 1), acc2(nb2 + 1);
      const uint64_t full_m1 = cf.is_cat1 ? ((cf.ncat1 >= 64) ? ~0ULL : ((1ULL << cf.ncat1) - 1ULL)) : 0ULL;
      const uint64_t full_m2 = cf.is_cat2 ? ((cf.ncat2 >= 64) ? ~0ULL : ((1ULL << cf.ncat2) - 1ULL)) : 0ULL;

      struct MargFrame { int32_t node, r1, r2, c1, c2; uint64_t m1, m2; };
      std::vector<MargFrame> stk;
      stk.reserve(128);

      for (int t = 0; t < cf.ntree; ++t) {
        const int32_t off = cf.tree_offset[t];
        stk.clear();
        stk.push_back({0, 0, static_cast<int32_t>(nb1) - 1, 0, static_cast<int32_t>(nb2) - 1, full_m1, full_m2});
        while (!stk.empty()) {
          MargFrame f = stk.back();
          stk.pop_back();
          const bivrf_v03::CompactNode& nd = cf.cnodes[static_cast<size_t>(off + f.node)];
          if (nd.left < 0) {
            const double lv = (cf.leaf_mode == 0) ? ((nd.val > 0.5) ? 1.0 : 0.0) : nd.val;
            if (lv == 0.0) continue;

            bivrf_v03::DoubleDouble mass1;
            if (!cf.is_cat1) {
              mass1 = seg1.query(f.r1, f.r2);
            } else {
              uint64_t u = f.m1;
              while (u) { int b = bivrf_v03::ctz64_portable(u); mass1 += p1[static_cast<size_t>(b)]; u &= (u - 1ULL); }
            }

            bivrf_v03::DoubleDouble mass2;
            if (!cf.is_cat2) {
              mass2 = seg2.query(f.c1, f.c2);
            } else {
              uint64_t u = f.m2;
              while (u) { int b = bivrf_v03::ctz64_portable(u); mass2 += p2[static_cast<size_t>(b)]; u &= (u - 1ULL); }
            }

            if (!mass2.is_zero()) {
              const bivrf_v03::DoubleDouble contrib1 = bivrf_v03::DoubleDouble::mul_double(mass2, lv);
              if (!cf.is_cat1) {
                if (safe_diff) {
                  acc1[static_cast<size_t>(f.r1)]     += contrib1;
                  acc1[static_cast<size_t>(f.r2 + 1)] -= contrib1;
                } else {
                  for (int32_t r = f.r1; r <= f.r2; ++r) acc1[static_cast<size_t>(r)] += contrib1;
                }
              } else {
                uint64_t u = f.m1;
                while (u) { int b = bivrf_v03::ctz64_portable(u); acc1[static_cast<size_t>(b)] += contrib1; u &= (u - 1ULL); }
              }
            }
            if (!mass1.is_zero()) {
              const bivrf_v03::DoubleDouble contrib2 = bivrf_v03::DoubleDouble::mul_double(mass1, lv);
              if (!cf.is_cat2) {
                if (safe_diff) {
                  acc2[static_cast<size_t>(f.c1)]     += contrib2;
                  acc2[static_cast<size_t>(f.c2 + 1)] -= contrib2;
                } else {
                  for (int32_t c = f.c1; c <= f.c2; ++c) acc2[static_cast<size_t>(c)] += contrib2;
                }
              } else {
                uint64_t u = f.m2;
                while (u) { int b = bivrf_v03::ctz64_portable(u); acc2[static_cast<size_t>(b)] += contrib2; u &= (u - 1ULL); }
              }
            }
          } else {
            int32_t lc = nd.left & bivrf_v03::CHILD_MASK;
            int32_t rc = nd.right;
            if ((nd.left & bivrf_v03::VAR_BIT) == 0) {
              if ((nd.left & bivrf_v03::CAT_BIT) == 0) {
                int32_t b = cf.split_bin[static_cast<size_t>(off + f.node)];
                int32_t lr2 = std::min(f.r2, b);
                if (f.r1 <= lr2) stk.push_back({lc, f.r1, lr2, f.c1, f.c2, f.m1, f.m2});
                int32_t rr1 = std::max(f.r1, b + 1);
                if (rr1 <= f.r2) stk.push_back({rc, rr1, f.r2, f.c1, f.c2, f.m1, f.m2});
              } else {
                uint64_t sm = static_cast<uint64_t>(nd.val);
                uint64_t lm = f.m1 & sm, rm = f.m1 & ~sm;
                if (lm) stk.push_back({lc, f.r1, f.r2, f.c1, f.c2, lm, f.m2});
                if (rm) stk.push_back({rc, f.r1, f.r2, f.c1, f.c2, rm, f.m2});
              }
            } else {
              if ((nd.left & bivrf_v03::CAT_BIT) == 0) {
                int32_t b = cf.split_bin[static_cast<size_t>(off + f.node)];
                int32_t lc2 = std::min(f.c2, b);
                if (f.c1 <= lc2) stk.push_back({lc, f.r1, f.r2, f.c1, lc2, f.m1, f.m2});
                int32_t rc1 = std::max(f.c1, b + 1);
                if (rc1 <= f.c2) stk.push_back({rc, f.r1, f.r2, rc1, f.c2, f.m1, f.m2});
              } else {
                uint64_t sm = static_cast<uint64_t>(nd.val);
                uint64_t lm = f.m2 & sm, rm = f.m2 & ~sm;
                if (lm) stk.push_back({lc, f.r1, f.r2, f.c1, f.c2, f.m1, lm});
                if (rm) stk.push_back({rc, f.r1, f.r2, f.c1, f.c2, f.m1, rm});
              }
            }
          }
        }
      }

      const double d_ntree = static_cast<double>(cf.ntree);
      auto& v1 = prep->v1[static_cast<size_t>(pi)];
      auto& v2 = prep->v2[static_cast<size_t>(pi)];
      v1.resize(nb1);
      v2.resize(nb2);
      if (!cf.is_cat1 && safe_diff) {
        bivrf_v03::DoubleDouble acc;
        for (size_t r = 0; r < nb1; ++r) { acc += acc1[r]; v1[r] = acc.div_double(d_ntree); }
      } else {
        for (size_t r = 0; r < nb1; ++r) v1[r] = acc1[r].div_double(d_ntree);
      }
      if (!cf.is_cat2 && safe_diff) {
        bivrf_v03::DoubleDouble acc;
        for (size_t c = 0; c < nb2; ++c) { acc += acc2[c]; v2[c] = acc.div_double(d_ntree); }
      } else {
        for (size_t c = 0; c < nb2; ++c) v2[c] = acc2[c].div_double(d_ntree);
      }
    } catch (...) {
#ifdef _OPENMP
#pragma omp critical
#endif
      {
        if (!omp_err) omp_err = std::current_exception();
      }
    }
  }
  if (omp_err) std::rethrow_exception(omp_err);
  if (empty_background) {
    stop("Background contains zero valid complete observations with positive weight for at least one model.");
  }

  double ens_phi0 = 0.0;
  for (int pi = 0; pi < n_models; ++pi) {
    ens_phi0 += w_m_n[static_cast<size_t>(pi)] * prep->phi0[static_cast<size_t>(pi)] * scale;
  }
  prep->ens_phi0 = ens_phi0;

  XPtr<bivrf_shap_internal::PreparedShapleyCache> pointer(
    prep.release(), true, bivrf_shap_internal::shap_prep_tag());
  // Extended queries retain this cache without receiving forest owners again.
  // Keep the owning XPtrs reachable for the full lifetime of the raw pointers.
  pointer.attr("forest_owners") = xptrs;
  return pointer;
}

// [[Rcpp::export(rng = false)]]
List bivrf_shapley_query_cpp(List xptrs,
                             SEXP prep_xp,
                             List q_vecs,
                             bool return_interactions = false,
                             int n_threads = 1,
                             bool return_pair_predictions = false) {
  if (TYPEOF(prep_xp) != EXTPTRSXP || R_ExternalPtrTag(prep_xp) != bivrf_shap_internal::shap_prep_tag()) {
    stop("Invalid prepared Shapley cache pointer.");
  }
  auto* prep = reinterpret_cast<bivrf_shap_internal::PreparedShapleyCache*>(R_ExternalPtrAddr(prep_xp));
  if (prep == nullptr || prep->magic != bivrf_shap_internal::PreparedShapleyCache::MAGIC) {
    stop("Null or corrupted prepared Shapley cache pointer.");
  }

  const int n_models = prep->n_models;
  const int n_vars   = prep->n_vars;
  if (xptrs.size() != n_models || q_vecs.size() != n_vars) {
    stop("`xptrs` or `q_vecs` length mismatch against prepared Shapley cache.");
  }

  NumericVector q0 = q_vecs[0];
  const size_t n_q = static_cast<size_t>(q0.size());
  if (n_q > static_cast<size_t>(std::numeric_limits<int>::max())) {
    stop("Query row count exceeds R 32-bit matrix row capacity.");
  }

#ifdef _OPENMP
  const int eff_t = std::max(1, n_threads);
#else
  (void)n_threads;
#endif

  std::vector<NumericVector> q_keep;
  q_keep.reserve(static_cast<size_t>(n_vars));
  std::vector<const double*> q_p(static_cast<size_t>(n_vars));
  for (int v = 0; v < n_vars; ++v) {
    q_keep.push_back(as<NumericVector>(q_vecs[v]));
    if (static_cast<size_t>(q_keep.back().size()) != n_q) stop("Query predictor vector length mismatch.");
    q_p[static_cast<size_t>(v)] = REAL(q_keep.back());
  }

  std::vector<bivrf_v03::CachedBivForest*> cf_ptrs(static_cast<size_t>(n_models));
  for (int pi = 0; pi < n_models; ++pi) {
    cf_ptrs[static_cast<size_t>(pi)] = bivrf_v03::get_checked_cf(xptrs[pi]);
    if (prep->forest_ptrs.size() != static_cast<size_t>(n_models) ||
        prep->forest_ptrs[static_cast<size_t>(pi)] != cf_ptrs[static_cast<size_t>(pi)]) {
      stop("Prepared Shapley cache does not match supplied forest pointers.");
    }
  }

  if (n_q == 0) {
    bivrf_v03::NamedResult res(3 + return_interactions + return_pair_predictions);
    res.add("shapley", NumericMatrix(0, n_vars));
    res.add("baseline", prep->ens_phi0);
    res.add("pred", NumericVector(0));
    if (return_interactions) res.add("interactions", NumericMatrix(0, n_models));
    if (return_pair_predictions) res.add("pair_predictions", NumericMatrix(0, n_models));
    return res.finish();
  }

  std::vector<uint8_t> na_q(n_q, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_t) if(eff_t > 1 && n_q >= 16384)
#endif
  for (int64_t ii = 0; ii < static_cast<int64_t>(n_q); ++ii) {
    size_t q = static_cast<size_t>(ii);
    for (int v = 0; v < n_vars; ++v) {
      if (std::isnan(q_p[static_cast<size_t>(v)][q])) { na_q[q] = 1; break; }
    }
  }

  // Precompute non-IMOS fallback query predictions if any model uses direct/sparse evaluation
  std::vector<std::vector<double>> fb_preds(static_cast<size_t>(n_models));
  std::exception_ptr fb_err = nullptr;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(eff_t) if(eff_t > 1 && n_models > 1)
#endif
  for (int pi = 0; pi < n_models; ++pi) {
    if (prep->use_imos[static_cast<size_t>(pi)]) continue;
    try {
      bivrf_v03::CachedBivForest& cf = *cf_ptrs[static_cast<size_t>(pi)];
      const double* x1q = q_p[static_cast<size_t>(prep->v1_i[static_cast<size_t>(pi)])];
      const double* x2q = q_p[static_cast<size_t>(prep->v2_i[static_cast<size_t>(pi)])];
      std::vector<int32_t> qc;
      std::vector<double> up;
      bivrf_v03::PairEvalStats st;
      bool sp_q = bivrf_v03::eval_cached_pair_core(cf, x1q, x2q, n_q, true, 1.0, "auto", 0.65, 1, true, qc, up, st, 0);
      auto& fp = fb_preds[static_cast<size_t>(pi)];
      fp.assign(n_q, NA_REAL);
      for (size_t q = 0; q < n_q; ++q) {
        if (!na_q[q]) fp[q] = sp_q ? ((qc[q] < 0) ? NA_REAL : up[static_cast<size_t>(qc[q])]) : up[q];
      }
    } catch (...) {
#ifdef _OPENMP
#pragma omp critical
#endif
      {
        if (!fb_err) fb_err = std::current_exception();
      }
    }
  }
  if (fb_err) std::rethrow_exception(fb_err);

  NumericMatrix shap_mat(static_cast<int>(n_q), n_vars);
  NumericVector pred_vec(static_cast<int>(n_q), NA_REAL);
  NumericMatrix inter_mat = return_interactions ? NumericMatrix(static_cast<int>(n_q), n_models) : NumericMatrix(0, 0);
  double* p_shap  = REAL(shap_mat);
  double* p_pred  = REAL(pred_vec);
  double* p_inter = return_interactions ? REAL(inter_mat) : nullptr;
  NumericMatrix pair_predictions = return_pair_predictions
    ? NumericMatrix(static_cast<int>(n_q), n_models) : NumericMatrix(0, 0);
  double* p_pairs = return_pair_predictions ? REAL(pair_predictions) : nullptr;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(eff_t) if(eff_t > 1 && n_q >= 2048)
#endif
  for (int64_t ii = 0; ii < static_cast<int64_t>(n_q); ++ii) {
    size_t q = static_cast<size_t>(ii);
    if (na_q[q]) {
      for (int v = 0; v < n_vars; ++v) p_shap[static_cast<size_t>(v) * n_q + q] = NA_REAL;
      if (return_interactions) {
        for (int pi = 0; pi < n_models; ++pi) p_inter[static_cast<size_t>(pi) * n_q + q] = NA_REAL;
      }
      p_pred[q] = NA_REAL;
      continue;
    }

    for (int v = 0; v < n_vars; ++v) p_shap[static_cast<size_t>(v) * n_q + q] = 0.0;
    double pr_acc = 0.0;
    bool row_bad = false;

    for (int pi = 0; pi < n_models; ++pi) {
      const double wk = prep->w_m_n[static_cast<size_t>(pi)] * prep->scale;
      const int vi1   = prep->v1_i[static_cast<size_t>(pi)];
      const int vi2   = prep->v2_i[static_cast<size_t>(pi)];
      const bivrf_v03::CachedBivForest& cf = *cf_ptrs[static_cast<size_t>(pi)];

      int32_t rq = bivrf_shap_internal::bin_val_safe(cf, false, q_p[static_cast<size_t>(vi1)][q]);
      int32_t cq = bivrf_shap_internal::bin_val_safe(cf, true,  q_p[static_cast<size_t>(vi2)][q]);
      if (rq < 0 || cq < 0 ||
          static_cast<size_t>(rq) >= prep->v1[static_cast<size_t>(pi)].size() ||
          static_cast<size_t>(cq) >= prep->v2[static_cast<size_t>(pi)].size()) {
        row_bad = true;
        break;
      }
      double f_val = prep->use_imos[static_cast<size_t>(pi)]
        ? cf.lut_norm[static_cast<size_t>(cq) * static_cast<size_t>(cf.lut_nb1) + static_cast<size_t>(rq)]
        : fb_preds[static_cast<size_t>(pi)][q];
      if (std::isnan(f_val)) {
        row_bad = true;
        break;
      }
      if (return_pair_predictions) p_pairs[static_cast<size_t>(pi) * n_q + q] = f_val;
      const double e1 = prep->v1[static_cast<size_t>(pi)][static_cast<size_t>(rq)];
      const double e2 = prep->v2[static_cast<size_t>(pi)][static_cast<size_t>(cq)];
      const double phi0_m = prep->phi0[static_cast<size_t>(pi)];
      const double phi1      = 0.5 * ((e1 - phi0_m) + (f_val - e2));
      const double phi2      = 0.5 * ((e2 - phi0_m) + (f_val - e1));
      const double inter_val = f_val - e1 - e2 + phi0_m;

      pr_acc += wk * f_val;
      p_shap[static_cast<size_t>(vi1) * n_q + q] += wk * phi1;
      p_shap[static_cast<size_t>(vi2) * n_q + q] += wk * phi2;
      if (return_interactions) p_inter[static_cast<size_t>(pi) * n_q + q] = wk * inter_val;
    }

    if (row_bad) {
      for (int v = 0; v < n_vars; ++v) p_shap[static_cast<size_t>(v) * n_q + q] = NA_REAL;
      if (return_interactions) {
        for (int pi = 0; pi < n_models; ++pi) p_inter[static_cast<size_t>(pi) * n_q + q] = NA_REAL;
      }
      p_pred[q] = NA_REAL;
    } else {
      p_pred[q] = pr_acc;
    }
  }

  bivrf_v03::NamedResult res(3 + return_interactions + return_pair_predictions);
  res.add("shapley", shap_mat);
  res.add("baseline", prep->ens_phi0);
  res.add("pred", pred_vec);
  if (return_interactions) res.add("interactions", inter_mat);
  if (return_pair_predictions) res.add("pair_predictions", pair_predictions);
  return res.finish();
}

// [[Rcpp::export(rng = false)]]
List bivrf_shapley_esm_cpp(List xptrs,
                           List bg_vecs,
                           NumericVector bg_weights,
                           List q_vecs,
                           IntegerVector var1_idx0,
                           IntegerVector var2_idx0,
                           NumericVector model_weights,
                           double scale = 1.0,
                           bool return_interactions = false,
                           int n_threads = 1) {
  SEXP prep_xp = bivrf_shapley_prepare_cpp(xptrs, bg_vecs, bg_weights, var1_idx0, var2_idx0, model_weights, scale, n_threads);
  return bivrf_shapley_query_cpp(xptrs, prep_xp, q_vecs, return_interactions, n_threads);
}

#include "bivrf_explain.h"

// [[Rcpp::export(rng = false)]]
NumericMatrix bivrf_bootstrap_counts_cpp(NumericVector weights, int replicates, int seed) {
  if (replicates < 0 || replicates == 1) stop("`background_boot` must be zero or at least two.");
  if (seed < 0) stop("`seed` must be a non-negative integer.");
  if (weights.size() == 0) stop("Bootstrap background must be non-empty.");
  if (weights.size() > std::numeric_limits<int>::max()) {
    stop("Bootstrap background exceeds supported matrix row count.");
  }
  std::vector<double> probabilities;
  bivrf_shap_internal::normalize_positive_weights(weights.begin(), weights.size(), "background_weights", probabilities);
  // Draw Kish effective sample size n_eff = (sum w)^2 / sum(w^2) per replicate
  // (equalling n_bg under uniform weights) so unequal-weight bootstrap SEs and
  // Silverman/Scott bandwidths reflect the true effective background sample size.
  bivrf_v03::DoubleDouble sum_sq;
  for (double p : probabilities) {
    sum_sq += bivrf_v03::DoubleDouble::mul_double(bivrf_v03::DoubleDouble(p), p);
  }
  const double sum_sq_d = sum_sq.to_double();
  const double n_eff = (sum_sq_d > 0.0) ? (1.0 / sum_sq_d) : static_cast<double>(probabilities.size());
  const R_xlen_t n_draws = std::max<R_xlen_t>(
    1,
    std::min<R_xlen_t>(weights.size(), static_cast<R_xlen_t>(std::llround(n_eff)))
  );
  std::partial_sum(probabilities.begin(), probabilities.end(), probabilities.begin());
  probabilities.back() = 1.0;
  NumericMatrix counts(static_cast<int>(weights.size()), replicates);
  for (int replicate = 0; replicate < replicates; ++replicate) {
    bivrf_explain_math::Xoshiro256 stream(static_cast<uint64_t>(seed) ^
      (UINT64_C(0x9e3779b97f4a7c15) * static_cast<uint64_t>(replicate + 1)));
    for (R_xlen_t draw = 0; draw < n_draws; ++draw) {
      const auto position = std::upper_bound(probabilities.begin(), probabilities.end(), stream.uniform());
      const size_t index = std::min(static_cast<size_t>(position - probabilities.begin()), probabilities.size() - 1);
      counts(index, replicate) += 1;
    }
  }
  return counts;
}

// [[Rcpp::export(rng = false)]]
SEXP bivrf_explain_prepare_cpp(SEXP point_pointer, List background, NumericVector weights,
                               NumericMatrix counts, double bw_mult, int n_threads = 1) {
  if (!std::isfinite(bw_mult) || bw_mult <= 0) stop("`bw_mult` must be positive finite.");
  for (double value : counts) {
    if (!std::isfinite(value) || value < 0 || value != std::floor(value) || value > INT_MAX) {
      stop("Bootstrap counts must be non-negative finite integers.");
    }
  }
  return bivrf_explain_internal::prepare(point_pointer, background, weights, counts, bw_mult, n_threads);
}

// [[Rcpp::export(rng = false)]]
List bivrf_explain_query_cpp(SEXP pointer, List query_values, List point_result,
                             bool conditional, bool knn, int k_min, int k_nn,
                             int n_threads = 1) {
  if (k_min < 1 || k_nn < 1 || n_threads < 1) stop("Neighbour counts and threads must be positive integers.");
  return bivrf_explain_internal::query(pointer, query_values, point_result,
                                     conditional, knn, k_min, k_nn, n_threads);
}

#include "bivrf_ale.h"

// [[Rcpp::export(rng = false)]]
List bivrf_ale_pair_cpp(SEXP pointer, NumericVector first, NumericVector second,
                       NumericVector weights, NumericVector edges1, NumericVector edges2,
                       int order, int axis, int n_threads = 1, bool reverse_axes = false) {
  return bivrf_ale_internal::evaluate(pointer, first, second, weights, edges1, edges2,
                                      order, axis, n_threads, reverse_axes);
}
