#ifndef BIVRF_BLOB_H
#define BIVRF_BLOB_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace bivrf_blob {

static constexpr int32_t  VAR_BIT    = (1 << 30);
static constexpr int32_t  CAT_BIT    = (1 << 29);
static constexpr int32_t  CHILD_MASK = (1 << 29) - 1;

struct alignas(16) CompactNode {
  double  val;
  int32_t left;
  int32_t right;
};

static_assert(std::is_trivially_copyable<CompactNode>::value,
              "CompactNode must be trivially copyable.");
static_assert(sizeof(CompactNode) == 16,
              "CompactNode must occupy exactly 16 bytes.");
static_assert(offsetof(CompactNode, val) == 0,
              "CompactNode::val must be at byte offset 0.");
static_assert(offsetof(CompactNode, left) == 8,
              "CompactNode::left must be at byte offset 8.");
static_assert(offsetof(CompactNode, right) == 12,
              "CompactNode::right must be at byte offset 12.");
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "IEEE-754 binary64 is required for compact_blob.");

static constexpr size_t   HEADER_BYTES     = 64u;
static constexpr size_t   PREFIX_BYTES     = 128u;
static constexpr uint32_t FORMAT_VERSION   = 2u;
static constexpr uint32_t ENDIAN_TAG       = 0x01020304u;
static constexpr uint32_t NODE_WIRE_BYTES  = 16u;
static constexpr uint32_t FLAG_CAT1        = 1u << 0;
static constexpr uint32_t FLAG_CAT2        = 1u << 1;
static constexpr uint32_t FLAG_VALID_MASK  = FLAG_CAT1 | FLAG_CAT2;
static constexpr unsigned char MAGIC[8]    = {'B', 'I', 'V', 'R', 'F', '0', '2', '\0'};

inline bool host_is_little_endian() noexcept {
  const uint32_t probe = 0x01020304u;
  unsigned char b[4];
  std::memcpy(b, &probe, 4);
  return b[0] == 0x04u && b[1] == 0x03u && b[2] == 0x02u && b[3] == 0x01u;
}

inline uint64_t align8(uint64_t n) noexcept {
  return (n + 7ULL) & ~7ULL;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) return false;
  out = a * b;
  return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (b > std::numeric_limits<uint64_t>::max() - a) return false;
  out = a + b;
  return true;
}

inline void write_le32(unsigned char* p, uint32_t v) noexcept {
  if (host_is_little_endian()) {
    std::memcpy(p, &v, 4);
  } else {
    p[0] = static_cast<unsigned char>(v & 0xFFu);
    p[1] = static_cast<unsigned char>((v >> 8) & 0xFFu);
    p[2] = static_cast<unsigned char>((v >> 16) & 0xFFu);
    p[3] = static_cast<unsigned char>((v >> 24) & 0xFFu);
  }
}

inline uint32_t read_le32(const unsigned char* p) noexcept {
  uint32_t v = 0u;
  if (host_is_little_endian()) {
    std::memcpy(&v, p, 4);
  } else {
    v = static_cast<uint32_t>(p[0]) |
        (static_cast<uint32_t>(p[1]) << 8) |
        (static_cast<uint32_t>(p[2]) << 16) |
        (static_cast<uint32_t>(p[3]) << 24);
  }
  return v;
}

inline void write_le_i32(unsigned char* p, int32_t v) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &v, 4);
  write_le32(p, u);
}

inline int32_t read_le_i32(const unsigned char* p) noexcept {
  const uint32_t u = read_le32(p);
  int32_t v = 0;
  std::memcpy(&v, &u, 4);
  return v;
}

inline void write_le64(unsigned char* p, uint64_t v) noexcept {
  if (host_is_little_endian()) {
    std::memcpy(p, &v, 8);
  } else {
    for (int i = 0; i < 8; ++i) {
      p[i] = static_cast<unsigned char>((v >> (8 * i)) & 0xFFULL);
    }
  }
}

inline uint64_t read_le64(const unsigned char* p) noexcept {
  uint64_t v = 0ULL;
  if (host_is_little_endian()) {
    std::memcpy(&v, p, 8);
  } else {
    for (int i = 0; i < 8; ++i) {
      v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
  }
  return v;
}

inline void write_le_f64(unsigned char* p, double d) noexcept {
  uint64_t bits = 0ULL;
  std::memcpy(&bits, &d, 8);
  write_le64(p, bits);
}

inline double read_le_f64(const unsigned char* p) noexcept {
  const uint64_t bits = read_le64(p);
  double d = 0.0;
  std::memcpy(&d, &bits, 8);
  return d;
}

inline void write_le_i32_array(unsigned char* dst, const int32_t* src, size_t n) noexcept {
  if (n == 0) return;
  if (host_is_little_endian()) {
    std::memcpy(dst, src, n * sizeof(int32_t));
  } else {
    for (size_t i = 0; i < n; ++i) write_le_i32(dst + i * 4u, src[i]);
  }
}

inline void read_le_i32_array(int32_t* dst, const unsigned char* src, size_t n) noexcept {
  if (n == 0) return;
  if (host_is_little_endian()) {
    std::memcpy(dst, src, n * sizeof(int32_t));
  } else {
    for (size_t i = 0; i < n; ++i) dst[i] = read_le_i32(src + i * 4u);
  }
}

inline void write_le_f64_array(unsigned char* dst, const double* src, size_t n) noexcept {
  if (n == 0) return;
  if (host_is_little_endian()) {
    std::memcpy(dst, src, n * sizeof(double));
  } else {
    for (size_t i = 0; i < n; ++i) write_le_f64(dst + i * 8u, src[i]);
  }
}

inline void read_le_f64_array(double* dst, const unsigned char* src, size_t n) noexcept {
  if (n == 0) return;
  if (host_is_little_endian()) {
    std::memcpy(dst, src, n * sizeof(double));
  } else {
    for (size_t i = 0; i < n; ++i) dst[i] = read_le_f64(src + i * 8u);
  }
}

inline void write_le_nodes_array(unsigned char* dst, const CompactNode* src, size_t n) noexcept {
  if (n == 0) return;
  if (host_is_little_endian()) {
    std::memcpy(dst, src, n * NODE_WIRE_BYTES);
  } else {
    for (size_t i = 0; i < n; ++i) {
      unsigned char* p = dst + i * NODE_WIRE_BYTES;
      write_le_f64(p + 0u, src[i].val);
      write_le_i32(p + 8u, src[i].left);
      write_le_i32(p + 12u, src[i].right);
    }
  }
}

inline void read_le_nodes_array(CompactNode* dst, const unsigned char* src, size_t n) noexcept {
  if (n == 0) return;
  if (host_is_little_endian()) {
    std::memcpy(dst, src, n * NODE_WIRE_BYTES);
  } else {
    for (size_t i = 0; i < n; ++i) {
      const unsigned char* p = src + i * NODE_WIRE_BYTES;
      dst[i].val   = read_le_f64(p + 0u);
      dst[i].left  = read_le_i32(p + 8u);
      dst[i].right = read_le_i32(p + 12u);
    }
  }
}

struct BlobHeader {
  uint32_t version          = 0u;
  uint32_t endian_tag       = 0u;
  uint32_t prefix_bytes     = 0u;
  uint32_t flags            = 0u;
  int32_t  ntree            = 0;
  int32_t  total_nodes      = 0;
  int32_t  leaf_mode        = 0;
  int32_t  n_class          = 1;
  int32_t  ncat1            = 1;
  int32_t  ncat2            = 1;
  int32_t  n_s1             = 0;
  int32_t  n_s2             = 0;
  int32_t  n_leaf_probs     = 0;
  uint32_t node_record_size = 0u;
  uint64_t off_cnodes       = 0ULL;
  uint64_t off_split_bin    = 0ULL;
  uint64_t off_tree_offset  = 0ULL;
  uint64_t off_all_s1       = 0ULL;
  uint64_t off_all_s2       = 0ULL;
  uint64_t off_leaf_probs   = 0ULL;
  uint64_t total_bytes      = 0ULL;
  uint64_t reserved         = 0ULL;

  bool is_cat1() const noexcept { return (flags & FLAG_CAT1) != 0u; }
  bool is_cat2() const noexcept { return (flags & FLAG_CAT2) != 0u; }
};

inline void write_header(unsigned char* dst, const BlobHeader& h) noexcept {
  std::memset(dst, 0, PREFIX_BYTES);
  std::memcpy(dst + 0u, MAGIC, 8u);
  write_le32(dst + 8u,  h.version);
  write_le32(dst + 12u, h.endian_tag);
  write_le32(dst + 16u, h.prefix_bytes);
  write_le32(dst + 20u, h.flags);
  write_le_i32(dst + 24u, h.ntree);
  write_le_i32(dst + 28u, h.total_nodes);
  write_le_i32(dst + 32u, h.leaf_mode);
  write_le_i32(dst + 36u, h.n_class);
  write_le_i32(dst + 40u, h.ncat1);
  write_le_i32(dst + 44u, h.ncat2);
  write_le_i32(dst + 48u, h.n_s1);
  write_le_i32(dst + 52u, h.n_s2);
  write_le_i32(dst + 56u, h.n_leaf_probs);
  write_le32(dst + 60u, h.node_record_size);
  write_le64(dst + 64u,  h.off_cnodes);
  write_le64(dst + 72u,  h.off_split_bin);
  write_le64(dst + 80u,  h.off_tree_offset);
  write_le64(dst + 88u,  h.off_all_s1);
  write_le64(dst + 96u,  h.off_all_s2);
  write_le64(dst + 104u, h.off_leaf_probs);
  write_le64(dst + 112u, h.total_bytes);
  write_le64(dst + 120u, h.reserved);
}

inline BlobHeader parse_and_validate_header(const unsigned char* raw, uint64_t blob_len) {
  if (raw == nullptr || blob_len < PREFIX_BYTES) {
    throw std::runtime_error("Corrupted or truncated `compact_blob` header.");
  }
  if (std::memcmp(raw, MAGIC, 8u) != 0) {
    throw std::runtime_error("Invalid `compact_blob` magic signature.");
  }
  BlobHeader h;
  h.version          = read_le32(raw + 8u);
  h.endian_tag       = read_le32(raw + 12u);
  h.prefix_bytes     = read_le32(raw + 16u);
  h.flags            = read_le32(raw + 20u);
  h.ntree            = read_le_i32(raw + 24u);
  h.total_nodes      = read_le_i32(raw + 28u);
  h.leaf_mode        = read_le_i32(raw + 32u);
  h.n_class          = read_le_i32(raw + 36u);
  h.ncat1            = read_le_i32(raw + 40u);
  h.ncat2            = read_le_i32(raw + 44u);
  h.n_s1             = read_le_i32(raw + 48u);
  h.n_s2             = read_le_i32(raw + 52u);
  h.n_leaf_probs     = read_le_i32(raw + 56u);
  h.node_record_size = read_le32(raw + 60u);
  h.off_cnodes       = read_le64(raw + 64u);
  h.off_split_bin    = read_le64(raw + 72u);
  h.off_tree_offset  = read_le64(raw + 80u);
  h.off_all_s1       = read_le64(raw + 88u);
  h.off_all_s2       = read_le64(raw + 96u);
  h.off_leaf_probs   = read_le64(raw + 104u);
  h.total_bytes      = read_le64(raw + 112u);
  h.reserved         = read_le64(raw + 120u);

  if (h.version != FORMAT_VERSION) {
    throw std::runtime_error("Unsupported `compact_blob` format version.");
  }
  if (h.endian_tag != ENDIAN_TAG) {
    throw std::runtime_error("Invalid `compact_blob` endianness marker.");
  }
  if (h.prefix_bytes != PREFIX_BYTES || h.node_record_size != NODE_WIRE_BYTES) {
    throw std::runtime_error("Invalid `compact_blob` header or record size.");
  }
  if ((h.flags & ~FLAG_VALID_MASK) != 0u || h.reserved != 0ULL) {
    throw std::runtime_error("Unsupported `compact_blob` flags or reserved header field.");
  }
  if (h.total_bytes != blob_len) {
    throw std::runtime_error("`compact_blob` length does not match header total_bytes.");
  }
  if (h.ntree < 1 || h.total_nodes < 1) {
    throw std::runtime_error("`compact_blob` must contain at least one tree and one node.");
  }
  if (h.leaf_mode < 0 || h.leaf_mode > 2) {
    throw std::runtime_error("Invalid `leaf_mode` in `compact_blob`.");
  }
  if (h.n_class < 1) {
    throw std::runtime_error("Invalid `n_class` in `compact_blob`.");
  }
  if ((h.is_cat1() && (h.ncat1 < 1 || h.ncat1 > 53)) ||
      (h.is_cat2() && (h.ncat2 < 1 || h.ncat2 > 53))) {
    throw std::runtime_error("Categorical `ncat` out of range 1..53 in `compact_blob`.");
  }
  if (h.n_s1 < 0 || h.n_s2 < 0 || h.n_leaf_probs < 0) {
    throw std::runtime_error("Negative section length in `compact_blob`.");
  }
  if (h.is_cat1() && h.n_s1 != 0) {
    throw std::runtime_error("Categorical axis 1 must not carry continuous splits in `compact_blob`.");
  }
  if (h.is_cat2() && h.n_s2 != 0) {
    throw std::runtime_error("Categorical axis 2 must not carry continuous splits in `compact_blob`.");
  }
  if (h.leaf_mode != 2 && h.n_leaf_probs != 0) {
    throw std::runtime_error("Unexpected `leaf_probs` payload for non-probability `compact_blob`.");
  }
  if (h.leaf_mode == 2 && (h.n_leaf_probs % h.n_class) != 0) {
    throw std::runtime_error("`n_leaf_probs` is not divisible by `n_class` in `compact_blob`.");
  }

  uint64_t sz_cnodes = 0ULL, sz_sb = 0ULL, sz_toff = 0ULL;
  uint64_t sz_s1 = 0ULL, sz_s2 = 0ULL, sz_lp = 0ULL;
  if (!checked_mul_u64(static_cast<uint64_t>(h.total_nodes), NODE_WIRE_BYTES, sz_cnodes) ||
      !checked_mul_u64(static_cast<uint64_t>(h.total_nodes), 4ULL, sz_sb) ||
      !checked_mul_u64(static_cast<uint64_t>(h.ntree) + 1ULL, 4ULL, sz_toff) ||
      !checked_mul_u64(static_cast<uint64_t>(h.n_s1), 8ULL, sz_s1) ||
      !checked_mul_u64(static_cast<uint64_t>(h.n_s2), 8ULL, sz_s2) ||
      !checked_mul_u64(static_cast<uint64_t>(h.n_leaf_probs), 8ULL, sz_lp)) {
    throw std::runtime_error("Section size overflow in `compact_blob`.");
  }

  auto check_sec = [&](uint64_t off, uint64_t sz, uint64_t min_off, uint64_t& end_out) {
    if ((off & 7ULL) != 0ULL || off < min_off) {
      throw std::runtime_error("Misaligned or overlapping section offset in `compact_blob`.");
    }
    if (!checked_add_u64(off, sz, end_out) || end_out > blob_len) {
      throw std::runtime_error("Section exceeds `compact_blob` bounds.");
    }
  };

  uint64_t cur_end = PREFIX_BYTES;
  check_sec(h.off_cnodes,      sz_cnodes, cur_end, cur_end);
  check_sec(h.off_split_bin,   sz_sb,     cur_end, cur_end);
  check_sec(h.off_tree_offset, sz_toff,   cur_end, cur_end);
  check_sec(h.off_all_s1,      sz_s1,     cur_end, cur_end);
  check_sec(h.off_all_s2,      sz_s2,     cur_end, cur_end);
  check_sec(h.off_leaf_probs,  sz_lp,     cur_end, cur_end);
  return h;
}

inline void verify_tree_acyclicity(const CompactNode* nodes, int32_t off, int32_t tlen,
                                   std::vector<uint8_t>& visit_state,
                                   std::vector<std::pair<int32_t, uint8_t>>& dfs_stk) {
  visit_state.assign(static_cast<size_t>(tlen), 0u);
  dfs_stk.clear();
  dfs_stk.emplace_back(0, 0u);
  while (!dfs_stk.empty()) {
    auto cur = dfs_stk.back();
    dfs_stk.pop_back();
    const int32_t u = cur.first;
    if (cur.second == 1u) {
      visit_state[static_cast<size_t>(u)] = 2u;
      continue;
    }
    const uint8_t st = visit_state[static_cast<size_t>(u)];
    if (st == 2u) continue;
    if (st == 1u) throw std::runtime_error("Cycle detected in compiled bivariate forest tree.");
    visit_state[static_cast<size_t>(u)] = 1u;
    dfs_stk.emplace_back(u, 1u);
    const CompactNode& nd = nodes[static_cast<size_t>(off + u)];
    if (nd.left >= 0) {
      const int32_t lc = nd.left & CHILD_MASK;
      const int32_t rc = nd.right;
      if (visit_state[static_cast<size_t>(lc)] == 1u || visit_state[static_cast<size_t>(rc)] == 1u) {
        throw std::runtime_error("Cycle detected in compiled bivariate forest tree.");
      }
      if (visit_state[static_cast<size_t>(rc)] == 0u) dfs_stk.emplace_back(rc, 0u);
      if (visit_state[static_cast<size_t>(lc)] == 0u) dfs_stk.emplace_back(lc, 0u);
    }
  }
}

} // namespace bivrf_blob

#endif
