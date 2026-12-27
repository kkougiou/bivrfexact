#ifndef BIVRF_EXACT_INT128_H
#define BIVRF_EXACT_INT128_H

#include <cmath>
#include <cstdint>
#include <limits>

namespace bivrf_v03 {

// Unsigned arithmetic implements two's-complement carries without signed overflow.
struct ExactInt128 {
  int64_t hi = 0;
  uint64_t lo = 0;

  static int64_t signed_high(uint64_t value) noexcept {
    return value <= static_cast<uint64_t>(INT64_MAX)
      ? static_cast<int64_t>(value) : -1 - static_cast<int64_t>(~value);
  }

  ExactInt128& operator+=(const ExactInt128& other) noexcept {
    const uint64_t previous = lo;
    lo += other.lo;
    hi = signed_high(static_cast<uint64_t>(hi) +
                     static_cast<uint64_t>(other.hi) + (lo < previous));
    return *this;
  }

  ExactInt128 operator-() const noexcept {
    ExactInt128 result;
    result.lo = ~lo + 1;
    result.hi = signed_high(~static_cast<uint64_t>(hi) + (result.lo == 0));
    return result;
  }

  ExactInt128& operator-=(const ExactInt128& other) noexcept {
    return *this += -other;
  }

  static ExactInt128 encode(double value, int exponent, bool probability) noexcept {
    ExactInt128 result;
    if (value == 0 || !std::isfinite(value)) return result;
    if (probability) {
      if (value < 0.0 || value > 1.0) return result;
      result.lo = static_cast<uint64_t>(std::llround(std::ldexp(value, 56)));
      return result;
    }
    int value_exponent = 0;
    const double fraction = std::frexp(std::abs(value), &value_exponent);
    const uint64_t mantissa = static_cast<uint64_t>(std::ldexp(fraction, 53));
    const int shift = value_exponent - 53 + exponent;
    if (shift >= 128) {
      return result;
    } else if (shift >= 64) {
      result.hi = signed_high(mantissa << (shift - 64));
    } else if (shift > 0) {
      result.lo = mantissa << shift;
      result.hi = signed_high(mantissa >> (64 - shift));
    } else if (shift > -64) {
      result.lo = mantissa >> (-shift);
    }
    return value < 0 ? -result : result;
  }

  // Shared bit-exact IEEE-754 RNE rounding from exact Euclidean quotient/remainder.
  static double finish_mean_rne(uint64_t qhi, uint64_t qlo, uint64_t remainder,
                                uint32_t denominator, int scale_exponent,
                                bool negative) noexcept {
    int bits = 0;
#if defined(__GNUC__) || defined(__clang__)
    if (qhi != 0) {
      bits = 128 - __builtin_clzll(qhi);
    } else if (qlo != 0) {
      bits = 64 - __builtin_clzll(qlo);
    }
#else
    for (uint64_t word = qhi ? qhi : qlo; word; word >>= 1) ++bits;
    if (qhi) bits += 64;
#endif
    if (bits == 0 && remainder == 0) return 0.0;

    uint64_t mantissa = 0;
    int binary_exponent = bits - 1;
    bool round_up = false;
    if (bits > 53) {
      const int shift = bits - 53;
      mantissa = shift >= 64 ? qhi >> (shift - 64)
        : (qlo >> shift) | (qhi << (64 - shift));
      const int half_bit = shift - 1;
      const bool half = half_bit >= 64
        ? ((qhi >> (half_bit - 64)) & 1) != 0 : ((qlo >> half_bit) & 1) != 0;
      bool below_half = remainder != 0;
      if (half_bit >= 64) {
        const int high_bits = half_bit - 64;
        below_half = below_half || qlo != 0 ||
          (high_bits > 0 && (qhi & ((uint64_t(1) << high_bits) - 1)) != 0);
      } else if (half_bit > 0) {
        below_half = below_half || (qlo & ((uint64_t(1) << half_bit) - 1)) != 0;
      }
      round_up = half && (below_half || (mantissa & 1));
    } else {
      mantissa = qlo;
      if (bits == 0) {
        binary_exponent = 0;
        do {
          remainder *= 2;
          --binary_exponent;
        } while (remainder < denominator);
        remainder -= denominator;
        mantissa = 1;
        bits = 1;
      }
      if (remainder == 0) {
        mantissa <<= (53 - bits);
        round_up = false;
      } else {
        for (int index = bits; index < 53; ++index) {
          remainder *= 2;
          mantissa = (mantissa << 1) | (remainder >= denominator);
          if (remainder >= denominator) remainder -= denominator;
        }
        round_up = remainder * 2 > denominator ||
          (remainder * 2 == denominator && (mantissa & 1));
      }
    }
    if (round_up) ++mantissa;
    const double result = std::ldexp(static_cast<double>(mantissa),
                                     binary_exponent - 52 - scale_exponent);
    return negative ? -result : result;
  }

  // Portable 4-word uint32_t division fallback (retained for non-int128 hosts & parity tests).
  double mean_portable(uint32_t denominator, int scale_exponent) const noexcept {
    if (denominator == 0u) return 0.0;
    const bool negative = hi < 0;
    const ExactInt128 magnitude = negative ? -*this : *this;
    const uint64_t upper = static_cast<uint64_t>(magnitude.hi);
    uint32_t words[4] = {
      static_cast<uint32_t>(upper >> 32), static_cast<uint32_t>(upper),
      static_cast<uint32_t>(magnitude.lo >> 32), static_cast<uint32_t>(magnitude.lo)
    };
    uint64_t remainder = 0;
    for (int index = 0; index < 4; ++index) {
      const uint64_t dividend = (remainder << 32) | words[index];
      words[index] = static_cast<uint32_t>(dividend / denominator);
      remainder = dividend % denominator;
    }
    const uint64_t qhi = (static_cast<uint64_t>(words[0]) << 32) | words[1];
    const uint64_t qlo = (static_cast<uint64_t>(words[2]) << 32) | words[3];
    return finish_mean_rne(qhi, qlo, remainder, denominator, scale_exponent, negative);
  }

#ifdef __SIZEOF_INT128__
  // Native unsigned __int128 division path (GCC/Clang 64-bit, -Wpedantic clean via __extension__).
  double mean_u128(uint32_t denominator, int scale_exponent) const noexcept {
    __extension__ typedef unsigned __int128 u128_t;
    if (denominator == 0u) return 0.0;
    const bool negative = hi < 0;
    const ExactInt128 magnitude = negative ? -*this : *this;
    uint64_t qhi = 0, qlo = 0, remainder = 0;
    if (magnitude.hi == 0) {
      qlo = magnitude.lo / denominator;
      remainder = magnitude.lo % denominator;
    } else {
      const u128_t mag = (static_cast<u128_t>(static_cast<uint64_t>(magnitude.hi)) << 64) |
                         static_cast<u128_t>(magnitude.lo);
      const u128_t d = static_cast<u128_t>(denominator);
      const u128_t q = mag / d;
      remainder = static_cast<uint64_t>(mag % d);
      qhi = static_cast<uint64_t>(q >> 64);
      qlo = static_cast<uint64_t>(q);
    }
    return finish_mean_rne(qhi, qlo, remainder, denominator, scale_exponent, negative);
  }
#endif

  // Divide by the tree count before rounding the binary significand. This avoids
  // dependence on whether the platform supplies 64-bit or 80-bit long double.
  double mean(uint32_t denominator, int scale_exponent) const noexcept {
#ifdef __SIZEOF_INT128__
    return mean_u128(denominator, scale_exponent);
#else
    return mean_portable(denominator, scale_exponent);
#endif
  }
};

static_assert(sizeof(ExactInt128) == 16, "ExactInt128 must use two 64-bit words.");

// Portable IEEE-754 double-double (~106-bit significand) arithmetic providing
// identical precision across x86-64, Apple Silicon ARM64, aarch64, and MSVC.
struct DoubleDouble {
  double hi = 0.0;
  double lo = 0.0;

  static inline void two_sum(double a, double b, double& s, double& e) noexcept {
    s = a + b;
    const double v = s - a;
    e = (a - (s - v)) + (b - v);
  }

  static inline void two_prod(double a, double b, double& p, double& e) noexcept {
    p = a * b;
    e = std::fma(a, b, -p);
  }

  DoubleDouble() noexcept = default;
  explicit DoubleDouble(double x) noexcept : hi(x), lo(0.0) {}
  DoubleDouble(double h, double l) noexcept : hi(h), lo(l) {}

  inline DoubleDouble& operator+=(double b) noexcept {
    double s = 0.0, e = 0.0;
    two_sum(hi, b, s, e);
    const double l = lo + e;
    two_sum(s, l, hi, lo);
    return *this;
  }

  inline DoubleDouble& operator-=(double b) noexcept {
    return (*this += -b);
  }

  inline DoubleDouble& operator+=(const DoubleDouble& b) noexcept {
    double s = 0.0, e = 0.0;
    two_sum(hi, b.hi, s, e);
    double t = 0.0, f = 0.0;
    two_sum(lo, b.lo, t, f);
    e += t;
    two_sum(s, e, s, e);
    e += f;
    two_sum(s, e, hi, lo);
    return *this;
  }

  inline DoubleDouble& operator-=(const DoubleDouble& b) noexcept {
    return (*this += DoubleDouble(-b.hi, -b.lo));
  }

  static inline DoubleDouble mul_dd(const DoubleDouble& a, const DoubleDouble& b) noexcept {
    double p = 0.0, e = 0.0;
    two_prod(a.hi, b.hi, p, e);
    e += a.hi * b.lo + a.lo * b.hi;
    double h = 0.0, l = 0.0;
    two_sum(p, e, h, l);
    return DoubleDouble(h, l);
  }

  static inline DoubleDouble mul_double(const DoubleDouble& a, double b) noexcept {
    double p = 0.0, e = 0.0;
    two_prod(a.hi, b, p, e);
    e += a.lo * b;
    double h = 0.0, l = 0.0;
    two_sum(p, e, h, l);
    return DoubleDouble(h, l);
  }

  static inline DoubleDouble div_dd(const DoubleDouble& a, const DoubleDouble& b) noexcept {
    const double q1 = a.hi / b.hi;
    const DoubleDouble qb = mul_double(b, q1);
    DoubleDouble r = a;
    r -= qb;
    const double q2 = r.hi / b.hi;
    const DoubleDouble q2b = mul_double(b, q2);
    r -= q2b;
    const double q3 = r.hi / b.hi;
    double s1 = 0.0, e1 = 0.0;
    two_sum(q1, q2, s1, e1);
    double h = 0.0, l = 0.0;
    two_sum(s1, e1 + q3, h, l);
    return DoubleDouble(h, l);
  }

  inline double div_double(double d) const noexcept {
    const double q1 = hi / d;
    double p_hi = 0.0, p_lo = 0.0;
    two_prod(q1, d, p_hi, p_lo);
    double r_hi = 0.0, r_lo = 0.0;
    two_sum(hi, -p_hi, r_hi, r_lo);
    const double q2 = (r_hi + (r_lo + lo - p_lo)) / d;
    return q1 + q2;
  }

  inline double to_double() const noexcept {
    return hi + lo;
  }

  inline bool is_zero() const noexcept {
    return hi == 0.0 && lo == 0.0;
  }
};

} // namespace bivrf_v03

#endif
