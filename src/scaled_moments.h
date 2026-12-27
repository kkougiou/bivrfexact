#ifndef BIVRF_SCALED_MOMENTS_H
#define BIVRF_SCALED_MOMENTS_H

#include <limits>

namespace bivrf_moments {

// Weighted Welford increment on the current scale, shared by both ensemble paths.
// Some platforms and emulators give long double only the range of double.
inline long double scaled_increment(long double x, long double old_mean,
                                    long double new_mean, long double weight,
                                    long double scale) noexcept {
  if (scale > std::numeric_limits<double>::max() / 2.0L) {
    // Opposite signs can make the unscaled difference unrepresentable.
    const auto difference = [x, scale](long double mean) {
      if ((x < 0) != (mean < 0)) return x / scale - mean / scale;
      return (x - mean) / scale;
    };
    return weight * difference(old_mean) * difference(new_mean);
  }
  if (scale < std::numeric_limits<double>::min()) {
    // A subnormal scale need not have a finite reciprocal.
    return weight * ((x - old_mean) / scale) * ((x - new_mean) / scale);
  }
  // Preserve the established rounding order for ordinary predictions.
  const long double inverse = 1.0L / scale;
  return weight * ((x - old_mean) * inverse) * ((x - new_mean) * inverse);
}

} // namespace bivrf_moments

#endif
