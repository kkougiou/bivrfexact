#ifndef BIVRF_EXPLAIN_MATH_H
#define BIVRF_EXPLAIN_MATH_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace bivrf_explain_math {

// Each replicate has its own SplitMix64-initialised xoshiro256** stream.
struct Xoshiro256 {
  uint64_t state[4];
  static uint64_t rotate(uint64_t value, int shift) {
    return (value << shift) | (value >> (64 - shift));
  }
  explicit Xoshiro256(uint64_t seed) {
    for (uint64_t& word : state) {
      seed += UINT64_C(0x9e3779b97f4a7c15);
      uint64_t value = seed;
      value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
      value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
      word = value ^ (value >> 31);
    }
  }
  uint64_t next() {
    const uint64_t result = rotate(state[1] * 5, 7) * 9;
    const uint64_t shifted = state[1] << 17;
    state[2] ^= state[0]; state[3] ^= state[1];
    state[1] ^= state[2]; state[0] ^= state[3];
    state[2] ^= shifted; state[3] = rotate(state[3], 45);
    return result;
  }
  double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
};

struct KernelDiagnostics {
  double ess = NA_REAL;
  double bandwidth_ratio = NA_REAL;
  double log_density = NA_REAL;
};

struct ConditionalAxis {
  std::vector<double> values;
  std::vector<size_t> sorted;
  bool categorical = false;

  ConditionalAxis() = default;
  ConditionalAxis(const std::vector<double>& input, bool is_categorical)
    : values(input), categorical(is_categorical) {
    for (size_t index = 0; index < values.size(); ++index) {
      if (std::isfinite(values[index])) sorted.push_back(index);
    }
    std::stable_sort(sorted.begin(), sorted.end(), [&](size_t left, size_t right) {
      return values[left] < values[right];
    });
  }

  double bandwidth(const std::vector<double>& weights, double multiplier,
                   bool frequency_weights, size_t sample_size) const {
    double mass = 0, mean = 0, squares = 0;
    for (size_t index : sorted) {
      mass += weights[index];
      mean += weights[index] * values[index];
      squares += weights[index] * weights[index];
    }
    if (!(mass > 0)) return 0;
    mean /= mass;
    double variance = 0;
    for (size_t index : sorted) {
      const double delta = values[index] - mean;
      variance += (weights[index] / mass) * delta * delta;
    }
    const double effective = frequency_weights ? static_cast<double>(sample_size)
      : mass * mass / squares;
    if (effective <= 1 || variance == 0) return 0;
    variance /= 1 - 1 / effective;
    return multiplier * 1.06 * std::sqrt(variance) * std::pow(effective, -0.2);
  }

  // Counts encode actual multinomial multiplicities. Null means one observation
  // per row in the point estimate. Ties prefer the lower coordinate.
  void nearest_into(double query, int k,
                    const std::vector<double>& weights, const double* counts,
                    std::vector<std::pair<size_t, int>>& selected) const {
    selected.clear();
    const auto middle = std::lower_bound(sorted.begin(), sorted.end(), query,
      [&](size_t index, double value) { return values[index] < value; });
    int64_t left = static_cast<int64_t>(middle - sorted.begin()) - 1;
    size_t right = static_cast<size_t>(middle - sorted.begin());
    while (k > 0 && (left >= 0 || right < sorted.size())) {
      const bool choose_left = left >= 0 && (right == sorted.size() ||
        std::abs(query - values[sorted[static_cast<size_t>(left)]]) <=
        std::abs(query - values[sorted[right]]));
      const size_t index = choose_left ? sorted[static_cast<size_t>(left--)] : sorted[right++];
      if (!(weights[index] > 0)) continue;
      const int available = counts ? static_cast<int>(counts[index]) : 1;
      const int used = std::min(k, available);
      if (used > 0) selected.emplace_back(index, used);
      k -= used;
    }
  }

  std::vector<std::pair<size_t, int>> nearest(double query, int k,
      const std::vector<double>& weights, const double* counts) const {
    std::vector<std::pair<size_t, int>> selected;
    nearest_into(query, k, weights, counts, selected);
    return selected;
  }

  double kernel(double query, const std::vector<double>& weights,
                const double* counts, double h, int k_min, int k_nn,
                bool knn, std::vector<std::pair<size_t, double>>& output,
                KernelDiagnostics* diag = nullptr,
                const double* log_weights = nullptr,
                std::vector<std::pair<size_t, int>>* selected_scratch = nullptr) const {
    output.clear();
    const auto log_w = [&](size_t idx) noexcept -> double {
      return log_weights ? log_weights[idx] : std::log(weights[idx]);
    };
    const auto marginal = [&]() {
      output.clear();
      for (size_t index : sorted) if (weights[index] > 0) output.emplace_back(index, weights[index]);
    };
    const double h_fixed = h;
    double bw_ratio = NA_REAL;
    double log_dens = NA_REAL;
    bool absent_level = false;
    if (categorical) {
      const auto first = std::lower_bound(sorted.begin(), sorted.end(), query,
        [&](size_t index, double value) { return values[index] < value; });
      double stratum_mass = 0.0;
      for (auto position = first; position != sorted.end() && values[*position] == query; ++position) {
        if (weights[*position] > 0) {
          output.emplace_back(*position, weights[*position]);
          stratum_mass += weights[*position];
        }
      }
      absent_level = output.empty();
      if (absent_level) {
        marginal();
        bw_ratio = INFINITY;
        log_dens = -INFINITY;
      } else {
        bw_ratio = 0.0;
        log_dens = (stratum_mass > 0.0) ? std::log(stratum_mass) : -INFINITY;
      }
    } else if (!std::isfinite(query)) {
      marginal();
    } else {
      std::vector<std::pair<size_t, int>> local_selected;
      auto& selected = selected_scratch ? *selected_scratch : local_selected;
      nearest_into(query, knn ? k_nn : k_min, weights, counts, selected);
      if (diag != nullptr) {
        const double d_k = selected.empty() ? INFINITY
          : std::abs(query - values[selected.back().first]);
        bw_ratio = (h_fixed > 0.0 && std::isfinite(h_fixed))
          ? (d_k / h_fixed)
          : (d_k == 0.0 ? 0.0 : INFINITY);
        if (h_fixed > 0.0 && std::isfinite(h_fixed)) {
          if (!selected.empty()) {
            const size_t nearest_idx = selected.front().first;
            const double d_near = std::abs(query - values[nearest_idx]);
            const double log_w_near = log_w(nearest_idx);
            const double extra_term = std::max(0.0, 50.0 - std::min(0.0, log_w_near));
            const double extra = h_fixed * std::sqrt(2.0 * extra_term);
            const double radius = std::hypot(d_near, extra) * (1.0 + 1e-12) + 1e-12 * h_fixed;
            const auto f_lo = std::isfinite(radius)
              ? std::lower_bound(sorted.begin(), sorted.end(), query - radius,
                  [&](size_t index, double value) { return values[index] < value; })
              : sorted.begin();
            const auto f_hi = std::isfinite(radius)
              ? std::upper_bound(f_lo, sorted.end(), query + radius,
                  [&](double value, size_t index) { return value < values[index]; })
              : sorted.end();
            double max_lp = -INFINITY;
            for (auto pos = f_lo; pos != f_hi; ++pos) {
              const size_t idx = *pos;
              if (!(weights[idx] > 0.0)) continue;
              const double z = (values[idx] - query) / h_fixed;
              const double lp = log_w(idx) - 0.5 * z * z;
              if (lp > max_lp) max_lp = lp;
            }
            if (std::isfinite(max_lp)) {
              double sum_e = 0.0;
              for (auto pos = f_lo; pos != f_hi; ++pos) {
                const size_t idx = *pos;
                if (!(weights[idx] > 0.0)) continue;
                const double z = (values[idx] - query) / h_fixed;
                sum_e += std::exp(log_w(idx) - 0.5 * z * z - max_lp);
              }
              log_dens = (sum_e > 0.0) ? (max_lp + std::log(sum_e)) : -INFINITY;
            } else {
              log_dens = -INFINITY;
            }
          } else {
            log_dens = -INFINITY;
          }
        } else {
          double exact_mass = 0.0;
          const auto first = std::lower_bound(sorted.begin(), sorted.end(), query,
            [&](size_t index, double value) { return values[index] < value; });
          for (auto pos = first; pos != sorted.end() && values[*pos] == query; ++pos) {
            if (weights[*pos] > 0.0) exact_mass += weights[*pos];
          }
          log_dens = (exact_mass > 0.0) ? std::log(exact_mass) : -INFINITY;
        }
      }
      if (knn) {
        for (const auto& entry : selected) {
          output.emplace_back(entry.first, counts
            ? weights[entry.first] * entry.second / counts[entry.first] : weights[entry.first]);
        }
      } else {
        if (!selected.empty()) h = std::max(h, std::abs(query - values[selected.back().first]));
        if (!std::isfinite(h)) {
          marginal();
        } else {
          double maximum_log = -INFINITY;
          const auto first = std::lower_bound(sorted.begin(), sorted.end(), query - 4 * h,
            [&](size_t index, double value) { return values[index] < value; });
          const auto last = std::upper_bound(first, sorted.end(), query + 4 * h,
            [&](double value, size_t index) { return value < values[index]; });
          for (auto position = first; position != last; ++position) {
            const size_t index = *position;
            if (!(weights[index] > 0)) continue;
            const double z = h > 0 ? (values[index] - query) / h : 0;
            maximum_log = std::max(maximum_log, log_w(index) - 0.5 * z * z);
          }
          for (auto position = first; position != last; ++position) {
            const size_t index = *position;
            if (!(weights[index] > 0)) continue;
            const double z = h > 0 ? (values[index] - query) / h : 0;
            output.emplace_back(index, std::exp(log_w(index) - 0.5 * z * z - maximum_log));
          }
        }
      }
    }
    double mass = 0;
    for (const auto& entry : output) mass += entry.second;
    if (!(mass > 0)) {
      marginal();
      for (const auto& entry : output) mass += entry.second;
    }
    double squares = 0;
    for (auto& entry : output) { entry.second /= mass; squares += entry.second * entry.second; }
    const double ess_val = absent_level ? 0 : 1 / squares;
    if (diag != nullptr) {
      diag->ess = ess_val;
      diag->bandwidth_ratio = bw_ratio;
      diag->log_density = log_dens;
    }
    return ess_val;
  }
};

} // namespace bivrf_explain_math
#endif
