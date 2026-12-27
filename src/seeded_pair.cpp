// Numeric two-class probability trees. All IDs in the trace are zero-based.
#include <Rcpp.h>
#include <array>
#include <numeric>
#include <random>
#include <vector>
#include <algorithm>
#include <cstdint>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace seeded_pair {
using Index = std::vector<int>;
using Orders = std::array<Index, 2>;
struct Data {
  std::array<const double*, 2> x;
  const int* y;
  std::array<Index, 2> by_class;
  Orders order;
};
struct Node {
  int left = 0, right = 0, variable = 0;
  double cut = 0, first = 0, second = 0;
};
struct Tree {
  Index counts;
  std::array<double, 2> importance{};
  std::vector<Node> nodes;
};
struct Split {
  double score = -1, cut = 0;
  int variable = 0;
};

// Scan complete tied groups. First candidate wins exact gain ties.
void consider(const Data& data, const Index& count, const Index& rows, int j,
              int begin, int end, int n, int positive, Split& best) {
  const double* x = data.x[j];
  int left = 0, ones = 0;
  for (int i = begin; i + 1 < end; ++i) {
    int row = rows[i];
    left += count[row];
    ones += count[row] * data.y[row];
    double low = x[row], high = x[rows[i + 1]];
    if (low == high) continue;
    int right = n - left;
    double a = ones, b = left - ones, c = positive - ones, d = right - c;
    double score = (a*a + b*b)/left + (c*c + d*d)/right;
    if (score > best.score) {
      double mid = (low + high) / 2.0;
      best = {score, mid == high ? low : mid, j};
    }
  }
}

// Each OpenMP lane owns its storage for the entire forest. Node ranges refer
// to the same observations in both sorted arrays, in predictor-specific order.
struct Workspace {
  Tree tree;
  Orders order;
  Index scratch;
  std::vector<std::pair<int,int>> ranges;
  std::vector<double> prediction;
  void prepare(int n, int draws, int queries) {
    const size_t rows = std::min(static_cast<size_t>(n), size_t(2) * draws);
    tree.counts.resize(n);
    tree.nodes.reserve(rows * 2 - 1);
    ranges.reserve(rows * 2 - 1);
    for (auto& index : order) index.reserve(rows);
    scratch.resize(rows);
    prediction.resize(queries);
  }
};

void grow(const Data& data, uint32_t seed, int draws, int mtry, int minimum, Workspace& work) {
  std::mt19937_64 random(seed);
  Tree& tree = work.tree;
  tree.nodes.clear();
  tree.importance = {};
  std::fill(tree.counts.begin(), tree.counts.end(), 0);
  for (const auto& group : data.by_class) {
    std::uniform_int_distribution<size_t> pick(0, group.size() - 1);
    for (int k = 0; k < draws; ++k) ++tree.counts[group[pick(random)]];
  }
  auto& queue = work.ranges;
  queue.clear();
  for (int j = 0; j < 2; ++j) {
    work.order[j].clear();
    for (int r : data.order[j]) if (tree.counts[r]) work.order[j].push_back(r);
  }
  queue.emplace_back(0, static_cast<int>(work.order[0].size()));
  for (size_t i = 0; i < queue.size(); ++i) {
    const int begin = queue[i].first, end = queue[i].second;
    int total = 0, ones = 0;
    for (int pos = begin; pos < end; ++pos) {
      const int r = work.order[0][pos];
      total += tree.counts[r];
      ones += data.y[r] * tree.counts[r];
    }
    int first = std::uniform_int_distribution<size_t>(0, 1)(random);
    if (mtry == 2) random();
    Split best;
    if (total > minimum && ones > 0 && ones < total) {
      for (int k = 0; k < mtry; ++k) {
        int j = first ^ k;
        consider(data, tree.counts, work.order[j], j, begin, end, total, ones, best);
      }
    }
    Node node;
    if (best.score < 0) {
      int first_count = data.y[0] ? ones : total - ones;
      node.first = double(first_count)/total;
      node.second = double(total - first_count)/total;
    } else {
      node.left = (int)queue.size();
      node.right = node.left + 1;
      node.variable = best.variable;
      const double a = ones, b = total - ones;
      tree.importance[node.variable] += best.score - (a*a + b*b)/total;
      node.cut = best.cut;
      // The split predictor is already partitioned. Stable-partition only the other one.
      const double* xp = data.x[node.variable];
      const auto& sorted = work.order[node.variable];
      int mid = begin;
      while (mid < end && xp[sorted[mid]] <= node.cut) ++mid;
      if (mid == begin || mid == end) throw std::runtime_error("Empty RF child");
      auto& other = work.order[1 - node.variable];
      int left = begin, right = mid;
      for (int pos = begin; pos < end; ++pos) {
        const int row = other[pos];
        work.scratch[xp[row] <= node.cut ? left++ : right++] = row;
      }
      std::copy(work.scratch.begin() + begin, work.scratch.begin() + end, other.begin() + begin);
      queue.emplace_back(begin, mid);
      queue.emplace_back(mid, end);
    }
    tree.nodes.push_back(node);
  }
}

void predict(Workspace& work, const double* query, int rows, bool first_positive) {
  const auto& nodes = work.tree.nodes;
  for (int i = 0; i < rows; ++i) {
    const Node* node = nodes.data();
    while (node->left) {
      double value = query[i + static_cast<size_t>(node->variable) * rows];
      node = &nodes[value <= node->cut ? node->left : node->right];
    }
    work.prediction[i] = first_positive ? node->first : node->second;
  }
}
}

// [[Rcpp::plugins(cpp17)]]
// [[Rcpp::plugins(openmp)]]
// The tree seeds initialise std::mt19937_64 independently of the R random stream.
// [[Rcpp::export(rng = false)]]
Rcpp::List bivrf_fit_exact_cpp(Rcpp::NumericMatrix x, Rcpp::IntegerVector y,
                               int seed, int draws, int mtry, int min_node_size,
                               int num_trees, int n_threads, bool keep_inbag,
                               Rcpp::Nullable<Rcpp::IntegerMatrix> sorted = R_NilValue,
                               Rcpp::Nullable<Rcpp::NumericMatrix> newdata = R_NilValue,
                               bool prediction_only = false) {
  using namespace seeded_pair;
  using namespace Rcpp;
  int n = x.nrow();
  if (num_trees<1 || n_threads<1 || n_threads>12 || x.ncol()!=2 || y.size()!=n || n<2 || seed<1 || draws<1 ||
      mtry<1 || mtry>2 || min_node_size<1) stop("Unsupported RF inputs");
  Data data;
  data.y = y.begin();
  for (int r=0; r<n; ++r) {
    if (y[r]!=0 && y[r]!=1) stop("Binary response required");
    data.by_class[y[r]!=y[0]].push_back(r);
  }
  for (auto& group : data.by_class)
    if (group.size() < size_t(draws)) stop("Invalid balanced class mass");
  for (int j=0; j<2; ++j) {
    data.x[j] = x.begin()+j*n;
    auto& order = data.order[j];
    order.resize(n);
    std::iota(order.begin(), order.end(), 0);
    for (int r : order) if (!R_finite(data.x[j][r])) stop("Finite predictors required");
    if (sorted.isNotNull()) {
      IntegerMatrix ranks(sorted);
      if (ranks.nrow()!=n || ranks.ncol()!=2) stop("Stale order dimensions");
      std::vector<bool> used(n, false);
      for (int i=0; i<n; ++i) {
        int id = ranks(i,j);
        if (id<1 || id>n || used[id-1]) stop("Invalid order mapping");
        order[i] = id-1;
        used[id-1] = true;
        if (i && data.x[j][id-1] < data.x[j][order[i-1]]) stop("Stale pair order");
      }
    } else {
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return data.x[j][a] < data.x[j][b];
      });
    }
  }
  if (prediction_only && (newdata.isNull() || keep_inbag)) stop("Prediction-only mode requires queries and no inbag trace");
  NumericMatrix query = newdata.isNull() ? NumericMatrix(0, 2) : NumericMatrix(newdata);
  if (query.ncol() != 2) stop("Two query columns required");
  for (double value : query) if (!R_finite(value)) stop("Finite RF query required");
  const int queries = query.nrow();
  const double* query_ptr = query.begin();
  const bool first_positive = data.y[0] == 1;
  int actual_threads = 1;
  List trees(prediction_only ? 0 : num_trees);
  NumericVector importance(2), probability(queries);
  const int capacity = std::min(num_trees, n_threads);
  std::vector<Workspace> lanes(capacity);
  std::vector<int> failed(capacity, 0);
  for (auto& lane : lanes) lane.prepare(n, draws, queries);
  for (int start = 0; start < num_trees;) {
    if (start % 64 == 0) checkUserInterrupt();
    const int width = std::min(num_trees - start, capacity);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads>1)
#endif
    for (int k=0; k<width; ++k) {
#ifdef _OPENMP
      if (k==0) actual_threads = omp_get_num_threads();
#endif
      uint32_t tree_seed = uint32_t(seed)*uint32_t(start+k+1);
      try {
        grow(data, tree_seed, draws, mtry, min_node_size, lanes[k]);
        if (queries) predict(lanes[k], query_ptr, queries, first_positive);
      } catch (...) {
        failed[k]=1;
      }
    }
    for (int k=0; k<width; ++k) {
      if (failed[k]) stop("Native tree construction failed");
      const auto& fit = lanes[k].tree;
      // Serial reduction preserves tree order for every thread count.
      for (int i = 0; i < queries; ++i) probability[i] += lanes[k].prediction[i];
      if (prediction_only) continue;
      for (int j=0; j<2; ++j) importance[j] += fit.importance[j];
      size_t size = fit.nodes.size();
      NumericVector left(size), right(size), variable(size), cut(size);
      List terminal(size);
      for (size_t i=0; i<size; ++i) {
        const auto& v = fit.nodes[i];
        left[i]=v.left;
        right[i]=v.right;
        variable[i]=v.variable;
        cut[i]=v.cut;
        terminal[i]= v.left ? NumericVector(0) : NumericVector::create(v.first,v.second);
      }
      trees[start+k] = List::create(_["inbag"]=keep_inbag ? NumericVector(fit.counts.begin(),fit.counts.end()) : NumericVector(0),
                          _["children"]=List::create(left,right), _["variable"]=variable,
                          _["cut"]=cut, _["terminal"]=terminal);
    }
    start += width;
  }
  for (double& value : probability) value /= num_trees;
  return List::create(_["direct_probability"]=probability, _["trees"]=trees, _["actual_threads"]=actual_threads,
                      _["importance"]=importance / num_trees);
}
