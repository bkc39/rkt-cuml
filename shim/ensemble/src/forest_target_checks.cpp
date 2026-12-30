#include "forest_target_checks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda/stream>
#include <format>
#include <limits>
#include <string>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "cumlrkt/limits.hpp"
#include "cumlrkt/support.hpp"
#include "device_leaves.hpp"
#include "forest_options.hpp"
#include "forest_targets.hpp"
#include "raftrkt/view.hpp"

namespace cumlrkt::ensemble {

namespace {

template <typename T>
constexpr double rounding = std::numeric_limits<T>::epsilon() / 2.0;

template <typename T>
constexpr double least_normal = std::numeric_limits<T>::min();

// A quarter of the largest T, for the rounding of what is added up.
template <typename T>
constexpr double most_sum = most_value<T> / overflow_margin;

// objectives.cuh rejects a side whose targets add up to this or less.
template <typename T>
constexpr double least_side = 10.0 * std::numeric_limits<T>::epsilon();

template <typename T>
std::string dtype() {
  return raftrkt::dtype_name(raftrkt::dtype_code<T>);
}

const char* criterion_name(int32_t criterion) {
  switch (criterion) {
    case CUML_ENSEMBLE_CRITERION_POISSON:
      return "'poisson";
    case CUML_ENSEMBLE_CRITERION_GAMMA:
      return "'gamma";
    case CUML_ENSEMBLE_CRITERION_INVERSE_GAUSSIAN:
      return "'inverse-gaussian";
    default:
      return "'mse";
  }
}

template <typename T>
logic_error too_large(const std::string& what) {
  return logic_error(
      std::format("y: too large for {}: {}; rescale it", dtype<T>(), what));
}

template <typename T>
logic_error too_small(const std::string& what) {
  return logic_error(
      std::format("y: too small for {}: {}; rescale it", dtype<T>(), what));
}

template <typename T>
struct subject {
  target_profile y;
  tree_weight tree;
  int32_t criterion;

  [[nodiscard]] double largest() const {
    return std::max(std::fabs(y.least), std::fabs(y.most));
  }
  [[nodiscard]] double mean() const {
    return y.largest_part + y.other_parts;
  }
  [[nodiscard]] const char* name() const {
    return criterion_name(criterion);
  }
};

// The domain of the criterion's deviance (decision E3-1).
template <typename T>
void require_domain(const target_rows<T>& rows, int32_t criterion,
                    cuda::stream_ref stream) {
  if (criterion == CUML_ENSEMBLE_CRITERION_MSE) {
    return;
  }
  const bool takes_zero = criterion == CUML_ENSEMBLE_CRITERION_POISSON;
  const int64_t i = first_target_below(rows, !takes_zero, stream);
  if (i >= 0) {
    throw logic_error(std::format(
        "y: {} needs targets {}, got {} at row {}", criterion_name(criterion),
        takes_zero ? "of at least 0" : "above 0",
        printed(static_cast<double>(read_one(rows.y, i, stream))), i));
  }
}

// A forest's value is a sum over its trees, in T.
template <typename T>
void require_sum_over_trees(const subject<T>& s, int32_t n_estimators) {
  if (s.largest() * n_estimators > most_sum<T>) {
    throw too_large<T>(std::format(
        "values up to {:.3g} over {}", s.largest(),
        n_estimators == 1 ? "1 tree" : std::format("{} trees", n_estimators)));
  }
}

// Whatever splits it, a leaf is the weighted mean, in double.
template <typename T>
void require_mean(const subject<T>& s) {
  if (!(s.largest() * s.tree.sum <= most_sum<double>)) {
    throw too_large<T>(
        std::format("values up to {:.3g} over a weight of {:.3g}", s.largest(),
                    s.tree.sum));
  }
  const double least = std::fabs(s.y.least) * s.tree.least;
  if (s.tree.summed && s.y.least != 0 && !(least >= least_normal<double>)) {
    throw too_small<T>(std::format("a value of {:.3g} with a weight of {:.3g}",
                                   s.y.least, s.tree.least));
  }
}

// What a tree's splits can gain in all, and the size of the terms whose
// difference each gain is.
struct spread {
  double all;
  double terms;
};

// The least spread, in roundings of its terms (decision E3-3). Nearer to one,
// a tree may lose nearly every split.
constexpr double least_spread = 64;

template <typename T>
void require_resolved(const subject<T>& s, const spread& in) {
  if (in.all >= least_spread * rounding<T> * in.terms) {
    return;
  }
  std::vector<std::string> remedies;
  if (s.criterion == CUML_ENSEMBLE_CRITERION_MSE) {
    remedies.emplace_back("subtract the mean");
  }
  if (sizeof(T) < sizeof(double)) {
    remedies.emplace_back("use float64");
  }
  throw logic_error(std::format(
      "y: varies too little about its mean of {:.3g} for {}{}{}", s.mean(),
      dtype<T>(), remedies.empty() ? "" : "; ", joined(remedies, " or ")));
}

template <typename T>
void require_mse(const target_rows<T>& rows, const subject<T>& s,
                 cuda::stream_ref stream) {
  const double square =
      s.largest() * s.tree.sum * s.largest() * std::max(s.tree.sum, 1.0);
  if (!(square <= most_sum<T>)) {
    throw too_large<T>(std::format(
        "'mse squares sums of values up to {:.3g} over a weight of {:.3g}",
        s.largest(), s.tree.sum));
  }
  const double unit = s.largest();
  const double mean = s.mean() / unit;
  const double variance = variance_over(rows, s.mean(), unit, stream);
  require_resolved(s, {variance, mean * mean});
  const double least = std::min(s.tree.sum, 1.0) * unit * std::sqrt(variance);
  if (!(least >= std::sqrt(least_normal<T>))) {
    throw too_small<T>(std::format(
        "'mse squares sums of a deviation of {:.3g} over a weight of {:.3g}",
        unit * std::sqrt(variance), s.tree.sum));
  }
  // A side's sum is the node's less the other side's, both rounded to T, and
  // its square is over as little as the least weight.
  const double noise = 2 * rounding<T>;
  if (s.tree.summed && variance / noise * (s.tree.least / s.tree.sum) <
                           noise * (variance + (mean * mean))) {
    throw logic_error(std::format(
        "sample-weight: weights from {:.3g} that add up to {:.3g} lose 'mse's "
        "gains in {}; use {}#:bootstrap #t",
        s.tree.least, s.tree.sum, dtype<T>(),
        sizeof(T) < sizeof(double) ? "float64 or " : ""));
  }
}

template <typename T>
void require_sides(const subject<T>& s) {
  // On average, over the positive ones: a side of less is never split off.
  const double each = s.tree.summed ? s.mean() * s.tree.sum /
                                          static_cast<double>(s.y.positive_rows)
                                    : s.mean() / s.y.positive_share;
  if (!(each > least_side<T>)) {
    throw too_small<T>(std::format(
        "{} splits off no targets that add up to {:.3g} or less, and one adds "
        "{:.3g} on average",
        s.name(), least_side<T>, each));
  }
  const double others = s.y.other_parts * s.tree.sum;
  if (!(others > least_side<T>)) {
    throw logic_error(std::format(
        "y: {} splits off no targets that add up to {:.3g} or less in {}, and "
        "all but the largest add up to {:.3g}",
        s.name(), least_side<T>, dtype<T>(), others));
  }
}

template <typename T>
double largest_term(const subject<T>& s) {
  const double w = s.tree.sum;
  const double logarithm = std::max(std::fabs(std::log(s.y.least_positive)),
                                    std::fabs(std::log(s.y.most)));
  switch (s.criterion) {
    case CUML_ENSEMBLE_CRITERION_POISSON:
      return w * s.y.most *
             std::max(1.0, logarithm + std::log(w / s.tree.least));
    case CUML_ENSEMBLE_CRITERION_GAMMA:
      return std::max(w * s.y.most, w * std::max(1.0, logarithm));
    default:
      return std::max({w * s.y.most, w * w, w / s.y.least_positive});
  }
}

template <typename T>
spread spread_of(const target_rows<T>& rows, const subject<T>& s,
                 cuda::stream_ref stream) {
  const double mean = s.mean();
  const double logarithm = std::max(1.0, std::fabs(std::log(mean)));
  switch (s.criterion) {
    case CUML_ENSEMBLE_CRITERION_POISSON:
      return {poisson_deviance(rows, mean, stream), mean * logarithm};
    case CUML_ENSEMBLE_CRITERION_GAMMA:
      return {gamma_deviance(rows, mean, stream), logarithm};
    default:
      return {inverse_gaussian_deviance(rows, mean, stream), 1 / (2 * mean)};
  }
}

template <typename T>
void require_deviance(const target_rows<T>& rows, const subject<T>& s,
                      cuda::stream_ref stream) {
  require_sides(s);
  if (const double term = largest_term(s); !(term <= most_sum<T>)) {
    throw logic_error(std::format(
        "y: {}'s terms reach {:.3g} in {}, for values from {:.3g} to {:.3g} "
        "over a weight of {:.3g}; rescale it",
        s.name(), term, dtype<T>(), s.y.least, s.y.most, s.tree.sum));
  }
  const spread in = spread_of(rows, s, stream);
  require_resolved(s, in);
  const bool squares_weights =
      s.criterion == CUML_ENSEMBLE_CRITERION_INVERSE_GAUSSIAN;
  if (squares_weights && !(s.tree.least >= std::sqrt(least_normal<T>))) {
    throw logic_error(
        std::format("sample-weight: {} squares a weight of {:.3g}, which is 0 "
                    "in {}; rescale the weights",
                    s.name(), s.tree.least, dtype<T>()));
  }
  if (!(in.all * std::min(s.tree.sum, 1.0) >= least_normal<T>)) {
    throw too_small<T>(
        std::format("{}'s gains are {:.3g} at the most", s.name(), in.all));
  }
}

}  // namespace

template <typename T>
void require_targets(const target_rows<T>& rows, const tree_weight& tree,
                     const forest_options& options, cuda::stream_ref stream) {
  const int32_t criterion = options.criterion;
  require_domain(rows, criterion, stream);
  const subject<T> s{profile_targets(rows, stream), tree, criterion};
  require_sum_over_trees(s, options.n_estimators);
  if (s.y.least == s.y.most) {
    require_mean(s);
  } else if (criterion == CUML_ENSEMBLE_CRITERION_MSE) {
    require_mse(rows, s, stream);
  } else {
    require_deviance(rows, s, stream);
  }
}

template void require_targets<float>(const target_rows<float>&,
                                     const tree_weight&, const forest_options&,
                                     cuda::stream_ref);
template void require_targets<double>(const target_rows<double>&,
                                      const tree_weight&, const forest_options&,
                                      cuda::stream_ref);

}  // namespace cumlrkt::ensemble
