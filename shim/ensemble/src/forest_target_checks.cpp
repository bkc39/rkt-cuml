#include "forest_target_checks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda/stream>
#include <format>
#include <limits>
#include <optional>
#include <string>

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
  // Whether the tree adds up weights.
  bool summed;
  // Whether the targets are less their mean.
  bool centred;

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
  if (s.summed && s.y.least != 0 && !(least >= least_normal<double>)) {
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

// In roundings of the terms. On noisy targets of many columns a forest loses
// 0.01 of its R² at 1,024 and half of it at 64 (plans/layout.md, leg E3).
template <typename T>
double roundings_of(const spread& in) {
  return in.all / (rounding<T> * in.terms);
}

// Below this 'mse's targets are centred, and those of the others refused, which
// no shift leaves the same (decision E3-3).
constexpr double least_uncentred = 65536;
constexpr double least_accepted = 2048;

template <typename T>
void require_resolved(const subject<T>& s, const spread& in) {
  if (roundings_of<T>(in) >= least_accepted) {
    return;
  }
  throw logic_error(std::format(
      "y: varies too little about its mean of {:.3g} for {} in {}; use "
      "#:split-criterion 'mse{}",
      s.mean(), s.name(), dtype<T>(),
      sizeof(T) < sizeof(double) ? ", or float64 for X and y" : ""));
}

// The variance is in squares of the largest target.
template <typename T>
void require_mse(const subject<T>& s, double variance) {
  const double unit = s.largest();
  const double square = unit * s.tree.sum * unit * std::max(s.tree.sum, 1.0);
  if (!(square <= most_sum<T>)) {
    throw too_large<T>(std::format(
        "'mse squares sums of {} up to {:.3g} over a weight of {:.3g}",
        s.centred ? "deviations" : "values", unit, s.tree.sum));
  }
  const double mean = s.mean() / unit;
  const double least = std::min(s.tree.sum, 1.0) * unit * std::sqrt(variance);
  if (!(least >= std::sqrt(least_normal<T>))) {
    throw too_small<T>(std::format(
        "'mse squares sums of a deviation of {:.3g} over a weight of {:.3g}",
        unit * std::sqrt(variance), s.tree.sum));
  }
  // A side's sum is the node's less the other side's, both rounded to T, and
  // its square is over as little as the least weight.
  const double noise = 2 * rounding<T>;
  if (s.summed && variance / noise * (s.tree.least / s.tree.sum) <
                      noise * (variance + (mean * mean))) {
    throw logic_error(std::format(
        "sample-weight: weights from {:.3g} that add up to {:.3g} lose 'mse's "
        "gains in {}; use {}#:bootstrap #t",
        s.tree.least, s.tree.sum, dtype<T>(),
        sizeof(T) < sizeof(double) ? "float64 or " : ""));
  }
}

// What 'mse's targets are to be less. Its gains are the same about any centre,
// but for their rounding.
template <typename T>
std::optional<T> mse_centre(const target_rows<T>& rows, const subject<T>& s,
                            cuda::stream_ref stream) {
  const auto variance_of = [&](const target_rows<T>& of, const subject<T>& t) {
    return variance_over(of, t.mean(), t.largest(), stream);
  };
  const double mean = s.mean() / s.largest();
  const double variance = variance_of(rows, s);
  if (roundings_of<T>({variance, mean * mean}) >= least_uncentred) {
    require_mse(s, variance);
    return std::nullopt;
  }
  target_rows<T> about_mean = rows;
  about_mean.centre = static_cast<T>(s.mean());
  subject<T> centred = s;
  centred.y = profile_targets(about_mean, stream);
  centred.centred = true;
  require_mse(centred, variance_of(about_mean, centred));
  return about_mean.centre;
}

// The rows that a side may be asked to have: those of a leaf, or a share of the
// rows too small to cost a forest its accuracy.
int64_t rows_of_a_side(const tree_weight& tree, int32_t min_samples_leaf) {
  constexpr int64_t leaves = 10000;
  return std::max({int64_t{1}, int64_t{min_samples_leaf}, tree.rows / leaves});
}

// The weights are to blame where equal ones would do.
template <typename T>
logic_error too_small_a_side(const subject<T>& s, const std::string& added,
                             bool weights) {
  return logic_error(std::format(
      "{}: too small for {}: {} splits off no targets that add up to {:.3g} or "
      "less, and one adds {}; rescale {}",
      weights ? "sample-weight" : "y", dtype<T>(), s.name(), least_side<T>,
      added, weights ? "the weights" : "it"));
}

template <typename T>
void require_sides(const subject<T>& s, int64_t rows) {
  // On average, over the positive ones.
  const double unweighted = s.mean() / s.y.positive_share;
  const double each =
      s.summed ? s.mean() * s.tree.sum / static_cast<double>(s.y.positive_rows)
               : unweighted;
  const auto reaches = [&](double one) {
    return one * static_cast<double>(rows) > least_side<T>;
  };
  if (!reaches(each)) {
    throw too_small_a_side(s, std::format("{:.3g} on average", each),
                           reaches(unweighted));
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

// Of the rows that add most_part or less, for the criteria that weigh those.
template <typename T>
double deviance_of(const target_rows<T>& rows, const subject<T>& s,
                   cuda::stream_ref stream, double most_part = any_part) {
  switch (s.criterion) {
    case CUML_ENSEMBLE_CRITERION_POISSON:
      return poisson_deviance(rows, s.mean(), stream);
    case CUML_ENSEMBLE_CRITERION_GAMMA:
      return gamma_deviance(rows, s.mean(), stream, most_part);
    default:
      return inverse_gaussian_deviance(rows, s.mean(), stream, most_part);
  }
}

template <typename T>
double terms_of(const subject<T>& s) {
  const double mean = s.mean();
  const double logarithm = std::max(1.0, std::fabs(std::log(mean)));
  switch (s.criterion) {
    case CUML_ENSEMBLE_CRITERION_POISSON:
      return mean * logarithm;
    case CUML_ENSEMBLE_CRITERION_GAMMA:
      return logarithm;
    default:
      return 1 / (2 * mean);
  }
}

// 'gamma and 'inverse-gaussian measure a target against itself, so the
// smallest may hold most of the deviance, and a side of them alone is lost: so
// two of a side's rows must do.
template <typename T>
void require_small_sides(const target_rows<T>& rows, const subject<T>& s,
                         const spread& in, int64_t rows_of_side,
                         cuda::stream_ref stream) {
  if (s.criterion == CUML_ENSEMBLE_CRITERION_POISSON) {
    return;
  }
  constexpr double most_lost = 0.01;
  const auto keeps = [&](const target_rows<T>& of) {
    const double part =
        least_side<T> / (2.0 * static_cast<double>(rows_of_side));
    return deviance_of(of, s, stream, part) <= most_lost * in.all;
  };
  if (keeps(rows)) {
    return;
  }
  target_rows<T> unweighted = rows;
  unweighted.summed = false;
  throw too_small_a_side(
      s, std::format("as little as {:.3g}", s.y.least_positive * s.tree.least),
      s.summed && keeps(unweighted));
}

template <typename T>
void require_deviance(const target_rows<T>& rows, const subject<T>& s,
                      int32_t min_samples_leaf, cuda::stream_ref stream) {
  const int64_t side = rows_of_a_side(s.tree, min_samples_leaf);
  require_sides(s, side);
  if (const double term = largest_term(s); !(term <= most_sum<T>)) {
    throw logic_error(std::format(
        "y: {}'s terms reach {:.3g} in {}, for values from {:.3g} to {:.3g} "
        "over a weight of {:.3g}; rescale it",
        s.name(), term, dtype<T>(), s.y.least, s.y.most, s.tree.sum));
  }
  const spread in{deviance_of(rows, s, stream), terms_of(s)};
  require_small_sides(rows, s, in, side, stream);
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
std::optional<T> checked_centre(const target_rows<T>& rows,
                                const tree_weight& tree,
                                const forest_options& options,
                                cuda::stream_ref stream) {
  const int32_t criterion = options.criterion;
  require_domain(rows, criterion, stream);
  const subject<T> s{.y = profile_targets(rows, stream),
                     .tree = tree,
                     .criterion = criterion,
                     .summed = rows.summed,
                     .centred = false};
  require_sum_over_trees(s, options.n_estimators);
  if (s.y.least == s.y.most) {
    require_mean(s);
    return std::nullopt;
  }
  if (criterion == CUML_ENSEMBLE_CRITERION_MSE) {
    return mse_centre(rows, s, stream);
  }
  require_deviance(rows, s, options.min_samples_leaf, stream);
  return std::nullopt;
}

template std::optional<float> checked_centre(const target_rows<float>&,
                                             const tree_weight&,
                                             const forest_options&,
                                             cuda::stream_ref);
template std::optional<double> checked_centre(const target_rows<double>&,
                                              const tree_weight&,
                                              const forest_options&,
                                              cuda::stream_ref);

}  // namespace cumlrkt::ensemble
