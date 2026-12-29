#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "cumlrkt/ensemble.h"
#include "ensemble_fixture.hpp"
#include "forest_fit_fixture.hpp"
#include "raftrkt/core.h"

namespace cumlrkt::test {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr float weight_2_60 = 0x1p60F;
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

template <typename T>
struct spoiled {
  const char* name;
  std::function<void(fit_call<T>&)> spoil;
  std::string message;
};

template <typename T>
void expect_a_refusal(const resources& res, const spoiled<T>& row) {
  fit_call<T> call(res, {});
  row.spoil(call);
  EXPECT_EQ(call.run(), row.message);
  EXPECT_EQ(call.kind, RR_ERROR_LOGIC);
  EXPECT_EQ(call.model.state, RR_DEPOSIT_OPEN);
  EXPECT_EQ(call.importances.state, RR_DEPOSIT_OPEN);
}

// Each is a logic error with this message, and the next fit works.
template <typename T>
void expect_refusals(const std::vector<spoiled<T>>& table) {
  const resources res;
  for (const spoiled<T>& row : table) {
    SCOPED_TRACE(row.name);
    expect_a_refusal(res, row);
  }
  fit_call<T> call(res, {});
  EXPECT_EQ(call.run(), "accepted");
}

template <typename T, typename V>
std::vector<V> but(std::vector<V> values, std::size_t at, T value) {
  values.at(at) = static_cast<V>(value);
  return values;
}

TEST(RandomForestChecks, AShapeOrADtypeOutOfRangeIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  using call = fit_call<float>;
  constexpr int64_t too_many_columns = (int64_t{1} << 24) + 1;
  constexpr int64_t too_many_rows = int64_t{1} << 31;
  const auto reshaped = [](int64_t n, int64_t d) {
    return [=](call& c) {
      c.x.shape[0] = n;
      c.x.shape[1] = d;
      c.x.strides[0] = d;
      c.x.strides[1] = 1;
    };
  };
  expect_refusals<float>({
      {"int32 X", [](call& c) { c.x.dtype = RR_DTYPE_INT32; },
       "X: expected float32 or float64, got int32"},
      {"no rows", reshaped(0, 4), "X: expected at least 1 row, got 0"},
      {"no columns", reshaped(default_rows, 0),
       "X: expected at least 1 column, got 0"},
      {"too many rows", reshaped(too_many_rows, 1),
       "X: 2147483648 rows do not fit the index type"},
      {"too many columns", reshaped(1, too_many_columns),
       "X: expected at most 16777216 columns, got 16777217"},
      {"a stride", [](call& c) { ++c.x.strides[0]; },
       "X: expected row-major, got strided 256x4"},
      {"too few codes", [](call& c) { --c.codes.shape[0]; },
       "y: expected 256 elements, got 255"},
      {"float codes", [](call& c) { c.codes.dtype = RR_DTYPE_FLOAT32; },
       "y: expected int32, got float32"},
      {"too few weights",
       [](call& c) { c.weigh(std::vector<float>(default_rows - 1, 1)); },
       "sample-weight: expected 256 elements, got 255"},
      {"weights of the other dtype",
       [](call& c) {
         c.weigh(every_row<float>(1));
         c.weights->dtype = RR_DTYPE_FLOAT64;
       },
       "sample-weight: expected float32, got float64"},
      {"too few class weights", [](call& c) { c.weigh_classes({1, 2}); },
       "class-weight: expected 3 elements, got 2"},
      {"one class", [](call& c) { c.n_classes = 1; },
       "n-classes: expected at least 2, got 1"},
      {"balanced and class weights",
       [](call& c) {
         c.weigh_classes({1, 2, 3});
         c.balanced = true;
       },
       "class-weight: expected none with balanced"},
  });
}

template <typename Field, typename Value>
std::function<void(fit_call<float>&)> with(Field field, Value value) {
  return [=](fit_call<float>& c) { c.options.*field = value; };
}

TEST(RandomForestChecks, AnOptionOutOfRangeIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  using o = ensemble::forest_options;
  using call = fit_call<float>;
  constexpr int32_t mse = 2;
  constexpr double zero_in_float32 = 1e-60;
  constexpr double past_float32 = 1e39;
  constexpr double half = 0.5;
  constexpr int32_t too_many_bins = 1025;
  constexpr double less_than_a_row = 0.001;
  const auto count = [](double m) {
    return [=](call& c) {
      c.options.max_features_mode = CUML_ENSEMBLE_MAX_FEATURES_COUNT;
      c.options.max_features = m;
    };
  };
  expect_refusals<float>({
      {"a regression criterion", with(&o::criterion, mse),
       "split-criterion: unknown code 2"},
      {"a negative criterion", with(&o::criterion, -1),
       "split-criterion: unknown code -1"},
      {"no trees", with(&o::n_estimators, 0),
       "n-estimators: expected at least 1, got 0"},
      {"depth 0", with(&o::max_depth, 0),
       "max-depth: expected at least 1, or -1 for no limit, got 0"},
      {"depth -2", with(&o::max_depth, -2),
       "max-depth: expected at least 1, or -1 for no limit, got -2"},
      {"one leaf", with(&o::max_leaf_nodes, 1),
       "max-leaf-nodes: expected at least 2, or -1 for no limit, got 1"},
      {"an unknown max-features mode", with(&o::max_features_mode, 2),
       "max-features: unknown mode 2"},
      {"a ratio of 0", with(&o::max_features, 0.0),
       "max-features: expected greater than 0, got 0"},
      {"a ratio that is 0 in float32", with(&o::max_features, zero_in_float32),
       "max-features: expected greater than 0, got 1e-60"},
      {"a ratio past 1", with(&o::max_features, 1 + half),
       "max-features: expected at most 1, got 1.5"},
      {"a NaN ratio", with(&o::max_features, nan),
       "max-features: expected greater than 0, got nan"},
      {"0 columns", count(0),
       "max-features: expected a whole number from 1 to the 4 columns of X, "
       "got 0"},
      {"5 columns of 4", count(4 + 1),
       "max-features: expected a whole number from 1 to the 4 columns of X, "
       "got 5"},
      {"half a column", count(1 + half),
       "max-features: expected a whole number from 1 to the 4 columns of X, "
       "got 1.5"},
      {"no bins", with(&o::n_bins, 0), "n-bins: expected at least 1, got 0"},
      {"1025 bins", with(&o::n_bins, too_many_bins),
       "n-bins: expected at most 1024, got 1025"},
      {"leaves of 0 rows", with(&o::min_samples_leaf, 0),
       "min-samples-leaf: expected at least 1, got 0"},
      {"splits of 1 row", with(&o::min_samples_split, 1),
       "min-samples-split: expected at least 2, got 1"},
      {"a negative decrease", with(&o::min_impurity_decrease, -1.0),
       "min-impurity-decrease: expected a finite value of at least 0, got -1"},
      {"a NaN decrease", with(&o::min_impurity_decrease, nan),
       "min-impurity-decrease: expected a finite value of at least 0, got nan"},
      {"a decrease past float32", with(&o::min_impurity_decrease, past_float32),
       "min-impurity-decrease: expected at most 3.4028234663852886e+38, got "
       "1e+39"},
      {"max-samples 0", with(&o::max_samples, 0.0),
       "max-samples: expected greater than 0, got 0"},
      {"max-samples 2", with(&o::max_samples, 1.0 + 1),
       "max-samples: expected at most 1, got 2"},
      {"a sample that rounds to no rows",
       with(&o::max_samples, less_than_a_row),
       "max-samples: 0.001 of 256 rows is none"},
      {"max-samples without bootstrap",
       [](call& c) {
         c.options.bootstrap = false;
         c.options.max_samples = half;
       },
       "max-samples: given without bootstrap; expected 1.0"},
      {"no streams", with(&o::n_streams, 0),
       "n-streams: expected at least 1, got 0"},
      {"batch 0", with(&o::max_batch_size, 0),
       "max-batch-size: expected at least 1, got 0"},
      {"a negative batch", with(&o::max_batch_size, -1),
       "max-batch-size: expected at least 1, got -1"},
  });
}

TEST(RandomForestChecks, ACodeOutsideTheClassesIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  using call = fit_call<double>;
  const auto code = [](std::size_t row, int32_t c) {
    return [=](call& k) { k.codes_like(but(k.labels, row, c)); };
  };
  constexpr std::size_t some_row = 5;
  constexpr std::size_t last_row = default_rows - 1;
  expect_refusals<double>({
      {"k", code(some_row, 3),
       "y: row 5: expected a class code from 0 to 2, got 3"},
      {"negative", code(last_row, -1),
       "y: row 255: expected a class code from 0 to 2, got -1"},
  });
}

template <typename T>
void refuses_non_finite_features() {
  using call = fit_call<T>;
  constexpr std::size_t row_7_column_2 = (7 * 4) + 2;
  const auto value = [](double v, bool col_major) {
    return [=](call& c) {
      c.features_like(but(c.features, row_7_column_2, v), col_major);
    };
  };
  expect_refusals<T>({
      {"NaN", value(nan, false),
       "X: row 7, column 2: expected a finite value, got nan"},
      {"-inf, column-major", value(-infinity, true),
       "X: row 7, column 2: expected a finite value, got -inf"},
  });
}

TEST(RandomForestChecks, ANonFiniteFeatureIsNamedByRowAndColumn) {
  CUMLRKT_REQUIRE_GPU();
  refuses_non_finite_features<float>();
  refuses_non_finite_features<double>();
}

TEST(RandomForestChecks, AWeightThatCannotCountIsRefused) {
  CUMLRKT_REQUIRE_GPU();
  using call = fit_call<double>;
  constexpr double huge = 1e300;
  constexpr double tiny = 1e-200;
  constexpr double half_of_float64 = 0x1p1015;
  constexpr double most_of_float64 = 1e308;
  constexpr std::size_t some_row = 9;
  const auto weight = [](double w) {
    return [=](call& c) { c.weigh(but(every_row<double>(1), some_row, w)); };
  };
  const auto every = [](double w, bool balanced) {
    return [=](call& c) {
      c.weigh(every_row(w));
      c.balanced = balanced;
    };
  };
  expect_refusals<double>({
      {"a NaN weight", weight(nan),
       "sample-weight: element 9: expected a finite value, got nan"},
      {"a negative weight", weight(-1),
       "sample-weight: element 9: expected at least 0, got -1"},
      {"weights of 0", every(0, false),
       "sample-weight: expected a positive sum, got 0"},
      {"a class weight of 0", [](call& c) { c.weigh_classes({1, 0, 2}); },
       "class-weight: class 1: expected a finite positive value, got 0"},
      {"an infinite class weight",
       [](call& c) { c.weigh_classes({1, 1, infinity}); },
       "class-weight: class 2: expected a finite positive value, got inf"},
      {"a product past float64",
       [](call& c) {
         c.weigh(but(every_row<double>(1), 4, huge));
         c.codes_like(but(c.labels, 4, 2));
         c.weigh_classes({1, 1, huge});
       },
       "class-weight: row 4: the weight times its class weight overflows "
       "float64; rescale the class weights"},
      {"a product below float64",
       [](call& c) {
         c.weigh(but(every_row<double>(1), 4, tiny));
         c.codes_like(but(c.labels, 4, 2));
         c.weigh_classes({1, 1, tiny});
       },
       "class-weight: row 4: the weight times its class weight is 0 in "
       "float64; rescale the class weights"},
      {"balanced weights past float64", every(most_of_float64, true),
       "sample-weight: the weights' sum overflows float64; rescale them"},
      {"a sum past float64", every(most_of_float64, false),
       "sample-weight: the weights add up to inf; rescale them"},
      {"a sum past half of float64", every(half_of_float64, false),
       "sample-weight: the weights add up to 8.98846567431158e+307; rescale "
       "them"},
      {"a subnormal sum",
       every(std::numeric_limits<double>::denorm_min(), false),
       "sample-weight: the weights add up to 1.265e-321; rescale them"},
  });
}

TEST(RandomForestChecks, WeightsThatXsDtypeCannotDivideByAreRefused) {
  CUMLRKT_REQUIRE_GPU();
  using call = fit_call<float>;
  const auto classes = [](double w) {
    return [=](call& c) {
      c.weigh_classes({w, w, w});
      c.options.bootstrap = false;
    };
  };
  const auto one_of = [](float w, float others) {
    return [=](call& c) {
      constexpr std::size_t some_row = 7;
      c.weigh(but(every_row(others), some_row, w));
      c.options.bootstrap = false;
    };
  };
  constexpr double large_sum = 0x1p123;
  constexpr double large_reciprocal = 0x1p119;
  constexpr double small_sum = 0x1p-136;
  constexpr float small = 0x1p-130F;
  constexpr float small_others = 0x1p-120F;
  constexpr float small_share = 0x1p-80F;
  expect_refusals<float>({
      {"a sum past float32", classes(large_sum),
       "class-weight: weights from 1.0633823966279327e+37 that add up to "
       "2.722258935367508e+39 lose their "
       "impurities in float32; rescale them"},
      {"a sum whose reciprocal is subnormal", classes(large_reciprocal),
       "class-weight: weights from 6.64613997892458e+35 that add up to "
       "1.7014118346046923e+38 lose their "
       "impurities in float32; rescale them"},
      {"a weight below float32", classes(small_sum),
       "class-weight: weights from 1.1479437019748901e-41 that add up to "
       "2.938735877055719e-39 lose their "
       "impurities in float32; rescale them"},
      {"a weight whose reciprocal is past float32", one_of(small, small_others),
       "sample-weight: weights from 7.346839692639297e-40 that add up to "
       "1.9184141273816659e-34 lose their impurities in float32; rescale "
       "them"},
      {"a weight below float32 beside the sum",
       one_of(small_share, weight_2_60),
       "sample-weight: weights from 8.271806125530277e-25 that add up to "
       "293994983674745978880 lose their impurities in float32; rescale them"},
  });
}

void expect_a_split(fit_call<float>& call, int32_t criterion) {
  call.options.criterion = criterion;
  call.options.bootstrap = false;
  ASSERT_EQ(call.run(), "accepted");
  EXPECT_GT(call.importance_values()[0], 0);
}

class RandomForestCriteria : public ::testing::TestWithParam<int32_t> {};
INSTANTIATE_TEST_SUITE_P(Both, RandomForestCriteria,
                         ::testing::Values(CUML_ENSEMBLE_CRITERION_GINI,
                                           CUML_ENSEMBLE_CRITERION_ENTROPY));

TEST_P(RandomForestCriteria, WeightsJustWithinTheLimitsSplit) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  for (const double w : {0x1p-126, 0x1p118}) {
    SCOPED_TRACE(w);
    fit_call<float> call(res, {});
    call.weigh_classes({w, w, w});
    expect_a_split(call, GetParam());
  }
}

TEST_P(RandomForestCriteria, AWeightJustWithinTheSumsReachSplits) {
  CUMLRKT_REQUIRE_GPU();
  constexpr float least = 0x1p-58F;
  const resources res;
  fit_call<float> call(res, {});
  std::vector<float> weights;
  std::ranges::transform(
      call.labels, std::back_inserter(weights),
      [](int32_t c) { return c == 1 ? least : weight_2_60; });
  call.weigh(weights);
  expect_a_split(call, GetParam());
}

// Three times its own weight is past float64, and its balanced weight is not.
TEST(RandomForestChecks, AClassOfMostOfTheWeightIsBalanced) {
  CUMLRKT_REQUIRE_GPU();
  constexpr double most = 7e307;
  constexpr double others = 1e290;
  constexpr std::size_t some_row = 9;
  const resources res;
  fit_call<double> call(res, {});
  call.weigh(but(every_row(others), some_row, most));
  call.balanced = true;
  EXPECT_EQ(call.run(), "accepted");
}

// The code is an answer, and no error, for the caller to name the class.
void expect_no_weight_for(int32_t code, fit_call<float>& call) {
  EXPECT_EQ(call.run(), "accepted");
  EXPECT_EQ(call.empty_class, code);
  EXPECT_EQ(call.model.state, RR_DEPOSIT_OPEN);
  EXPECT_EQ(call.importances.state, RR_DEPOSIT_OPEN);
}

TEST(RandomForestChecks, TheFirstBalancedClassOfNoWeightIsAnswered) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  fit_call<float> call(res, {.k = 4});
  call.balanced = true;
  std::vector<float> weights;
  std::ranges::transform(
      call.labels, std::back_inserter(weights),
      [](int32_t c) { return c == 1 || c == 2 ? 0.0F : 1.0F; });
  call.weigh(weights);
  expect_no_weight_for(1, call);

  std::ranges::replace(call.labels, 3, 0);
  call.codes_like(std::vector<int32_t>(call.labels));
  call.weigh(every_row<float>(1));
  expect_no_weight_for(3, call);
}

TEST(RandomForestChecks, TheOptionsBoundATreesLeavesAndItsBatch) {
  CUMLRKT_REQUIRE_GPU();
  const resources res;
  const auto size = [&](int32_t depth, int32_t leaves) {
    fit_call<float> call(res, {});
    call.options.max_depth = depth;
    call.options.max_leaf_nodes = leaves;
    const ensemble::forest_size s = call.checked().size;
    return std::pair{s.leaves, s.batch};
  };
  using bounds = std::pair<int64_t, int64_t>;
  constexpr int64_t every_batch = default_rows / 2;
  EXPECT_EQ(size(-1, -1), bounds(default_rows, every_batch));
  EXPECT_EQ(size(3, -1), bounds(8, every_batch));
  EXPECT_EQ(size(3, 6), bounds(6, 2));
  // Past the bits of an int64.
  for (const int32_t deep : {31, 64, 100}) {
    EXPECT_EQ(size(deep, -1), bounds(default_rows, every_batch)) << deep;
  }
}

// Its weights are spent on the draws.
TEST(RandomForestChecks, ABootstrapTakesWeightsBelowXsDtype) {
  CUMLRKT_REQUIRE_GPU();
  constexpr double small = 0x1p-136;
  const resources res;
  fit_call<float> drawn(res, {});
  drawn.weigh_classes({small, small, small});
  EXPECT_EQ(drawn.run(), "accepted");
}

TEST(RandomForestChecks, ProductsThatCumlIndexesByIntAreRefused) {
  CUMLRKT_REQUIRE_GPU();
  using call = fit_call<float>;
  constexpr int32_t many = 5'000'000;
  constexpr int32_t more = 20'000'000;
  expect_refusals<float>({
      {"leaf values", [](call& c) { c.n_classes = many; },
       "max-batch-size: 511 nodes of 5000000 classes at once are more than "
       "2147483647 values"},
      {"counts",
       [](call& c) {
         c.n_classes = more;
         c.options.max_leaf_nodes = 2;
       },
       "n-bins: 128 bins of 20000000 classes are more than 2147483647 counts"},
  });
}

}  // namespace
}  // namespace cumlrkt::test
