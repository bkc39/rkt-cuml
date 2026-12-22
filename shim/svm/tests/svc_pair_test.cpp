#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "cumlrkt/svm.h"
#include "raftrkt/c_api.h"
#include "svm_fixture.hpp"

namespace cumlrkt::test {
namespace {

constexpr int64_t pair_rows = 60;
constexpr int64_t pair_cols = 3;
constexpr int32_t pair_classes = 3;
constexpr double spread = 1.5;
constexpr unsigned pair_seed = 11;
constexpr double heavy = 1e30;
constexpr double heavier = 1e10;
constexpr int dyadic_bits = 8;
constexpr int32_t default_degree = 3;
constexpr double default_tol = 1e-3;
constexpr double default_cache = 1024.0;
constexpr int32_t default_nochange = 1000;
constexpr double weight_step = 0.25;
constexpr int64_t weight_period = 5;
constexpr double asymmetric_value = 0.5;
constexpr double too_long_float = 1e19;
constexpr double too_long_double = 1e160;

const std::vector<int32_t> kernels{CUML_SVM_KERNEL_LINEAR, CUML_SVM_KERNEL_POLY,
                                   CUML_SVM_KERNEL_RBF, CUML_SVM_KERNEL_SIGMOID,
                                   CUML_SVM_KERNEL_PRECOMPUTED};

struct data {
  std::vector<double> x;
  std::vector<int32_t> codes;
  int64_t n;
  int64_t d;
};

data three_classes() {
  std::mt19937 gen(pair_seed);
  std::normal_distribution<double> normal;
  data p{{}, {}, pair_rows, pair_cols};
  for (int64_t i = 0; i < pair_rows; ++i) {
    const auto c = static_cast<int32_t>((i * 7) % pair_classes);
    p.codes.push_back(c);
    for (int64_t j = 0; j < pair_cols; ++j) {
      const double centre = (j == c % pair_cols) ? spread : 0.0;
      p.x.push_back(
          std::ldexp(std::round(std::ldexp(normal(gen) + centre, dyadic_bits)),
                     -dyadic_bits));
    }
  }
  return p;
}

data gram_of(const data& p) {
  data g{std::vector<double>(static_cast<std::size_t>(p.n * p.n)), p.codes, p.n,
         p.n};
  for (int64_t i = 0; i < p.n; ++i) {
    for (int64_t j = 0; j < p.n; ++j) {
      double s = 0.0;
      for (int64_t k = 0; k < p.d; ++k) {
        s += p.x[(i * p.d) + k] * p.x[(j * p.d) + k];
      }
      g.x[(i * p.n) + j] = s;
    }
  }
  return g;
}

data for_kernel(const data& p, int32_t kernel) {
  return kernel == CUML_SVM_KERNEL_PRECOMPUTED ? gram_of(p) : p;
}

std::vector<int32_t> rows_of_pair(const data& p, int32_t a, int32_t b) {
  std::vector<int32_t> rows;
  for (int64_t i = 0; i < p.n; ++i) {
    if (p.codes[i] == a || p.codes[i] == b) {
      rows.push_back(static_cast<int32_t>(i));
    }
  }
  return rows;
}

data gathered(const data& p, const std::vector<int32_t>& rows, int32_t positive,
              bool gram) {
  data g{{}, {}, static_cast<int64_t>(rows.size()), 0};
  g.d = gram ? g.n : p.d;
  for (const int32_t r : rows) {
    g.codes.push_back(p.codes[r] == positive ? 1 : 0);
    if (gram) {
      for (const int32_t c : rows) {
        g.x.push_back(p.x[(static_cast<int64_t>(r) * p.n) + c]);
      }
    } else {
      for (int64_t j = 0; j < p.d; ++j) {
        g.x.push_back(p.x[(static_cast<int64_t>(r) * p.d) + j]);
      }
    }
  }
  return g;
}

struct call {
  int32_t n_classes = 2;
  int32_t negative = 0;
  int32_t positive = 1;
  int32_t kernel = CUML_SVM_KERNEL_RBF;
  std::optional<std::vector<double>> weight = std::nullopt;
  std::optional<std::vector<double>> class_weight = std::nullopt;
  double C = 1.0;
};

template <typename T>
struct fit_out {
  std::string status;
  int32_t empty = -1;
  double gamma = 0.0;
  int32_t n_iter = 0;
  int32_t n_negative = 0;
  int32_t n_positive = 0;
  std::vector<T> sv;
  std::vector<int32_t> support;
  std::vector<T> dual;
  std::vector<T> b;
  int64_t peak = 0;
};

template <typename T>
fit_out<T> run(const data& p, const call& c) {
  const resources res;
  const filled<T> x(res, std::vector<T>(p.x.begin(), p.x.end()), {p.n, p.d});
  const filled<int32_t> codes(res, p.codes, {p.n});
  std::optional<filled<T>> w;
  if (c.weight) {
    w.emplace(res, std::vector<T>(c.weight->begin(), c.weight->end()),
              std::vector<int64_t>{p.n});
  }
  std::optional<filled<double>> cw;
  if (c.class_weight) {
    cw.emplace(
        res, *c.class_weight,
        std::vector<int64_t>{static_cast<int64_t>(c.class_weight->size())});
  }
  fit_out<T> o;
  record out(res);
  int status = RR_OK;
  {
    const allocation_meter meter;
    status = cuml_svm_svc_fit(
        res.handle, x.view(), codes.view(), w ? w->view() : nullptr,
        cw ? cw->view() : nullptr, &out.r, c.n_classes, c.negative, c.positive,
        c.kernel, default_degree, CUML_SVM_GAMMA_SCALE, 0.0, 0.0, c.C,
        default_tol, default_cache, -1, default_nochange, &o.gamma, &o.n_iter,
        &o.n_negative, &o.n_positive, &o.empty);
    o.peak = meter.peak();
  }
  o.status = outcome(status);
  if (status != RR_OK || o.empty != -1) {
    expect_untouched(out);
    return o;
  }
  const bool gram = c.kernel == CUML_SVM_KERNEL_PRECOMPUTED;
  const int32_t first = gram ? 0 : 1;
  if (!gram) {
    o.sv = out.read<T>(0);
  }
  o.support = out.read<int32_t>(first);
  o.dual = out.read<T>(first + 1);
  o.b = out.read<T>(first + 2);
  return o;
}

template <typename T>
std::vector<int32_t> mapped_support(const fit_out<T>& fit,
                                    const std::vector<int32_t>& rows) {
  std::vector<int32_t> mapped;
  mapped.reserve(fit.support.size());
  for (const int32_t s : fit.support) {
    mapped.push_back(rows.empty() ? s : rows[s]);
  }
  return mapped;
}

template <typename T>
void expect_fit_parts(const fit_out<T>& got, const fit_out<T>& want) {
  EXPECT_EQ(got.gamma, want.gamma);
  EXPECT_EQ(got.n_iter, want.n_iter);
  EXPECT_EQ(got.n_negative, want.n_negative);
  EXPECT_EQ(got.n_positive, want.n_positive);
}

template <typename T>
void expect_same_fit(const fit_out<T>& got, const fit_out<T>& want,
                     const std::vector<int32_t>& rows) {
  ASSERT_EQ(got.status, "accepted");
  ASSERT_EQ(want.status, "accepted");
  expect_fit_parts(got, want);
  EXPECT_TRUE(bitwise(got.sv, want.sv));
  EXPECT_TRUE(bitwise(got.dual, want.dual));
  EXPECT_TRUE(bitwise(got.b, want.b));
  EXPECT_EQ(got.support, mapped_support(want, rows));
}

template <typename T>
void pair_is_its_rows() {
  const data base = three_classes();
  for (const int32_t kernel : kernels) {
    SCOPED_TRACE(kernel);
    const bool gram = kernel == CUML_SVM_KERNEL_PRECOMPUTED;
    const data p = for_kernel(base, kernel);
    const std::vector<int32_t> rows = rows_of_pair(p, 0, 2);
    call pair{.n_classes = pair_classes, .negative = 0, .positive = 2};
    pair.kernel = kernel;
    call binary{};
    binary.kernel = kernel;
    expect_same_fit(run<T>(p, pair), run<T>(gathered(p, rows, 2, gram), binary),
                    rows);
  }
}

TEST(svc_pair, a_pair_fit_is_the_fit_on_its_rows_bitwise) {
  CUMLRKT_REQUIRE_GPU();
  pair_is_its_rows<float>();
  pair_is_its_rows<double>();
}

template <typename T>
void rest_is_all_rows() {
  const data base = three_classes();
  for (const int32_t kernel : kernels) {
    SCOPED_TRACE(kernel);
    const data p = for_kernel(base, kernel);
    call ovr{.n_classes = pair_classes, .negative = -1, .positive = 1};
    ovr.kernel = kernel;
    data binary_codes = p;
    for (int32_t& c : binary_codes.codes) {
      c = c == 1 ? 1 : 0;
    }
    call binary{};
    binary.kernel = kernel;
    expect_same_fit(run<T>(p, ovr), run<T>(binary_codes, binary), {});
  }
}

TEST(svc_pair, a_class_against_the_rest_is_a_fit_on_every_row) {
  CUMLRKT_REQUIRE_GPU();
  rest_is_all_rows<float>();
  rest_is_all_rows<double>();
}

template <typename T>
void binary_call_gathers_nothing() {
  data p = three_classes();
  for (int32_t& c : p.codes) {
    c = c == 2 ? 1 : c;
  }
  const fit_out<T> binary = run<T>(p, call{});
  const fit_out<T> selected =
      run<T>(p, call{.n_classes = pair_classes, .negative = 0, .positive = 1});
  expect_same_fit(binary, selected, {});
  EXPECT_EQ(selected.peak - binary.peak,
            p.n * static_cast<int64_t>(sizeof(int32_t)));
}

TEST(svc_pair, the_binary_call_gathers_no_rows) {
  CUMLRKT_REQUIRE_GPU();
  binary_call_gathers_nothing<float>();
  binary_call_gathers_nothing<double>();
}

std::vector<double> stepped_weights(int64_t n) {
  std::vector<double> w;
  w.reserve(static_cast<std::size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    w.push_back(weight_step * static_cast<double>(1 + (i % weight_period)));
  }
  return w;
}

template <typename T>
std::vector<double> folded(const std::vector<double>& w,
                           const std::vector<int32_t>& codes,
                           const std::vector<double>& cw) {
  std::vector<double> out;
  out.reserve(w.size());
  for (std::size_t i = 0; i < w.size(); ++i) {
    out.push_back(static_cast<double>(static_cast<T>(
        static_cast<double>(static_cast<T>(w[i])) * cw[codes[i]])));
  }
  return out;
}

template <typename T>
void fold_is_its_weights() {
  const data base = three_classes();
  const std::vector<double> cw{0.3, 1.7, 2.9};
  const std::vector<double> w = stepped_weights(base.n);
  for (const int32_t kernel : kernels) {
    SCOPED_TRACE(kernel);
    const data p = for_kernel(base, kernel);
    for (const bool weighted : {false, true}) {
      const std::vector<double> given =
          weighted ? w
                   : std::vector<double>(static_cast<std::size_t>(p.n), 1.0);
      call with_cw{.n_classes = pair_classes, .negative = 1, .positive = 2};
      with_cw.kernel = kernel;
      with_cw.class_weight = cw;
      if (weighted) {
        with_cw.weight = w;
      }
      call with_w{.n_classes = pair_classes, .negative = 1, .positive = 2};
      with_w.kernel = kernel;
      with_w.weight = folded<T>(given, p.codes, cw);
      expect_same_fit(run<T>(p, with_cw), run<T>(p, with_w), {});
    }
  }
}

TEST(svc_pair, class_weights_are_the_sample_weights_they_fold_to) {
  CUMLRKT_REQUIRE_GPU();
  fold_is_its_weights<float>();
  fold_is_its_weights<double>();
}

int32_t first_of(const data& p, int32_t code) {
  for (int64_t i = 0; i < p.n; ++i) {
    if (p.codes[i] == code) {
      return static_cast<int32_t>(i);
    }
  }
  return -1;
}

template <typename T>
void messages_name_rows_of_x() {
  data p = three_classes();
  const int32_t r = first_of(p, 2);
  p.x[static_cast<std::size_t>(r * p.d) + 1] = std::nan("");
  const call clean{.n_classes = pair_classes, .negative = 0, .positive = 1};
  EXPECT_EQ(run<T>(p, clean).status, "accepted");
  const call dirty{.n_classes = pair_classes, .negative = 0, .positive = 2};
  EXPECT_EQ(run<T>(p, dirty).status,
            "X: row " + std::to_string(r) +
                ", column 1: expected a finite value, got nan");
  data g = gram_of(three_classes());
  g.x[static_cast<std::size_t>(r * g.n) + first_of(g, 0)] = asymmetric_value;
  call gram = dirty;
  gram.kernel = CUML_SVM_KERNEL_PRECOMPUTED;
  EXPECT_EQ(run<T>(g, gram).status.rfind(
                std::format("X: element ({}, {}) is ", first_of(g, 0), r), 0),
            0U);
  std::vector<double> w(static_cast<std::size_t>(p.n), 1.0);
  w[static_cast<std::size_t>(r)] = -1.0;
  call weighted = dirty;
  weighted.weight = w;
  EXPECT_EQ(run<T>(three_classes(), weighted).status,
            "sample-weight: negative weight -1 at row " + std::to_string(r));
  data large = three_classes();
  large.x[static_cast<std::size_t>(r * large.d)] =
      std::is_same_v<T, float> ? too_long_float : too_long_double;
  EXPECT_EQ(run<T>(large, dirty)
                .status.rfind("X: row " + std::to_string(r) +
                                  ": expected a squared norm of at most",
                              0),
            0U);
  data nan_gram = gram_of(three_classes());
  const int32_t r0 = rows_of_pair(nan_gram, 0, 0).at(1);
  nan_gram.x[static_cast<std::size_t>(r * nan_gram.n) + r0] = std::nan("");
  EXPECT_EQ(
      run<T>(nan_gram, gram).status,
      std::format("X: row {}, column {}: expected a finite value, got nan", r,
                  r0));
}

TEST(svc_pair, a_sub_fit_names_rows_of_x) {
  CUMLRKT_REQUIRE_GPU();
  messages_name_rows_of_x<float>();
  messages_name_rows_of_x<double>();
}

struct empty_case {
  call c;
  int32_t want;
};

TEST(svc_pair, an_empty_side_is_reported_not_fitted) {
  CUMLRKT_REQUIRE_GPU();
  const data p = three_classes();
  std::vector<double> only_one(static_cast<std::size_t>(p.n), 0.0);
  std::vector<double> no_two(static_cast<std::size_t>(p.n), 1.0);
  for (int64_t i = 0; i < p.n; ++i) {
    only_one[i] = p.codes[i] == 1 ? 1.0 : 0.0;
    no_two[i] = p.codes[i] == 2 ? 0.0 : 1.0;
  }
  const std::vector<double> none(static_cast<std::size_t>(p.n), 0.0);
  const std::vector<empty_case> table{
      {{.n_classes = 3, .negative = -1, .positive = 1, .weight = only_one}, -2},
      {{.n_classes = 3, .negative = -1, .positive = 2, .weight = no_two}, 2},
      {{.n_classes = 3, .negative = 0, .positive = 2, .weight = no_two}, 2},
      {{.n_classes = 3, .negative = 0, .positive = 1, .weight = no_two}, -1},
      {{.n_classes = 3, .negative = 2, .positive = 1, .weight = no_two}, 2},
      {{.n_classes = 3, .negative = -1, .positive = 0, .weight = none}, 0}};
  for (const empty_case& e : table) {
    EXPECT_EQ(run<double>(p, e.c).empty, e.want)
        << e.c.negative << " against " << e.c.positive;
  }
}

struct refusal {
  call c;
  std::string prefix;
};

TEST(svc_pair, the_problem_and_class_weights_are_refused_before_a_fit) {
  CUMLRKT_REQUIRE_GPU();
  const data p = three_classes();
  data four = p;
  four.codes[3] = 3;
  const std::vector<refusal> table{
      {{.n_classes = 1, .negative = 0, .positive = 1},
       "n-classes: expected at least 2"},
      {{.n_classes = 3, .negative = 0, .positive = 3},
       "positive: expected a class code below n-classes"},
      {{.n_classes = 3, .negative = 1, .positive = 1},
       "negative: expected -1 or a class code other than positive"},
      {{.n_classes = 3, .negative = -2, .positive = 1},
       "negative: expected -1 or a class code other than positive"},
      {{.n_classes = 2, .negative = 0, .positive = 1},
       "y: row 2: expected a class code 0 or 1"},
      {{.n_classes = 3,
        .negative = 0,
        .positive = 1,
        .class_weight = std::vector<double>{1.0, 1.0}},
       "class-weight: expected 3 elements, got 2"},
      {{.n_classes = 3,
        .negative = 0,
        .positive = 1,
        .class_weight = std::vector<double>{1.0, 0.0, 1.0}},
       "class-weight: class 1: expected a finite positive value, got 0"},
      {{.n_classes = 3,
        .negative = 0,
        .positive = 1,
        .class_weight =
            std::vector<double>{1.0, std::numeric_limits<double>::infinity(),
                                1.0}},
       "class-weight: class 1: expected a finite positive value, got inf"},
  };
  for (const refusal& r : table) {
    SCOPED_TRACE(r.prefix);
    const std::string got = run<double>(p, r.c).status;
    EXPECT_EQ(got.rfind(r.prefix, 0), 0U) << got;
  }
  EXPECT_EQ(
      run<double>(four, {.n_classes = 3, .negative = 0, .positive = 1}).status,
      "y: row 3: expected a class code from 0 to 2");
}

TEST(svc_pair, an_overflowing_fold_and_penalty_are_refused) {
  CUMLRKT_REQUIRE_GPU();
  const data p = three_classes();
  const int32_t r = first_of(p, 1);
  std::vector<double> w(static_cast<std::size_t>(p.n), 1.0);
  w[static_cast<std::size_t>(r)] = heavy;
  EXPECT_EQ(
      run<float>(p, {.n_classes = 3,
                     .negative = 0,
                     .positive = 1,
                     .weight = w,
                     .class_weight = std::vector<double>{1.0, heavier, 1.0}})
          .status,
      "class-weight: row " + std::to_string(r) +
          ": the weight times its class weight overflows float32; "
          "rescale the class weights");
  const std::string got =
      run<float>(p, {.n_classes = 3,
                     .negative = 0,
                     .positive = 1,
                     .class_weight = std::vector<double>{1.0, 3e38, 1.0},
                     .C = 10.0})
          .status;
  EXPECT_EQ(got.rfind("class-weight: row " + std::to_string(r) +
                          ": C*w overflows float32",
                      0),
            0U)
      << got;
}

}  // namespace
}  // namespace cumlrkt::test
