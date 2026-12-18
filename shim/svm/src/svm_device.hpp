#pragma once

#include <cstdint>
#include <rmm/cuda_stream_view.hpp>
#include <utility>

namespace cumlrkt::svm {

int64_t first_bad_code(const int32_t* codes, int64_t n, int32_t n_classes,
                       rmm::cuda_stream_view stream);

int64_t count_selected(const int32_t* codes, int64_t n, int32_t negative,
                       int32_t positive, rmm::cuda_stream_view stream);

void select_rows(const int32_t* codes, int64_t n, int32_t negative,
                 int32_t positive, int32_t* rows, rmm::cuda_stream_view stream);

void map_through(int32_t* indices, int64_t n, const int32_t* rows,
                 rmm::cuda_stream_view stream);

template <typename T>
void labels_to(const int32_t* codes, const int32_t* rows, int64_t n,
               int32_t positive, T* out, rmm::cuda_stream_view stream);

template <typename T>
void gather_weights(const T* w, const int32_t* rows, int64_t n, T* out,
                    rmm::cuda_stream_view stream);

template <typename T>
void fold_weights(T* w, const int32_t* codes, const int32_t* rows, int64_t n,
                  const double* class_weight, rmm::cuda_stream_view stream);

template <typename T>
void gather_rows(const T* x, int64_t d, const int32_t* rows, int64_t n,
                 bool column_major, T* out, rmm::cuda_stream_view stream);

template <typename T>
void gather_gram(const T* x, int64_t side, const int32_t* rows, int64_t n,
                 T* out, rmm::cuda_stream_view stream);

template <typename T>
double side_penalty(const int32_t* codes, const int32_t* rows, const T* w,
                    int64_t n, double C, int32_t code, bool rest,
                    rmm::cuda_stream_view stream);

template <typename T>
int64_t first_infinite_penalty(const T* w, int64_t n, double C,
                               rmm::cuda_stream_view stream);

template <typename T>
double penalty_total(const T* w, int64_t n, double C,
                     rmm::cuda_stream_view stream);

template <typename T>
std::pair<double, double> target_extremes(const T* y, const T* w, int64_t n,
                                          double C,
                                          rmm::cuda_stream_view stream);

template <typename T>
int64_t first_asymmetric(const T* x, int64_t n, rmm::cuda_stream_view stream);

int64_t first_outside(const int32_t* idx, int64_t n, int64_t bound,
                      rmm::cuda_stream_view stream);

template <typename T>
double largest_squared_norm(const T* x, int64_t n, int64_t d,
                            rmm::cuda_stream_view stream);

template <typename T>
double absolute_total(const T* x, int64_t n, rmm::cuda_stream_view stream);

template <typename T>
std::pair<int64_t, int64_t> sign_counts(const T* dual, int64_t n,
                                        rmm::cuda_stream_view stream);

template <typename T, typename L>
void threshold_labels(const T* decision, int64_t n, const L* classes, L* out,
                      rmm::cuda_stream_view stream);

}  // namespace cumlrkt::svm
