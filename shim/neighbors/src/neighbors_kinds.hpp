#pragma once

#include "cumlrkt/model.hpp"
#include "cumlrkt/neighbors.h"

namespace cumlrkt::neighbors {

inline constexpr model_kind ivfflat_kind{CUML_NEIGHBORS_MODEL_KIND_IVFFLAT,
                                         "ivfflat"};
inline constexpr model_kind ivfpq_kind{CUML_NEIGHBORS_MODEL_KIND_IVFPQ,
                                       "ivfpq"};
inline constexpr model_kind rbc_kind{CUML_NEIGHBORS_MODEL_KIND_RBC, "rbc"};

}  // namespace cumlrkt::neighbors
