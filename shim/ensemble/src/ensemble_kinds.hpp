#pragma once

#include "cumlrkt/ensemble.h"
#include "cumlrkt/model.hpp"

namespace cumlrkt::ensemble {

inline constexpr model_kind forest_kind{CUML_ENSEMBLE_MODEL_KIND_FOREST,
                                        "forest"};

}  // namespace cumlrkt::ensemble
