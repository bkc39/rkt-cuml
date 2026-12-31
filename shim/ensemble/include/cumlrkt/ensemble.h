#ifndef CUMLRKT_ENSEMBLE_H
#define CUMLRKT_ENSEMBLE_H

#include "cumlrkt/api.h"
#include "raftrkt/abi.h"

#ifdef __cplusplus
extern "C" {
#endif

CUMLRKT_API const char* cuml_ensemble_last_error(void);
CUMLRKT_API int cuml_ensemble_last_error_kind(void);
CUMLRKT_API int cuml_ensemble_check_abi(const rr_abi_tag* loaded);
CUMLRKT_API const char* cuml_ensemble_libcuml_version(void);

#ifdef __cplusplus
}
#endif

#endif
