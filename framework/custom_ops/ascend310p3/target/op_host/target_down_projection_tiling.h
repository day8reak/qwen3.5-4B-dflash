#pragma once
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TargetDownProjectionTiling)
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cube);
    TILING_DATA_FIELD_DEF(uint32_t, rows);
    TILING_DATA_FIELD_DEF(uint32_t, tileM);
    TILING_DATA_FIELD_DEF(uint32_t, tileN);
    TILING_DATA_FIELD_DEF(uint32_t, schedule);
    TILING_DATA_FIELD_DEF(uint32_t, layout);
    TILING_DATA_FIELD_DEF(uint32_t, cores);
    TILING_DATA_FIELD_DEF(uint32_t, scratch);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(TargetDownProjection, TargetDownProjectionTiling)
}
