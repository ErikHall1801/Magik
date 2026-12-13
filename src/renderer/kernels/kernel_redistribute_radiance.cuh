#pragma once

#include <cstdint>
#include "internal_math.h"
#include "wavefront.h"

namespace magik
{
    void launch_kernel_redistribute_radiance_async(wavefront_state_t& state, stage_t& stage, cudaStream_t user_stream);
}
