#pragma once

#include <cstdint>
#include "internal_math.h"
#include "wavefront.h"
#include "stage.h"

namespace magik
{
    void launch_kernel_generate_initial_conditions_async(wavefront_state_t& wavefront_state, cudaStream_t user_stream, stage_t& stage);
}
