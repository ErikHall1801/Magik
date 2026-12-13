#pragma once

#include <cstdint>
#include "internal_math.h"
#include "wavefront.h"

namespace magik
{
    void launch_kernel_splat_to_renderbuffer_sync(wavefront_state_t& state, stage_t& stage, color_pipeline_descriptor_t &color_pipeline_descriptor, float* d_renderbuffer, cudaStream_t user_stream);
}
