#pragma once

#include <cstdint>
#include "internal_math.h"
#include "wavefront.h"

namespace magik
{
    void launch_kernel_generate_free_queue_async(wavefront_state_t& wavefront_state, uint32_t threads_per_block, cudaStream_t user_stream);

    void launch_kernel_assign_from_free_queue_async(wavefront_state_t& state, wavefront_settings_t& wavefront_settings, cudaStream_t user_stream);

    void launch_kernel_check_convergence_async(wavefront_state_t& state, stage_t& stage, color_pipeline_descriptor_t& color_pipeline_descriptor, cudaStream_t user_stream);
}
