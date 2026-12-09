#pragma once

#include <cstdint>
#include "internal_math.h"
#include "wavefront.h"

namespace magik
{
    void launch_kernel_generate_work_queue_temp(wavefront_state_t& wavefront_state, cudaStream_t user_stream, render_settings_t& render_settings);

    void launch_kernel_assign_from_work_queue(wavefront_state_t& wavefront_state, cudaStream_t user_stream, render_settings_t& render_settings);
}
