#pragma once

#include "internal_math.h"
#include <cstdint>

namespace magik
{
    struct render_settings_t
    {
        // CUDA Specific
        uint32_t threads_per_block_x = 16;
        uint32_t threads_per_block_y = 16;
        uint32_t wavefront_threads_per_block = 256;

        // Basic
        uint32_t n_geodesic_step_limit = 512;
        uint32_t n_reflected_limit = 10;
        uint32_t x_sample_min = 64;
        uint32_t x_sample_max = 1024;
        float noise_threshold = 0.005f;
        float noise_floor = 0.0001f;
        uint32_t ray_pool_capacity = 1000000;
        uint64_t global_seed = 352412;
    
        // Advanced
        float refill_threshold = 0.5f;
        uint32_t progression_tile_size = 64;
    };
}
