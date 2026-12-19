#pragma once
#include <curand_kernel.h> 

namespace magik
{
    static constexpr uint32_t RNG_COUNTER_BITS = 16;
    static constexpr uint64_t RNG_COUNTER_MASK = (uint64_t(1) << RNG_COUNTER_BITS) - 1;

    __device__ static uint64_t unpack_path_index(uint64_t packed)
    {
        return packed >> RNG_COUNTER_BITS; 
    }
    
    __device__ static uint32_t unpack_counter(uint64_t packed)
    { 
        return uint32_t(packed & RNG_COUNTER_MASK);
    }

    __device__ static uint64_t pack_rng_variables(uint64_t path_index, uint32_t counter)
    {
        return (path_index << RNG_COUNTER_BITS) | counter;
    }

    __device__ static void bump_packed_rng_variables_counter(uint64_t* packed_rng_variables)
    {
        *packed_rng_variables += 1;
    }

    __device__ static curandStatePhilox4_32_10_t create_philox_rng(uint64_t global_seed, uint64_t packed_rng_variables)
    {
        curandStatePhilox4_32_10_t r;
        curand_init(global_seed, unpack_path_index(packed_rng_variables), uint64_t(unpack_counter(packed_rng_variables)) << 32, &r);
        return r;
    }
}
