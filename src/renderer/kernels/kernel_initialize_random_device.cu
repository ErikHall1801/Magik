#include "kernel_initialize_random_device.cuh"
#include "cuda_device_utilities.cuh"
#include "cuda_host_utilities.h"

namespace magik
{
    static __global__ void kernel_initialize_random_device(curandState_t* d_random_device, uint32_t x_resolution, uint32_t y_resolution)
    {
        if(!is_valid_thread(x_resolution, y_resolution)) return;
        uint32_t thread_id = get_thread_id(x_resolution);

        curand_init(clock64(), thread_id, 0, &d_random_device[thread_id]);
    }

    void launch_kernel_initialize_random_device_async(wavefront_state_t& wavefront_state, cudaStream_t user_stream)
    {
        dim3 threads_per_block = dim3(16, 16, 1);
        dim3 n_block = magik::compute_n_blocks(wavefront_state.film_pool_x_resolution, wavefront_state.film_pool_y_resolution, 16, 16);

        curandState_t* d_random_device = wavefront_state.ray_pool.get<random_device_t>();

        kernel_initialize_random_device<<<n_block, threads_per_block, 0, user_stream>>>(d_random_device, wavefront_state.film_pool_x_resolution, wavefront_state.film_pool_y_resolution);
        check_cuda_errors(cudaGetLastError());
    }
}
