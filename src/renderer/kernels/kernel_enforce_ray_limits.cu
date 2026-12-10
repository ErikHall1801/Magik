#include "kernel_enforce_ray_limits.cuh"
#include "cuda_device_utilities.cuh"
#include "cuda_host_utilities.h"
#include "render_settings.h"

namespace magik
{
    struct kernel_enforce_ray_limits_args_t
    {
        uint32_t* d_n_geodesic_step = nullptr;
        uint32_t* d_n_reflected = nullptr;

        uint32_t* d_advance_A_queue_count = nullptr;
        uint32_t* d_advance_A_queue_count_total = nullptr;
        uint32_t* d_advance_A_queue_id = nullptr;

        uint32_t* d_advance_B_queue_count = nullptr;
        uint32_t* d_advance_B_queue_id = nullptr;

        uint32_t* d_free_queue_count = nullptr;
        uint32_t* d_free_queue_id = nullptr;
        
        uint32_t* d_pixel_id = nullptr;
        uint32_t* d_x_sample = nullptr;

        uint32_t n_geodesic_step_limit;
        uint32_t n_reflected_limit;

        __host__ void create(wavefront_state_t& wavefront_state, render_settings_t& render_settings)
        {
            d_n_geodesic_step = wavefront_state.ray_pool.get<n_geodesic_step_t>();
            d_n_reflected = wavefront_state.ray_pool.get<n_reflected_t>();
            d_advance_A_queue_count = wavefront_state.queue_pool.get_count_ptr<advance_A_queue_t>();
            d_advance_A_queue_count_total = d_advance_A_queue_count + wavefront_state.queue_pool.n_queue;
            d_advance_A_queue_id = wavefront_state.queue_pool.get_id_ptr<advance_A_queue_t>();
            d_advance_B_queue_count = wavefront_state.queue_pool.get_count_ptr<advance_B_queue_t>();
            d_advance_B_queue_id = wavefront_state.queue_pool.get_id_ptr<advance_B_queue_t>();
            d_free_queue_count = wavefront_state.queue_pool.get_count_ptr<free_queue_t>();
            d_free_queue_id = wavefront_state.queue_pool.get_id_ptr<free_queue_t>();

            d_pixel_id = wavefront_state.ray_pool.get<pixel_id_t>();
            d_x_sample = wavefront_state.film_pool.get<x_sample_t>();

            n_geodesic_step_limit = render_settings.n_geodesic_step_limit;
            n_reflected_limit = render_settings.n_reflected_limit;
        }
    };

    static __global__ void kernel_enforce_ray_limits(kernel_enforce_ray_limits_args_t args)
    {
        uint32_t queue_index = blockIdx.x * blockDim.x + threadIdx.x;
        if(queue_index == 0) { *args.d_advance_A_queue_count_total += *args.d_advance_A_queue_count; }
        if(queue_index >= *args.d_advance_A_queue_count) return;
        uint32_t ray_id = args.d_advance_A_queue_id[queue_index];
        uint32_t pixel_id = args.d_pixel_id[ray_id];

        uint32_t n_geodesic_step = args.d_n_geodesic_step[ray_id];
        uint32_t n_reflected = args.d_n_reflected[ray_id];

        bool terminate = false;

        if(n_geodesic_step > args.n_geodesic_step_limit) { terminate = true; }

        if(n_reflected > args.n_reflected_limit) { terminate = true; }

        uint32_t slot = 0;

        if(terminate)
        {
            slot = atomicAdd(args.d_free_queue_count, 1);
            args.d_free_queue_id[slot] = ray_id;
            atomicAdd(&args.d_x_sample[pixel_id], 1);
        }
        else
        {
            slot = atomicAdd(args.d_advance_B_queue_count, 1);
            args.d_advance_B_queue_id[slot] = ray_id;
        }
    }

    void launch_kernel_enforce_ray_limits_async(wavefront_state_t& wavefront_state, cudaStream_t user_stream, render_settings_t& render_settings)
    {
        uint32_t threads_per_block = render_settings.wavefront_threads_per_block;
        uint32_t n_block = (wavefront_state.queue_ceiling + threads_per_block - 1) / threads_per_block;

        kernel_enforce_ray_limits_args_t args;
        args.create(wavefront_state, render_settings);

        kernel_enforce_ray_limits<<<n_block, threads_per_block, 0, user_stream>>>(args);
        check_cuda_errors(cudaGetLastError());

        wavefront_state.queue_pool.zero_count_async<advance_A_queue_t>(user_stream);
    }
}
