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
        uint32_t* d_advance_A_queue_id = nullptr;

        uint32_t* d_advance_B_queue_count = nullptr;
        uint32_t* d_advance_B_queue_id = nullptr;

        uint32_t* d_redistribute_queue_count = nullptr;
        uint32_t* d_redistribute_queue_id = nullptr;
        
        uint32_t* d_pixel_id = nullptr;
        float* d_spectral_radiance = nullptr;

        uint32_t n_geodesic_step_limit;
        uint32_t n_reflected_limit;

        __host__ static kernel_enforce_ray_limits_args_t create(wavefront_state_t& state, render_settings_t& render_settings)
        {
            kernel_enforce_ray_limits_args_t r;
            auto& ray_pool = state.paths.ray_pool;
            auto& queue_pool = state.paths.queue_pool; 

            r.d_n_geodesic_step = ray_pool.get<n_geodesic_step_t>();
            r.d_n_reflected = ray_pool.get<n_reflected_t>();
            r.d_advance_A_queue_count = queue_pool.get_live_count_device_ptr<advance_A_queue_t>();
            r.d_advance_A_queue_id = queue_pool.get_id_device_ptr<advance_A_queue_t>();
            r.d_advance_B_queue_count = queue_pool.get_live_count_device_ptr<advance_B_queue_t>();
            r.d_advance_B_queue_id = queue_pool.get_id_device_ptr<advance_B_queue_t>();
            r.d_redistribute_queue_count = queue_pool.get_live_count_device_ptr<redistribute_queue_t>();
            r.d_redistribute_queue_id = queue_pool.get_id_device_ptr<redistribute_queue_t>();

            r.d_pixel_id = ray_pool.get<pixel_id_t>();
            r.d_spectral_radiance = ray_pool.get<spectral_radiance_t>();

            r.n_geodesic_step_limit = render_settings.n_geodesic_step_limit;
            r.n_reflected_limit = render_settings.n_reflected_limit;
            return r;
        }
    };

    static __global__ void kernel_enforce_ray_limits(kernel_enforce_ray_limits_args_t args)
    {
        uint32_t n = *args.d_advance_A_queue_count;
        for(uint32_t queue_index = blockIdx.x * blockDim.x + threadIdx.x; queue_index < n; queue_index += gridDim.x * blockDim.x)
        {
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
                slot = atomicAdd(args.d_redistribute_queue_count, 1);
                args.d_redistribute_queue_id[slot] = ray_id;
                args.d_spectral_radiance[ray_id] = 0.0f;
            }
            else
            {
                slot = atomicAdd(args.d_advance_B_queue_count, 1);
                args.d_advance_B_queue_id[slot] = ray_id;
            }
        }
    }

    void launch_kernel_enforce_ray_limits_async(wavefront_state_t& state, render_settings_t& render_settings, cudaStream_t user_stream)
    {
        auto& queue_pool = state.paths.queue_pool;
        uint32_t threads_per_block = render_settings.wavefront_threads_per_block;
        uint32_t n_block = state.advance_graph.n_block; // (queue_pool.ceiling + threads_per_block - 1) / threads_per_block;

        kernel_enforce_ray_limits_args_t args = kernel_enforce_ray_limits_args_t::create(state, render_settings);

        kernel_enforce_ray_limits<<<n_block, threads_per_block, 0, user_stream>>>(args);
        check_cuda_errors(cudaGetLastError());

        queue_pool.zero_count_async<advance_A_queue_t>(user_stream);
    }
}
