#include "kernel_advance_geodesic.cuh"
#include "cuda_device_utilities.cuh"
#include "cuda_host_utilities.h"
#include "stage.h"

#include "relativity_utilities.cuh"
#include "metric_minkowski.cuh"
#include "metric_schwarzschild.cuh"
#include "metric_kerr.cuh"

#include "device_sort.cuh" 
#include <bit>

namespace magik
{
    struct key_ray_id_t
    {
        __device__ uint32_t operator()(uint32_t ray_id) const {return ray_id;}
    };

    struct kernel_advance_geodesic_args_t
    {
        uint32_t* d_advance_queue_count = nullptr;
        uint32_t* d_advance_queue_id = nullptr;
        uint32_t* d_intersect_queue_count = nullptr;
        uint32_t* d_intersect_queue_id = nullptr;

        vec4f* d_next_four_position = nullptr;
        vec4f* d_next_four_momentum = nullptr;
        vec4f* d_current_four_position = nullptr;
        vec4f* d_current_four_momentum = nullptr;
        vec4f* d_momentum_derivative_start = nullptr;
        vec4f* d_momentum_derivative_end = nullptr;
        float* d_affine_parameter = nullptr;
        float* d_delta_affine_parameter = nullptr;
        uint32_t* d_n_geodesic_step = nullptr;

        __host__ void create(wavefront_state_t& state)
        {
            auto& ray_pool = state.paths.ray_pool;
            auto& queue_pool = state.paths.queue_pool; 

            d_advance_queue_count = queue_pool.get_live_count_device_ptr<advance_A_queue_t>();
            d_advance_queue_id = queue_pool.get_id_device_ptr<advance_A_queue_t>();
            d_intersect_queue_count = queue_pool.get_live_count_device_ptr<intersect_queue_t>();
            d_intersect_queue_id = queue_pool.get_id_device_ptr<intersect_queue_t>();  

            d_next_four_position = ray_pool.get<next_four_position_t>();
            d_next_four_momentum = ray_pool.get<next_four_momentum_t>();
            d_current_four_position = ray_pool.get<current_four_position_t>();
            d_current_four_momentum = ray_pool.get<current_four_momentum_t>();
            d_momentum_derivative_start = ray_pool.get<momentum_derivative_start_t>();
            d_momentum_derivative_end = ray_pool.get<momentum_derivative_end_t>();
            d_affine_parameter = ray_pool.get<affine_parameter_t>();
            d_delta_affine_parameter = ray_pool.get<delta_affine_parameter_t>();
            d_n_geodesic_step = ray_pool.get<n_geodesic_step_t>(); 
        }
    };

    template<e_magik_spacetime_metric_types T> static __global__ void kernel_advance_geodesic(typename metric<T>::params_t metric_parameters, kernel_advance_geodesic_args_t args)
    {
        uint32_t queue_index = blockIdx.x * blockDim.x + threadIdx.x;
        if(queue_index >= *args.d_advance_queue_count) return;
        uint32_t ray_id = args.d_advance_queue_id[queue_index];

        geodesic_step_values_t y1, y0{args.d_next_four_position[ray_id], args.d_next_four_momentum[ray_id]};
        float h_step = args.d_delta_affine_parameter[ray_id], h_taken;

        y1 = metric<T>::solve_step(y0, metric_parameters, &h_step, &h_taken);

        args.d_current_four_position[ray_id] = y1.four_position;
        args.d_current_four_momentum[ray_id] = y1.four_momentum;
        // args.d_next_four_position[ray_id] = y1.four_position;
        // args.d_next_four_momentum[ray_id] = y1.four_momentum;
        args.d_affine_parameter[ray_id] += h_taken;
        args.d_delta_affine_parameter[ray_id] = h_step;

        // geodesic_step_values_t ys;
        // ys = metric<T>::geodesic_rhs(y0, metric_parameters);
        // args.d_momentum_derivative_start[ray_id] = ys.four_momentum;

        // ys = metric<T>::geodesic_rhs(y1, metric_parameters);
        // args.d_momentum_derivative_end[ray_id] = ys.four_momentum;

        args.d_n_geodesic_step[ray_id]++;

        uint32_t slot = atomicAdd(args.d_intersect_queue_count, 1);
        args.d_intersect_queue_id[slot] = ray_id;
    }

    void launch_kernel_advance_geodesic_async(wavefront_state_t& state, stage_t& stage, cudaStream_t user_stream)
    {
        uint32_t threads_per_block = stage.render_settings.wavefront_threads_per_block;
        uint32_t n_block = (state.paths.queue_pool.ceiling + threads_per_block - 1) / threads_per_block;

        uint32_t n_key_bits = static_cast<uint32_t>(std::bit_width(state.paths.ray_pool.n_element_count - 1));
        auto& queue_pool = state.paths.queue_pool;
        sort_queue_async<advance_A_queue_t>(queue_pool, key_ray_id_t{}, n_key_bits, state.memory.d_cub_scratch, state.memory.total_size_cub_scratch_max, threads_per_block, user_stream);

        kernel_advance_geodesic_args_t args;
        args.create(state);
        bool time_reversed = true;

        bool successful = dispatch_list(supported_metrics{}, stage.relativity_settings.metric_type, [&](auto tag)
        {
            constexpr auto T = decltype(tag)::value;
            kernel_advance_geodesic<T><<<n_block, threads_per_block, 0, user_stream>>>(metric<T>::make_params(stage.relativity_settings, time_reversed), args);
        });

        state.paths.ray_pool.swap_members<current_four_position_t, next_four_position_t>();
        state.paths.ray_pool.swap_members<current_four_momentum_t, next_four_momentum_t>();

        check_cuda_errors(cudaGetLastError());

        MAGIK_ASSERT(successful, "Kernel launch failure");

        state.paths.queue_pool.zero_count_async<advance_A_queue_t>(user_stream); 
    }
}
