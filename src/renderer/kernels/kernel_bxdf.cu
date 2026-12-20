#include "kernel_bxdf.cuh"
#include "cuda_device_utilities.cuh"
#include "cuda_host_utilities.h"
#include "stage.h"

#include "relativity_utilities.cuh"
#include "metric_minkowski.cuh"
#include "metric_schwarzschild.cuh"
#include "metric_kerr.cuh"

#include "bxdf_utilities.cuh"
#include "matter_examples.cuh"

#include "cuda_device_random_utilities.cuh"

namespace magik
{
    struct kernel_bxdf_args_t
    {
        uint32_t* d_bxdf_queue_id = nullptr;
        uint32_t* d_bxdf_queue_count = nullptr;
        uint32_t* d_redistribute_queue_id = nullptr;
        uint32_t* d_redistribute_queue_count = nullptr;
        uint32_t* d_advance_A_queue_id = nullptr;
        uint32_t* d_advance_A_queue_count = nullptr;

        uint32_t* d_hit_matter_slot = nullptr;
        vec4f* d_hit_normal = nullptr;
        float* d_sensor_wavelength_nm = nullptr;
        uint64_t* d_packed_rng_variables = nullptr;
        uint32_t* d_n_reflected = nullptr;
        float* d_spectral_radiance = nullptr;
        vec4f* d_current_four_position = nullptr;
        vec4f* d_current_four_momentum = nullptr;
        vec4f* d_next_four_position = nullptr;
        vec4f* d_next_four_momentum = nullptr;
        vec4f* d_momentum_derivative_start = nullptr;
        vec4f* d_momentum_derivative_end = nullptr;
        float* d_initial_four_vector_contraction = nullptr;
        float* d_throughput = nullptr;
        vec2f* d_packed_affine_parameters = nullptr;

        uint64_t global_seed;

        __host__ static kernel_bxdf_args_t create(wavefront_state_t& state, uint64_t global_seed)
        {
            kernel_bxdf_args_t r;
            auto& ray_pool = state.paths.ray_pool;
            auto& queue_pool = state.paths.queue_pool; 

            r.d_bxdf_queue_id = queue_pool.get_id_device_ptr<bxdf_queue_t>();
            r.d_bxdf_queue_count = queue_pool.get_live_count_device_ptr<bxdf_queue_t>();
            r.d_redistribute_queue_id = queue_pool.get_id_device_ptr<redistribute_queue_t>();
            r.d_redistribute_queue_count = queue_pool.get_live_count_device_ptr<redistribute_queue_t>();
            r.d_advance_A_queue_id = queue_pool.get_id_device_ptr<advance_A_queue_t>();
            r.d_advance_A_queue_count = queue_pool.get_live_count_device_ptr<advance_A_queue_t>();
            r.d_hit_matter_slot = ray_pool.get<hit_matter_slot_t>();
            r.d_hit_normal = ray_pool.get<hit_normal_t>();
            r.d_sensor_wavelength_nm = ray_pool.get<sensor_wavelength_nm_t>();
            r.d_packed_rng_variables = ray_pool.get<packed_rng_variables_t>();
            r.d_n_reflected = ray_pool.get<n_reflected_t>();
            r.d_spectral_radiance = ray_pool.get<spectral_radiance_t>();
            r.d_current_four_position = ray_pool.get<current_four_position_t>();
            r.d_current_four_momentum = ray_pool.get<current_four_momentum_t>();
            r.d_next_four_position = ray_pool.get<next_four_position_t>();
            r.d_next_four_momentum = ray_pool.get<next_four_momentum_t>();
            r.d_momentum_derivative_start = ray_pool.get<momentum_derivative_start_t>();
            r.d_momentum_derivative_end = ray_pool.get<momentum_derivative_end_t>();
            r.d_initial_four_vector_contraction = ray_pool.get<initial_four_vector_contraction_t>();
            r.d_throughput = ray_pool.get<throughput_t>();
            r.d_packed_affine_parameters = ray_pool.get<packed_affine_parameters_t>();
            r.global_seed = global_seed;

            return r;
        }
    };

    template<e_magik_spacetime_metric_types T, class bxdf_matter> static __global__ void kernel_bxdf(typename metric<T>::params_t metric_parameters, uint32_t kernel_matter_slot, kernel_bxdf_args_t args)
    {
        uint32_t n = *args.d_bxdf_queue_count;
        for(uint32_t queue_index = blockIdx.x * blockDim.x + threadIdx.x; queue_index < n; queue_index += gridDim.x * blockDim.x)
        {
            uint32_t ray_id = args.d_bxdf_queue_id[queue_index];
            uint32_t matter_slot = args.d_hit_matter_slot[ray_id];
            if(matter_slot != kernel_matter_slot) continue;

            curandStatePhilox4_32_10 rng_state = create_philox_rng(args.global_seed, args.d_packed_rng_variables[ray_id]);

            bxdf_velocity_context v_context = generate_velocity_context(args.d_sensor_wavelength_nm[ray_id], metric<T>::length_scale(metric_parameters), args.d_initial_four_vector_contraction[ray_id], args.d_packed_affine_parameters[ray_id].x, args.d_packed_affine_parameters[ray_id].y, args.d_throughput[ray_id], args.d_current_four_position[ray_id], args.d_current_four_momentum[ray_id], args.d_next_four_position[ray_id], args.d_next_four_momentum[ray_id], args.d_momentum_derivative_start[ray_id], args.d_momentum_derivative_end[ray_id], vec3f{args.d_hit_normal[ray_id].x, args.d_hit_normal[ray_id].y, args.d_hit_normal[ray_id].z}, &rng_state);
            vec3f result_three_velocity = -bxdf_matter::local_proper_velocity_function(v_context); // Negated so authors direct physical velocities

            bxdf_material_context m_context = generate_material_context<T>(metric_parameters, v_context, -result_three_velocity / magik::speed_of_light);
            bxdf_result result_material = bxdf_matter::material_function(m_context);

            apply_bxdf_result<T>(metric_parameters, result_material, ray_id, args.d_n_reflected, args.d_spectral_radiance, args.d_current_four_position, args.d_current_four_momentum, args.d_next_four_position, args.d_next_four_momentum, args.d_initial_four_vector_contraction, args.d_throughput, m_context.redshift_factor, m_context.dimensionless_four_velocity, m_context.global_frame_facing_normal);

            if(result_material.type == ABSORBED)
            {
                uint32_t redistribute_slot = atomicAdd(args.d_redistribute_queue_count, 1);
                args.d_redistribute_queue_id[redistribute_slot] = ray_id;
            }
            else
            {
                uint32_t advance_slot = atomicAdd(args.d_advance_A_queue_count, 1);
                args.d_advance_A_queue_id[advance_slot] = ray_id;
            }

            bump_packed_rng_variables_counter(&args.d_packed_rng_variables[ray_id]);
        }
    }
 
    /*
    This is temporary logic to get something on the screen. The proper bxdf pipeline will
    utilize NVRTC throughout and not rely on a compile-time matter list at all. The hope 
    is that once we expand the system, while a lot of logic will have to change, the core
    concepts stay the same. 
    Regardless of how NVRTC works, we will need to sort the bxdf queue and matter evalu-
    uation stays the same too. 
    */
    template<class... T> struct matter_list {};

    using registered_matter = matter_list<bxdf_null_matter_t, bxdf_diffuse_matter_t, bxdf_illuminant_matter_t, bxdf_horizon_matter_t>;

    template<e_magik_spacetime_metric_types T, class... matter_type> static void launch_all_matter_types(typename metric<T>::params_t metric_parameters, uint32_t threads_per_block, uint32_t n_block, cudaStream_t user_stream, kernel_bxdf_args_t args, matter_list<matter_type...>)
    {
        uint32_t slot = 0;
        (kernel_bxdf<T, matter_type><<<n_block, threads_per_block, 0, user_stream>>>(metric_parameters, slot++, args), ...);
    }

    void launch_kernel_bxdf_async(wavefront_state_t& state, stage_t& stage, cudaStream_t user_stream)
    {
        auto& queue_pool = state.paths.queue_pool;
        uint32_t threads_per_block = stage.render_settings.wavefront_threads_per_block;
        uint32_t n_block = state.device_cycle.n_block; // (queue_pool.ceiling + threads_per_block - 1) / threads_per_block;

        kernel_bxdf_args_t args = kernel_bxdf_args_t::create(state, stage.render_settings.global_seed);
        bool time_reversed = true;

        bool successful = dispatch_list(supported_metrics{}, stage.relativity_settings.metric_type, [&](auto tag)
        {
            constexpr auto T = decltype(tag)::value;
            launch_all_matter_types<T>(metric<T>::make_params(stage.relativity_settings, time_reversed), threads_per_block, n_block, user_stream, args, registered_matter{});
        });

        check_cuda_errors(cudaGetLastError());

        MAGIK_ASSERT(successful, "Kernel launch failure");

        queue_pool.zero_count_async<bxdf_queue_t>(user_stream);
    }
}
