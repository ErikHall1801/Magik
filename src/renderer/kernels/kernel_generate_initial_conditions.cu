#include "kernel_generate_initial_conditions.cuh"
#include "cuda_device_utilities.cuh"
#include "cuda_host_utilities.h"

#include "kernel_advance_geodesic.cuh"
#include "relativity_utilities.cuh"
#include "metric_minkowski.cuh"
#include "metric_schwarzschild.cuh"
#include "metric_kerr.cuh"

namespace magik
{   
    struct kernel_generate_initial_conditions_args_t
    {
        vec4f* d_initial_observer_spatial_direction = nullptr;
        vec4f* d_initial_observer_spatial_position = nullptr;
        vec4f* d_current_four_position = nullptr;
        vec4f* d_current_four_momentum = nullptr;
        vec4f* d_next_four_position = nullptr;
        vec4f* d_next_four_momentum = nullptr;
        float* d_initial_four_vector_contraction = nullptr;
        float* d_affine_parameter = nullptr;
        float* d_delta_affine_parameter = nullptr;
        uint32_t* d_n_geodesic_step = nullptr;
        uint32_t* d_n_reflected = nullptr;
        float* d_spectral_radiace = nullptr;

        uint32_t* d_initial_conditions_queue_id = nullptr;
        uint32_t* d_initial_conditions_queue_count = nullptr;
        uint32_t* d_initial_conditions_queue_count_total = nullptr;
        uint32_t* d_advance_A_queue_id = nullptr;
        uint32_t* d_advance_A_queue_count = nullptr;

        uint32_t x_resolution;
        uint32_t y_resolution;
        contravariant_seed_vectors_t seed_vector;
        vec3f local_proper_velocity;

        __host__ void create(wavefront_state_t& wavefront_state, stage_t& stage)
        {
            d_initial_observer_spatial_direction = wavefront_state.ray_pool.get<initial_observer_spatial_direction_t>();
            d_initial_observer_spatial_position = wavefront_state.ray_pool.get<initial_observer_spatial_position_t>();
            d_current_four_position = wavefront_state.ray_pool.get<current_four_position_t>();
            d_current_four_momentum = wavefront_state.ray_pool.get<current_four_momentum_t>();
            d_next_four_position = wavefront_state.ray_pool.get<next_four_position_t>();
            d_next_four_momentum = wavefront_state.ray_pool.get<next_four_momentum_t>();
            d_initial_four_vector_contraction = wavefront_state.ray_pool.get<initial_four_vector_contraction_t>();
            d_affine_parameter = wavefront_state.ray_pool.get<affine_parameter_t>();
            d_delta_affine_parameter = wavefront_state.ray_pool.get<delta_affine_parameter_t>();
            d_n_geodesic_step = wavefront_state.ray_pool.get<n_geodesic_step_t>();
            d_n_reflected = wavefront_state.ray_pool.get<n_reflected_t>();
            d_spectral_radiace = wavefront_state.ray_pool.get<spectral_radiance_t>();

            d_initial_conditions_queue_id = wavefront_state.queue_pool.get_id_ptr<initial_conditions_queue_t>();
            d_initial_conditions_queue_count = wavefront_state.queue_pool.get_count_ptr<initial_conditions_queue_t>();
            d_initial_conditions_queue_count_total = d_initial_conditions_queue_count + wavefront_state.queue_pool.n_queue;
            d_advance_A_queue_id = wavefront_state.queue_pool.get_id_ptr<advance_A_queue_t>();
            d_advance_A_queue_count = wavefront_state.queue_pool.get_count_ptr<advance_A_queue_t>();

            x_resolution = wavefront_state.film_pool_x_resolution;
            y_resolution = wavefront_state.film_pool_y_resolution;

            vec3f local_basis_x = stage.optical_system_settings.orientation * vec3f{1.0f, 0.0f, 0.0f};
            vec3f local_basis_y = stage.optical_system_settings.orientation * vec3f{0.0f, 1.0f, 0.0f};
            vec3f local_basis_z = stage.optical_system_settings.orientation * vec3f{0.0f, 0.0f, 1.0f};
            seed_vector.X = { local_basis_x.x, local_basis_x.y, local_basis_x.z, 0.0f };
            seed_vector.Y = { local_basis_y.x, local_basis_y.y, local_basis_y.z, 0.0f };
            seed_vector.Z = { local_basis_z.x, local_basis_z.y, local_basis_z.z, 0.0f };

            local_proper_velocity = stage.relativity_settings.observer_local_proper_velocity;
        }
    };

    template<e_magik_spacetime_metric_types T> static __global__ void kernel_generate_initial_conditions(typename metric<T>::params_t metric_parameters, kernel_generate_initial_conditions_args_t args)
    {
        uint32_t queue_index = blockIdx.x * blockDim.x + threadIdx.x;
        if(queue_index == 0) { *args.d_initial_conditions_queue_count_total += *args.d_initial_conditions_queue_count; }
        if(queue_index >= *args.d_initial_conditions_queue_count) return;
        uint32_t ray_id = args.d_initial_conditions_queue_id[queue_index];

        vec4f observer_three_direction = args.d_initial_observer_spatial_direction[ray_id];
        vec4f observer_three_position = args.d_initial_observer_spatial_position[ray_id];

        float m_length_scale = metric<T>::length_scale(metric_parameters);
        vec4f initial_four_position = convert_si_position_to_dimensionless_coordinate_system(observer_three_position, 1.0f, m_length_scale, m_length_scale/magik::speed_of_light);
        vec4f four_velocity = rest_frame_four_velocity<T>(initial_four_position, contravariant_seed_vectors_t{}, args.local_proper_velocity/magik::speed_of_light, metric_parameters);
        vec4f initial_four_momentum = rest_frame_direction_to_global_four_momentum<T>(initial_four_position, args.seed_vector, vec3f{observer_three_direction.x, observer_three_direction.y, observer_three_direction.z}/m_length_scale, four_velocity, 0.0f, metric_parameters);

        args.d_current_four_position[ray_id] = initial_four_position;
        args.d_current_four_momentum[ray_id] = initial_four_momentum;
        args.d_next_four_position[ray_id] = initial_four_position;
        args.d_next_four_momentum[ray_id] = initial_four_momentum;
        args.d_initial_four_vector_contraction[ray_id] = vector_dot_product(four_velocity, initial_four_momentum);
        args.d_affine_parameter[ray_id] = 0.0f;
        args.d_delta_affine_parameter[ray_id] = metric<T>::initial_h_step();
        args.d_n_geodesic_step[ray_id] = 0;
        args.d_n_reflected[ray_id] = 0;
        args.d_spectral_radiace[ray_id] = 0;

        uint32_t slot = atomicAdd(args.d_advance_A_queue_count, 1);
        args.d_advance_A_queue_id[slot] = ray_id;
    }

    void launch_kernel_generate_initial_conditions_async(wavefront_state_t& wavefront_state, cudaStream_t user_stream, stage_t& stage)
    {
        uint32_t threads_per_block = stage.render_settings.wavefront_threads_per_block;
        uint32_t n_block = (wavefront_state.queue_ceiling + threads_per_block - 1) / threads_per_block;

        kernel_generate_initial_conditions_args_t args;
        args.create(wavefront_state, stage);
        bool time_reversed = true;

        bool successful = dispatch_list(supported_metrics{}, stage.relativity_settings.metric_type, [&](auto tag)
        {
            constexpr auto T = decltype(tag)::value;
            kernel_generate_initial_conditions<T><<<n_block, threads_per_block, 0, user_stream>>>(metric<T>::make_params(stage.relativity_settings, time_reversed), args);
        });

        check_cuda_errors(cudaGetLastError());
        wavefront_state.queue_pool.zero_count_async<initial_conditions_queue_t>(user_stream);
    }
}
