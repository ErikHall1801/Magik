#pragma once

#include "internal_math.h"
#include "device_arena.h"
#include <cstdint>
#include "cuda_runtime.h"
#include <curand_kernel.h>
#include "curand.h"

namespace magik
{
    struct ray_queue_base_t 
    {
        uint32_t* d_count = nullptr; 
        uint32_t* d_id = nullptr; 
    };

    struct work_queue_t : ray_queue_base_t {};

    struct lens_queue_t : ray_queue_base_t {};

    struct initial_conditions_queue_t : ray_queue_base_t {};

    struct advance_A_queue_t : ray_queue_base_t {};

    struct advance_B_queue_t : ray_queue_base_t {};

    struct intersect_queue_t : ray_queue_base_t {};

    struct bxdf_queue_t : ray_queue_base_t {};

    struct redistribute_queue_t : ray_queue_base_t {};

    struct free_queue_t : ray_queue_base_t {};

    struct complete_queue_t : ray_queue_base_t {};

    template<typename... T_queue> struct queue_pool_t : T_queue...
    {
        uint32_t* d_count_base = nullptr;
        uint32_t* d_id_base = nullptr;

        size_t size_of_d_count_block = 0;
        size_t size_of_d_id_block = 0;

        size_t n_queue = sizeof...(T_queue);

        static constexpr size_t align_up(size_t x)
        {
            return (x + 255) & ~(255);
        }

        size_t total_bytes(const size_t n_element)
        {
            size_t bytes_id = align_up(n_element * sizeof(uint32_t));
            size_t bytes_count = align_up(sizeof(uint32_t));
            return sizeof...(T_queue) * (bytes_id + bytes_count);
        }

        template<typename Q> uint32_t* get_count_ptr()
        {
            return static_cast<const Q&>(*this).d_count;
        }

        template<typename Q> uint32_t* get_id_ptr()
        {
            return static_cast<const Q&>(*this).d_id;
        }

        template<typename Q> void zero_count_async(cudaStream_t user_stream)
        {
            check_cuda_errors(cudaMemsetAsync(get_count_ptr<Q>(), 0x0, sizeof(uint32_t), user_stream));
        }

        template<typename Q> void set_count_async(uint32_t value, cudaStream_t user_stream)
        {
            check_cuda_errors(cudaMemcpyAsync(get_count_ptr<Q>(), &value, sizeof(uint32_t), cudaMemcpyHostToDevice, user_stream));
        }

        void reset_all_counts(cudaStream_t user_stream)
        {
            check_cuda_errors(cudaMemsetAsync(d_count_base, 0, size_of_d_count_block, user_stream));
        }

        template<typename queue_A, typename queue_B> void swap_queues()
        {
            auto& a = static_cast<queue_A&>(*this);
            auto& b = static_cast<queue_B&>(*this);
            std::swap(a.d_count, b.d_count);
            std::swap(a.d_id, b.d_id);
        }

        void assign(device_mem_arena* arena, const size_t n_element)
        {
            const size_t id_stride = (n_element + 63) & ~size_t(63);

            size_t total_size_of_count = n_queue * sizeof(uint32_t) * 2;
            size_t total_size_of_id = n_queue * id_stride * sizeof(uint32_t);

            size_of_d_count_block = total_size_of_count;
            size_of_d_id_block = total_size_of_id;

            uint32_t* d_count_base_ptr = static_cast<uint32_t*>(device_arena_push(arena, total_size_of_count));
            uint32_t* d_id_base_ptr = static_cast<uint32_t*>(device_arena_push(arena, total_size_of_id));

            d_count_base = d_count_base_ptr;
            d_id_base = d_id_base_ptr;

            size_t i_push_count = 0;
            auto push_count = [&](ray_queue_base_t& q)
            {
                q.d_count = d_count_base_ptr + i_push_count;
                i_push_count++;
            };
            (push_count(static_cast<T_queue&>(*this)), ...);

            size_t i_push_id = 0;
            auto push_id = [&](ray_queue_base_t& q)
            {
                q.d_id = d_id_base_ptr + i_push_id * id_stride;
                i_push_id++;
            };
            (push_id(static_cast<T_queue&>(*this)), ...);
        }
    };

    // Info
    struct pixel_id_t { using type = uint32_t; uint32_t n_dimension = 1; };

    struct x_sample_t { using type = uint32_t; uint32_t n_dimension = 1; };

    struct last_noise_test_scene_color_t { using type = vec3f; uint32_t n_dimension = 1; };

    struct batch_mean_square_sum_t { using type = vec3f; uint32_t n_dimension = 1; };

    struct last_noise_test_x_sample_t { using type = uint32_t; uint32_t n_dimension = 1; };

    struct n_batch_t { using type = uint32_t; uint32_t n_dimension = 1; };

    struct needs_samples_t { using type = bool; uint32_t n_dimension = 1; };

    struct active_pixel_t { using type = uint32_t; uint32_t n_dimension = 1; };

    // Spectral 
    struct sensor_wavelength_nm_t { using type = float; uint32_t n_dimension = 1; };

    struct throughput_t { using type = float; uint32_t n_dimension = 1; };

    struct spectral_radiance_t { using type = float; uint32_t n_dimension = 1; };

    struct intrinsic_spectral_irradiance_t { using type = float; uint32_t n_dimension = 1; };

    // Randomness
    struct random_device_t { using type = curandState_t; uint32_t n_dimension = 1; };

    // Geodesic
    struct initial_observer_spatial_direction_t { using type = vec4f; uint32_t n_dimension = 1; };

    struct initial_observer_spatial_position_t { using type = vec4f; uint32_t n_dimension = 1; };

    struct initial_four_vector_contraction_t { using type = float; uint32_t n_dimension = 1; };

    struct affine_parameter_t { using type = float; uint32_t n_dimension = 1; };

    struct delta_affine_parameter_t { using type = float; uint32_t n_dimension = 1; };

    struct current_four_position_t { using type = vec4f; uint32_t n_dimension = 1; };

    struct current_four_momentum_t { using type = vec4f; uint32_t n_dimension = 1; };

    struct next_four_position_t { using type = vec4f; uint32_t n_dimension = 1; };

    struct next_four_momentum_t { using type = vec4f; uint32_t n_dimension = 1; };

    struct momentum_derivative_start_t { using type = vec4f; uint32_t n_dimension = 1; };

    struct momentum_derivative_end_t { using type = vec4f; uint32_t n_dimension = 1; };

    // Hit
    struct hit_matter_slot_t { using type = uint32_t; uint32_t n_dimension = 1; };

    struct hit_normal_t { using type = vec4f; uint32_t n_dimension = 1; }; 

    // Statistics
    struct n_geodesic_step_t { using type = uint32_t; uint32_t n_dimension = 1; };

    struct n_reflected_t { using type = uint32_t; uint32_t n_dimension = 1; };

    template<typename R> struct pool_member_t : R // This is important, this inherets the dimension
    {
        R::type* ptr = nullptr;
    };

    template<typename... T> struct soa_pool_t : pool_member_t<T>...
    {
        static constexpr size_t align_up(size_t x)
        {
            return (x + 255) & ~(255);
        }

        template<typename R> size_t raw_bytes(size_t n_element) const
        {
            return n_element * static_cast<const pool_member_t<R>&>(*this).n_dimension * sizeof(typename R::type);
        }

        size_t total_bytes(size_t n_element) const
        {
            return (align_up(raw_bytes<T>(n_element)) + ...);
        }

        void assign(device_mem_arena* arena, const size_t n_element)
        {
            ((static_cast<pool_member_t<T>&>(*this).ptr = static_cast<typename T::type*>(device_arena_push(arena, raw_bytes<T>(n_element)))), ...);
        }

        template<typename R> typename R::type* get() const
        {
            return static_cast<const pool_member_t<R>&>(*this).ptr;
        }

        template<typename R> void set_n_dimension(const uint32_t n_dimension)
        {
            static_cast<pool_member_t<R>&>(*this).n_dimension = n_dimension;
        }

        template<typename R> void memset_async(cudaStream_t user_stream, const size_t n_element, int value)
        {
            size_t memeber_size = n_element * sizeof(typename R::type) * (size_t)R::n_dimension;
            check_cuda_errors(cudaMemsetAsync(get<R>(), value, memeber_size, user_stream));
        }
    };
}
