#pragma once

#include "internal_math.h"
#include "device_arena.h"
#include <cstdint>
#include "cuda_runtime.h"
#include <curand_kernel.h>

namespace magik
{
    struct ray_queue_base_header_t
    {
        uint32_t live_count = 0;
    };

    struct ray_queue_base_t 
    {
        ray_queue_base_header_t* d_header = nullptr;
        uint32_t* d_id_A = nullptr;
        uint32_t* d_id_B = nullptr;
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
        static constexpr uint64_t n_queue = sizeof...(T_queue);
        uint64_t n_element_count = 0;
        uint64_t ceiling = 0;

        ray_queue_base_header_t* h_header_base = nullptr;
        ray_queue_base_header_t* d_header_base = nullptr;
        uint64_t total_size_of_d_header_base = 0;
        uint64_t total_size_of_d_id_base = 0;

        uint32_t* d_sort_key_A = nullptr;
        uint32_t* d_sort_key_B = nullptr;
        uint64_t total_size_of_d_sort = 0;

        void allocate_host_header_array()
        {
            check_cuda_errors(cudaMallocHost(&h_header_base, sizeof...(T_queue)*sizeof(ray_queue_base_header_t)));
        }

        void release_host_header_array()
        {
            check_cuda_errors(cudaFreeHost(h_header_base));
        }

        uint64_t total_bytes_id(const uint64_t n_element) const 
        {
            return 2*n_queue*align_up(n_element*sizeof(uint32_t), 256);
        }

        uint64_t total_bytes_header() const 
        {
            return align_up(n_queue*sizeof(ray_queue_base_header_t), 256);
        }

        uint64_t total_bytes_sort(const uint64_t n_element) const
        {
            return 2*align_up(n_element*sizeof(uint32_t), 256);
        }

        uint64_t total_bytes(const uint64_t n_element) const 
        {
            return (total_bytes_id(n_element) + total_bytes_header() + total_bytes_sort(n_element));
        }

        void assign(device_mem_arena* arena, uint64_t n_element)
        {
            n_element_count = n_element;
            total_size_of_d_header_base = total_bytes_header();
            total_size_of_d_id_base = total_bytes_id(n_element);
            total_size_of_d_sort = total_bytes_sort(n_element);

            d_header_base = static_cast<ray_queue_base_header_t*>(device_arena_push(arena, n_queue * sizeof(ray_queue_base_header_t)));

            uint64_t i = 0;
            ((static_cast<T_queue&>(*this).d_header = d_header_base + i++), ...);
            ((static_cast<T_queue&>(*this).d_id_A = static_cast<uint32_t*>(device_arena_push(arena, n_element * sizeof(uint32_t))),
            static_cast<T_queue&>(*this).d_id_B = static_cast<uint32_t*>(device_arena_push(arena, n_element * sizeof(uint32_t)))), ...);

            d_sort_key_A = static_cast<uint32_t*>(device_arena_push(arena, n_element * sizeof(uint32_t)));
            d_sort_key_B = static_cast<uint32_t*>(device_arena_push(arena, n_element * sizeof(uint32_t)));
        }

        template<typename Q> ray_queue_base_header_t* get_header_device_ptr() const 
        {
            return static_cast<const Q&>(*this).d_header; 
        }

        template<typename Q> uint32_t* get_id_device_ptr() const 
        { 
            return static_cast<const Q&>(*this).d_id_A; 
        }

        template<typename Q> uint32_t* get_live_count_device_ptr() const
        {
            return reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(get_header_device_ptr<Q>()) + offsetof(ray_queue_base_header_t, live_count));
        }

        template<typename Q> void zero_count_async(cudaStream_t s) 
        {
            check_cuda_errors(cudaMemsetAsync(get_live_count_device_ptr<Q>(), 0, sizeof(uint32_t), s));
        }

        void reset_header_async(cudaStream_t s) 
        { 
            check_cuda_errors(cudaMemsetAsync(d_header_base, 0, n_queue * sizeof(ray_queue_base_header_t), s)); 
        }

        template<typename queue_A, typename queue_B> void swap_queues()
        {
            std::swap(static_cast<queue_A&>(*this).d_header, static_cast<queue_B&>(*this).d_header);
            std::swap(static_cast<queue_A&>(*this).d_id_A, static_cast<queue_B&>(*this).d_id_A);
            std::swap(static_cast<queue_A&>(*this).d_id_B, static_cast<queue_B&>(*this).d_id_B);
        }

        template<typename Q> void swap_id_buffers()
        {
            std::swap(static_cast<Q&>(*this).d_id_A, static_cast<Q&>(*this).d_id_B);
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

    struct pixel_order_t { using type = uint32_t; uint32_t n_dimension = 1; };

    // Spectral 
    struct sensor_wavelength_nm_t { using type = float; uint32_t n_dimension = 1; };

    struct throughput_t { using type = float; uint32_t n_dimension = 1; };

    struct spectral_radiance_t { using type = float; uint32_t n_dimension = 1; };

    struct intrinsic_spectral_irradiance_t { using type = float; uint32_t n_dimension = 1; };

    // Randomness
    struct packed_rng_variables_t { using type = uint64_t; uint32_t n_dimension = 1; }; // highest 48 bit = path index (Unique to each path across the wavefront), lowest 16 bit = counter 

    // Geodesic
    struct initial_observer_spatial_direction_t { using type = vec4f; uint32_t n_dimension = 1; };

    struct initial_observer_spatial_position_t { using type = vec4f; uint32_t n_dimension = 1; };

    struct initial_four_vector_contraction_t { using type = float; uint32_t n_dimension = 1; };

    struct packed_affine_parameters_t { using type = vec2f; uint32_t n_dimension = 1; }; // .x := affine parameter, .y := delta affine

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
        size_t n_element_count = 0;

        template<typename R> size_t raw_bytes(size_t n_element) const
        {
            return n_element * static_cast<const pool_member_t<R>&>(*this).n_dimension * sizeof(typename R::type);
        }

        size_t total_bytes(size_t n_element) const
        {
            return (align_up(raw_bytes<T>(n_element), 256) + ...);
        }

        void assign(device_mem_arena* arena, const size_t n_element)
        {
            ((static_cast<pool_member_t<T>&>(*this).ptr = static_cast<typename T::type*>(device_arena_push(arena, raw_bytes<T>(n_element)))), ...);
            n_element_count = n_element;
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

        template<typename A, typename B> void swap_members()
        {
            static_assert(std::is_same_v<typename A::type, typename B::type>);
            std::swap(static_cast<pool_member_t<A>&>(*this).ptr, static_cast<pool_member_t<B>&>(*this).ptr);
        } 
    };
}
