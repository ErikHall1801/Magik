#pragma once

#include <cstdint>
#include "ray.h"
#include "device_arena.h"
#include "color_pipeline.h" 
#include "stage.h"
#include "cuda_runtime.h"
#include "internal_error.h"

namespace magik
{
    using queue_pool_layout = queue_pool_t<work_queue_t, lens_queue_t, initial_conditions_queue_t, advance_A_queue_t, advance_B_queue_t, intersect_queue_t, bxdf_queue_t, redistribute_queue_t, free_queue_t, complete_queue_t>;

    using ray_pool_layout = soa_pool_t<pixel_id_t, sensor_wavelength_nm_t, throughput_t, spectral_radiance_t, random_device_t, initial_observer_spatial_direction_t, initial_observer_spatial_position_t, initial_four_vector_contraction_t, affine_parameter_t, delta_affine_parameter_t, current_four_position_t, current_four_momentum_t, next_four_position_t, next_four_momentum_t, momentum_derivative_start_t, momentum_derivative_end_t, hit_matter_slot_t, hit_normal_t, n_geodesic_step_t, n_reflected_t>;

    using film_pool_layout = soa_pool_t<intrinsic_spectral_irradiance_t, x_sample_t>;

    using adaptive_sampler_pool_layout = soa_pool_t<last_noise_test_scene_color_t, batch_mean_square_sum_t, last_noise_test_x_sample_t, n_batch_t, needs_samples_t, active_pixel_t>;

    typedef enum e_magik_wavefront_state_update_policy_types : uint32_t
    {
        MAGIK_WAVEFRONT_UPDATE_POLICY_NONE = 0,
        MAGIK_WAVEFRONT_UPDATE_POLICY_RESET = 1,
        MAGIK_WAVEFRONT_UPDATE_POLICY_REALLOC = 2,
    } e_magik_wavefront_state_update_policy_types; 

    struct wavefront_state_t
    {
        struct film_t
        {
            uint32_t x_resolution = 0;
            uint32_t y_resolution = 0;
            uint32_t n_isi_bin = 0;
            film_pool_layout pool;
        } film;

        struct ray_t
        {
            uint32_t capacity = 0;
            ray_pool_layout pool;
        } ray;

        struct queue_t
        {
            bool is_render_complete = false;
            uint32_t ceiling = 0;
            queue_pool_layout pool;
        } queue;

        struct adaptive_sampler_t
        {
            uint32_t n_advance_since_noise_test = 0;
            unsigned long long* d_n_work_item_issued;
            unsigned long long* d_n_active;
            void* d_cub_scratch = nullptr;
            adaptive_sampler_pool_layout pool;
        } adaptive_sampler;

        struct memory_t
        {
            size_t total_size_queue_pool = 0;
            size_t total_size_ray_pool = 0;
            size_t total_size_film_pool = 0;
            size_t total_size_adaptive_sampler_pool = 0;
            size_t total_size_cub_scratch = 0;
            device_mem_arena arena;
        } memory;

        struct statistics_t
        {
            uint32_t paths_in_flight = 0;
            uint32_t paths_started = 0;
            uint32_t paths_finished = 0;
            uint32_t slots_retired = 0;

            uint32_t work_items_processed = 0;
            uint32_t lens_items_processed = 0;
            uint32_t initial_conditions_processed = 0;
            uint32_t advance_items_processed = 0;
            uint32_t intersect_items_processed = 0;
            uint32_t bxdf_items_processed = 0;
            uint32_t redistribute_items_processed = 0;
        } statistics;
    };

    struct update_wavefront_state_t
    {
        e_magik_wavefront_state_update_policy_types& update_policy;

        wavefront_state_t& wavefront_state; 
        cudaStream_t user_stream;
        render_settings_t& render_settings;

        uint32_t target_film_pool_x_resolution;
        uint32_t target_film_pool_y_resolution;
        uint32_t target_n_isi_bin;
        uint32_t target_ray_pool_capacity;
    };

    void update_wavefront_state(update_wavefront_state_t args);

    struct wavefront_advance_args_t
    {
        wavefront_state_t& wavefront_state;
        stage_t& stage;
        color_pipeline_descriptor_t& color_pipeline;
        cudaStream_t user_stream;
    };

    void wavefront_advance(wavefront_advance_args_t args);

    void release_wavefront_state(device_mem_arena* wavefront_state_arena, cudaStream_t user_stream);
}
