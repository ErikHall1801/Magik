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

    using convergence_pool_layout = soa_pool_t<last_noise_test_scene_color_t, batch_mean_square_sum_t, last_noise_test_x_sample_t, n_batch_t, needs_samples_t, active_pixel_t>;

    typedef enum e_magik_wavefront_state_update_policy_types : uint32_t
    {
        MAGIK_WAVEFRONT_UPDATE_POLICY_NONE = 0,
        MAGIK_WAVEFRONT_UPDATE_POLICY_RESET = 1,
        MAGIK_WAVEFRONT_UPDATE_POLICY_REALLOC = 2,
    } e_magik_wavefront_state_update_policy_types; 

    struct wavefront_state_t
    {
        /*
        * Each member of the wavefront's state is to be considered the answer to a 
        * question. They do not, on their own, have any functionality. They simply store
        * data in a layout roughly in line with the wavefront's control flow. 
        */

        /*
        * This member is responsible for holding data associated with the wavefront's
        * progress. The convergence pool contains data used to decide if a given pixel
        * needs further work or can be considered done. 
        */
        struct progress_t
        {
            bool is_work_complete = false;
            uint64_t n_iteration = 0; 
            unsigned long long* d_n_work_item_issued = nullptr;
            unsigned long long* d_n_active = nullptr;
            convergence_pool_layout convergence_pool;
        } progress;

        /*
        * This member holds the data of all paths currently in flight of the wavefront. 
        * The ray pool stores the actual path state, such as four position and momenta. 
        * The queue pool stores to what kernel each path has to be sent on the next 
        * step. This member is sized by the ray pool capacity. 
        */
        struct paths_t
        {
            uint32_t n_snapshot_in_flight = 0;
            uint32_t n_snapshot_retired = 0;
            uint32_t n_work_count = 0;
            uint32_t n_per_frame_total_started = 0;
            uint32_t n_per_frame_total_finished = 0;
            uint32_t n_per_frame_total_work_items_processed = 0;
            uint32_t n_per_frame_total_lens_items_processed = 0;
            uint32_t n_per_frame_total_initial_conditions_processed = 0;
            uint32_t n_per_frame_total_advance_items_processed = 0;
            uint32_t n_per_frame_total_intersect_items_processed = 0;
            uint32_t n_per_frame_total_bxdf_items_processed = 0;
            uint32_t n_per_frame_total_redistribute_items_processed = 0;
            ray_pool_layout ray_pool;
            queue_pool_layout queue_pool;
        } paths;

        /*
        * This member stores the intrinsic spectral irradiance and x sample count of 
        * each pixel. It is sized after the render framebuffer and the number of ISI 
        * bins. The data of this member is ultimately used to generate the RGB output. 
        */
        struct film_t
        {
            uint64_t x_resolution;
            uint64_t y_resolution;
            uint64_t n_isi_bin;
            film_pool_layout pool;
        } film;

        /*
        * This member holds the raw memory used by the wavefront. Magik's wavefront 
        * useses a unified, or packed, memory pilosophy in which all data needed by 
        * the renderer is stored in a single continious block with a layout favorable
        * to access patterns. 
        */
        struct memory_t
        {
            uint64_t total_size_queue_pool = 0;
            uint64_t total_size_ray_pool = 0;
            uint64_t total_size_film_pool = 0;
            uint64_t total_size_convergence_pool = 0;
            uint64_t total_size_cub_scratch = 0;
            void* d_cub_scratch = nullptr;
            device_mem_arena arena;
        } memory;
    };

    struct update_wavefront_state_t
    {
        e_magik_wavefront_state_update_policy_types& update_policy;

        wavefront_state_t& state;
        cudaStream_t user_stream;

        uint32_t target_ray_pool_capacity;
        uint32_t target_x_resolution;
        uint32_t target_y_resolution;
        uint32_t target_n_isi_bin;
        uint32_t target_wavefront_threads_per_block;
    };

    void update_wavefront_state(update_wavefront_state_t args);

    void release_wavefront_state(device_mem_arena* wavefront_state_arena, cudaStream_t user_stream);

    struct wavefront_cycle_args_t
    {
        wavefront_state_t& wavefront_state;
        stage_t& stage;
        color_pipeline_descriptor_t& color_pipeline;
        cudaStream_t user_stream;
    };

    void wavefront_cycle(wavefront_cycle_args_t args);
}
