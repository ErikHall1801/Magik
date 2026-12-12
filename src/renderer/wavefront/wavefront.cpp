#include "wavefront.h"
#include "kernel_generate_thin_lens_ray.cuh"
#include "kernel_splat_to_renderbuffer.cuh"
#include "kernel_generate_initial_conditions.cuh"
#include "kernel_advance_geodesic.cuh"
#include "kernel_intersect.cuh"
#include "kernel_bxdf.cuh"
#include "kernel_enforce_ray_limits.cuh"
#include "kernel_redistribute_radiance.cuh" 
#include "utility_kernels.cuh"
#include "device_algorithms.cuh"

namespace magik
{
    static void allocate_wavefront_state_async(wavefront_state_t& wavefront_state, cudaStream_t user_stream)
    {
        wavefront_state.film.pool.set_n_dimension<intrinsic_spectral_irradiance_t>(wavefront_state.film.n_isi_bin);

        size_t n_element = size_t(wavefront_state.film.x_resolution) * size_t(wavefront_state.film.y_resolution);
        size_t total_size_bytes = 0;
        size_t total_size_queue_pool = wavefront_state.queue.pool.total_bytes(wavefront_state.ray.capacity);
        size_t total_size_ray_pool = wavefront_state.ray.pool.total_bytes(wavefront_state.ray.capacity);
        size_t total_size_film_pool = wavefront_state.film.pool.total_bytes(n_element);
        size_t total_size_adaptive_sampler_pool = wavefront_state.adaptive_sampler.pool.total_bytes(n_element);
        size_t total_size_cub_scratch = align_up(query_active_pixel_compaction_scratch_bytes(n_element), 256);
        size_t total_size_d_n_work_items_issued = align_up(sizeof(unsigned long long), 256);
        size_t total_size_d_n_active = align_up(sizeof(unsigned long long), 256);
        total_size_bytes += align_up(total_size_queue_pool + total_size_ray_pool + total_size_film_pool + total_size_adaptive_sampler_pool + total_size_cub_scratch + total_size_d_n_work_items_issued + total_size_d_n_active, 256);

        wavefront_state.memory.arena = device_arena_create_async(user_stream, total_size_bytes);
        wavefront_state.queue.pool.assign(&wavefront_state.memory.arena, wavefront_state.ray.capacity);
        wavefront_state.ray.pool.assign(&wavefront_state.memory.arena, wavefront_state.ray.capacity);
        wavefront_state.film.pool.assign(&wavefront_state.memory.arena, n_element);
        wavefront_state.adaptive_sampler.pool.assign(&wavefront_state.memory.arena, n_element);

        wavefront_state.adaptive_sampler.d_n_work_item_issued = (unsigned long long*)device_arena_push(&wavefront_state.memory.arena, sizeof(unsigned long long));
        wavefront_state.adaptive_sampler.d_n_active = (unsigned long long*)device_arena_push(&wavefront_state.memory.arena, sizeof(unsigned long long));
        wavefront_state.adaptive_sampler.d_cub_scratch = device_arena_push(&wavefront_state.memory.arena, total_size_cub_scratch);

        wavefront_state.memory.total_size_queue_pool = total_size_queue_pool;
        wavefront_state.memory.total_size_ray_pool = total_size_ray_pool;
        wavefront_state.memory.total_size_film_pool = total_size_film_pool;
        wavefront_state.memory.total_size_adaptive_sampler_pool = total_size_adaptive_sampler_pool;
        wavefront_state.memory.total_size_cub_scratch = total_size_cub_scratch;
        
        check_cuda_errors(cudaMemsetAsync(wavefront_state.memory.arena.d_base, 0x0, total_size_bytes, user_stream));
    }

    static void reset_wavefront_state_async(wavefront_state_t& wavefront_state, cudaStream_t user_stream, render_settings_t& render_settings)
    {
        size_t n_element = size_t(wavefront_state.film.x_resolution) * size_t(wavefront_state.film.y_resolution);

        wavefront_state.statistics.n_interation = 0;

        wavefront_state.queue.pool.reset_all_counts(user_stream);
        wavefront_state.queue.pool.set_count_async<work_queue_t>(n_element, user_stream);
        wavefront_state.queue.ceiling = wavefront_state.ray.capacity;
        wavefront_state.queue.is_render_complete = false;

        wavefront_state.ray.pool.memset_async<spectral_radiance_t>(static_cast<cudaStream_t>(user_stream), wavefront_state.ray.capacity, 0x0);
        wavefront_state.ray.pool.memset_async<initial_four_vector_contraction_t>(static_cast<cudaStream_t>(user_stream), wavefront_state.ray.capacity, 0x0);
        wavefront_state.ray.pool.memset_async<affine_parameter_t>(static_cast<cudaStream_t>(user_stream), wavefront_state.ray.capacity, 0x0);
        wavefront_state.ray.pool.memset_async<delta_affine_parameter_t>(static_cast<cudaStream_t>(user_stream), wavefront_state.ray.capacity, 0x0);
        wavefront_state.ray.pool.memset_async<n_geodesic_step_t>(static_cast<cudaStream_t>(user_stream), wavefront_state.ray.capacity, 0x0);
        wavefront_state.ray.pool.memset_async<n_reflected_t>(static_cast<cudaStream_t>(user_stream), wavefront_state.ray.capacity, 0x0);
        wavefront_state.ray.pool.memset_async<sensor_wavelength_nm_t>(user_stream, wavefront_state.ray.capacity, 0x0);
        wavefront_state.ray.pool.memset_async<throughput_t>(user_stream, wavefront_state.ray.capacity, 0x0);

        wavefront_state.film.pool.memset_async<intrinsic_spectral_irradiance_t>(user_stream, n_element, 0x0);
        wavefront_state.film.pool.memset_async<x_sample_t>(user_stream, n_element, 0x0);
        
        wavefront_state.adaptive_sampler.pool.memset_async<last_noise_test_scene_color_t>(user_stream, n_element, 0x0);
        wavefront_state.adaptive_sampler.pool.memset_async<batch_mean_square_sum_t>(user_stream, n_element, 0x0);
        wavefront_state.adaptive_sampler.pool.memset_async<last_noise_test_x_sample_t>(user_stream, n_element, 0x0);
        wavefront_state.adaptive_sampler.pool.memset_async<n_batch_t>(user_stream, n_element, 0x0);

        check_cuda_errors(cudaMemsetAsync(wavefront_state.adaptive_sampler.d_n_work_item_issued, 0x0, sizeof(unsigned long long), user_stream));
        wavefront_state.adaptive_sampler.pool.memset_async<needs_samples_t>(user_stream, n_element, 0x01);
        
        launch_active_pixel_compaction_async(wavefront_state.adaptive_sampler.d_cub_scratch, wavefront_state.memory.total_size_cub_scratch, wavefront_state.adaptive_sampler.pool.get<needs_samples_t>(), wavefront_state.adaptive_sampler.pool.get<active_pixel_t>(), wavefront_state.adaptive_sampler.d_n_active, n_element, user_stream);
        launch_kernel_generate_work_queue_async(wavefront_state, user_stream, render_settings);
    }

    static void realloc_wavefront_state(wavefront_state_t& wavefront_state, cudaStream_t user_stream, render_settings_t& render_settings, uint32_t x_resolution_target, uint32_t y_resolution_target, uint32_t n_isi_bin)
    {
        wavefront_state.film.x_resolution = x_resolution_target;
        wavefront_state.film.y_resolution = y_resolution_target;
        wavefront_state.film.n_isi_bin = n_isi_bin;
        wavefront_state.ray.capacity = render_settings.ray_pool_capacity;

        release_wavefront_state(&wavefront_state.memory.arena, user_stream);
        allocate_wavefront_state_async(wavefront_state, user_stream);
        reset_wavefront_state_async(wavefront_state, user_stream, render_settings);

        check_cuda_errors(cudaStreamSynchronize(user_stream));
        check_cuda_errors(cudaGetLastError());
    }

    static void fetch_queue_counts(uint32_t& advance_A_queue_count, uint32_t& complete_queue_count, uint32_t& work_queue_count, uint32_t& free_queue_count, wavefront_state_t& wavefront_state, cudaStream_t user_stream)
    {
        constexpr uint32_t stride_to_count_copies = wavefront_state.queue.pool.n_queue;
        uint32_t queue_array[2*stride_to_count_copies];

        check_cuda_errors(cudaMemcpyAsync(queue_array, wavefront_state.queue.pool.d_count_base, wavefront_state.queue.pool.size_of_d_count_block, cudaMemcpyDeviceToHost, user_stream));
        check_cuda_errors(cudaStreamSynchronize(user_stream));
        
        size_t i_work = wavefront_state.queue.pool.get_count_ptr<work_queue_t>() - wavefront_state.queue.pool.d_count_base;
        size_t i_lens = wavefront_state.queue.pool.get_count_ptr<lens_queue_t>() - wavefront_state.queue.pool.d_count_base;
        size_t i_initial_conditions = wavefront_state.queue.pool.get_count_ptr<initial_conditions_queue_t>() - wavefront_state.queue.pool.d_count_base;
        size_t i_advance_A = wavefront_state.queue.pool.get_count_ptr<advance_A_queue_t>() - wavefront_state.queue.pool.d_count_base;
        size_t i_advance_B = wavefront_state.queue.pool.get_count_ptr<advance_B_queue_t>() - wavefront_state.queue.pool.d_count_base;
        size_t i_intersect = wavefront_state.queue.pool.get_count_ptr<intersect_queue_t>() - wavefront_state.queue.pool.d_count_base;
        size_t i_bxdf = wavefront_state.queue.pool.get_count_ptr<bxdf_queue_t>() - wavefront_state.queue.pool.d_count_base;
        size_t i_redistribute = wavefront_state.queue.pool.get_count_ptr<redistribute_queue_t>() - wavefront_state.queue.pool.d_count_base;
        size_t i_free = wavefront_state.queue.pool.get_count_ptr<free_queue_t>() - wavefront_state.queue.pool.d_count_base;
        size_t i_complete = wavefront_state.queue.pool.get_count_ptr<complete_queue_t>() - wavefront_state.queue.pool.d_count_base;

        advance_A_queue_count = queue_array[i_advance_A];
        complete_queue_count = queue_array[i_complete];
        work_queue_count = queue_array[i_work];
        free_queue_count = queue_array[i_free];

        wavefront_state.statistics.paths_in_flight = wavefront_state.ray.capacity - complete_queue_count - work_queue_count - free_queue_count;
        wavefront_state.statistics.paths_started = queue_array[i_lens + stride_to_count_copies];
        wavefront_state.statistics.paths_finished = queue_array[i_free];
        wavefront_state.statistics.slots_retired = queue_array[i_complete];

        wavefront_state.statistics.work_items_processed = queue_array[i_work + stride_to_count_copies];
        wavefront_state.statistics.lens_items_processed = queue_array[i_lens + stride_to_count_copies];
        wavefront_state.statistics.initial_conditions_processed = queue_array[i_initial_conditions + stride_to_count_copies];
        wavefront_state.statistics.advance_items_processed = queue_array[i_advance_A + stride_to_count_copies] + queue_array[i_advance_B + stride_to_count_copies];
        wavefront_state.statistics.intersect_items_processed = queue_array[i_intersect + stride_to_count_copies];
        wavefront_state.statistics.bxdf_items_processed = queue_array[i_bxdf + stride_to_count_copies];
        wavefront_state.statistics.redistribute_items_processed = queue_array[i_redistribute + stride_to_count_copies];

        check_cuda_errors(cudaMemsetAsync(wavefront_state.queue.pool.d_count_base + stride_to_count_copies, 0x0, stride_to_count_copies * sizeof(uint32_t), user_stream));
    }

    void update_wavefront_state(update_wavefront_state_t args)
    {
        switch(args.update_policy)
        {
            case MAGIK_WAVEFRONT_UPDATE_POLICY_NONE:
            {
                break;
            }

            case MAGIK_WAVEFRONT_UPDATE_POLICY_RESET:
            {
                reset_wavefront_state_async(args.wavefront_state, args.user_stream, args.render_settings);
                break;
            }

            case MAGIK_WAVEFRONT_UPDATE_POLICY_REALLOC:
            {
                realloc_wavefront_state(args.wavefront_state, args.user_stream, args.render_settings, args.target_film_pool_x_resolution, args.target_film_pool_y_resolution, args.target_n_isi_bin);
                break;
            }
        }

        args.update_policy = MAGIK_WAVEFRONT_UPDATE_POLICY_NONE;
    }

    void wavefront_advance(wavefront_advance_args_t args)
    {
        if(args.wavefront_state.queue.is_render_complete) return;

        for(uint32_t i = 0; i < 8; i++)
        {
            launch_kernel_assign_from_work_queue_async(args.wavefront_state, args.user_stream, args.stage.render_settings);

            launch_kernel_generate_thin_lens_ray_async(args.wavefront_state, args.user_stream, args.stage, args.color_pipeline);

            launch_kernel_generate_initial_conditions_async(args.wavefront_state, args.user_stream, args.stage);

            launch_kernel_advance_geodesic_async(args.wavefront_state, args.user_stream, args.stage);

            launch_kernel_intersect_async(args.wavefront_state, args.user_stream, args.stage);

            launch_kernel_bxdf_async(args.wavefront_state, args.user_stream, args.stage);

            launch_kernel_redistribute_radiance_async(args.wavefront_state, args.user_stream, args.stage);

            launch_kernel_enforce_ray_limits_async(args.wavefront_state, args.user_stream, args.stage.render_settings);

            args.wavefront_state.queue.pool.swap_queues<advance_A_queue_t, advance_B_queue_t>();

            args.wavefront_state.statistics.n_interation++;
        }

        launch_kernel_check_convergence_async(args.wavefront_state, args.user_stream, args.stage.render_settings, args.color_pipeline);
        launch_active_pixel_compaction_async(args.wavefront_state.adaptive_sampler.d_cub_scratch, args.wavefront_state.memory.total_size_cub_scratch, args.wavefront_state.adaptive_sampler.pool.get<needs_samples_t>(), args.wavefront_state.adaptive_sampler.pool.get<active_pixel_t>(), args.wavefront_state.adaptive_sampler.d_n_active, size_t(args.wavefront_state.film.x_resolution)*size_t(args.wavefront_state.film.y_resolution), args.user_stream);

        check_cuda_errors(cudaStreamSynchronize(args.user_stream));
        check_cuda_errors(cudaGetLastError());

        uint32_t advance_A_queue_count, complete_queue_count, work_queue_count, free_queue_count;
        fetch_queue_counts(advance_A_queue_count, complete_queue_count, work_queue_count, free_queue_count, args.wavefront_state, args.user_stream);
        uint32_t in_flight = args.wavefront_state.ray.capacity - complete_queue_count - work_queue_count - free_queue_count;
        bool refill = (free_queue_count >= args.wavefront_state.ray.capacity * args.stage.render_settings.refill_threshold) || (in_flight == 0 && free_queue_count > 0);

        MAGIK_ASSERT((advance_A_queue_count + complete_queue_count + work_queue_count + free_queue_count) == args.wavefront_state.ray.capacity, "Rays leak !");

        if(refill)
        {
            args.wavefront_state.queue.pool.swap_queues<free_queue_t, work_queue_t>();
            args.wavefront_state.queue.pool.zero_count_async<free_queue_t>(args.user_stream);
            args.wavefront_state.queue.ceiling = in_flight + free_queue_count;
        }
        else
        {
            args.wavefront_state.queue.ceiling = in_flight;
        }

        if(complete_queue_count == args.wavefront_state.ray.capacity)
        {
            args.wavefront_state.queue.is_render_complete = true;
        }
    }

    void release_wavefront_state(device_mem_arena* wavefront_state_arena, cudaStream_t user_stream)
    {
        device_arena_destroy_async(user_stream, wavefront_state_arena);
        check_cuda_errors(cudaStreamSynchronize(user_stream));
        check_cuda_errors(cudaGetLastError());
    }
}
