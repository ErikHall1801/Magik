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
    static void allocate_wavefront_state_async(wavefront_state_t& state, uint32_t ray_pool_capacity, uint32_t x_resolution, uint32_t y_resolution, uint32_t n_isi_bin, cudaStream_t user_stream)
    {
        auto& film_pool = state.film.pool;
        auto& ray_pool = state.paths.ray_pool;
        auto& queue_pool = state.paths.queue_pool;
        auto& convergence_pool = state.progress.convergence_pool;
        
        state.film.x_resolution = x_resolution;
        state.film.y_resolution = y_resolution;
        state.film.n_isi_bin = n_isi_bin;
        uint32_t n_pixel = x_resolution*y_resolution;

        film_pool.set_n_dimension<intrinsic_spectral_irradiance_t>(n_isi_bin);

        size_t total_size_bytes = 0;
        size_t total_size_queue_pool = queue_pool.total_bytes(ray_pool_capacity);
        size_t total_size_ray_pool = ray_pool.total_bytes(ray_pool_capacity);
        size_t total_size_film_pool = film_pool.total_bytes(n_pixel);
        size_t total_size_convergence_pool = convergence_pool.total_bytes(n_pixel);
        size_t total_size_cub_scratch = align_up(query_active_pixel_compaction_scratch_bytes(n_pixel), 256);
        size_t total_size_d_n_work_items_issued = align_up(sizeof(unsigned long long), 256);
        size_t total_size_d_n_active = align_up(sizeof(unsigned long long), 256);
        total_size_bytes += align_up(total_size_queue_pool + total_size_ray_pool + total_size_film_pool + total_size_convergence_pool + total_size_cub_scratch + total_size_d_n_work_items_issued + total_size_d_n_active, 256);

        auto& arena = state.memory.arena;
        auto& progress = state.progress;
        auto& memory = state.memory;
        arena = device_arena_create_async(user_stream, total_size_bytes);
        queue_pool.assign(&arena, ray_pool_capacity);
        ray_pool.assign(&arena, ray_pool_capacity);
        film_pool.assign(&arena, n_pixel);
        convergence_pool.assign(&arena, n_pixel);
        progress.d_n_work_item_issued = (unsigned long long*)device_arena_push(&arena, sizeof(unsigned long long));
        progress.d_n_active = (unsigned long long*)device_arena_push(&arena, sizeof(unsigned long long));
        memory.d_cub_scratch = device_arena_push(&arena, total_size_cub_scratch);
        memory.total_size_queue_pool = total_size_queue_pool;
        memory.total_size_ray_pool = total_size_ray_pool;
        memory.total_size_film_pool = total_size_film_pool;
        memory.total_size_convergence_pool = total_size_convergence_pool;
        memory.total_size_cub_scratch = total_size_cub_scratch;

        check_cuda_errors(cudaMemsetAsync(arena.d_base, 0x0, total_size_bytes, user_stream));
    }

    static void reset_wavefront_state_async(wavefront_state_t& state, uint32_t wavefront_threads_per_block, cudaStream_t user_stream)
    {
        auto& progress = state.progress;
        progress.n_iteration = 0;
        progress.is_work_complete = false;

        auto& queue_pool = state.paths.queue_pool;
        auto& ray_pool = state.paths.ray_pool;
        uint32_t n_paths = ray_pool.n_element_count;
        queue_pool.reset_all_counts(user_stream);
        queue_pool.ceiling = queue_pool.n_element_count;
        ray_pool.memset_async<spectral_radiance_t>(user_stream, n_paths, 0x0);
        ray_pool.memset_async<initial_four_vector_contraction_t>(user_stream, n_paths, 0x0);
        ray_pool.memset_async<affine_parameter_t>(user_stream, n_paths, 0x0);
        ray_pool.memset_async<delta_affine_parameter_t>(user_stream, n_paths, 0x0);
        ray_pool.memset_async<n_geodesic_step_t>(user_stream, n_paths, 0x0);
        ray_pool.memset_async<n_reflected_t>(user_stream, n_paths, 0x0);
        ray_pool.memset_async<sensor_wavelength_nm_t>(user_stream, n_paths, 0x0);
        ray_pool.memset_async<throughput_t>(user_stream, n_paths, 0x0);

        auto& film_pool = state.film.pool;
        auto& convergence_pool = state.progress.convergence_pool;
        uint32_t n_pixel = film_pool.n_element_count;
        film_pool.memset_async<intrinsic_spectral_irradiance_t>(user_stream, n_pixel, 0x0);
        film_pool.memset_async<x_sample_t>(user_stream, n_pixel, 0x0);
        convergence_pool.memset_async<last_noise_test_scene_color_t>(user_stream, n_pixel, 0x0);
        convergence_pool.memset_async<batch_mean_square_sum_t>(user_stream, n_pixel, 0x0);
        convergence_pool.memset_async<last_noise_test_x_sample_t>(user_stream, n_pixel, 0x0);
        convergence_pool.memset_async<n_batch_t>(user_stream, n_pixel, 0x0);
        convergence_pool.memset_async<needs_samples_t>(user_stream, n_pixel, 0x01);

        check_cuda_errors(cudaMemsetAsync(state.progress.d_n_work_item_issued, 0x0, sizeof(unsigned long long), user_stream));

        launch_active_pixel_compaction_async(state.memory.d_cub_scratch, state.memory.total_size_cub_scratch, convergence_pool.get<needs_samples_t>(), convergence_pool.get<active_pixel_t>(), state.progress.d_n_active, n_pixel, user_stream);
        launch_kernel_generate_work_queue_async(state, wavefront_threads_per_block, user_stream);
    }

    static void realloc_wavefront_state(wavefront_state_t& state, uint32_t ray_pool_capacity, uint32_t x_resolution, uint32_t y_resolution, uint32_t n_isi_bin, uint32_t wavefront_threads_per_block, cudaStream_t user_stream)
    {
        release_wavefront_state(&state.memory.arena, user_stream);
        allocate_wavefront_state_async(state, ray_pool_capacity, x_resolution, y_resolution, n_isi_bin, user_stream);
        reset_wavefront_state_async(state, wavefront_threads_per_block, user_stream);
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
                reset_wavefront_state_async(args.state, args.target_wavefront_threads_per_block, args.user_stream);
                break;
            }

            case MAGIK_WAVEFRONT_UPDATE_POLICY_REALLOC:
            {
                realloc_wavefront_state(args.state, args.target_ray_pool_capacity, args.target_x_resolution, args.target_y_resolution, args.target_n_isi_bin, args.target_wavefront_threads_per_block, args.user_stream);
                break;
            }
        }

        args.update_policy = MAGIK_WAVEFRONT_UPDATE_POLICY_NONE;
    }

    void release_wavefront_state(device_mem_arena* wavefront_state_arena, cudaStream_t user_stream)
    {
        device_arena_destroy_async(user_stream, wavefront_state_arena);
        check_cuda_errors(cudaStreamSynchronize(user_stream));
        check_cuda_errors(cudaGetLastError());
    }

    static bool is_work_complete(magik::wavefront_state_t &state)
    {
        return state.progress.is_work_complete;
    }

    static void advance_paths(wavefront_state_t &state, stage_t &stage, color_pipeline_descriptor_t &color_pipeline, cudaStream_t &user_stream)
    {
        auto& active_settings = stage.render_settings;

        for(uint32_t n = 0; n < 8; n++)
        {
            launch_kernel_assign_from_work_queue_async(state, active_settings, user_stream);

            launch_kernel_generate_thin_lens_ray_async(state, stage, color_pipeline, user_stream);

            launch_kernel_generate_initial_conditions_async(state, stage, user_stream);

            launch_kernel_advance_geodesic_async(state, stage, user_stream);

            launch_kernel_intersect_async(state, stage, user_stream);

            launch_kernel_bxdf_async(state, stage, user_stream);

            launch_kernel_redistribute_radiance_async(state, stage, user_stream);

            launch_kernel_enforce_ray_limits_async(state, active_settings, user_stream);

            state.paths.queue_pool.swap_queues<advance_A_queue_t, advance_B_queue_t>();

            state.progress.n_iteration++;
        }
    }

    static void check_pixel_convergence(wavefront_state_t &state, stage_t &stage, color_pipeline_descriptor_t &color_pipeline, cudaStream_t &user_stream)
    {
        auto& active_settings = stage.render_settings;
        auto& active_camera = stage.optical_system_settings;
        auto& film_pool = state.film.pool;
        launch_kernel_check_convergence_async(state, active_settings, color_pipeline, user_stream);
        launch_active_pixel_compaction_async(state.memory.d_cub_scratch, state.memory.total_size_cub_scratch, state.progress.convergence_pool.get<needs_samples_t>(), state.progress.convergence_pool.get<active_pixel_t>(), state.progress.d_n_active, film_pool.n_element_count, user_stream);
    }

    static void fetch_queue_counts_sync_point(wavefront_state_t &state, stage_t &stage, cudaStream_t &user_stream)
    {
        auto& queue_pool = state.paths.queue_pool;
        auto d_count_base = queue_pool.d_count_base;

        constexpr uint32_t stride_to_count_copies = queue_pool_layout::n_queue;
        uint32_t queue_array[2*stride_to_count_copies];

        check_cuda_errors(cudaMemcpyAsync(queue_array, d_count_base, queue_pool.size_of_d_count_block, cudaMemcpyDeviceToHost, user_stream));
        check_cuda_errors(cudaStreamSynchronize(user_stream));

        uint64_t i_work = queue_pool.get_count_ptr<work_queue_t>() - d_count_base;
        uint64_t i_lens = queue_pool.get_count_ptr<lens_queue_t>() - d_count_base;
        uint64_t i_initial_conditions = queue_pool.get_count_ptr<initial_conditions_queue_t>() - d_count_base;
        uint64_t i_advance_A = queue_pool.get_count_ptr<advance_A_queue_t>() - d_count_base;
        uint64_t i_advance_B = queue_pool.get_count_ptr<advance_B_queue_t>() - d_count_base;
        uint64_t i_intersect = queue_pool.get_count_ptr<intersect_queue_t>() - d_count_base;
        uint64_t i_bxdf = queue_pool.get_count_ptr<bxdf_queue_t>() - d_count_base;
        uint64_t i_redistribute = queue_pool.get_count_ptr<redistribute_queue_t>() - d_count_base;
        uint64_t i_free = queue_pool.get_count_ptr<free_queue_t>() - d_count_base;
        uint64_t i_complete = queue_pool.get_count_ptr<complete_queue_t>() - d_count_base;

        auto& paths = state.paths;
        paths.n_snapshot_in_flight = stage.render_settings.ray_pool_capacity - queue_array[i_complete] - queue_array[i_work] - queue_array[i_free];
        paths.n_snapshot_retired = queue_array[i_complete];
        paths.n_work_count = queue_array[i_work];
        paths.n_per_frame_total_started = queue_array[i_lens + stride_to_count_copies];
        paths.n_per_frame_total_finished = queue_array[i_free];
        paths.n_per_frame_total_work_items_processed = queue_array[i_work + stride_to_count_copies];
        paths.n_per_frame_total_lens_items_processed = queue_array[i_lens + stride_to_count_copies];
        paths.n_per_frame_total_initial_conditions_processed = queue_array[i_initial_conditions + stride_to_count_copies];
        paths.n_per_frame_total_advance_items_processed = queue_array[i_advance_A + stride_to_count_copies] + queue_array[i_advance_B + stride_to_count_copies];
        paths.n_per_frame_total_intersect_items_processed = queue_array[i_intersect + stride_to_count_copies];
        paths.n_per_frame_total_bxdf_items_processed = queue_array[i_bxdf + stride_to_count_copies];
        paths.n_per_frame_total_redistribute_items_processed = queue_array[i_redistribute + stride_to_count_copies];

        MAGIK_ASSERT((queue_array[i_advance_A] +  queue_array[i_complete] + queue_array[i_work] + queue_array[i_free]) == stage.render_settings.ray_pool_capacity, "Rays leak !");

        check_cuda_errors(cudaMemsetAsync(d_count_base + stride_to_count_copies, 0x0, stride_to_count_copies * sizeof(uint32_t), user_stream));
    }

    static void refill_or_complete(wavefront_state_t &state, stage_t &stage, cudaStream_t &user_stream)
    {
        auto& paths = state.paths;
        auto& queue_pool = state.paths.queue_pool;
        uint32_t free_queue_count = paths.n_per_frame_total_finished;
        uint32_t paths_capacity = paths.ray_pool.n_element_count;
        uint32_t in_flight = paths.n_snapshot_in_flight;
        bool refill = (free_queue_count >= paths_capacity * stage.render_settings.refill_threshold) || (in_flight == 0 && free_queue_count > 0);

        if(refill)
        {
            queue_pool.swap_queues<free_queue_t, work_queue_t>();
            queue_pool.zero_count_async<free_queue_t>(user_stream);
            queue_pool.ceiling = in_flight + free_queue_count;
        }
        else
        {
            queue_pool.ceiling = in_flight;
        }

        if(paths.n_snapshot_retired == paths_capacity)
        {
            state.progress.is_work_complete = true;
        }
    }

    static void sort_queues()
    {

    }

    void wavefront_cycle(wavefront_cycle_args_t args)
    {
        auto& state = args.wavefront_state;
        auto& stage = args.stage;
        auto& user_stream = args.user_stream;
        auto& color_pipeline = args.color_pipeline;

        if(is_work_complete(state)){return;}

        advance_paths(state, stage, color_pipeline, user_stream);
        check_pixel_convergence(state, stage, color_pipeline, user_stream);
        fetch_queue_counts_sync_point(state, stage, user_stream);
        refill_or_complete(state, stage, user_stream);
        sort_queues();
    }
}
