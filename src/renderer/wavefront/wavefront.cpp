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
    static void initialize_paths_from_work_queue(wavefront_state_t &state, stage_t &stage, color_pipeline_descriptor_t& color_pipeline, cudaStream_t &user_stream)
    {
        launch_kernel_assign_from_work_queue_async(state,  stage.render_settings, user_stream);
        launch_kernel_generate_thin_lens_ray_async(state, stage, color_pipeline, user_stream);
        launch_kernel_generate_initial_conditions_async(state, stage, user_stream);
    }

    static void allocate_wavefront_state_async(wavefront_state_t& state, uint32_t ray_pool_capacity, uint32_t tile_size, uint32_t x_resolution, uint32_t y_resolution, uint32_t n_isi_bin, uint32_t wavefront_threads_per_pixel, cudaStream_t user_stream)
    {
        auto& film_pool = state.film.pool;
        auto& ray_pool = state.paths.ray_pool;
        auto& queue_pool = state.paths.queue_pool;
        auto& convergence_pool = state.progress.convergence_pool;

        uint32_t n_pixel = x_resolution*y_resolution;

        film_pool.set_n_dimension<intrinsic_spectral_irradiance_t>(n_isi_bin);

        size_t total_size_bytes = 0;
        size_t total_size_queue_pool = queue_pool.total_bytes(ray_pool_capacity);
        size_t total_size_ray_pool = ray_pool.total_bytes(ray_pool_capacity);
        size_t total_size_film_pool = film_pool.total_bytes(n_pixel);
        size_t total_size_convergence_pool = convergence_pool.total_bytes(n_pixel);
        size_t total_size_cub_scratch_max = align_up( std::max(query_active_pixel_compaction_scratch_bytes(n_pixel), query_queue_sort_scratch_bytes(ray_pool_capacity)) , 256);
        size_t total_size_d_n_work_items_issued = align_up(sizeof(unsigned long long), 256);
        size_t total_size_d_n_active = align_up(sizeof(unsigned long long), 256);
        total_size_bytes += align_up(total_size_queue_pool + total_size_ray_pool + total_size_film_pool + total_size_convergence_pool + total_size_cub_scratch_max + total_size_d_n_work_items_issued + total_size_d_n_active, 256);

        auto& arena = state.memory.arena;
        auto& progress = state.progress;
        auto& memory = state.memory;
        arena = device_arena_create_async(user_stream, total_size_bytes);
        queue_pool.assign(&arena, ray_pool_capacity);
        queue_pool.allocate_host_header_array();
        ray_pool.assign(&arena, ray_pool_capacity);
        film_pool.assign(&arena, n_pixel);
        convergence_pool.assign(&arena, n_pixel);
        progress.d_n_work_item_issued = (unsigned long long*)device_arena_push(&arena, sizeof(unsigned long long));
        progress.d_n_active = (unsigned long long*)device_arena_push(&arena, sizeof(unsigned long long));
        memory.d_cub_scratch = device_arena_push(&arena, total_size_cub_scratch_max);
        memory.total_size_queue_pool = total_size_queue_pool;
        memory.total_size_ray_pool = total_size_ray_pool;
        memory.total_size_film_pool = total_size_film_pool;
        memory.total_size_convergence_pool = total_size_convergence_pool;
        memory.total_size_cub_scratch_max = total_size_cub_scratch_max;

        check_cuda_errors(cudaMemsetAsync(arena.d_base, 0x0, total_size_bytes, user_stream));

        launch_kernel_compute_pixel_morton_value(progress.convergence_pool.get<pixel_order_t>(), tile_size, x_resolution, y_resolution, wavefront_threads_per_pixel, user_stream);
    }

    static void advance_paths(wavefront_state_t &state, stage_t &stage, color_pipeline_descriptor_t &color_pipeline, cudaStream_t &user_stream)
    {
        for(uint32_t n = 0; n < 8; n++)
        {
            launch_kernel_advance_geodesic_async(state, stage, user_stream);
            launch_kernel_intersect_async(state, stage, user_stream);
            launch_kernel_bxdf_async(state, stage, user_stream);
            launch_kernel_redistribute_radiance_async(state, stage, user_stream);
            launch_kernel_enforce_ray_limits_async(state, stage.render_settings, user_stream);

            state.paths.queue_pool.swap_queues<advance_A_queue_t, advance_B_queue_t>();
        }
    }

    static void reset_wavefront_state_async(wavefront_state_t& state, stage_t &stage, color_pipeline_descriptor_t& color_pipeline, cudaStream_t user_stream)
    {
        auto& progress = state.progress;
        progress.n_iteration = 0;
        progress.total_paths_completed = 0;
        progress.is_work_complete = false;

        auto& queue_pool = state.paths.queue_pool;
        auto& ray_pool = state.paths.ray_pool;
        uint32_t n_paths = ray_pool.n_element_count;
        queue_pool.reset_header_async(user_stream);
        queue_pool.ceiling = queue_pool.n_element_count;
        ray_pool.memset_async<spectral_radiance_t>(user_stream, n_paths, 0x0);
        ray_pool.memset_async<initial_four_vector_contraction_t>(user_stream, n_paths, 0x0);
        ray_pool.memset_async<packed_affine_parameters_t>(user_stream, n_paths, 0x0);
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

        launch_active_pixel_compaction_async(state.memory.d_cub_scratch, state.memory.total_size_cub_scratch_max, convergence_pool.get<needs_samples_t>(), progress.convergence_pool.get<pixel_order_t>(), convergence_pool.get<active_pixel_t>(), state.progress.d_n_active, n_pixel, user_stream);
        launch_kernel_generate_work_queue_async(state, stage.render_settings.wavefront_threads_per_block, user_stream);

        initialize_paths_from_work_queue(state, stage, color_pipeline, user_stream);

        int n_sm = 0;
        int device = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, device);
        state.advance_graph.n_block = n_sm * (2048 / stage.render_settings.wavefront_threads_per_block);

        if(state.advance_graph.cycle_graph)
        {
            check_cuda_errors(cudaGraphExecDestroy(state.advance_graph.cycle_graph));
            state.advance_graph.cycle_graph = nullptr;
        }

        cudaGraph_t g = nullptr;
        check_cuda_errors(cudaStreamBeginCapture(user_stream, cudaStreamCaptureModeThreadLocal));
        advance_paths(state, stage, color_pipeline, user_stream);
        check_cuda_errors(cudaStreamEndCapture(user_stream, &g));
        check_cuda_errors(cudaGraphInstantiate(&state.advance_graph.cycle_graph, g, 0));
        check_cuda_errors(cudaGraphDestroy(g));
    }

    static void realloc_wavefront_state(wavefront_state_t& state, stage_t &stage, color_pipeline_descriptor_t& color_pipeline, cudaStream_t user_stream)
    {
        auto& optical_system = stage.optical_system_settings;
        auto& active_settings = stage.render_settings;
        release_wavefront_state(state, user_stream);
        allocate_wavefront_state_async(state, active_settings.ray_pool_capacity, active_settings.progression_tile_size, optical_system.x_resolution, optical_system.y_resolution, color_pipeline.n_spectral_bin, stage.render_settings.wavefront_threads_per_block, user_stream);
        reset_wavefront_state_async(state, stage, color_pipeline, user_stream);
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
                reset_wavefront_state_async(args.state, args.stage, args.color_pipeline, args.user_stream);
                break;
            }

            case MAGIK_WAVEFRONT_UPDATE_POLICY_REALLOC:
            {
                realloc_wavefront_state(args.state, args.stage, args.color_pipeline, args.user_stream);
                break;
            }
        }

        args.update_policy = MAGIK_WAVEFRONT_UPDATE_POLICY_NONE;
    }

    void release_wavefront_state(wavefront_state_t& state, cudaStream_t user_stream)
    {
        device_arena_destroy_async(user_stream, &state.memory.arena);
        state.paths.queue_pool.release_host_header_array();
        check_cuda_errors(cudaStreamSynchronize(user_stream));
        check_cuda_errors(cudaGetLastError());
    }

    static bool is_work_complete(magik::wavefront_state_t &state)
    {
        return state.progress.is_work_complete;
    }

    static void check_pixel_convergence(wavefront_state_t &state, stage_t &stage, color_pipeline_descriptor_t &color_pipeline, cudaStream_t &user_stream)
    {
        auto& active_settings = stage.render_settings;
        auto& active_camera = stage.optical_system_settings;
        auto& film_pool = state.film.pool;
        launch_kernel_check_convergence_async(state, stage, color_pipeline, user_stream);
        launch_active_pixel_compaction_async(state.memory.d_cub_scratch, state.memory.total_size_cub_scratch_max, state.progress.convergence_pool.get<needs_samples_t>(), state.progress.convergence_pool.get<pixel_order_t>(), state.progress.convergence_pool.get<active_pixel_t>(), state.progress.d_n_active, film_pool.n_element_count, user_stream);
    }

    static void fetch_queue_counts_sync_point(wavefront_state_t &state, stage_t &stage, cudaStream_t &user_stream)
    {
        auto& queue_pool = state.paths.queue_pool;
        auto d_header_base = queue_pool.d_header_base;

        auto queue_header_array = state.paths.queue_pool.h_header_base;
        check_cuda_errors(cudaMemcpyAsync(queue_header_array, d_header_base, queue_pool.n_queue*sizeof(ray_queue_base_header_t), cudaMemcpyDeviceToHost, user_stream));
        check_cuda_errors(cudaStreamSynchronize(user_stream));

        // The idea is that we update this eventually so that the host itself calculates the runtime totlas
        uint32_t i_work = queue_pool.get_header_device_ptr<work_queue_t>() - d_header_base;
        uint32_t i_initial_conditions = queue_pool.get_header_device_ptr<initial_conditions_queue_t>() - d_header_base;
        uint32_t i_advance_A = queue_pool.get_header_device_ptr<advance_A_queue_t>() - d_header_base;
        uint32_t i_advance_B = queue_pool.get_header_device_ptr<advance_B_queue_t>() - d_header_base;
        uint32_t i_intersect = queue_pool.get_header_device_ptr<intersect_queue_t>() - d_header_base;
        uint32_t i_bxdf = queue_pool.get_header_device_ptr<bxdf_queue_t>() - d_header_base;
        uint32_t i_redistribute = queue_pool.get_header_device_ptr<redistribute_queue_t>() - d_header_base;
        uint32_t i_free = queue_pool.get_header_device_ptr<free_queue_t>() - d_header_base;
        uint32_t i_complete = queue_pool.get_header_device_ptr<complete_queue_t>() - d_header_base;

        auto& paths = state.paths;
        paths.sync_timepoint_ns = time_now();
        paths.snapshot_n_in_flight = stage.render_settings.ray_pool_capacity - queue_header_array[i_complete].live_count - queue_header_array[i_work].live_count - queue_header_array[i_free].live_count;
        paths.snapshot_count_complete = queue_header_array[i_complete].live_count;
        paths.snapshot_count_work = queue_header_array[i_work].live_count;
        paths.snapshot_count_advance_A = queue_header_array[i_advance_A].live_count;
        paths.snapshot_count_free = queue_header_array[i_free].live_count;

        MAGIK_ASSERT((queue_header_array[i_advance_A].live_count +  queue_header_array[i_complete].live_count + queue_header_array[i_work].live_count + queue_header_array[i_free].live_count + queue_header_array[i_redistribute].live_count) == stage.render_settings.ray_pool_capacity, "Rays leak !");
    }

    static void refill_or_complete(wavefront_state_t &state, stage_t &stage, cudaStream_t &user_stream)
    {
        auto& paths = state.paths;
        auto& queue_pool = state.paths.queue_pool;
        uint32_t free_queue_count = paths.snapshot_count_free;
        uint32_t paths_capacity = paths.ray_pool.n_element_count;
        uint32_t in_flight = paths.snapshot_n_in_flight;
        bool refill = (free_queue_count >= paths_capacity * stage.render_settings.refill_threshold) || (in_flight == 0 && free_queue_count > 0);

        if(refill)
        {
            queue_pool.swap_queues<free_queue_t, work_queue_t>();
            queue_pool.zero_count_async<free_queue_t>(user_stream);
            paths.snapshot_count_work = free_queue_count;
            state.progress.total_paths_completed += free_queue_count;
        }

        queue_pool.ceiling = in_flight + paths.snapshot_count_work;

        if(paths.snapshot_count_complete == paths_capacity)
        {
            state.progress.is_work_complete = true;
        }
    }

    void wavefront_cycle(wavefront_cycle_args_t args)
    {
        auto& state = args.wavefront_state;
        auto& stage = args.stage;
        auto& user_stream = args.user_stream;
        auto& color_pipeline = args.color_pipeline;

        if(is_work_complete(state)){return;}

        if(state.paths.queue_pool.ceiling == 0) return;
        {
            cudaGraphLaunch(state.advance_graph.cycle_graph, user_stream);
            // advance_paths(state, stage, color_pipeline, user_stream);
            state.progress.n_iteration += 8;
        }

        check_pixel_convergence(state, stage, color_pipeline, user_stream);
        fetch_queue_counts_sync_point(state, stage, user_stream);
        refill_or_complete(state, stage, user_stream);

        if(state.paths.snapshot_count_work > 0)
        {
            initialize_paths_from_work_queue(state, stage, color_pipeline, user_stream);
        }
    }
}
