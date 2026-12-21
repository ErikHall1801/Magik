#include "renderer.h"

namespace magik
{
    static MAGIK_HOST bool is_nominal(magik_render_manager* manager)
    {
        return manager->is_running.load(std::memory_order_relaxed);
    }

    static MAGIK_HOST void initialize(magik_render_manager* manager)
    {
        set_cuda_device(manager->cuda_device); 
        manager->pending.framebuffer = MAGIK_FRAMEBUFFER_UPDATE_POLICY_REALLOC_RENDERBUFFER;
        manager->pending.wavefront = MAGIK_WAVEFRONT_UPDATE_POLICY_REALLOC;
        manager->pending.color_pipeline = MAGIK_COLOR_PIPELINE_UPDATE_POLICY_STRICT;
        manager->cqs_streams.borrow_registry.rng.seed();
        manager->status.type = MAGIK_STATUS_0;
        manager->status.reason = MAGIK_RESULT_SUCCESS;
        manager->is_running = true;
    }

    static MAGIK_HOST void apply_update_policy(magik_render_manager* manager)
    {
        update_render_framebuffer_t framebuffer
        {
            .update_policy = manager->pending.framebuffer,
            .render_framebuffer = manager->render_framebuffer,
            .x_resolution_target = manager->stage.optical_system_settings.x_resolution,
            .y_resolution_target = manager->stage.optical_system_settings.y_resolution,
        };

        update_wavefront_state_t wavefront
        {
            .update_policy = manager->pending.wavefront,
            .state = manager->wavefront_state,
            .stage = manager->stage,
            .color_pipeline = manager->color_pipeline_descriptor,
            .user_stream = static_cast<cudaStream_t>(manager->cuda_stream)
        };

        update_color_pipeline_t color_pipeline
        {
            .update_policy = manager->pending.color_pipeline,
            .pipeline = manager->color_pipeline_descriptor,
            .color_settings = manager->stage.color_settings,
        };

        update_render_framebuffer(framebuffer);
        update_color_pipeline(color_pipeline);
        update_wavefront_state(wavefront);
    }

    static MAGIK_HOST void set_activity(magik_render_manager* manager)
    {
        using namespace std::chrono_literals;

        if(manager->activity.type == MAGIK_USER_PAUSE)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            return;
        }
        
        if(manager->wavefront_state.progress.is_work_complete)
        {
            manager->activity.type = MAGIK_IDLE;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        else
        {
            manager->activity.type = MAGIK_RENDERING;
        }
    }

    static MAGIK_HOST void compute_wavefront_sample(magik_render_manager* manager)
    {
        if(manager->status.type != MAGIK_STATUS_0) return;
        
        if(manager->activity.type != MAGIK_RENDERING) return;

        wavefront_cycle_args_t wavefront_args
        {
            .wavefront_state = manager->wavefront_state,
            .stage = manager->stage,
            .color_pipeline = manager->color_pipeline_descriptor,
            .user_stream = static_cast<cudaStream_t>(manager->cuda_stream)
        };

        manager->performance_statistics.latest_wavefront_ms = timer_measure_durration(wavefront_cycle, wavefront_args);
    }

    static MAGIK_HOST void update_performance_statistics(magik_render_manager* manager)
    {
        manager->performance_statistics.total_borrow_registry_host = sum_memory_usage_by_type<MAGIK_CQS_MEMORY_HOST>(manager->cqs_streams.borrow_registry);
        manager->performance_statistics.total_borrow_registry_device = sum_memory_usage_by_type<MAGIK_CQS_MEMORY_CUDA_DEVICE>(manager->cqs_streams.borrow_registry);
        manager->performance_statistics.total_borrow_registry_pinned = sum_memory_usage_by_type<MAGIK_CQS_MEMORY_CUDA_HOST_PINNED>(manager->cqs_streams.borrow_registry);
        manager->performance_statistics.total_borrow_registry_unified = sum_memory_usage_by_type<MAGIK_CQS_MEMORY_CUDA_UNIFIED>(manager->cqs_streams.borrow_registry);

        manager->performance_statistics.total_wavefront_ray_pool = manager->wavefront_state.memory.total_size_ray_pool;
        manager->performance_statistics.total_wavefront_film_pool = manager->wavefront_state.memory.total_size_film_pool;
        manager->performance_statistics.total_wavefront_queue_pool = manager->wavefront_state.memory.total_size_queue_pool;

        manager->performance_statistics.timestamp_ns = manager->wavefront_state.paths.sync_timepoint_ns;
        manager->performance_statistics.total_paths_completed = manager->wavefront_state.progress.total_paths_completed + manager->wavefront_state.paths.snapshot_count_start_from_free_queue;
        manager->performance_statistics.paths_in_flight = manager->wavefront_state.paths.snapshot_n_in_flight;
    }

    static MAGIK_HOST void splat_to_renderbuffer(magik_render_manager* manager)
    {
        if(!manager->pending.convert_render_framebuffer) return;

        if(manager->activity.type != MAGIK_RENDERING) return;

        auto temp = manager->render_framebuffer.aov_collection.find("beauty");
        float* d_ptr = nullptr;
        if(temp != manager->render_framebuffer.aov_collection.end()) {d_ptr = temp->second.d_data;}

        launch_kernel_splat_to_renderbuffer_sync(manager->wavefront_state, manager->stage, manager->color_pipeline_descriptor, d_ptr, static_cast<cudaStream_t>(manager->cuda_stream));

        manager->pending.convert_render_framebuffer = false;
    }

    static MAGIK_HOST void release(magik_render_manager* manager)
    {
        release_render_framebuffer(manager->render_framebuffer);
        release_wavefront_state(manager->wavefront_state, static_cast<cudaStream_t>(manager->cuda_stream));
        release_cqs_borrow_registry(manager->cqs_streams.borrow_registry);
    }

    void run(magik_render_manager* manager)
    {
        initialize(manager);

        while(is_nominal(manager))
        {
            auto total_start = timer_start();

            consume_forward_mutating_commands(manager);
            apply_update_policy(manager);
            set_activity(manager);
            compute_wavefront_sample(manager);
            update_performance_statistics(manager);
            splat_to_renderbuffer(manager);
            consume_forward_observing_commands(manager);
            try_dispatch_event_cqs_buffer(manager);

            manager->performance_statistics.latest_total_ms = timer_stop(total_start);
        }

        release(manager);
    }
}
