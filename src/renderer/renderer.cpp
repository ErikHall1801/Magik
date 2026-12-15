#include "renderer.h"

namespace magik
{
    struct initialize_t
    {
        magik_render_manager::pending_t& pending_policies;
        cqs_borrow_registry_t& borrow_registry;
        e_magik_manager_status_types& worker_status;
        e_magik_result_types& worker_status_reason;

        uint32_t& worker_cuda_device;

        std::atomic<bool>& worker_running;

        static MAGIK_HOST initialize_t create(magik_render_manager* manager)
        {
            return
            {
                manager->pending,
                manager->cqs_streams.borrow_registry,
                manager->status.type,
                manager->status.reason,
                manager->cuda_device,
                manager->is_running
            };
        }
    };

    static MAGIK_HOST void initialize(initialize_t args)
    {
        args.pending_policies.framebuffer = MAGIK_FRAMEBUFFER_UPDATE_POLICY_REALLOC_RENDERBUFFER;
        args.pending_policies.wavefront = MAGIK_WAVEFRONT_UPDATE_POLICY_REALLOC;
        args.pending_policies.color_pipeline = MAGIK_COLOR_PIPELINE_UPDATE_POLICY_STRICT;

        args.borrow_registry.rng.seed();

        args.worker_status = MAGIK_STATUS_0;
        args.worker_status_reason = MAGIK_RESULT_SUCCESS;

        set_cuda_device(args.worker_cuda_device); 

        args.worker_running = true;
    }

    struct process_command_buffers_t
    {
        bool& mgr_convert_render_framebuffer;
        bool is_swap_ready;
        e_magik_manager_status_types& mgr_status;
        e_magik_result_types& mgr_status_reason;
        cqs_streams_t& mgr_cqs_stream;
        render_framebuffer_t& mgr_render_framebuffer;
        stage_t& mgr_stage;
        e_magik_render_framebuffer_update_policy_types& framebuffer_update_policy;
        e_magik_wavefront_state_update_policy_types& wavefront_update_policy;
        e_magik_color_pipeline_update_policy_types& color_pipeline_update_policy;
        magik_render_manager::activity_t& mgr_activity;
        float latest_total_ms;
        float latest_wavefront_ms;
        uint64_t total_borrow_registry_host;
        uint64_t total_borrow_registry_device;
        uint64_t total_borrow_registry_pinned;
        uint64_t total_borrow_registry_unified;
        uint64_t total_wavefront_ray_pool;
        uint64_t total_wavefront_film_pool;
        uint64_t total_wavefront_queue_pool;
        uint64_t timestamp_ns;
        uint64_t total_paths_completed;
        uint32_t paths_in_flight;

        static MAGIK_HOST process_command_buffers_t create(magik_render_manager* manager)
        {
            process_command_buffers_t result
            {
                manager->pending.convert_render_framebuffer, 
                manager->cqs_streams.command.is_swap_ready.load(std::memory_order_acquire), 
                manager->status.type, 
                manager->status.reason, 
                manager->cqs_streams, 
                manager->render_framebuffer, 
                manager->stage, 
                manager->pending.framebuffer, 
                manager->pending.wavefront, 
                manager->pending.color_pipeline, 
                manager->activity, 
                manager->performance_statistics.latest_total_ms,
                manager->performance_statistics.latest_wavefront_ms,
                manager->performance_statistics.total_borrow_registry_host,
                manager->performance_statistics.total_borrow_registry_device,
                manager->performance_statistics.total_borrow_registry_pinned,
                manager->performance_statistics.total_borrow_registry_unified,
                manager->performance_statistics.total_wavefront_ray_pool,
                manager->performance_statistics.total_wavefront_film_pool,
                manager->performance_statistics.total_wavefront_queue_pool,
                manager->performance_statistics.timestamp_ns,
                manager->performance_statistics.total_paths_completed,
                manager->performance_statistics.paths_in_flight
            };
            return result;
        }
    };

    static MAGIK_HOST void process_mutating_commands(process_command_buffers_t args)
    {
        command_context_t ctx
        {
            args.mgr_convert_render_framebuffer, 
            args.is_swap_ready, 
            args.framebuffer_update_policy, 
            args.wavefront_update_policy, 
            args.color_pipeline_update_policy, 
            args.mgr_status, 
            args.mgr_status_reason, 
            args.mgr_cqs_stream, 
            args.mgr_render_framebuffer, 
            args.mgr_stage, 
            args.mgr_activity.type, 
            args.latest_total_ms,
            args.latest_wavefront_ms,
            args.total_borrow_registry_host,
            args.total_borrow_registry_device,
            args.total_borrow_registry_pinned,
            args.total_borrow_registry_unified,
            args.total_wavefront_ray_pool,
            args.total_wavefront_film_pool,
            args.total_wavefront_queue_pool,
            args.timestamp_ns,
            args.total_paths_completed,
            args.paths_in_flight
        };
        consume_forward_mutating_commands(ctx);
    }

    static MAGIK_HOST void process_observering_commands(process_command_buffers_t args)
    {
        command_context_t ctx
        {
            args.mgr_convert_render_framebuffer, 
            args.is_swap_ready, 
            args.framebuffer_update_policy, 
            args.wavefront_update_policy, 
            args.color_pipeline_update_policy, 
            args.mgr_status, 
            args.mgr_status_reason, 
            args.mgr_cqs_stream, 
            args.mgr_render_framebuffer, 
            args.mgr_stage, 
            args.mgr_activity.type, 
            args.latest_total_ms,
            args.latest_wavefront_ms,
            args.total_borrow_registry_host,
            args.total_borrow_registry_device,
            args.total_borrow_registry_pinned,
            args.total_borrow_registry_unified,
            args.total_wavefront_ray_pool,
            args.total_wavefront_film_pool,
            args.total_wavefront_queue_pool,
            args.timestamp_ns,
            args.total_paths_completed,
            args.paths_in_flight
        };        
        consume_forward_observing_commands(ctx);
    }

    struct apply_update_policy_t
    {
        update_render_framebuffer_t framebuffer;
        update_wavefront_state_t wavefront;
        update_color_pipeline_t color_pipeline;

        static MAGIK_HOST apply_update_policy_t create(magik_render_manager* manager)
        {
            return
            { 
                .framebuffer =
                {
                    .update_policy = manager->pending.framebuffer,
                    .render_framebuffer = manager->render_framebuffer,
                    .x_resolution_target = manager->stage.optical_system_settings.x_resolution,
                    .y_resolution_target = manager->stage.optical_system_settings.y_resolution,
                },
                .wavefront =
                {
                    .update_policy = manager->pending.wavefront,
                    .state = manager->wavefront_state,
                    .user_stream = static_cast<cudaStream_t>(manager->cuda_stream),
                    .target_ray_pool_capacity = manager->stage.render_settings.ray_pool_capacity,
                    .target_x_resolution = manager->stage.optical_system_settings.x_resolution,
                    .target_y_resolution = manager->stage.optical_system_settings.y_resolution,
                    .target_n_isi_bin = manager->stage.color_settings.n_isi_bin,
                    .target_wavefront_threads_per_block = manager->stage.render_settings.wavefront_threads_per_block,
                },
                .color_pipeline
                {
                    .update_policy = manager->pending.color_pipeline,
                    .pipeline = manager->color_pipeline_descriptor,
                    .color_settings = manager->stage.color_settings,
                },
            };
        }
    };

    static MAGIK_HOST void apply_update_policy(apply_update_policy_t args)
    {
        update_render_framebuffer(args.framebuffer);
        update_wavefront_state(args.wavefront);
        update_color_pipeline(args.color_pipeline);
    }

    struct set_activity_t
    {
        magik_render_manager::activity_t& activity_args;
        bool& is_render_complete;

        static MAGIK_HOST set_activity_t create(magik_render_manager* manager)
        {
            return
            {
                .activity_args = manager->activity,
                .is_render_complete = manager->wavefront_state.progress.is_work_complete
            };
        }
    };

    static MAGIK_HOST void set_activity(set_activity_t args)
    {
        using namespace std::chrono_literals;

        if(args.activity_args.type == MAGIK_USER_PAUSE)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            return;
        }
        
        if(args.is_render_complete)
        {
            args.activity_args.type = MAGIK_IDLE;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        else
        {
            args.activity_args.type = MAGIK_RENDERING;
        }
    }

    struct compute_wavefront_sample_t
    {
        wavefront_cycle_args_t wavefront_args;
        magik_render_manager::activity_t activity_args;
        magik_render_manager::status_t status_args;

        static MAGIK_HOST compute_wavefront_sample_t create(magik_render_manager* manager)
        {
            return
            {
                .wavefront_args = 
                {
                    .wavefront_state = manager->wavefront_state,
                    .stage = manager->stage,
                    .color_pipeline = manager->color_pipeline_descriptor,
                    .user_stream = static_cast<cudaStream_t>(manager->cuda_stream)
                },
                .activity_args = manager->activity,
                .status_args = manager->status,
            };
        }
    };

    static MAGIK_HOST void compute_wavefront_sample(compute_wavefront_sample_t args)
    {
        if(args.status_args.type != MAGIK_STATUS_0) return;

        if(args.activity_args.type != MAGIK_RENDERING) return;

        wavefront_cycle(args.wavefront_args);
    }

    struct splat_to_renderbuffer_t
    {
        wavefront_state_t& wavefront_state;
        cudaStream_t user_stream;
        magik_render_manager::activity_t m_activity;
        stage_t& stage;
        color_pipeline_descriptor_t& color_pipeline_descriptor;
        float* d_renderbuffer;

        static MAGIK_HOST splat_to_renderbuffer_t create(magik_render_manager* manager)
        {
            auto temp = manager->render_framebuffer.aov_collection.find("beauty");

            float* d_ptr = nullptr;

            if(temp != manager->render_framebuffer.aov_collection.end())
            {
                d_ptr = temp->second.d_data;
            }

            return
            {
                .wavefront_state = manager->wavefront_state,
                .user_stream = static_cast<cudaStream_t>(manager->cuda_stream),
                .m_activity = manager->activity,
                .stage = manager->stage,
                .color_pipeline_descriptor = manager->color_pipeline_descriptor,
                .d_renderbuffer = d_ptr
            };
        }
    };

    static MAGIK_HOST void splat_to_renderbuffer(splat_to_renderbuffer_t args)
    {
        if(args.m_activity.type != MAGIK_RENDERING) return;

        launch_kernel_splat_to_renderbuffer_sync(args.wavefront_state, args.stage, args.color_pipeline_descriptor, args.d_renderbuffer, args.user_stream);
    }

    struct dispatch_event_buffer_t
    {
        base_cqs_double_buffer_t& event_db;

        static MAGIK_HOST dispatch_event_buffer_t create(magik_render_manager* manager)
        {
            return
            {
                .event_db = manager->cqs_streams.event,
            };
        }
    };

    static MAGIK_HOST void dispatch_event_buffer(dispatch_event_buffer_t args)
    {
        try_dispatch_cqs_buffer(args.event_db);
    }

    struct release_t
    {
        render_framebuffer_t& render_framebuffer;
        wavefront_state_t& wavefront_state;
        cudaStream_t user_stream;
        cqs_borrow_registry_t& borrow_registry;

        static MAGIK_HOST release_t create(magik_render_manager* manager)
        {
            return
            {
                manager->render_framebuffer,
                manager->wavefront_state,
                static_cast<cudaStream_t>(manager->cuda_stream),
                manager->cqs_streams.borrow_registry
            };
        }
    };

    static MAGIK_HOST void release(release_t args)
    {
        release_render_framebuffer(args.render_framebuffer);
        release_wavefront_state(args.wavefront_state, args.user_stream);
        release_cqs_borrow_registry(args.borrow_registry);
    }

    void run(magik_render_manager* manager)
    {
        initialize(initialize_t::create(manager));

        while(manager->is_nominal())
        {
            auto total_start = timer_start();

            auto pcb_args = process_command_buffers_t::create(manager);
            process_mutating_commands(pcb_args);

            apply_update_policy(apply_update_policy_t::create(manager));

            set_activity(set_activity_t::create(manager));

            manager->performance_statistics.latest_wavefront_ms = timer_measure_durration(compute_wavefront_sample, compute_wavefront_sample_t::create(manager));

            // mega tmp
            {
                manager->performance_statistics.total_borrow_registry_host = sum_memory_usage_by_type<MAGIK_CQS_MEMORY_HOST>(manager->cqs_streams.borrow_registry);
                manager->performance_statistics.total_borrow_registry_device = sum_memory_usage_by_type<MAGIK_CQS_MEMORY_CUDA_DEVICE>(manager->cqs_streams.borrow_registry);
                manager->performance_statistics.total_borrow_registry_pinned = sum_memory_usage_by_type<MAGIK_CQS_MEMORY_CUDA_HOST_PINNED>(manager->cqs_streams.borrow_registry);
                manager->performance_statistics.total_borrow_registry_unified = sum_memory_usage_by_type<MAGIK_CQS_MEMORY_CUDA_UNIFIED>(manager->cqs_streams.borrow_registry);
                
                manager->performance_statistics.total_wavefront_ray_pool = manager->wavefront_state.memory.total_size_ray_pool;
                manager->performance_statistics.total_wavefront_film_pool = manager->wavefront_state.memory.total_size_film_pool;
                manager->performance_statistics.total_wavefront_queue_pool = manager->wavefront_state.memory.total_size_queue_pool;

                manager->performance_statistics.timestamp_ns = manager->wavefront_state.paths.sync_timepoint_ns;
                manager->performance_statistics.total_paths_completed = manager->wavefront_state.progress.total_paths_completed + manager->wavefront_state.paths.snapshot_count_free;
                manager->performance_statistics.paths_in_flight = manager->wavefront_state.paths.snapshot_n_in_flight;
            }

            if(manager->pending.convert_render_framebuffer)
            {
                splat_to_renderbuffer(splat_to_renderbuffer_t::create(manager));
                manager->pending.convert_render_framebuffer = false;
            }

            process_observering_commands(pcb_args);

            dispatch_event_buffer(dispatch_event_buffer_t::create(manager));

            manager->performance_statistics.latest_total_ms = timer_stop(total_start);
        }

        release(release_t::create(manager));
    }
}
