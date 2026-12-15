#pragma once

#include "magik.h"
#include "wavefront.h"
#include "kernel_splat_to_renderbuffer.cuh"
#include "framebuffer.h"
#include "command.h"
#include "stage.h"
#include "cuda_host_utilities.h"
#include "color_pipeline.h"
#include <thread>
#include <atomic>
#include <cstring>
#include "internal_sundial.h"

struct magik_render_manager
{
    // The manager is omniscient but greedy. 
    // It only hands the exact data functions 
    // need to work and not one byte more. 

    // thread and sync
    std::thread worker_thread;
    std::atomic<bool> is_running = false;

    // CUDA
    void* cuda_stream = nullptr;
    bool owns_stream = false;
    uint32_t cuda_device = 0;

    // DCC <-> worker
    magik::cqs_streams_t cqs_streams;
    magik::render_framebuffer_t render_framebuffer;

    // Worker only
    magik::stage_t stage;
    magik::wavefront_state_t wavefront_state;
    magik::color_pipeline_descriptor_t color_pipeline_descriptor;

    struct activity_t
    {
        e_magik_activity_types type;
    } activity;

    struct status_t
    {
        e_magik_manager_status_types type;
        e_magik_result_types reason;
    } status;

    struct pending_t
    {
        bool convert_render_framebuffer = true;
        magik::e_magik_render_framebuffer_update_policy_types framebuffer;
        magik::e_magik_wavefront_state_update_policy_types wavefront;
        magik::e_magik_color_pipeline_update_policy_types color_pipeline;
    } pending;

    struct performance_statistics_t
    {
        // Timings
        float latest_total_ms = 0.0f;
        float latest_wavefront_ms = 0.0f;

        // General memory
        uint64_t total_borrow_registry_host = 0;
        uint64_t total_borrow_registry_device = 0;
        uint64_t total_borrow_registry_pinned = 0;
        uint64_t total_borrow_registry_unified = 0;

        // Wavefront memory
        uint64_t total_wavefront_ray_pool = 0;
        uint64_t total_wavefront_film_pool = 0;
        uint64_t total_wavefront_queue_pool = 0;

        // Asset memory

        // Wavefront performance
        uint64_t timestamp_ns = 0;
        uint64_t total_paths_completed = 0;
        uint32_t paths_in_flight = 0;
    } performance_statistics;

    MAGIK_HOST bool is_nominal()
    {
        return is_running.load(std::memory_order_relaxed);
    }
};

namespace magik
{
    void run(magik_render_manager* manager);
}
