#pragma once

#include <chrono>

namespace magik
{
    struct performance_statistics_t
    {
        // Timings
        float latest_total_cycle_time_ms = 0.0f;
        float latest_wavefront_cycle_time_ms = 0.0f;

        // Memory
        size_t total_borrow_registry_host = 0;
        size_t total_borrow_registry_device = 0;
        size_t total_borrow_registry_pinned = 0;
        size_t total_borrow_registry_unified = 0;
        size_t total_wavefront_ray_pool = 0;
        size_t total_wavefront_film_pool = 0;
        size_t total_wavefront_queue_pool = 0;
        size_t total_render_framebuffer = 0;

        // Wavefront 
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
    };

    template<typename T_function, typename... function_args> static float timer_measure_durration(T_function&& f, function_args&&... f_args)
    {
        auto t0 = std::chrono::steady_clock::now();
        std::forward<T_function>(f)(std::forward<function_args>(f_args)...);
        auto t1 = std::chrono::steady_clock::now();
        auto e = t1-t0;
        return std::chrono::duration_cast<std::chrono::duration<float, std::milli>>(e).count();
    }

    static auto timer_start()
    {
        return std::chrono::steady_clock::now();
    }

    static float timer_stop(std::chrono::steady_clock::time_point t0)
    {
        auto t1 = std::chrono::steady_clock::now();
        auto e = t1-t0;
        return std::chrono::duration_cast<std::chrono::duration<float, std::milli>>(e).count();
    }
}
