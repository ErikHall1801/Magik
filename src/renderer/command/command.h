#pragma once

#include "magik.h"
#include "internal_error.h"
#include "stage.h"
#include "framebuffer.h"
#include "wavefront.h"
#include "color_pipeline.h"
#include <string> // ???
#include <array>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <atomic>
#include <memory>
#include <unordered_map>
#include <vector>
#include <random>
#include "internal_sundial.h"

namespace magik
{
    typedef enum e_magik_cqs_command_application_types
    {
        MAGIK_MUTATING = 0,
        MAGIK_OBSERVING = 1
    } e_magik_cqs_command_application_types;

    // General buffer types
    struct base_cqs_buffer_t
    {
        uint32_t cycles_since_resize = 0;
        std::vector<uint32_t> elements;
    };

    struct base_cqs_double_buffer_t
    {
        std::atomic<bool> is_swap_ready;
        base_cqs_buffer_t buffer_collection[2];
        base_cqs_buffer_t* read = nullptr;
        base_cqs_buffer_t* write = nullptr;
    };

    struct cqs_borrow_registry_element_t
    {
        e_magik_cqs_memory_types memory_type;
        uint64_t user_data;
        void* _data = nullptr;
        size_t _size = 0;
    };

    struct cqs_borrow_registry_t
    {
        // Key = Session handle
        std::mt19937_64 rng;
        std::unordered_map<uint64_t, cqs_borrow_registry_element_t> elements;
    };

    struct cqs_streams_t
    {
        cqs_borrow_registry_t borrow_registry; // The memory Magik borrowed to the DCC
        base_cqs_double_buffer_t command;// DCC -> Magik
        base_cqs_double_buffer_t event;  // Magik <- DCC
    };

    // Command buffer specific
    struct command_context_t
    {
        bool& mgr_convert_render_framebuffer;
        bool is_swap_ready;
        e_magik_render_framebuffer_update_policy_types& render_framebuffer_update_policy;
        e_magik_wavefront_state_update_policy_types& wavefront_update_policy;
        e_magik_color_pipeline_update_policy_types& color_pipeline_update_policy;

        e_magik_manager_status_types& status;
        e_magik_result_types& status_reason;
        cqs_streams_t& cqs_streams;
        render_framebuffer_t& render_framebuffer;
        stage_t& stage;

        e_magik_activity_types& activity_type;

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
    };

    struct command_element_t
    {
        uint32_t id;
        uint32_t size;
        e_magik_cqs_command_application_types application_type;
        void (*apply)(command_context_t, const void*);
    };
    
    struct event_element_t
    {
        uint32_t id;
        uint32_t size;
    };

    const command_element_t* find_command(uint32_t type);

    template<typename T_header> bool push_element(base_cqs_buffer_t* buffer, const void* element)
    {
        MAGIK_ASSERT(buffer && element, "Nullptr provided to push function");
        MAGIK_ASSERT(reinterpret_cast<uintptr_t>(element) % alignof(uint32_t) == 0, "Packed element size is not alligned");

        T_header header; 
        memcpy(&header, element, sizeof(T_header));

        if constexpr(std::is_same_v<T_header, magik_command_header_t>)
        {
            auto* e = find_command(static_cast<uint32_t>(header.type));
            MAGIK_ASSERT(e != nullptr, "Invalid command pushed");
            if(e == nullptr){ return false; }

            MAGIK_ASSERT(e->size == header.size, "Command size mismatch");
            if(e->size != header.size){ return false; }
        }

        const uint32_t* head = static_cast<const uint32_t*>(element);
        size_t start = buffer->elements.size();

        uint32_t current_size = buffer->elements.capacity();
        buffer->elements.insert(buffer->elements.end(), head, head + header.size / sizeof(uint32_t));
        uint32_t new_size = buffer->elements.capacity();

        if(current_size != new_size)
        {
            buffer->cycles_since_resize = 0; 
        }
        else
        {
            buffer->cycles_since_resize++;
        }

        memcpy(buffer->elements.data() + start, &header, sizeof(T_header));
        return true;
    }

    template<e_magik_cqs_memory_types e> size_t sum_memory_usage_by_type(cqs_borrow_registry_t& borrow_registry)
    {
        size_t total = 0;

        for(auto [key, value] : borrow_registry.elements)
        {
            if(value.memory_type == e)
            {
                total += value._size;
            }
        }

        return total;
    }

    bool extract_event_element(base_cqs_buffer_t* event_buffer, event_element_t& evt, size_t& playhead, size_t& command_offset);

    bool try_dispatch_cqs_buffer(base_cqs_double_buffer_t& double_buffer);

    void consume_forward_mutating_commands(command_context_t ctx);

    void consume_forward_observing_commands(command_context_t ctx);

    bool release_cqs_borrow_registry_element_by_session_handle(cqs_borrow_registry_t& borrow_registry, uint64_t session_handle);

    void release_cqs_borrow_registry(cqs_borrow_registry_t& borrow_registry);
}
