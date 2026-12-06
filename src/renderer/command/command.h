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

namespace magik
{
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

    typedef enum e_magik_cqs_memory_types
    {
        MAGIK_CQS_MEMORY_HOST = 0,
        MAGIK_CQS_MEMORY_CUDA_HOST_PINNED = 2,
        MAGIK_CQS_MEMORY_CUDA_UNIFIED = 3,
        MAGIK_CQS_MEMORY_CUDA_DEVICE = 4, // This is where framebuffers will go through, then the DCC can use OpenGL interops. 
    } e_magik_cqs_memory_types;

    typedef enum e_magik_cqs_borrow_state_types
    {
        MAGIK_CQS_BORROWED = 0,
        MAGIK_CQS_RETURNED = 1
    } e_magik_cqs_borrow_state_types;

    struct cqs_borrow_registry_element_t
    {
        e_magik_cqs_memory_types memory_type;
        e_magik_cqs_borrow_state_types state_type;
        uint64_t _user_data;
        void* _data = nullptr;
        size_t _size = 0;
    };

    struct cqs_borrow_registry_t
    {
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
        e_magik_framebuffer_update_policy_types& framebuffer_update_policy;
        e_magik_wavefront_buffer_update_policy_types& wavefront_update_policy;
        e_magik_color_pipeline_update_policy_types& color_pipeline_update_policy;

        e_magik_manager_status_types& status;
        e_magik_result_types& status_reason;
        cqs_streams_t& cqs_streams;
        framebuffer_swapchain_t& framebuffer_swapchain;
        stage_t& stage;

        e_magik_activity_types& activity_type;
    };

    struct command_element_t
    {
        uint32_t id;
        uint32_t size;
        void (*apply)(command_context_t, const void*);
    };
    
    struct event_element_t
    {
        uint32_t id;
        uint32_t size;
    };

    template<typename T_header> void push_element(base_cqs_buffer_t* buffer, const void* element)
    {
        MAGIK_ASSERT(buffer && element, "Nullptr provided to push function");
        MAGIK_ASSERT(reinterpret_cast<uintptr_t>(element) % alignof(uint32_t) == 0, "Packed element size is not alligned");

        T_header header; 
        memcpy(&header, element, sizeof(T_header));

        const uint32_t* head = static_cast<const uint32_t*>(element);
        size_t start = buffer->elements.size();

        uint32_t current_size = buffer->elements.size();
        buffer->elements.insert(buffer->elements.end(), head, head + header.size / sizeof(uint32_t));
        uint32_t new_size = buffer->elements.size();
        if(current_size != new_size)
        { 
            buffer->cycles_since_resize = 0; 
        }
        else
        {
            buffer->cycles_since_resize++;
        }

        header.handle = 0;
        memcpy(buffer->elements.data() + start, &header, sizeof(magik_command_header_t));
    }

    bool extract_event_element(base_cqs_buffer_t* event_buffer, event_element_t& evt, size_t& playhead, size_t& command_offset);

    bool try_dispatch_cqs_buffer(base_cqs_double_buffer_t& double_buffer);

    void consume_forward_command_buffer(command_context_t ctx);

    void release_cqs_borrow_registry(cqs_borrow_registry_t& borrow_registry);
}
