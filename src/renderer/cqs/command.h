#pragma once

#include "cqs.h"
#include "renderer.h"
#include <memory>

namespace magik
{
    struct command_element_t
    {
        uint32_t id;
        uint32_t size;
        e_magik_cqs_command_application_types application_type;
        void (*apply)(magik_render_manager_t, const void*);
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

    bool try_dispatch_event_cqs_buffer(magik_render_manager_t ctx);
    
    bool try_dispatch_command_cqs_buffer(magik_render_manager_t ctx);

    void consume_forward_mutating_commands(magik_render_manager_t ctx);

    void consume_forward_observing_commands(magik_render_manager_t ctx);

    bool release_cqs_borrow_registry_element_by_session_handle(cqs_borrow_registry_t& borrow_registry, uint64_t session_handle);

    void release_cqs_borrow_registry(cqs_borrow_registry_t& borrow_registry);
}
