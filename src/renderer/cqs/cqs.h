#pragma once

#include "magik.h"

#include <unordered_map>
#include <vector>
#include <atomic>
#include <random>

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
        base_cqs_buffer_t cycle_commands;
        cqs_borrow_registry_t borrow_registry; // The memory Magik borrowed to the DCC
        base_cqs_double_buffer_t command;// DCC -> Magik
        base_cqs_double_buffer_t event;  // Magik <- DCC
    };
}
