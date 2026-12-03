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
#include <vector>

namespace magik
{
    // General buffer types
    struct base_cqs_buffer_t
    {
        uint32_t n_pushed_elements;
        std::vector<uint32_t> elements;
    };

    struct base_cqs_double_buffer_t
    {
        std::atomic<bool> is_swap_ready;
        base_cqs_buffer_t buffer_collection[2];
        base_cqs_buffer_t* read = nullptr;
        base_cqs_buffer_t* write = nullptr;
    };

    struct cqs_streams_t
    {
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

    struct command_result_t
    {
        e_magik_result_severity_types severity = MAGIK_RESULT_SEVERITY_NONE;
        e_magik_result_types error = MAGIK_RESULT_SUCCESS;
    };

    struct command_element_t
    {
        uint32_t id;
        uint32_t size;
        command_result_t (*apply)(command_context_t, const void*);
    };
    
    struct event_element_t
    {
        uint32_t id;
        uint32_t size;
    };

    void push_command(base_cqs_buffer_t* command_buffer, const void* command);

    void push_event(base_cqs_buffer_t* event_buffer, const void* evt);

    bool extract_event_element(base_cqs_buffer_t* event_buffer, event_element_t& evt, size_t& playhead, size_t& command_offset);

    bool try_dispatch_cqs_buffer(base_cqs_double_buffer_t& double_buffer);

    void consume_forward_command_buffer(command_context_t ctx);
}
