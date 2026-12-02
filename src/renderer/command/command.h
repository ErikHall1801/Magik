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
    struct command_buffer_t
    {
        uint32_t n_pushed_command;
        std::vector<uint32_t> buffer;
    };

    struct command_double_buffer_t
    {
        std::atomic<bool> is_swap_ready;
        command_buffer_t command_buffer_collection[2];
        command_buffer_t* read = nullptr;
        command_buffer_t* write = nullptr;
    };

    struct command_streams_t
    {
        command_double_buffer_t forward; // DCC to Magik
        command_double_buffer_t backward; // Magik to DCC
    };

    struct command_context_t
    {
        e_magik_framebuffer_update_policy_types& framebuffer_update_policy;
        e_magik_wavefront_buffer_update_policy_types& wavefront_update_policy;
        e_magik_color_pipeline_update_policy_types& color_pipeline_update_policy;

        e_magik_manager_status_types& status;
        e_magik_result_types& status_reason;
        command_streams_t& command_streams;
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

    e_magik_result_types push_command(command_buffer_t* command_buffer, const void* command);

    bool try_dispatch_command_buffer(command_double_buffer_t& double_buffer);

    bool extract_command_element(command_buffer_t* command_buffer, command_element_t& cmd, size_t& playhead, size_t& command_offset);

    void consume_forward_command_buffer(command_context_t ctx);
}
