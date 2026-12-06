#pragma once

#include "magik.h"
#include "internal_memory.h"
#include "internal_error.h"
#include "opengl_interop.cuh"

#include <atomic>
#include <memory>
#include <string>
#include <unordered_map>
#include <variant>

namespace magik
{
    typedef enum e_magik_render_framebuffer_update_policy_types : uint32_t
    {
        MAGIK_FRAMEBUFFER_UPDATE_POLICY_NONE = 0,
        MAGIK_FRAMEBUFFER_UPDATE_POLICY_REALLOC_RENDERBUFFER = 1
    } e_magik_render_framebuffer_update_policy_types;

    struct render_framebuffer_base_t
    {
        uint32_t x_resolution = 0;
        uint32_t y_resolution = 0;
        uint32_t channels = 0;
        float* d_data = nullptr;
    };

    struct render_framebuffer_t
    {
        std::unordered_map<std::string, render_framebuffer_base_t> aov_collection;
    };

    struct update_render_framebuffer_t
    {
        e_magik_render_framebuffer_update_policy_types& update_policy;

        render_framebuffer_t& render_framebuffer;
        uint32_t x_resolution_target;
        uint32_t y_resolution_target;
    };

    void update_render_framebuffer(update_render_framebuffer_t args);

    void release_render_framebuffer(render_framebuffer_t& render_framebuffer);
}
