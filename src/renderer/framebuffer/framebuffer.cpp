#include "framebuffer.h"

namespace magik
{
    static void realloc_render_framebuffer(render_framebuffer_t& render_framebuffer, uint32_t x_resolution_target, uint32_t y_resolution_target)
    {
        for(auto&[key, value] : render_framebuffer.aov_collection)
        {
            if((value.x_resolution != x_resolution_target) || (value.y_resolution != y_resolution_target))
            {
                check_cuda_errors(cudaFree(value.d_data));
                value.x_resolution = x_resolution_target;
                value.y_resolution = y_resolution_target;
                check_cuda_errors(cudaMalloc(reinterpret_cast<void**>(&value.d_data), static_cast<size_t>(value.x_resolution)*static_cast<size_t>(value.y_resolution)*static_cast<size_t>(value.channels)*sizeof(float)));
            }
        }
    }

    void update_render_framebuffer(update_render_framebuffer_t args)
    {
        if(args.update_policy == MAGIK_FRAMEBUFFER_UPDATE_POLICY_REALLOC_RENDERBUFFER)
        {
            realloc_render_framebuffer(args.render_framebuffer, args.x_resolution_target, args.y_resolution_target);
        }

        args.update_policy = MAGIK_FRAMEBUFFER_UPDATE_POLICY_NONE;
    }

    void release_render_framebuffer(render_framebuffer_t& render_framebuffer)
    {
        for(const auto& [key, value] : render_framebuffer.aov_collection)
        {
            check_cuda_errors(cudaFree(value.d_data));
        }

        render_framebuffer.aov_collection.clear();
    }
}
