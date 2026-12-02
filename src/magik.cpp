/*
* This file is no longer public and implements the core host-side API logic. 
*/

#include "magik.h"
#include "internal_error.h"
#include "renderer.h"
#include "host_trace_geodesic.h"

/**
* [SECTION] Interop initialization
*/

MAGIK_API e_magik_result_types magik_gl_init(magik_gl_loader_proc loader)
{
    if(!loader)
    {
        return MAGIK_RESULT_INVALID_POINTER;
    }

    if(!magik::opengl_init((void* (*)(const char*))loader))
    {
        return MAGIK_RESULT_GL_LOADER_FAILED;
    }

    return MAGIK_RESULT_SUCCESS;
}



/**
* [SECTION] Info
*/

MAGIK_API void magik_get_system_Info()
{
    magik::printf_system_info();
}



/**
* [SECTION] Tests
*/



/**
* [SECTION] Version checking
*/

MAGIK_API e_magik_result_types magik_get_version(uint32_t* major, uint32_t* minor, uint32_t* revision, const char** as_char)
{
    if(major) *major = MAGIK_VERSION_MAJOR;
    if(minor) *minor = MAGIK_VERSION_MINOR;
    if(revision) *revision = MAGIK_VERSION_REVISION;
    if(as_char) 
    {
        static char buffer[256];
        snprintf(buffer, sizeof(buffer), "Magik ! %u.%u.%u - %s", 
                MAGIK_VERSION_MAJOR, MAGIK_VERSION_MINOR, MAGIK_VERSION_REVISION, MAGIK_VERSION_NAME);
        *as_char = buffer;
    }

    return MAGIK_RESULT_SUCCESS;
}



/**
* [SECTION] Memory
*/



/**
* [SECTION] Render manager
*/

MAGIK_API e_magik_result_types magik_render_manager_create(magik_render_manager_t* manager, magik_manager_descriptor_t descriptor)
{
    int32_t n_cuda_device = magik::get_cuda_device_count();

    if(descriptor.user_device_id >= n_cuda_device)
    {
        return MAGIK_RESULT_INVALID_CUDA_DEVICE;
    }

    magik_render_manager* new_manager = new magik_render_manager();
    
    new_manager->cuda_device = descriptor.user_device_id;

    if(descriptor.user_stream != nullptr)
    {
        new_manager->owns_stream = false;
        new_manager->cuda_stream = descriptor.user_stream;
    }
    else
    {
        new_manager->owns_stream = true;
        magik::create_cuda_stream(&new_manager->cuda_stream);
    }

    new_manager->command_streams.forward.is_swap_ready = false;
    new_manager->command_streams.forward.read = &new_manager->command_streams.forward.command_buffer_collection[0];
    new_manager->command_streams.forward.write = &new_manager->command_streams.forward.command_buffer_collection[1];

    new_manager->command_streams.backward.is_swap_ready = false;
    new_manager->command_streams.backward.read = &new_manager->command_streams.backward.command_buffer_collection[0];
    new_manager->command_streams.backward.write = &new_manager->command_streams.backward.command_buffer_collection[1];

    new_manager->worker_thread = std::thread(magik::run, new_manager);

    *manager = new_manager;
    return MAGIK_RESULT_SUCCESS;
}

MAGIK_API e_magik_result_types magik_render_manager_destroy(magik_render_manager_t manager)
{
    manager->is_running.store(false, std::memory_order_release);
    manager->worker_thread.join();

    if(manager->owns_stream)
    {
        magik::destroy_cuda_stream(&manager->cuda_stream);
    }

    delete manager;
    return MAGIK_RESULT_SUCCESS;
}



/**
* [SECTION] Renderer statistics
*/



/**
* [SECTION] Framebuffer
*/

MAGIK_API e_magik_result_types magik_configure_framebuffer_collection(magik_framebuffer_collection_external_t* framebuffer, e_magik_framebuffer_collection_config_types config_type)
{
    return magik::configure_external_framebuffer_collection(framebuffer, config_type);
}

MAGIK_API e_magik_result_types magik_framebuffer_collection_fetch(magik_render_manager_t manager, bool* is_new_fetch, magik_framebuffer_collection_external_t framebuffer)
{
    return magik::fetch_framebuffer_collection(manager->is_running.load(std::memory_order_relaxed), manager->display_type, manager->activity.type, manager->framebuffer_swapchain, framebuffer, is_new_fetch);
}

MAGIK_API e_magik_result_types magik_extract_config_host(magik_render_manager_t manager, magik_framebuffer_container_config_host_t* container, magik_framebuffer_collection_external_t framebuffer, const char* name)
{
    return magik::extract_config_host(manager->is_running.load(std::memory_order_relaxed), container, framebuffer, name);
}

MAGIK_API e_magik_result_types magik_extract_config_opengl_interop(magik_render_manager_t manager, magik_framebuffer_container_config_opengl_interop_t* container, magik_framebuffer_collection_external_t framebuffer, const char* name)
{
    return magik::extract_config_opengl_interop(manager->is_running.load(std::memory_order_relaxed), container, framebuffer, name);
}

MAGIK_API e_magik_result_types magik_destroy_framebuffer_collection(magik_framebuffer_collection_external_t framebuffer)
{
    return magik::destroy_external_framebuffer_collection(framebuffer);
}



/**
* [SECTION] Relativity
*/

MAGIK_API e_magik_result_types magik_trace_geodesic(magik_trace_geodesic_container_t* container, magik_trace_geodesic_inital_conditions_t initial_conditions, magik_trace_geodesic_metric_parameters_t metric_parameters, magik_trace_geodesic_integrator_parameters_t integrator_parameters)
{
    if(!container || !container->steps) return MAGIK_RESULT_INVALID_POINTER;

    if(container->capacity != (sizeof(magik_trace_geodesic_step_t)*container->n_allocated_step)) return MAGIK_RESULT_HOST_TRACE_ALLOCATED_STEPS_AND_CAPACITY_MISMATCH;

    bool successful = magik::host_trace_geodesic(container, initial_conditions, metric_parameters, integrator_parameters);

    if(!successful) return MAGIK_RESULT_UNKNOWN_ERROR;

    return MAGIK_RESULT_SUCCESS;
}



/**
* [SECTION] Command Queue System
*/

MAGIK_API magik_command_header_t magik_make_command_header(uint32_t type, uint32_t size)
{
    return {type, size, 0, 0};
}

MAGIK_API bool magik_cqs_poll_commands(magik_render_manager_t manager, magik_cqs_command_union_t* cmd_union, e_magik_result_types* result)
{
    static_assert(sizeof(magik_cqs_command_union_t) == 256);

    if(!manager || !cmd_union || !result) { return false; }

    magik::command_element_t cmd_element;
    size_t playhead = cmd_union->playhead;
    size_t command_offset = cmd_union->offset;

    bool r = magik::extract_command_element(manager->command_streams.backward.read, cmd_element, playhead, command_offset);

    if(r)
    {
        if(cmd_element.size > sizeof(cmd_union->cmd)) { *result = MAGIK_RESULT_COMMAND_SIZE_MISMATCH; return false; }
        memcpy(&cmd_union->cmd, manager->command_streams.backward.read->buffer.data() + command_offset, cmd_element.size);
        cmd_union->type = static_cast<e_magik_cqs_command_types>(cmd_element.id);
        cmd_union->playhead = playhead;
        cmd_union->offset = command_offset;
    }
    else
    {
        cmd_union->playhead = 0;
        cmd_union->offset = 0;
        manager->command_streams.backward.is_swap_ready.store(true, std::memory_order_release);
    }

    return r;
}

MAGIK_API e_magik_result_types magik_cqs_push_command(magik_render_manager_t manager, const void* command)
{
    return magik::push_command(manager->command_streams.forward.write, command);
}

MAGIK_API e_magik_result_types magik_cqs_dispatch_command_buffer(magik_render_manager_t manager, bool* is_dispatched)
{
    *is_dispatched = magik::try_dispatch_command_buffer(manager->command_streams.forward);
    return MAGIK_RESULT_SUCCESS;
}
