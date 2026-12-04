/*
* This file is no longer public and implements the core host-side API logic. 
*/

#include "magik.h"
#include "internal_error.h"
#include "renderer.h"
#include "host_trace_geodesic.h"
#include "command.h"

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

    new_manager->cqs_streams.command.is_swap_ready = false;
    new_manager->cqs_streams.command.read = &new_manager->cqs_streams.command.buffer_collection[0];
    new_manager->cqs_streams.command.write = &new_manager->cqs_streams.command.buffer_collection[1];

    new_manager->cqs_streams.event.is_swap_ready = false;
    new_manager->cqs_streams.event.read = &new_manager->cqs_streams.event.buffer_collection[0];
    new_manager->cqs_streams.event.write = &new_manager->cqs_streams.event.buffer_collection[1];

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

MAGIK_API magik_cqs_event_union_t magik_make_event_union()
{
    magik_cqs_event_union_t u;
    u.playhead = 0;
    u.offset = 0;
    return u;
}

MAGIK_API bool magik_cqs_poll_events(magik_render_manager_t manager, magik_cqs_event_union_t* event_union, e_magik_result_types* result)
{
    if(!manager || !event_union) 
    {
        *result = MAGIK_RESULT_INVALID_POINTER;
        return false;
    }

    magik::event_element_t evt{};
    size_t playhead = event_union->playhead;
    size_t offset = event_union->offset;

    bool r_ = magik::extract_event_element(manager->cqs_streams.event.read, evt, playhead, offset);

    if(r_)
    {
        event_union->playhead = playhead;
        event_union->offset = offset;
        event_union->type = static_cast<e_magik_cqs_event_types>(evt.id);
        memcpy(&event_union->_union, manager->cqs_streams.event.read->elements.data() + offset, evt.size);
    }
    else
    {
        event_union->playhead = 0;
        event_union->offset = 0;
        manager->cqs_streams.event.read->elements.clear();
        manager->cqs_streams.event.is_swap_ready.store(true, std::memory_order_relaxed);
    }

    *result = MAGIK_RESULT_SUCCESS;
    return r_;
}

MAGIK_API e_magik_result_types magik_cqs_push_command(magik_render_manager_t manager, const void* command)
{
    if(!manager || !command) return MAGIK_RESULT_INVALID_POINTER;
    magik::push_element<magik_command_header_t>(manager->cqs_streams.command.write, command);
    return MAGIK_RESULT_SUCCESS;
}

MAGIK_API e_magik_result_types magik_cqs_dispatch_command_buffer(magik_render_manager_t manager, bool* is_dispatched)
{
    if(!manager || !is_dispatched) return MAGIK_RESULT_INVALID_POINTER;
    *is_dispatched = magik::try_dispatch_cqs_buffer(manager->cqs_streams.command);
    return MAGIK_RESULT_SUCCESS;
}
