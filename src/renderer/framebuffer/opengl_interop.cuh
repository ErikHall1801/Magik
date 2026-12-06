#pragma once

#include "magik.h"
#include "internal_error.h"
#include <stdint.h>

namespace magik
{
    bool opengl_init(void* (*loader)(const char*));

    e_magik_result_types get_opengl_info();

    e_magik_result_types gl_register_buffer(uint32_t gl_buffer_id, void** cuda_resource);

    e_magik_result_types gl_unregister_buffer(void** cuda_resource);

    e_magik_result_types map_cuda_to_opengl_buffer(void* cuda_resource, const void* d_ptr, size_t size_of_buffer);
}
