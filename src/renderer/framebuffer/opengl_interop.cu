#include "opengl_interop.cuh"
#include <glad/glad.h>
#include "cuda_runtime.h"
#include "cuda_gl_interop.h"
#include "cuda_host_utilities.h"
#include <iostream>

namespace magik
{
    static bool g_opengl_loaded = false;

    bool opengl_init(void* (*loader)(const char*))
    {
        g_opengl_loaded = gladLoadGLLoader((GLADloadproc)loader) != 0;
        return g_opengl_loaded;
    }

    e_magik_result_types get_opengl_info()
    {
        if(!g_opengl_loaded) return MAGIK_RESULT_GL_FUNCTIONS_NOT_LOADED;

        const GLubyte* version  = glGetString(GL_VERSION);
        if(version)
        {
            std::cout << "OpenGL Version: " << version << std::endl;
        }
        else
        {
            std::cout << "Failed to get OpenGL Version" << std::endl;
        }

        return MAGIK_RESULT_SUCCESS;
    }

    e_magik_result_types gl_register_buffer(uint32_t gl_buffer_id, void** cuda_resource)
    {
        if(!cuda_resource || gl_buffer_id == 0) return MAGIK_RESULT_INVALID_POINTER;
        if(!g_opengl_loaded) return MAGIK_RESULT_GL_FUNCTIONS_NOT_LOADED;

        cudaGraphicsResource_t res = nullptr;
        check_cuda_errors(cudaGraphicsGLRegisterBuffer(&res, gl_buffer_id, cudaGraphicsRegisterFlagsWriteDiscard));
        *cuda_resource = res;
        return MAGIK_RESULT_SUCCESS;
    }

    e_magik_result_types gl_unregister_buffer(void** cuda_resource)
    {
        if(!cuda_resource || !*cuda_resource) return MAGIK_RESULT_INVALID_POINTER;
        check_cuda_errors(cudaGraphicsUnregisterResource(static_cast<cudaGraphicsResource_t>(*cuda_resource)));
        *cuda_resource = nullptr;
        return MAGIK_RESULT_SUCCESS;
    }

    e_magik_result_types map_cuda_to_opengl_buffer(void* cuda_resource, const void* d_ptr, size_t size_of_buffer)
    {
        if(!cuda_resource || !d_ptr) return MAGIK_RESULT_INVALID_POINTER;

        if(!g_opengl_loaded) return MAGIK_RESULT_GL_FUNCTIONS_NOT_LOADED;

        cudaGraphicsResource_t cuda_res = static_cast<cudaGraphicsResource_t>(cuda_resource);
        check_cuda_errors(cudaGraphicsMapResources(1, &cuda_res, 0));

        void* d_resource_ptr = nullptr;
        size_t size_of_resource = 0;
        check_cuda_errors(cudaGraphicsResourceGetMappedPointer(&d_resource_ptr, &size_of_resource, cuda_res));

        if(size_of_buffer > size_of_resource) 
        {
            check_cuda_errors(cudaGraphicsUnmapResources(1, &cuda_res, 0));
            return MAGIK_RESULT_GL_BUFFER_SIZE_MISMATCH;
        }

        check_cuda_errors(cudaMemcpy(d_resource_ptr, d_ptr, size_of_buffer, cudaMemcpyDeviceToDevice));
        check_cuda_errors(cudaGraphicsUnmapResources(1, &cuda_res, 0));

        return MAGIK_RESULT_SUCCESS;
    }
}
