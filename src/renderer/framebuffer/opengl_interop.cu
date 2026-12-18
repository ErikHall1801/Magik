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

        unsigned int n_gl_device = 0;
        int gl_device = 0;
        if(cudaGLGetDevices(&n_gl_device, &gl_device, 1, cudaGLDeviceListAll) != cudaSuccess || n_gl_device == 0) {return MAGIK_RESULT_CUDA_GL_NO_DEVICE;}

        int previous_device = 0;
        cudaGetDevice(&previous_device);
        cudaSetDevice(gl_device);

        cudaGraphicsResource_t res = nullptr;
        auto result = cudaGraphicsGLRegisterBuffer(&res, gl_buffer_id, cudaGraphicsRegisterFlagsWriteDiscard);
        
        cudaSetDevice(previous_device);

        if(result != cudaError_t::cudaSuccess) return MAGIK_RESULT_CUDA_GL_BUFFER_REGISTRATION_FAILED;
        *cuda_resource = res;
        return MAGIK_RESULT_SUCCESS;
    }

    e_magik_result_types gl_unregister_buffer(void** cuda_resource)
    {
        if(!cuda_resource || !*cuda_resource) return MAGIK_RESULT_INVALID_POINTER;
        auto result = cudaGraphicsUnregisterResource(static_cast<cudaGraphicsResource_t>(*cuda_resource));
        if(result != cudaError_t::cudaSuccess) return MAGIK_RESULT_CUDA_GL_BUFFER_UNREGISTRATION_FAILED;
        *cuda_resource = nullptr;
        return MAGIK_RESULT_SUCCESS;
    }

    e_magik_result_types map_cuda_to_opengl_buffer(void* cuda_resource, const void* d_ptr, size_t size_of_buffer)
    {
        if(!cuda_resource || !d_ptr) return MAGIK_RESULT_INVALID_POINTER;

        if(!g_opengl_loaded) return MAGIK_RESULT_GL_FUNCTIONS_NOT_LOADED;

        cudaPointerAttributes attr;
        if(cudaPointerGetAttributes(&attr, d_ptr) != cudaSuccess) return MAGIK_RESULT_INVALID_POINTER;
        if(attr.type != cudaMemoryTypeDevice && attr.type != cudaMemoryTypeManaged) return MAGIK_RESULT_INVALID_POINTER;

        int previous_device = 0;
        cudaGetDevice(&previous_device);
        cudaSetDevice(attr.device);

        cudaGraphicsResource_t cuda_res = static_cast<cudaGraphicsResource_t>(cuda_resource);
        auto result = cudaGraphicsMapResources(1, &cuda_res, 0);
        if(result != cudaError_t::cudaSuccess) 
        {
            cudaSetDevice(previous_device);
            return MAGIK_RESULT_CUDA_GL_RESOURCE_MAP_FAILED;
        }

        void* d_resource_ptr = nullptr;
        size_t size_of_resource = 0;
        result = cudaGraphicsResourceGetMappedPointer(&d_resource_ptr, &size_of_resource, cuda_res);
        if(result != cudaError_t::cudaSuccess)
        {
            cudaSetDevice(previous_device);
            cudaGraphicsUnmapResources(1, &cuda_res, 0);
            return MAGIK_RESULT_CUDA_GL_GET_MAPPED_POINTER_FAILED;
        }

        if(size_of_buffer > size_of_resource) 
        {
            result = cudaGraphicsUnmapResources(1, &cuda_res, 0);
            if(result != cudaError_t::cudaSuccess) 
            {
                cudaSetDevice(previous_device);
                return MAGIK_RESULT_CUDA_GL_UNMAP_RESOURCES_FAILED;
            }

            cudaSetDevice(previous_device);
            return MAGIK_RESULT_GL_BUFFER_SIZE_MISMATCH;
        }

        result = cudaMemcpy(d_resource_ptr, d_ptr, size_of_buffer, cudaMemcpyDeviceToDevice);
        if(result != cudaError_t::cudaSuccess)
        {
            cudaGraphicsUnmapResources(1, &cuda_res, 0);
            cudaSetDevice(previous_device);
            return MAGIK_RESULT_CUDA_GL_MEMCPY_FAILED;
        }
        
        result = cudaGraphicsUnmapResources(1, &cuda_res, 0);
        if(result != cudaError_t::cudaSuccess)
        {
            cudaSetDevice(previous_device);
            return MAGIK_RESULT_CUDA_GL_UNMAP_RESOURCES_FAILED;
        }

        cudaSetDevice(previous_device);

        return MAGIK_RESULT_SUCCESS;
    }
}
