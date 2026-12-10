#include "utility_kernels.cuh"
#include "cuda_device_utilities.cuh"
#include "cuda_host_utilities.h"
#include "render_settings.h"

namespace magik
{
    __global__ static void kernel_generate_work_queue_temp(uint64_t ray_pool_capacity, uint32_t* d_work_queue_id)
    {
        uint32_t thread_id = blockIdx.x * blockDim.x + threadIdx.x;
        if(thread_id >= ray_pool_capacity) return;
        d_work_queue_id[thread_id] = thread_id;
    }

    void launch_kernel_generate_work_queue_temp(wavefront_state_t& wavefront_state, cudaStream_t user_stream, render_settings_t& render_settings)
    {
        uint32_t threads_per_block = render_settings.wavefront_threads_per_block;
        uint32_t n_block = (wavefront_state.ray_pool_capacity + threads_per_block - 1) / threads_per_block;
        kernel_generate_work_queue_temp<<<n_block, threads_per_block, 0, user_stream>>>(wavefront_state.ray_pool_capacity, wavefront_state.queue_pool.get_id_ptr<work_queue_t>());

        wavefront_state.queue_pool.set_count_async<work_queue_t>(wavefront_state.ray_pool_capacity, user_stream);
    }

    struct kernel_assign_from_work_queue_t
    {
        uint32_t x_sample_max;
        uint64_t n_pixel;

        uint32_t* d_complete_queue_id;
        uint32_t* d_complete_queue_count;
        uint32_t* d_work_queue_id;
        uint32_t* d_work_queue_count;
        uint32_t* d_work_queue_count_total;
        uint32_t* d_lens_queue_id;
        uint32_t* d_lens_queue_count;

        unsigned long long* d_n_work_item_issued; 
        uint32_t* d_pixel_id;
        curandState_t* d_random_device;

        __host__ void create(wavefront_state_t& wavefront_state, render_settings_t& render_settings)
        {
            x_sample_max = render_settings.x_sample_max;
            n_pixel = uint64_t(wavefront_state.film_pool_x_resolution) * uint64_t(wavefront_state.film_pool_y_resolution);
            d_complete_queue_id = wavefront_state.queue_pool.get_id_ptr<complete_queue_t>();
            d_complete_queue_count = wavefront_state.queue_pool.get_count_ptr<complete_queue_t>();
            d_work_queue_id = wavefront_state.queue_pool.get_id_ptr<work_queue_t>();
            d_work_queue_count = wavefront_state.queue_pool.get_count_ptr<work_queue_t>();
            d_work_queue_count_total = d_work_queue_count + wavefront_state.queue_pool.n_queue;
            d_lens_queue_id = wavefront_state.queue_pool.get_id_ptr<lens_queue_t>();
            d_lens_queue_count = wavefront_state.queue_pool.get_count_ptr<lens_queue_t>();
            d_n_work_item_issued = wavefront_state.d_n_work_item_issued;
            d_pixel_id = wavefront_state.ray_pool.get<pixel_id_t>();
            d_random_device = wavefront_state.ray_pool.get<random_device_t>();
        }
    };

    __global__ static void kernel_assign_from_work_queue(kernel_assign_from_work_queue_t args)
    {
        uint32_t queue_index = blockIdx.x * blockDim.x + threadIdx.x;
        if(queue_index == 0) { *args.d_work_queue_count_total += *args.d_work_queue_count; }
        if(queue_index >= *args.d_work_queue_count) return;
        uint32_t ray_id = args.d_work_queue_id[queue_index];

        unsigned long long item = atomicAdd(args.d_n_work_item_issued, 1ull);
        if(item >= args.n_pixel * args.x_sample_max)
        {
            uint32_t slot = atomicAdd(args.d_complete_queue_count, 1);
            args.d_complete_queue_id[slot] = ray_id;
            return;
        }

        args.d_pixel_id[ray_id] = static_cast<uint32_t>(item % args.n_pixel);
        curand_init(clock64(), ray_id, 0, &args.d_random_device[ray_id]);

        uint32_t slot = atomicAdd(args.d_lens_queue_count, 1);
        args.d_lens_queue_id[slot] = ray_id;
    }

    void launch_kernel_assign_from_work_queue(wavefront_state_t& wavefront_state, cudaStream_t user_stream, render_settings_t& render_settings)
    {
        uint32_t threads_per_block = render_settings.wavefront_threads_per_block;
        uint32_t n_block = (wavefront_state.ray_pool_capacity + threads_per_block - 1) / threads_per_block;

        kernel_assign_from_work_queue_t args;
        args.create(wavefront_state, render_settings);

        kernel_assign_from_work_queue<<<n_block, threads_per_block, 0, user_stream>>>(args);

        wavefront_state.queue_pool.zero_count_async<work_queue_t>(user_stream);
    }
}