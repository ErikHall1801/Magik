#include "kernel_generate_thin_lens_ray.cuh"
#include "cuda_device_utilities.cuh"
#include "cuda_host_utilities.h"
#include "device_sensor_utilities.cuh"
#include "thin_lens.cuh"

namespace magik
{
    struct kernel_generate_thin_lens_ray_args_t
    {
        curandStatePhilox4_32_10* d_random_device = nullptr;
        uint32_t* d_pixel_id = nullptr;
        vec4f* d_initial_observer_spatial_direction = nullptr;
        vec4f* d_initial_observer_spatial_position = nullptr;
        float* d_sensor_wavelength_nm = nullptr;
        float* d_throughput = nullptr;

        uint32_t* d_lens_queue_id = nullptr;
        uint32_t* d_lens_queue_count = nullptr;
        uint32_t* d_lens_queue_count_total = nullptr;
        uint32_t* d_initial_conditions_queue_id = nullptr;
        uint32_t* d_initial_conditions_queue_count = nullptr;

        uint32_t x_resolution;
        uint32_t y_resolution;
        float max_wavelength_nm;
        float min_wavelength_nm;
        float focal_length;
        float sensor_diagonal_mm;
        vec3f position;
        mat3f orientation;

        color_pipeline_descriptor_t color_pipeline_descriptor;

        __host__ void create(wavefront_state_t& state, stage_t& stage, color_pipeline_descriptor_t& host_color_pipeline_descriptor)
        {
            auto& ray_pool = state.paths.ray_pool;
            auto& queue_pool = state.paths.queue_pool;

            d_random_device = ray_pool.get<random_device_t>();
            d_pixel_id = ray_pool.get<pixel_id_t>();
            d_initial_observer_spatial_direction = ray_pool.get<initial_observer_spatial_direction_t>();
            d_initial_observer_spatial_position = ray_pool.get<initial_observer_spatial_position_t>();
            d_sensor_wavelength_nm = ray_pool.get<sensor_wavelength_nm_t>();
            d_throughput = ray_pool.get<throughput_t>();
            
            d_lens_queue_id = queue_pool.get_id_device_ptr<lens_queue_t>();
            d_lens_queue_count = queue_pool.get_live_count_device_ptr<lens_queue_t>();
            d_lens_queue_count_total = d_lens_queue_count + queue_pool.n_queue;
            d_initial_conditions_queue_id = queue_pool.get_id_device_ptr<initial_conditions_queue_t>();
            d_initial_conditions_queue_count = queue_pool.get_live_count_device_ptr<initial_conditions_queue_t>();

            auto& optical_system_settings = stage.optical_system_settings;
            x_resolution = optical_system_settings.x_resolution;
            y_resolution = optical_system_settings.y_resolution;

            max_wavelength_nm = stage.color_settings.isi_max_wavelength_nm;
            min_wavelength_nm = stage.color_settings.isi_min_wavelength_nm;
            focal_length = stage.optical_system_settings.focal_length;
            sensor_diagonal_mm = stage.optical_system_settings.sensor_diagonal_mm;
            position = stage.optical_system_settings.position;
            orientation = stage.optical_system_settings.orientation;

            color_pipeline_descriptor = host_color_pipeline_descriptor;
        }
    };

    static __global__ void kernel_generate_thin_lens_ray(kernel_generate_thin_lens_ray_args_t args)
    {
        uint32_t queue_index = blockIdx.x * blockDim.x + threadIdx.x;
        if(queue_index == 0) { *args.d_lens_queue_count_total += *args.d_lens_queue_count; }
        if(queue_index >= *args.d_lens_queue_count) return;

        uint32_t ray_id = args.d_lens_queue_id[queue_index];
        uint32_t pixel_id = args.d_pixel_id[ray_id];

        // Logic for making the ray dir and orig. 
        vec3f ray_dir, ray_orig;

        vec3f sensor_pos = generate_z_aligned_sensor_position(args.sensor_diagonal_mm, pixel_id, args.x_resolution, args.y_resolution, &args.d_random_device[ray_id]);
        vec3f sensor_dir = vec3f{0.0f, 0.0f, -1.0f};

        magik::generate_thin_lens_ray(&ray_dir, &ray_orig, sensor_dir, sensor_pos, args.focal_length);

        // To world space
        ray_orig = args.orientation * ray_orig;
        ray_orig += args.position;

        args.d_initial_observer_spatial_direction[ray_id] = vec4f{ray_dir.x, ray_dir.y, ray_dir.z, 0.0f};
        args.d_initial_observer_spatial_position[ray_id] = vec4f{ray_orig.x, ray_orig.y, ray_orig.z, 0.0f};

        float pdf; // Setting for the sampling strategy ? 
        draw_random_wavelength_cmf_inverse_cdf(&args.d_sensor_wavelength_nm[ray_id], &pdf, args.color_pipeline_descriptor, &args.d_random_device[ray_id]);
        args.d_throughput[ray_id] = 1.0f / pdf;

        uint32_t slot = atomicAdd(args.d_initial_conditions_queue_count, 1);
        args.d_initial_conditions_queue_id[slot] = ray_id;
    }

    void launch_kernel_generate_thin_lens_ray_async(wavefront_state_t& state, stage_t& stage, color_pipeline_descriptor_t& color_pipeline_descriptor, cudaStream_t user_stream)
    {
        uint32_t threads_per_block = stage.render_settings.wavefront_threads_per_block;
        uint32_t n_block = (state.paths.queue_pool.ceiling + threads_per_block - 1) / threads_per_block;

        kernel_generate_thin_lens_ray_args_t args;
        args.create(state, stage, color_pipeline_descriptor);

        kernel_generate_thin_lens_ray<<<n_block, threads_per_block, 0, user_stream>>>(args);
        check_cuda_errors(cudaGetLastError());
        
        state.paths.queue_pool.zero_count_async<lens_queue_t>(user_stream);
    }
}
