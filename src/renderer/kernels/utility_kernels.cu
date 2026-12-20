#include "utility_kernels.cuh"
#include "cuda_device_utilities.cuh"
#include "cuda_host_utilities.h"
#include "render_settings.h"
#include "device_color_utilities.cuh"
#include "internal_error.h"
#include "cuda_device_random_utilities.cuh"

namespace magik
{
    __global__ static void kernel_generate_free_queue(uint64_t n_element, uint32_t* d_free_queue_id, uint32_t* d_free_queue_live_count)
    {
        uint32_t thread_id = blockIdx.x * blockDim.x + threadIdx.x;
        if(thread_id == 0) { *d_free_queue_live_count = static_cast<uint32_t>(n_element); }
        if(thread_id >= n_element) return;
        d_free_queue_id[thread_id] = thread_id;
    }

    void launch_kernel_generate_free_queue_async(wavefront_state_t& state, uint32_t wavefront_threads_per_block, cudaStream_t user_stream)
    {
        auto& queue_pool = state.paths.queue_pool;
        uint32_t n_element = static_cast<uint32_t>(state.paths.ray_pool.n_element_count);
        uint32_t n_block = (n_element + wavefront_threads_per_block - 1) / wavefront_threads_per_block;

        kernel_generate_free_queue<<<n_block, wavefront_threads_per_block, 0, user_stream>>>(n_element, queue_pool.get_id_device_ptr<free_queue_t>(), queue_pool.get_live_count_device_ptr<free_queue_t>());
        check_cuda_errors(cudaGetLastError());
    }

    struct kernel_assign_from_free_queue_t
    {
        uint32_t* d_complete_queue_id;
        uint32_t* d_complete_queue_count;
        uint32_t* d_free_queue_id;
        uint32_t* d_free_queue_count;
        uint32_t* d_lens_queue_id;
        uint32_t* d_lens_queue_count;

        unsigned long long* d_n_work_item_issued; 
        uint32_t* d_pixel_id;
        uint64_t* d_packed_rng_variables;
        uint32_t* d_active_pixel;
        unsigned long long* d_n_active;

        __host__ static kernel_assign_from_free_queue_t create(wavefront_state_t& state, render_settings_t& render_settings)
        {
            kernel_assign_from_free_queue_t r;
            auto& ray_pool = state.paths.ray_pool;
            auto& queue_pool = state.paths.queue_pool;

            r.d_complete_queue_id = queue_pool.get_id_device_ptr<complete_queue_t>();
            r.d_complete_queue_count = queue_pool.get_live_count_device_ptr<complete_queue_t>();
            r.d_free_queue_id = queue_pool.get_id_device_ptr<free_queue_t>();
            r.d_free_queue_count = queue_pool.get_live_count_device_ptr<free_queue_t>();
            r.d_lens_queue_id = queue_pool.get_id_device_ptr<lens_queue_t>();
            r.d_lens_queue_count = queue_pool.get_live_count_device_ptr<lens_queue_t>();
            r.d_n_work_item_issued = state.progress.d_n_work_item_issued;;
            r.d_pixel_id = ray_pool.get<pixel_id_t>();
            r.d_packed_rng_variables = ray_pool.get<packed_rng_variables_t>();
            r.d_active_pixel = state.progress.convergence_pool.get<active_pixel_t>();
            r.d_n_active = state.progress.d_n_active;
            return r;
        }
    };

    __global__ static void kernel_assign_from_free_queue(kernel_assign_from_free_queue_t args)
    {
        uint32_t queue_index = blockIdx.x * blockDim.x + threadIdx.x;
        if(queue_index >= *args.d_free_queue_count) return;
        uint32_t ray_id = args.d_free_queue_id[queue_index];

        unsigned long long n_active = *args.d_n_active;
        if(n_active == 0)
        {
            uint32_t slot = atomicAdd(args.d_complete_queue_count, 1);
            args.d_complete_queue_id[slot] = ray_id;
            return;
        }

        unsigned long long item = atomicAdd(args.d_n_work_item_issued, 1ull);
        args.d_pixel_id[ray_id] = args.d_active_pixel[item % n_active];
        
        args.d_packed_rng_variables[ray_id] = pack_rng_variables(item, 0);

        uint32_t slot = atomicAdd(args.d_lens_queue_count, 1);
        args.d_lens_queue_id[slot] = ray_id;
    }

    void launch_kernel_assign_from_free_queue_async(wavefront_state_t& state, render_settings_t& render_settings, cudaStream_t user_stream)
    {
        uint32_t threads_per_block = render_settings.wavefront_threads_per_block;
        uint32_t n_block = (state.paths.ray_pool.n_element_count + threads_per_block - 1) / threads_per_block;

        kernel_assign_from_free_queue_t args = kernel_assign_from_free_queue_t::create(state, render_settings);

        kernel_assign_from_free_queue<<<n_block, threads_per_block, 0, user_stream>>>(args);
        check_cuda_errors(cudaGetLastError());

        state.paths.queue_pool.zero_count_async<free_queue_t>(user_stream);
    }

    struct kernel_check_convergence_t
    {
        uint32_t x_resolution;
        uint32_t y_resolution;

        uint32_t n_isi_bin;
        uint32_t x_sample_min;
        uint32_t x_sample_max;
        float noise_threshold;
        float noise_floor;

        color_pipeline_descriptor_t color_pipeline;

        float* d_intrinsic_spectral_irradiance;
        uint32_t* d_x_sample;
        vec3f* d_last_noise_test_scene_color;
        vec3f* d_batch_mean_square_sum;
        uint32_t* d_last_noise_test_x_sample;
        uint32_t* d_n_batch;
        bool* d_needs_samples;

        __host__ static kernel_check_convergence_t create(wavefront_state_t& state, stage_t& stage, color_pipeline_descriptor_t& color_pipeline_descriptor)
        {
            kernel_check_convergence_t r;
            auto& optical_system_settings = stage.optical_system_settings;
            r.x_resolution = optical_system_settings.x_resolution;
            r.y_resolution = optical_system_settings.y_resolution;
            r.n_isi_bin = stage.color_settings.n_isi_bin;

            r.x_sample_min = stage.render_settings.x_sample_min;
            r.x_sample_max = stage.render_settings.x_sample_max;
            r.noise_threshold = stage.render_settings.noise_threshold;
            r.noise_floor = stage.render_settings.noise_floor;

            r.color_pipeline = color_pipeline_descriptor;

            auto& film_pool = state.film.pool;
            auto& adaptive_sampler_pool = state.progress.convergence_pool;
            r.d_intrinsic_spectral_irradiance = film_pool.get<intrinsic_spectral_irradiance_t>();
            r.d_x_sample = film_pool.get<x_sample_t>();
            r.d_last_noise_test_scene_color = adaptive_sampler_pool.get<last_noise_test_scene_color_t>();
            r.d_batch_mean_square_sum = adaptive_sampler_pool.get<batch_mean_square_sum_t>();
            r.d_last_noise_test_x_sample = adaptive_sampler_pool.get<last_noise_test_x_sample_t>();
            r.d_n_batch = adaptive_sampler_pool.get<n_batch_t>();
            r.d_needs_samples = adaptive_sampler_pool.get<needs_samples_t>();

            return r;
        }
    };

    __global__ static void kernel_check_convergence(kernel_check_convergence_t args)
    {
        if(!magik::is_valid_thread(args.x_resolution, args.y_resolution)) return;
        uint32_t pixel_id = magik::get_n_dimensional_thread_id(args.x_resolution, 1);

        uint32_t x_sample = args.d_x_sample[pixel_id];
        uint32_t b = x_sample - args.d_last_noise_test_x_sample[pixel_id];
        if(b == 0) return;

        intrinsic_spectral_irradiance_to_color_args_t isi_args;
        isi_args.n_isi_bin = args.n_isi_bin;
        isi_args.ray_id = pixel_id;
        isi_args.d_intrinsic_spectral_irradiance = args.d_intrinsic_spectral_irradiance;
        isi_args.isi_to_scene_referred_weights = args.color_pipeline.isi_to_scene_referred_weights;
        isi_args.x_sample = 1;

        vec3f now_scene_color = intrinsic_spectral_irradiance_to_scene_color(isi_args);
        vec3f delta = now_scene_color - args.d_last_noise_test_scene_color[pixel_id];

        args.d_batch_mean_square_sum[pixel_id] += delta*delta / static_cast<float>(b);
        args.d_n_batch[pixel_id] += 1;
        args.d_last_noise_test_scene_color[pixel_id] = now_scene_color;
        args.d_last_noise_test_x_sample[pixel_id] = x_sample;

        if(x_sample >= args.x_sample_max)
        {
            args.d_needs_samples[pixel_id] = false;
            return;
        }

        uint32_t n_batch = args.d_n_batch[pixel_id];
        if(x_sample < args.x_sample_min || n_batch < 2)
        {
            args.d_needs_samples[pixel_id] = true;
            return;
        }

        float x_samplef = static_cast<float>(x_sample);
        float n_batch_f = static_cast<float>(n_batch);
        vec3f mean = now_scene_color / x_samplef;
        vec3f sigma2 = (args.d_batch_mean_square_sum[pixel_id] - vec3f{x_samplef, x_samplef, x_samplef} * mean*mean) / (n_batch_f - 1.0f);
        sigma2 = vec3f{fmaxf(sigma2.x, 0.0f), fmaxf(sigma2.y, 0.0f), fmaxf(sigma2.z, 0.0f)};
        vec3f error = vec3f{sqrtf(sigma2.x / x_samplef), sqrtf(sigma2.y / x_samplef), sqrtf(sigma2.z / x_samplef)};
        vec3f rel_error = error / vec3f{fmaxf(fabsf(mean.x), args.noise_floor), fmaxf(fabsf(mean.y), args.noise_floor), fmaxf(fabsf(mean.z), args.noise_floor)};
        float rel_errorf = fmaxf(fmaxf(rel_error.x, rel_error.y), rel_error.z);

        args.d_needs_samples[pixel_id] = rel_errorf > args.noise_threshold;
    }

    void launch_kernel_check_convergence_async(wavefront_state_t& state, stage_t& stage, color_pipeline_descriptor_t& color_pipeline_descriptor, cudaStream_t user_stream)
    {
        dim3 threads_per_block = dim3(stage.render_settings.threads_per_block_x, stage.render_settings.threads_per_block_y, 1);
        dim3 n_block = magik::compute_n_blocks(stage.optical_system_settings.x_resolution, stage.optical_system_settings.y_resolution, stage.render_settings.threads_per_block_x, stage.render_settings.threads_per_block_y);

        kernel_check_convergence_t args = kernel_check_convergence_t::create(state, stage, color_pipeline_descriptor);

        kernel_check_convergence<<<n_block, threads_per_block, 0, user_stream>>>(args);
        check_cuda_errors(cudaGetLastError());
    }
}