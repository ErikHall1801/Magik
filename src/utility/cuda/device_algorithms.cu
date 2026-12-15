#include "device_algorithms.cuh"

#include <cub/device/device_select.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include "cuda_host_utilities.h"
#include "internal_error.h"
#include <bit>

namespace magik
{
    size_t query_active_pixel_compaction_scratch_bytes(uint32_t n_pixel)
    {
        size_t scratch_bytes = 0;

        check_cuda_errors(cub::DeviceSelect::Flagged(
            nullptr, scratch_bytes,
            static_cast<const uint32_t*>(nullptr),
            thrust::make_permutation_iterator(static_cast<const bool*>(nullptr), static_cast<const uint32_t*>(nullptr)),
            static_cast<uint32_t*>(nullptr),
            static_cast<unsigned long long*>(nullptr),
            static_cast<int>(n_pixel)));

        return scratch_bytes;
    }

    void launch_active_pixel_compaction_async(void* d_scratch, size_t scratch_bytes, const bool* d_needs_samples, const uint32_t* d_pixel_order, uint32_t* d_active_pixel, unsigned long long* d_n_active, uint32_t n_pixel, cudaStream_t user_stream)
    {
        check_cuda_errors(cub::DeviceSelect::Flagged(
            d_scratch,
            scratch_bytes,
            d_pixel_order,                                                          // was: thrust::counting_iterator<uint32_t>(0)
            thrust::make_permutation_iterator(d_needs_samples, d_pixel_order),     // was: d_needs_samples
            d_active_pixel,
            d_n_active,
            static_cast<int>(n_pixel),
            user_stream));
    }

    size_t query_queue_sort_scratch_bytes(uint32_t n_element)
    {
        size_t scratch_bytes = 0;
        cub::DoubleBuffer<uint32_t> keys(nullptr, nullptr);
        cub::DoubleBuffer<uint32_t> ids(nullptr, nullptr);
        check_cuda_errors(cub::DeviceRadixSort::SortPairs(nullptr, scratch_bytes, keys, ids, static_cast<int>(n_element), 0, 32));
        return scratch_bytes; 
    }

    __device__ inline uint32_t spread_bits_16(uint32_t v)   // 0000abcd → 0a0b0c0d
    {
        v &= 0x0000FFFF;
        v = (v | (v << 8)) & 0x00FF00FF;
        v = (v | (v << 4)) & 0x0F0F0F0F;
        v = (v | (v << 2)) & 0x33333333;
        v = (v | (v << 1)) & 0x55555555;
        return v;
    }

    __device__ uint32_t morton_2d(uint32_t x, uint32_t y)
    {
        return spread_bits_16(x) | (spread_bits_16(y) << 1);
    }

    __global__ static void kernel_generate_morton_keys(uint32_t* d_key, uint32_t* d_pixel_id, uint32_t x_resolution, uint32_t y_resolution)
    {
        uint32_t thread_id = blockIdx.x * blockDim.x + threadIdx.x;
        if(thread_id >= x_resolution*y_resolution) return;
        d_key[thread_id] = morton_2d(thread_id % x_resolution, thread_id / x_resolution);
        d_pixel_id[thread_id] = thread_id;
    }

    void launch_kernel_compute_pixel_morton_value(uint32_t* d_pixel_order, uint32_t x_resolution, uint32_t y_resolution, uint32_t threads_per_block, cudaStream_t user_stream)
    {
        uint32_t n_pixel = x_resolution*y_resolution;
        uint32_t n_key_bits = 2*std::bit_width(std::max(x_resolution, y_resolution) -1);

        uint32_t* d_key_in_tmp_buffer = nullptr;
        uint32_t* d_key_out_tmp_buffer = nullptr;
        uint32_t* d_value_in_tmp_buffer = nullptr;
        check_cuda_errors(cudaMallocAsync(&d_key_in_tmp_buffer, n_pixel * sizeof(uint32_t), user_stream));
        check_cuda_errors(cudaMallocAsync(&d_key_out_tmp_buffer, n_pixel * sizeof(uint32_t), user_stream));
        check_cuda_errors(cudaMallocAsync(&d_value_in_tmp_buffer, n_pixel * sizeof(uint32_t), user_stream));

        uint32_t n_block = (n_pixel + threads_per_block - 1) / threads_per_block;
        kernel_generate_morton_keys<<<n_block, threads_per_block, 0, user_stream>>>(d_key_in_tmp_buffer, d_value_in_tmp_buffer, x_resolution, y_resolution);
        check_cuda_errors(cudaGetLastError());

        size_t scratch_bytes = 0;
        check_cuda_errors(cub::DeviceRadixSort::SortPairs(nullptr, scratch_bytes, d_key_in_tmp_buffer, d_key_out_tmp_buffer, d_value_in_tmp_buffer, d_pixel_order, static_cast<int>(n_pixel), 0, n_key_bits, user_stream));
        void* d_scratch = nullptr;
        check_cuda_errors(cudaMallocAsync(&d_scratch, scratch_bytes, user_stream));
        check_cuda_errors(cub::DeviceRadixSort::SortPairs(d_scratch, scratch_bytes, d_key_in_tmp_buffer, d_key_out_tmp_buffer, d_value_in_tmp_buffer, d_pixel_order, static_cast<int>(n_pixel), 0, n_key_bits, user_stream));

        check_cuda_errors(cudaFreeAsync(d_scratch, user_stream));
        check_cuda_errors(cudaFreeAsync(d_value_in_tmp_buffer, user_stream));
        check_cuda_errors(cudaFreeAsync(d_key_out_tmp_buffer, user_stream));
        check_cuda_errors(cudaFreeAsync(d_key_in_tmp_buffer, user_stream));
    }
}
