#pragma once
#include <cub/device/device_radix_sort.cuh>
#include <type_traits>
#include "ray.h"
#include "cuda_host_utilities.h"

namespace magik
{
    template<typename T_key_op>
    __global__ void kernel_generate_sort_keys(const uint32_t* d_id, const uint32_t* d_live_count, uint32_t* d_key, uint32_t n, uint32_t sentinel, T_key_op key_op)
    {
        uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n) return;
        d_key[i] = (i < *d_live_count) ? key_op(d_id[i]) : sentinel;
    }

    // Sorts queue Q by key_op(ray_id). Only the order of d_id changes; live_count stays.
    // n_key_bits: number of bits key_op can produce (at most 31; one bit is reserved for the sentinel).
    template<typename Q, typename T_queue_pool, typename T_key_op> void sort_queue_async(T_queue_pool& queue_pool, T_key_op key_op, uint32_t n_key_bits, void* d_scratch, size_t scratch_bytes, uint32_t threads_per_block, cudaStream_t user_stream)
    {
        static_assert(std::is_trivially_copyable_v<T_key_op>, "key op is passed to a kernel by value");

        uint32_t n = static_cast<uint32_t>(queue_pool.ceiling);
        if(n == 0) return;

        uint32_t sentinel = 1u << n_key_bits;
        uint32_t n_block = (n + threads_per_block - 1) / threads_per_block;

        kernel_generate_sort_keys<<<n_block, threads_per_block, 0, user_stream>>>(queue_pool.template get_id_device_ptr<Q>(), queue_pool.template get_live_count_device_ptr<Q>(), queue_pool.d_sort_key_A, n, sentinel, key_op);
        check_cuda_errors(cudaGetLastError());

        uint32_t* d_queue_id = queue_pool.template get_id_device_ptr<Q>();
        cub::DoubleBuffer<uint32_t> keys(queue_pool.d_sort_key_A, queue_pool.d_sort_key_B);
        cub::DoubleBuffer<uint32_t> ids(d_queue_id, queue_pool.d_sort_id);

        check_cuda_errors(cub::DeviceRadixSort::SortPairs(d_scratch, scratch_bytes, keys, ids, static_cast<int>(n), 0, n_key_bits + 1, user_stream));

        if(ids.Current() != d_queue_id) { queue_pool.template swap_id_with_sort_buffer<Q>(); }
    }
}