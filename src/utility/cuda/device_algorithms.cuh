#pragma once

namespace magik
{
    size_t query_active_pixel_compaction_scratch_bytes(uint32_t n_pixel);

    void launch_active_pixel_compaction_async(void* d_scratch, size_t scratch_bytes, const bool* d_needs_samples, uint32_t* d_active_pixel, unsigned long long* d_n_active, uint32_t n_pixel, cudaStream_t user_stream);

    /*template<typename Q, typename T_key_op> void sort_queue_async(queue_pool_layout& queue_pool, T_key_op key_op, uint32_t n_key_bits, void* d_scratch, size_t scratch_bytes, cudaStream_t user_stream)
    {
        uint32_t n = queue_pool.ceiling;

        // Generate Keys

        // Sort 
    }*/
}
