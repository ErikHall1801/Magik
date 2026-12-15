#pragma once

namespace magik
{
    size_t query_active_pixel_compaction_scratch_bytes(uint32_t n_pixel);

    void launch_active_pixel_compaction_async(void* d_scratch, size_t scratch_bytes, const bool* d_needs_samples, uint32_t* d_active_pixel, unsigned long long* d_n_active, uint32_t n_pixel, cudaStream_t user_stream);

    size_t query_queue_sort_scratch_bytes(uint32_t n_element);
}
