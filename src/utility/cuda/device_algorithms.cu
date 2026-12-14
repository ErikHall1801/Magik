#include "device_algorithms.cuh"

#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#include "cuda_host_utilities.h"
#include "ray.h"

namespace magik
{
    size_t query_active_pixel_compaction_scratch_bytes(uint32_t n_pixel)
    {
        size_t scratch_bytes = 0;

        check_cuda_errors(cub::DeviceSelect::Flagged(
            nullptr,
            scratch_bytes,
            thrust::counting_iterator<uint32_t>(0),
            static_cast<bool*>(nullptr),                 // d_flags
            static_cast<uint32_t*>(nullptr),             // d_out
            static_cast<unsigned long long*>(nullptr),   // d_num_selected_out
            static_cast<int>(n_pixel)));

        return scratch_bytes;
    }

    void launch_active_pixel_compaction_async(void* d_scratch, size_t scratch_bytes, const bool* d_needs_samples, uint32_t* d_active_pixel, unsigned long long* d_n_active, uint32_t n_pixel, cudaStream_t user_stream)
    {
        check_cuda_errors(cub::DeviceSelect::Flagged(
            d_scratch,
            scratch_bytes,
            thrust::counting_iterator<uint32_t>(0),
            d_needs_samples,
            d_active_pixel,
            d_n_active,
            static_cast<int>(n_pixel),
            user_stream));
    }
}
