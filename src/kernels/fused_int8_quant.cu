/*
 * Fused INT8 activation quantization kernel for Jetson Orin.
 * Combines abs().amax() reduction + scale computation + int8 quantization
 * into a single kernel launch.
 *
 * Input:  x (FP16, [M, K])
 * Output: x_int8 (INT8, [M, K]), scales (FP32, [M, 1])
 *
 * Per-token (per-row) symmetric quantization:
 *   scale[m] = max(abs(x[m, :])) / 127.0
 *   x_int8[m, k] = round(x[m, k] / scale[m]).clamp(-128, 127)
 */

#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

// Kernel for M >= 1: one block per row, block-level reduction for amax
template <int BLOCK_SIZE>
__global__ void fused_absmax_quantize_kernel(
    const __half* __restrict__ input,   // [M, K]
    int8_t* __restrict__ output,        // [M, K]
    float* __restrict__ scales,         // [M]
    const int M,
    const int K
) {
    const int row = blockIdx.x;
    if (row >= M) return;

    const __half* row_input = input + row * K;
    int8_t* row_output = output + row * K;

    // Step 1: Find per-row absmax using block reduction
    float thread_max = 0.0f;
    for (int k = threadIdx.x; k < K; k += BLOCK_SIZE) {
        float val = __half2float(row_input[k]);
        float abs_val = fabsf(val);
        thread_max = fmaxf(thread_max, abs_val);
    }

    // Block-level max reduction using CUB
    typedef cub::BlockReduce<float, BLOCK_SIZE> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    float row_max = BlockReduce(temp_storage).Reduce(thread_max, cub::Max());

    // Broadcast row_max and compute scale
    __shared__ float shared_scale;
    __shared__ float shared_inv_scale;
    if (threadIdx.x == 0) {
        float scale = row_max / 127.0f;
        // Avoid division by zero
        shared_scale = scale;
        shared_inv_scale = (scale > 0.0f) ? (127.0f / row_max) : 0.0f;
        scales[row] = scale;
    }
    __syncthreads();

    float inv_scale = shared_inv_scale;

    // Step 2: Quantize using the computed scale
    for (int k = threadIdx.x; k < K; k += BLOCK_SIZE) {
        float val = __half2float(row_input[k]);
        float scaled = val * inv_scale;
        // Round to nearest, clamp to [-128, 127]
        int quantized = __float2int_rn(scaled);
        quantized = min(max(quantized, -128), 127);
        row_output[k] = static_cast<int8_t>(quantized);
    }
}

// Python-facing function
std::tuple<torch::Tensor, torch::Tensor> fused_int8_quantize(
    torch::Tensor input  // [M, K] FP16
) {
    TORCH_CHECK(input.is_cuda(), "Input must be on CUDA");
    TORCH_CHECK(input.dtype() == torch::kFloat16, "Input must be FP16");
    TORCH_CHECK(input.dim() == 2, "Input must be 2D [M, K]");

    const int M = input.size(0);
    const int K = input.size(1);

    auto output = torch::empty({M, K}, torch::TensorOptions()
        .dtype(torch::kInt8).device(input.device()));
    auto scales = torch::empty({M, 1}, torch::TensorOptions()
        .dtype(torch::kFloat32).device(input.device()));

    // Choose block size based on K
    const int block_size = (K >= 2048) ? 256 : 128;

    if (block_size == 256) {
        fused_absmax_quantize_kernel<256><<<M, 256>>>(
            reinterpret_cast<const __half*>(input.data_ptr<at::Half>()),
            output.data_ptr<int8_t>(),
            scales.data_ptr<float>(),
            M, K
        );
    } else {
        fused_absmax_quantize_kernel<128><<<M, 128>>>(
            reinterpret_cast<const __half*>(input.data_ptr<at::Half>()),
            output.data_ptr<int8_t>(),
            scales.data_ptr<float>(),
            M, K
        );
    }

    return std::make_tuple(output, scales);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_int8_quantize", &fused_int8_quantize,
          "Fused absmax + INT8 quantization (CUDA)");
}
