#include "ImageProcessing.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <memory>
#include <stdexcept>

#define MIN_VALUE 0
#define MAX_VALUE 255

#define BLOCK_SIZE_X 16
#define BLOCK_SIZE_Y 8
/*
 * ============================================================
 * CUDA BLOCK_SIZE
 * GPU: NVIDIA GeForce RTX 3050 Laptop GPU
 * SM count: 16
 * Max threads per SM: 1536 (48 warps)
 * Max threads per block: 1024
 * Warp size: 32
 * Max blocks per SM: 16
 * Register per SM: 65536
 * Shared memory per SM: 102400
 * Register per block: 65536
 * Shared memory per block: 49152
 *
 * Configurazioni testate:
 * - BLOCK_SIZE_X * BLOCK_SIZE_Y deve essere multiplo di WARP_SIZE = 32 e <= di MAX_THREAD_PER_BLOCK = 1024
 *
 * BLOCK_SIZE    THREADS/BLOCK   BLOCKS/SM   WARPS/SM   OCCUPANCY
 * ------------------------------------------------------------
 * 8x4               32             16         16        33.33%
 * 8x8               64             16         32        66.67%
 * 16x8             128             12         48       100.00%
 * 16x16            256              6         48       100.00%
 * 32x16            512              3         48       100.00%
 * 32x32           1024              1         32        66.67%
 *
 * RISULTATI
 * ------------------------------------------------------------
 *
 * SoA (Structure of Arrays):
 * - 8x4, 16x8, 16x16 e 32x16: prestazioni molto simili.
 * - 8x8 e 32x32: risultati variabili in funzione delle dimensioni
 *   dell'immagine e del kernel.
 *
 * CONFIGURAZIONE SCELTA
 * ------------------------------------------------------------
 * BLOCK_SIZE_X = 16
 * BLOCK_SIZE_Y = 16
 *
 * Motivi della scelta:
 * - 256 thread per block.
 * - 6 block residenti per SM.
 * - 48 warp residenti per SM.
 * - Occupancy teorica del 100%.
 * - Buon compromesso tra dimensione dei block e occupazione
 *   degli SM.
 * - Prestazioni tra le migliori osservate.
 *
 * ============================================================
 */


inline void checkCuda(const cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}

__device__ uint8_t getChannelAsUint8(const float channel) {
    if (channel < MIN_VALUE)
        return MIN_VALUE;
    if (channel > MAX_VALUE)
        return MAX_VALUE;
    return static_cast<uint8_t>(channel);
}

__global__ void convolutionKernel(
        const uint8_t* d_originalReds, const uint8_t* d_originalGreens, const uint8_t* d_originalBlues,
        uint8_t* d_outputReds, uint8_t* d_outputGreens, uint8_t* d_outputBlues,
        const float* d_kernelWeights,
        const unsigned int width, const unsigned int outputWidth, const unsigned int outputHeight, const unsigned int order) {
    // Pixel to thread
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Check inside the image
    if (x >= outputWidth || y >= outputHeight) return;

    float channelRed = 0;
    float channelGreen = 0;
    float channelBlue = 0;

    // Convolution
    for (unsigned int j = 0; j < order; j++) {
        const unsigned int rowOffset = (y + j) * width + x;
        const unsigned int kernelOffset = j * order;

        for (unsigned int i = 0; i < order; i++) {
            const unsigned int pos = rowOffset + i;
            const float kernelWeight = d_kernelWeights[kernelOffset + i];
            channelRed += static_cast<float>(d_originalReds[pos]) * kernelWeight;
            channelGreen += static_cast<float>(d_originalGreens[pos]) * kernelWeight;
            channelBlue += static_cast<float>(d_originalBlues[pos]) * kernelWeight;
        }
    }

    const unsigned int outputPos = y * outputWidth + x;
    d_outputReds[outputPos] = getChannelAsUint8(channelRed);
    d_outputGreens[outputPos] = getChannelAsUint8(channelGreen);
    d_outputBlues[outputPos] = getChannelAsUint8(channelBlue);
}

std::unique_ptr<Image> ImageProcessing::convolution(const Image &image, const Kernel &kernel) {
    // Recovering variables
    const unsigned int order = kernel.getOrder();
    const auto kernelWeights = kernel.getWeights();

    const unsigned int width = image.getWidth();
    const unsigned int height = image.getHeight();
    const auto originalReds = image.getReds();
    const auto originalGreens = image.getGreens();
    const auto originalBlues = image.getBlues();

    const unsigned int outputHeight = height - (order - 1);
    const unsigned int outputWidth = width - (order - 1);

    const size_t inputSize = width * height;
    const size_t outputSize = outputWidth * outputHeight;
    const size_t kernelSize = order * order;

    // Output host
    std::vector<uint8_t> reds(outputSize);
    std::vector<uint8_t> greens(outputSize);
    std::vector<uint8_t> blues(outputSize);

    // Device pointers
    uint8_t *d_originalReds = nullptr;
    uint8_t *d_originalGreens = nullptr;
    uint8_t *d_originalBlues = nullptr;

    uint8_t *d_outputReds = nullptr;
    uint8_t *d_outputGreens = nullptr;
    uint8_t *d_outputBlues = nullptr;

    float* d_kernelWeights = nullptr;

    // GPU Memory Allocation
    checkCuda(cudaMalloc(&d_originalReds, inputSize * sizeof(uint8_t)));
    checkCuda(cudaMalloc(&d_originalGreens, inputSize * sizeof(uint8_t)));
    checkCuda(cudaMalloc(&d_originalBlues, inputSize * sizeof(uint8_t)));

    checkCuda(cudaMalloc(&d_outputReds, outputSize * sizeof(uint8_t)));
    checkCuda(cudaMalloc(&d_outputGreens, outputSize * sizeof(uint8_t)));
    checkCuda(cudaMalloc(&d_outputBlues, outputSize * sizeof(uint8_t)));

    checkCuda(cudaMalloc(&d_kernelWeights, kernelSize * sizeof(float)));

    // Copy inputs from host to device
    checkCuda(cudaMemcpy(d_originalReds, originalReds.data(),
               inputSize * sizeof(uint8_t),
               cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(d_originalGreens, originalGreens.data(),
               inputSize * sizeof(uint8_t),
               cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(d_originalBlues, originalBlues.data(),
               inputSize * sizeof(uint8_t),
               cudaMemcpyHostToDevice));

    checkCuda(cudaMemcpy(d_kernelWeights, kernelWeights.data(),
               kernelSize * sizeof(float),
               cudaMemcpyHostToDevice));

    // Kernel configuration
    dim3 threadsPerBlock(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 blocksPerGrid(
        (outputWidth + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X,
        (outputHeight + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y
    );

    // Kernel launch
    convolutionKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_originalReds, d_originalGreens, d_originalBlues,
        d_outputReds, d_outputGreens, d_outputBlues,
        d_kernelWeights,
        width, outputWidth, outputHeight, order
    );

    checkCuda(cudaGetLastError());              // check launch errors
    checkCuda(cudaDeviceSynchronize());    // synchronize and intercept kernel errors

    // Copy output from device to host
    checkCuda(cudaMemcpy(reds.data(), d_outputReds,
               outputSize * sizeof(uint8_t),
               cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(greens.data(), d_outputGreens,
               outputSize * sizeof(uint8_t),
               cudaMemcpyDeviceToHost));
    checkCuda(cudaMemcpy(blues.data(), d_outputBlues,
               outputSize * sizeof(uint8_t),
               cudaMemcpyDeviceToHost));

    // Free device memories
    checkCuda(cudaFree(d_originalReds));
    checkCuda(cudaFree(d_originalGreens));
    checkCuda(cudaFree(d_originalBlues));

    checkCuda(cudaFree(d_outputReds));
    checkCuda(cudaFree(d_outputGreens));
    checkCuda(cudaFree(d_outputBlues));

    checkCuda(cudaFree(d_kernelWeights));

    return std::make_unique<Image>(outputWidth, outputHeight, reds, greens, blues);
}


std::unique_ptr<Image> ImageProcessing::extendEdge(const Image &image, const unsigned int padding) {
    const auto originalReds = image.getReds();
    const auto originalGreens = image.getGreens();
    const auto originalBlues = image.getBlues();
    const unsigned int height = image.getHeight();
    const unsigned int width = image.getWidth();

    const unsigned int extendedHeight = height + 2 * padding;
    const unsigned int extendedWidth = width + 2 * padding;

    std::vector<uint8_t> reds(extendedWidth * extendedHeight);
    std::vector<uint8_t> greens(extendedWidth * extendedHeight);
    std::vector<uint8_t> blues(extendedWidth * extendedHeight);
    // copy image main data
    for (unsigned int j = 0; j < height; j++) {
        for (unsigned int i = 0; i < width; i++) {
            const unsigned int pos = (j + padding) * extendedWidth + (i + padding);
            const unsigned int idx = j * width + i;
            reds[pos] = originalReds[idx];
            greens[pos] = originalGreens[idx];
            blues[pos] = originalBlues[idx];
        }
    }

    // fill left internal new columns
    for (unsigned int j = 0; j < height; j++) {
        for (unsigned int i = 0; i < padding; i++) {
            const unsigned int pos = (j + padding) * extendedWidth + i;
            const unsigned int idx = j * width;
            reds[pos] = originalReds[idx];
            greens[pos] = originalGreens[idx];
            blues[pos] = originalBlues[idx];
        }
    }

    // fill right internal new columns
    for (unsigned int j = 0; j < height; j++) {
        for (unsigned int i = 0; i < padding; i++) {
            const unsigned int pos = (j + padding) * extendedWidth + (padding + width + i);
            const unsigned int idx = j * width + (width - 1);
            reds[pos] = originalReds[idx];
            greens[pos] = originalGreens[idx];
            blues[pos] = originalBlues[idx];
        }
    }

    // fill top internal new rows
    for (unsigned int j = 0; j < padding; j++) {
        for (unsigned int i = 0; i < width; i++) {
            const unsigned int pos = j * extendedWidth + (padding + i);
            const unsigned int idx = i;
            reds[pos] = originalReds[idx];
            greens[pos] = originalGreens[idx];
            blues[pos] = originalBlues[idx];
        }
    }

    // fill bottom internal new rows
    for (unsigned int j = 0; j < padding; j++) {
        for (unsigned int i = 0; i < width; i++) {
            const unsigned int pos = (padding + height + j) * extendedWidth + (padding + i);
            const unsigned int idx = (height - 1) * width + i;
            reds[pos] = originalReds[idx];
            greens[pos] = originalGreens[idx];
            blues[pos] = originalBlues[idx];
        }
    }

    // fill corners
    for (unsigned int j = 0; j < padding; j++) {
        for (unsigned int i = 0; i < padding; i++) {
            const unsigned int pos0 = j * extendedWidth + i;
            const unsigned int idx0 = 0;
            reds[pos0] = originalReds[idx0];
            greens[pos0] = originalGreens[idx0];
            blues[pos0] = originalBlues[idx0];

            // bottom-left
            const unsigned int pos1 = (extendedHeight - 1 - j) * extendedWidth + i;
            const unsigned int idx1 = (height - 1) * width;
            reds[pos1] = originalReds[idx1];
            greens[pos1] = originalGreens[idx1];
            blues[pos1] = originalBlues[idx1];

            // top-right
            const unsigned int pos2 = j * extendedWidth + (extendedWidth - 1 - i);
            const unsigned int idx2 = width - 1;
            reds[pos2] = originalReds[idx2];
            greens[pos2] = originalGreens[idx2];
            blues[pos2] = originalBlues[idx2];

            // bottom-right
            const unsigned int pos3 = (extendedHeight - 1 - j) * extendedWidth + (extendedWidth - 1 - i);
            const unsigned int idx3 = (height - 1) * width + (width - 1);
            reds[pos3] = originalReds[idx3];
            greens[pos3] = originalGreens[idx3];
            blues[pos3] = originalBlues[idx3];
        }
    }

    return std::make_unique<Image>(extendedWidth, extendedHeight, reds, greens, blues);
}