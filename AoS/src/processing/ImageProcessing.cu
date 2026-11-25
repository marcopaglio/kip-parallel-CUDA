#include "ImageProcessing.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <memory>
#include <stdexcept>

#define MIN_VALUE 0
#define MAX_VALUE 255

#define BLOCK_SIZE_X 16
#define BLOCK_SIZE_Y 16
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
 * AoS (Array of Structures):
 * - 8x4, 8x8 e 32x32: prestazioni inferiori.
 * - 16x8, 16x16 e 32x16: prestazioni migliori e molto simili.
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

#define OUTPUTS_PER_THREAD 4

#define MAX_KERNEL_SIZE 25
#define MAX_KERNEL_ELEMENTS (MAX_KERNEL_SIZE * MAX_KERNEL_SIZE)

__device__ __constant__ float dc_kernelWeights[MAX_KERNEL_ELEMENTS];

inline void checkCuda(const cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}

__host__ __device__ uint8_t getChannelAsUint8(const float channel) {
    if (channel < MIN_VALUE)
        return MIN_VALUE;
    if (channel > MAX_VALUE)
        return MAX_VALUE;
    return static_cast<uint8_t>(channel);
}

__global__ void convolutionKernel(
        const Pixel* d_originalData, Pixel* d_pixels,
        const unsigned int width, const unsigned int height,
        const unsigned int outputWidth, const unsigned int outputHeight, const unsigned int order) {
    // shared memory
    extern __shared__ Pixel sharedTile[];

    const unsigned int tileWidth = BLOCK_SIZE_X * OUTPUTS_PER_THREAD + order - 1;
    const unsigned int tileHeight = BLOCK_SIZE_Y + order - 1;
    const unsigned int tileElements = tileWidth * tileHeight;

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int baseX = blockIdx.x * BLOCK_SIZE_X * OUTPUTS_PER_THREAD;
    const unsigned int baseY = blockIdx.y * BLOCK_SIZE_Y;

    // Loading tile
    const unsigned int threadId = ty * BLOCK_SIZE_X + tx;
    const unsigned int threadCount = BLOCK_SIZE_X * BLOCK_SIZE_Y;
    const unsigned int numBatches = (tileElements + threadCount - 1) / threadCount;

    for (unsigned int batch = 0; batch < numBatches; batch++) {
        const unsigned int dest = threadId + batch * threadCount;

        if (dest < tileElements) {
            const unsigned int destX = dest % tileWidth;
            const unsigned int destY = dest / tileWidth;
            const unsigned int srcX = baseX + destX;
            const unsigned int srcY = baseY + destY;

            if (srcX < width && srcY < height)
                sharedTile[dest] = d_originalData[srcY * width + srcX];
            else    // not used if image is extended before convolution
                sharedTile[dest] = Pixel{0, 0, 0};
        }
    }

    __syncthreads();    // wait for loading

    // Pixel to thread
    const unsigned int x = baseX + tx * OUTPUTS_PER_THREAD;
    const unsigned int y = baseY + ty;

    if (x >= outputWidth || y >= outputHeight) return; // check inside the image

    // Convolution
    float channelReds[OUTPUTS_PER_THREAD] = {0.0f};
    float channelGreens[OUTPUTS_PER_THREAD] = {0.0f};
    float channelBlues[OUTPUTS_PER_THREAD] = {0.0f};

    for (unsigned int j = 0; j < order; j++) {
        const unsigned int rowOffset = (ty + j) * tileWidth + tx * OUTPUTS_PER_THREAD;

        for (unsigned int i = 0; i < order + OUTPUTS_PER_THREAD; i++) {
            Pixel originalPixel = sharedTile[rowOffset + i];

            for (unsigned int p = 0; p < OUTPUTS_PER_THREAD; p++) {
                if (i >= p && i < p + order) {
                    const float kernelWeight = dc_kernelWeights[j * order + i - p];

                    channelReds[p] += static_cast<float>(originalPixel.getR()) * kernelWeight;
                    channelGreens[p] += static_cast<float>(originalPixel.getG()) * kernelWeight;
                    channelBlues[p] += static_cast<float>(originalPixel.getB()) * kernelWeight;
                }
            }
        }
    }

    for (unsigned int p = 0; p < OUTPUTS_PER_THREAD; p++) {
        const unsigned int outputX = x + p;

        if (outputX < outputWidth)
            d_pixels[y * outputWidth + outputX] = Pixel(getChannelAsUint8(channelReds[p]),
                getChannelAsUint8(channelGreens[p]), getChannelAsUint8(channelBlues[p]));
    }
}

std::unique_ptr<Image> ImageProcessing::convolution(const Image &image, const Kernel &kernel) {
    // Recovering variables
    const unsigned int order = kernel.getOrder();
    const auto kernelWeights = kernel.getWeights();

    const unsigned int width = image.getWidth();
    const unsigned int height = image.getHeight();
    auto originalData = image.getData();

    const unsigned int outputHeight = image.getHeight() - (order - 1);
    const unsigned int outputWidth = image.getWidth() - (order - 1);

    const size_t inputSize = width * height;
    const size_t outputSize = outputWidth * outputHeight;
    const size_t kernelSize = order * order;

    // Output host
    std::vector<Pixel> pixels(outputWidth * outputHeight);

    // Device pointers
    Pixel *d_originalData = nullptr;
    Pixel *d_pixels = nullptr;

    // GPU Memory Allocation
    checkCuda(cudaMalloc(&d_originalData, inputSize * sizeof(Pixel)));
    checkCuda(cudaMalloc(&d_pixels, outputSize * sizeof(Pixel)));

    // Register to pinned memory
    checkCuda(cudaHostRegister(originalData.data(),
        inputSize * sizeof(Pixel),
        cudaHostRegisterDefault));
    checkCuda(cudaHostRegister(pixels.data(),
        outputSize * sizeof(Pixel),
        cudaHostRegisterDefault));

    // Copy inputs from host to device
    checkCuda(cudaMemcpyToSymbol(dc_kernelWeights, kernelWeights.data(),
        kernelSize * sizeof(float)));

    checkCuda(cudaMemcpy(d_originalData, originalData.data(),
            inputSize * sizeof(Pixel),
            cudaMemcpyHostToDevice));

    // Kernel configuration
    dim3 threadsPerBlock(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 blocksPerGrid(
        (outputWidth + BLOCK_SIZE_X * OUTPUTS_PER_THREAD - 1) / (BLOCK_SIZE_X * OUTPUTS_PER_THREAD),
        (outputHeight + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y
    );

    const unsigned int tileWidth = BLOCK_SIZE_X * OUTPUTS_PER_THREAD + order - 1;
    const unsigned int tileHeight = BLOCK_SIZE_Y + order - 1;
    const size_t sharedMemorySize = tileWidth * tileHeight * sizeof(Pixel);

    // Kernel launch
    convolutionKernel<<<blocksPerGrid, threadsPerBlock, sharedMemorySize>>>(
        d_originalData, d_pixels,
        width, height,
        outputWidth, outputHeight, order
    );

    checkCuda(cudaGetLastError());              // check launch errors
    checkCuda(cudaDeviceSynchronize());    // synchronize and intercept kernel errors

    // Copy output from device to host
    checkCuda(cudaMemcpy(pixels.data(), d_pixels,
            outputSize * sizeof(Pixel),
            cudaMemcpyDeviceToHost));

    // Unregister from pinned memory
    checkCuda(cudaHostUnregister(originalData.data()));
    checkCuda(cudaHostUnregister(pixels.data()));

    // Free device memories
    checkCuda(cudaFree(d_originalData));
    checkCuda(cudaFree(d_pixels));

    return std::make_unique<Image>(outputWidth, outputHeight, pixels);
}


std::unique_ptr<Image> ImageProcessing::extendEdge(const Image &image, const unsigned int padding) {
    const auto originalData = image.getData();
    const unsigned int height = image.getHeight();
    const unsigned int width = image.getWidth();

    const unsigned int extendedHeight = height + 2 * padding;
    const unsigned int extendedWidth = width + 2 * padding;

    std::vector<Pixel> pixels(extendedWidth * extendedHeight);
    // copy image main data
    for (unsigned int j = 0; j < height; j++) {
        for (unsigned int i = 0; i < width; i++) {
            pixels[(j + padding) * extendedWidth + (i + padding)] = originalData[j * width + i];
        }
    }

    // fill left internal new columns
    for (unsigned int j = 0; j < height; j++) {
        for (unsigned int i = 0; i < padding; i++) {
            pixels[(j + padding) * extendedWidth + i] = originalData[j * width];
        }
    }

    // fill right internal new columns
    for (unsigned int j = 0; j < height; j++) {
        for (unsigned int i = 0; i < padding; i++) {
            pixels[(j + padding) * extendedWidth + (padding + width + i)] = originalData[j * width + (width - 1)];
        }
    }

    // fill top internal new rows
    for (unsigned int j = 0; j < padding; j++) {
        for (unsigned int i = 0; i < width; i++) {
            pixels[j * extendedWidth + (padding + i)] = originalData[i];
        }
    }

    // fill bottom internal new rows
    for (unsigned int j = 0; j < padding; j++) {
        for (unsigned int i = 0; i < width; i++) {
            pixels[(padding + height + j) * extendedWidth + (padding + i)] = originalData[(height - 1) * width + i];
        }
    }

    // fill corners
    for (unsigned int j = 0; j < padding; j++) {
        for (unsigned int i = 0; i < padding; i++) {
            pixels[j * extendedWidth + i] = originalData[0];                                                                                // top-left
            pixels[(extendedHeight - 1 - j) * extendedWidth + i] = originalData[(height - 1) * width];                                      // bottom-left
            pixels[j * extendedWidth + (extendedWidth - 1 - i)] = originalData[width - 1];                                                  // top-right
            pixels[(extendedHeight - 1 - j) * extendedWidth + (extendedWidth - 1 - i)] = originalData[(height - 1) * width + (width - 1)];  // bottom-right
        }
    }

    return std::make_unique<Image>(extendedWidth, extendedHeight, pixels);
}