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

#define OUTPUTS_PER_THREAD 4

#define MAX_KERNEL_SIZE 25
#define MAX_KERNEL_ELEMENTS (MAX_KERNEL_SIZE * MAX_KERNEL_SIZE)

__device__ __constant__ float dc_kernelWeights[MAX_KERNEL_ELEMENTS];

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
        const unsigned int width, const unsigned int height,
        const unsigned int outputWidth, const unsigned int outputHeight, const unsigned int order) {
    // shared memory
    extern __shared__ uint8_t sharedMemory[];

    const unsigned int tileWidth = BLOCK_SIZE_X * OUTPUTS_PER_THREAD + order - 1;
    const unsigned int tileHeight = BLOCK_SIZE_Y + order - 1;
    const unsigned int tileElements = tileWidth * tileHeight;

    uint8_t* sharedRedTile = sharedMemory;
    uint8_t* sharedGreenTile = sharedRedTile + tileElements;
    uint8_t* sharedBlueTile = sharedGreenTile + tileElements;

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int baseX = blockIdx.x * BLOCK_SIZE_X * OUTPUTS_PER_THREAD;  // Image origin x_0
    const unsigned int baseY = blockIdx.y * BLOCK_SIZE_Y;                       // Image origin y_0

    // Tile uploading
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

            if (srcX < width && srcY < height) {
                sharedRedTile[dest] = d_originalReds[srcY * width + srcX];
                sharedGreenTile[dest] = d_originalGreens[srcY * width + srcX];
                sharedBlueTile[dest] = d_originalBlues[srcY * width + srcX];
            } else {    // not used if image is extended before convolution
                sharedRedTile[dest] = 0;
                sharedGreenTile[dest] = 0;
                sharedBlueTile[dest] = 0;
            }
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

        for (unsigned int i = 0; i < order + OUTPUTS_PER_THREAD - 1; i++) {
            const unsigned int sharedPos = rowOffset + i;

            const float r = sharedRedTile[sharedPos];
            const float g = sharedGreenTile[sharedPos];
            const float b = sharedBlueTile[sharedPos];

            for (unsigned int p = 0; p < OUTPUTS_PER_THREAD; p++) {
                if (i >= p && i < p + order) {
                    const float kernelWeight = dc_kernelWeights[j * order + i - p];

                    channelReds[p] += r * kernelWeight;
                    channelGreens[p] += g * kernelWeight;
                    channelBlues[p] += b * kernelWeight;
                }
            }
        }
    }

    for (unsigned int p = 0; p < OUTPUTS_PER_THREAD; p++) {
        const unsigned int outputX = x + p;

        if (outputX < outputWidth) {
            d_outputReds[y * outputWidth + outputX] = getChannelAsUint8(channelReds[p]);
            d_outputGreens[y * outputWidth + outputX] = getChannelAsUint8(channelGreens[p]);
            d_outputBlues[y * outputWidth + outputX] = getChannelAsUint8(channelBlues[p]);
        }
    }
}

std::unique_ptr<Image> ImageProcessing::convolution(const Image &image, const Kernel &kernel) {
    // Recovering variables
    const unsigned int order = kernel.getOrder();
    const auto kernelWeights = kernel.getWeights();

    const unsigned int width = image.getWidth();
    const unsigned int height = image.getHeight();
    auto originalReds = image.getReds();
    auto originalGreens = image.getGreens();
    auto originalBlues = image.getBlues();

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

    // GPU Memory Allocation
    checkCuda(cudaMalloc(&d_originalReds, inputSize * sizeof(uint8_t)));
    checkCuda(cudaMalloc(&d_originalGreens, inputSize * sizeof(uint8_t)));
    checkCuda(cudaMalloc(&d_originalBlues, inputSize * sizeof(uint8_t)));

    checkCuda(cudaMalloc(&d_outputReds, outputSize * sizeof(uint8_t)));
    checkCuda(cudaMalloc(&d_outputGreens, outputSize * sizeof(uint8_t)));
    checkCuda(cudaMalloc(&d_outputBlues, outputSize * sizeof(uint8_t)));

    // Register to pinned memory
    checkCuda(cudaHostRegister(originalReds.data(),
        inputSize * sizeof(uint8_t),
        cudaHostRegisterDefault));
    checkCuda(cudaHostRegister(originalGreens.data(),
        inputSize * sizeof(uint8_t),
        cudaHostRegisterDefault));
    checkCuda(cudaHostRegister(originalBlues.data(),
        inputSize * sizeof(uint8_t),
        cudaHostRegisterDefault));

    checkCuda(cudaHostRegister(reds.data(),
        outputSize * sizeof(uint8_t),
        cudaHostRegisterDefault));
    checkCuda(cudaHostRegister(greens.data(),
        outputSize * sizeof(uint8_t),
        cudaHostRegisterDefault));
    checkCuda(cudaHostRegister(blues.data(),
        outputSize * sizeof(uint8_t),
        cudaHostRegisterDefault));

    // Copy inputs from host to device
    if (kernelSize > MAX_KERNEL_ELEMENTS)
        throw std::runtime_error("Kernel size exceeds constant memory capacity");
    checkCuda(cudaMemcpyToSymbol(dc_kernelWeights, kernelWeights.data(),
        kernelSize * sizeof(float)));

    checkCuda(cudaMemcpy(d_originalReds, originalReds.data(),
               inputSize * sizeof(uint8_t),
               cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(d_originalGreens, originalGreens.data(),
               inputSize * sizeof(uint8_t),
               cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(d_originalBlues, originalBlues.data(),
               inputSize * sizeof(uint8_t),
               cudaMemcpyHostToDevice));
    /*
    checkCuda(cudaMemcpyAsync(d_originalReds, originalReds.data(),
               inputSize * sizeof(uint8_t),
               cudaMemcpyHostToDevice, stream));
    checkCuda(cudaMemcpyAsync(d_originalGreens, originalGreens.data(),
               inputSize * sizeof(uint8_t),
               cudaMemcpyHostToDevice, stream));
    checkCuda(cudaMemcpyAsync(d_originalBlues, originalBlues.data(),
               inputSize * sizeof(uint8_t),
               cudaMemcpyHostToDevice, stream));
    */

    // Kernel configuration
    dim3 threadsPerBlock(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 blocksPerGrid(
        (outputWidth + BLOCK_SIZE_X * OUTPUTS_PER_THREAD - 1) / (BLOCK_SIZE_X * OUTPUTS_PER_THREAD),
        (outputHeight + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y
    );

    const unsigned int tileWidth = BLOCK_SIZE_X * OUTPUTS_PER_THREAD + order - 1;
    const unsigned int tileHeight = BLOCK_SIZE_Y + order - 1;
    const size_t sharedMemorySize = 3 * tileWidth * tileHeight * sizeof(uint8_t);

    // Kernel launch
    convolutionKernel<<<blocksPerGrid, threadsPerBlock, sharedMemorySize>>>(
        d_originalReds, d_originalGreens, d_originalBlues,
        d_outputReds, d_outputGreens, d_outputBlues,
        width, height,
        outputWidth, outputHeight, order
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
    /*
    checkCuda(cudaMemcpyAsync(reds.data(), d_outputReds,
        outputSize * sizeof(uint8_t),
        cudaMemcpyDeviceToHost, stream));
    checkCuda(cudaMemcpyAsync(greens.data(), d_outputGreens,
            outputSize * sizeof(uint8_t),
            cudaMemcpyDeviceToHost, stream));
    checkCuda(cudaMemcpyAsync(blues.data(), d_outputBlues,
        outputSize * sizeof(uint8_t),
        cudaMemcpyDeviceToHost, stream));

    // Wait for all operations
    checkCuda(cudaStreamSynchronize(stream));

    // Destroy stream
    checkCuda(cudaStreamDestroy(stream));
    */

    // Unregister from pinned memory
    checkCuda(cudaHostUnregister(originalReds.data()));
    checkCuda(cudaHostUnregister(originalGreens.data()));
    checkCuda(cudaHostUnregister(originalBlues.data()));

    checkCuda(cudaHostUnregister(reds.data()));
    checkCuda(cudaHostUnregister(greens.data()));
    checkCuda(cudaHostUnregister(blues.data()));

    // Free device memories
    checkCuda(cudaFree(d_originalReds));
    checkCuda(cudaFree(d_originalGreens));
    checkCuda(cudaFree(d_originalBlues));

    checkCuda(cudaFree(d_outputReds));
    checkCuda(cudaFree(d_outputGreens));
    checkCuda(cudaFree(d_outputBlues));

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