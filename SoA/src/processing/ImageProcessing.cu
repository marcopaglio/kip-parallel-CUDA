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
#define NUM_THREADS (BLOCK_SIZE_X * BLOCK_SIZE_Y)

#define OUTPUTS_PER_THREAD 4
#define O_TILE_WIDTH (BLOCK_SIZE_X * OUTPUTS_PER_THREAD)

#define MAX_KERNEL_SIZE 25
#define MAX_KERNEL_ELEMENTS (MAX_KERNEL_SIZE * MAX_KERNEL_SIZE)

__constant__ float dc_kernelWeights[MAX_KERNEL_ELEMENTS];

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
        const unsigned int outputWidth, const unsigned int outputHeight, const unsigned int order,
        const unsigned int tileWidth, const unsigned int tileHeight) {
    // shared memory
    extern __shared__ uint8_t ds_tile[];

    const unsigned int tileElements = tileWidth * tileHeight;

    uint8_t* ds_redTile = ds_tile;
    uint8_t* ds_greenTile = ds_redTile + tileElements;
    uint8_t* ds_blueTile = ds_greenTile + tileElements;

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int baseX = blockIdx.x * O_TILE_WIDTH;  // Image origin x_0
    const unsigned int baseY = blockIdx.y * BLOCK_SIZE_Y;       // Image origin y_0

    // Tile uploading
    const unsigned int threadId = ty * BLOCK_SIZE_X + tx;
    const unsigned int numBatches = (tileElements + NUM_THREADS - 1) / NUM_THREADS;

    for (unsigned int batch = 0; batch < numBatches; batch++) {
        const unsigned int dest = threadId + batch * NUM_THREADS;

        if (dest < tileElements) {
            const unsigned int destX = dest % tileWidth;
            const unsigned int destY = dest / tileWidth;
            const unsigned int srcX = baseX + destX;
            const unsigned int srcY = baseY + destY;

            if (srcX < width && srcY < height) {
                const unsigned int pos = srcY * width + srcX;

                ds_redTile[dest] = d_originalReds[pos];
                ds_greenTile[dest] = d_originalGreens[pos];
                ds_blueTile[dest] = d_originalBlues[pos];
            } else {    // ghost cells not used if image is extended before convolution
                ds_redTile[dest] = 0;
                ds_greenTile[dest] = 0;
                ds_blueTile[dest] = 0;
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
        const unsigned int tileRowOffset = (ty + j) * tileWidth + tx * OUTPUTS_PER_THREAD;
        const unsigned int kernelOffset = j * order;

        for (unsigned int i = 0; i < order + OUTPUTS_PER_THREAD - 1; i++) {
            const unsigned int tilePos = tileRowOffset + i;
            const unsigned int kernelPos = kernelOffset + i;

            const float r = ds_redTile[tilePos];
            const float g = ds_greenTile[tilePos];
            const float b = ds_blueTile[tilePos];

#pragma unroll
            for (unsigned int p = 0; p < OUTPUTS_PER_THREAD; p++) {
                if (i >= p && i < p + order) {
                    const float kernelWeight = dc_kernelWeights[kernelPos - p];

                    channelReds[p] += r * kernelWeight;
                    channelGreens[p] += g * kernelWeight;
                    channelBlues[p] += b * kernelWeight;
                }
            }
        }
    }

#pragma unroll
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

    const unsigned int outputWidth = width - (order - 1);
    const unsigned int outputHeight = height - (order - 1);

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

    // Copy into constant memory
    if (kernelSize > MAX_KERNEL_ELEMENTS)
        throw std::runtime_error("Kernel size exceeds constant memory capacity");
    checkCuda(cudaMemcpyToSymbol(dc_kernelWeights, kernelWeights.data(),
        kernelSize * sizeof(float)));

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
    checkCuda(cudaMemcpy(d_originalReds, originalReds.data(),
               inputSize * sizeof(uint8_t),
               cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(d_originalGreens, originalGreens.data(),
               inputSize * sizeof(uint8_t),
               cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(d_originalBlues, originalBlues.data(),
               inputSize * sizeof(uint8_t),
               cudaMemcpyHostToDevice));

    // Kernel configuration
    dim3 threadsPerBlock(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 blocksPerGrid(
        (outputWidth + O_TILE_WIDTH - 1) / O_TILE_WIDTH,
        (outputHeight + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y
    );

    const unsigned int tileWidth = O_TILE_WIDTH + order - 1;
    const unsigned int tileHeight = BLOCK_SIZE_Y + order - 1;
    const size_t sharedMemorySize = 3 * tileWidth * tileHeight * sizeof(uint8_t);

    // Kernel launch
    convolutionKernel<<<blocksPerGrid, threadsPerBlock, sharedMemorySize>>>(
        d_originalReds, d_originalGreens, d_originalBlues,
        d_outputReds, d_outputGreens, d_outputBlues,
        width, height,
        outputWidth, outputHeight, order,
        tileWidth, tileHeight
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