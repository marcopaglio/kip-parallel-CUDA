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

#define MAX_KERNEL_SIZE 25
#define MAX_KERNEL_ELEMENTS (MAX_KERNEL_SIZE * MAX_KERNEL_SIZE)

__constant__ float dc_kernelWeights[MAX_KERNEL_ELEMENTS];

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
        //const float* d_kernelWeights,
        const unsigned int width, const unsigned int height,
        const unsigned int outputWidth, const unsigned int outputHeight, const unsigned int order,
        const unsigned int tileWidth, const unsigned int tileHeight) {
    // shared memory
    extern __shared__ Pixel ds_tile[];

    const unsigned int tileElements = tileWidth * tileHeight;

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int baseX = blockIdx.x * BLOCK_SIZE_X;
    const unsigned int baseY = blockIdx.y * BLOCK_SIZE_Y;

    // Loading tile
    const unsigned int threadId = ty * BLOCK_SIZE_X + tx;
    const unsigned int numBatches = (tileElements + NUM_THREADS - 1) / NUM_THREADS;

    for (unsigned int batch = 0; batch < numBatches; batch++) {
        const unsigned int dest = threadId + batch * NUM_THREADS;

        if (dest < tileElements) {
            const unsigned int destX = dest % tileWidth;
            const unsigned int destY = dest / tileWidth;
            const unsigned int srcX = baseX + destX;
            const unsigned int srcY = baseY + destY;

            if (srcX < width && srcY < height)
                ds_tile[dest] = d_originalData[srcY * width + srcX];
            else // not used if image is extended before convolution
                ds_tile[dest] = Pixel{0, 0, 0};
        }
    }

    __syncthreads();    // wait for loading

    // Pixel to thread
    const unsigned int x = baseX + tx;
    const unsigned int y = baseY + ty;

    if (x >= outputWidth || y >= outputHeight) return; // check inside the image

    // Convolution
    float channelRed = 0;
    float channelGreen = 0;
    float channelBlue = 0;

    for (unsigned int j = 0; j < order; j++) {
        const unsigned int tileRowOffset = (ty + j) * tileWidth + tx;
        const unsigned int kernelOffset = j * order;

        for (unsigned int i = 0; i < order; i++) {
            Pixel originalPixel = ds_tile[tileRowOffset + i];
            const float kernelWeight = dc_kernelWeights[kernelOffset + i];
            channelRed += static_cast<float>(originalPixel.getR()) * kernelWeight;
            channelGreen += static_cast<float>(originalPixel.getG()) * kernelWeight;
            channelBlue += static_cast<float>(originalPixel.getB()) * kernelWeight;
        }
    }

    d_pixels[y * outputWidth + x] = Pixel(getChannelAsUint8(channelRed),
                         getChannelAsUint8(channelGreen), getChannelAsUint8(channelBlue));
}

std::unique_ptr<Image> ImageProcessing::convolution(const Image &image, const Kernel &kernel) {
    // Recovering variables
    const unsigned int order = kernel.getOrder();
    const auto kernelWeights = kernel.getWeights();

    const unsigned int width = image.getWidth();
    const unsigned int height = image.getHeight();
    const auto originalData = image.getData();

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
    //float *d_kernelWeights = nullptr;

    // GPU Memory Allocation
    checkCuda(cudaMalloc(&d_originalData, inputSize * sizeof(Pixel)));
    checkCuda(cudaMalloc(&d_pixels, outputSize * sizeof(Pixel)));
    //checkCuda(cudaMalloc(&d_kernelWeights, kernelSize * sizeof(float)));

    // Copy into constant memory
    if (kernelSize > MAX_KERNEL_ELEMENTS)
        throw std::runtime_error("Kernel size exceeds constant memory capacity");
    checkCuda(cudaMemcpyToSymbol(dc_kernelWeights, kernelWeights.data(),
        kernelSize * sizeof(float)));

    // Copy inputs from host to device
    checkCuda(cudaMemcpy(d_originalData, originalData.data(),
            inputSize * sizeof(Pixel),
            cudaMemcpyHostToDevice));
    /*
    checkCuda(cudaMemcpy(d_kernelWeights, kernelWeights.data(),
            kernelSize * sizeof(float),
            cudaMemcpyHostToDevice));
    */

    // Kernel configuration
    dim3 threadsPerBlock(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 blocksPerGrid(
        (outputWidth + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X,
        (outputHeight + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y
    );

    const unsigned int tileWidth = BLOCK_SIZE_X + order - 1;
    const unsigned int tileHeight = BLOCK_SIZE_Y + order - 1;
    const size_t sharedMemorySize = tileWidth * tileHeight * sizeof(Pixel);

    // Kernel launch
    convolutionKernel<<<blocksPerGrid, threadsPerBlock, sharedMemorySize>>>(
        d_originalData, d_pixels,
        //d_kernelWeights,
        width, height,
        outputWidth, outputHeight, order,
        tileWidth, tileHeight
    );

    checkCuda(cudaGetLastError());              // check launch errors
    checkCuda(cudaDeviceSynchronize());    // synchronize and intercept kernel errors

    // Copy output from device to host
    checkCuda(cudaMemcpy(pixels.data(), d_pixels,
            outputSize * sizeof(Pixel),
            cudaMemcpyDeviceToHost));

    // Free device memories
    checkCuda(cudaFree(d_originalData));
    checkCuda(cudaFree(d_pixels));
    //checkCuda(cudaFree(d_kernelWeights));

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