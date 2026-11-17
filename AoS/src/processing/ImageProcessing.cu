#include "ImageProcessing.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <iostream>
#include <vector>
#include <memory>
#include <stdexcept>

#define MIN_VALUE 0
#define MAX_VALUE 255
#define BLOCK_SIZE 16 // BLOCK_SIZE^2 must be multiple of WARP_SIZE = 32 and <= 1024; i.e. 8, 16, 24, 32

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
        const Pixel* originalData, Pixel* pixels, const float* kernelWeights,
        const unsigned int width, const unsigned int outputWidth, const unsigned int outputHeight, const unsigned int order) {
    // Pixel to thread
    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Check inside the image
    if (x >= outputWidth || y >= outputHeight) return;

    float channelRed = 0;
    float channelGreen = 0;
    float channelBlue = 0;

    for (unsigned int j = 0; j < order; j++) {
        for (unsigned int i = 0; i < order; i++) {
            Pixel originalPixel = originalData[(y + j) * width + (x + i)];
            const float kernelWeight = kernelWeights[j * order + i];
            channelRed += static_cast<float>(originalPixel.getR()) * kernelWeight;
            channelGreen += static_cast<float>(originalPixel.getG()) * kernelWeight;
            channelBlue += static_cast<float>(originalPixel.getB()) * kernelWeight;
        }
    }

    pixels[y * outputWidth + x] = Pixel(getChannelAsUint8(channelRed),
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

    std::vector<Pixel> flattenedData;
    flattenedData.reserve(inputSize);
    for (const auto& row : originalData) {
        flattenedData.insert(
            flattenedData.end(),
            row.begin(),
            row.end()
        );
    }

    // Output host
    std::vector pixels(outputHeight, std::vector<Pixel>(outputWidth));

    // Device pointers
    Pixel *d_originalData = nullptr;
    Pixel *d_pixels = nullptr;
    float *d_kernelWeights = nullptr;

    // GPU Memory Allocation
    checkCuda(cudaMalloc(&d_originalData, inputSize * sizeof(Pixel)));
    checkCuda(cudaMalloc(&d_pixels, outputSize * sizeof(Pixel)));
    checkCuda(cudaMalloc(&d_kernelWeights, kernelSize * sizeof(float)));

    // Copy inputs from host to device
    checkCuda(cudaMemcpy(d_originalData, flattenedData.data(),
            inputSize * sizeof(Pixel),
            cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(d_kernelWeights, kernelWeights.data(),
            kernelSize * sizeof(float),
            cudaMemcpyHostToDevice));

    // Kernel configuration
    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 blocksPerGrid(
        (outputWidth + BLOCK_SIZE - 1) / BLOCK_SIZE,
        (outputHeight + BLOCK_SIZE - 1) / BLOCK_SIZE
    );

    // Kernel launch
    convolutionKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_originalData, d_pixels, d_kernelWeights,
        width, outputWidth, outputHeight, order
    );

    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());

    // Copy output from device to host
    std::vector<Pixel> flattenedPixels(outputSize);
    checkCuda(cudaMemcpy(flattenedPixels.data(), d_pixels,
            outputSize * sizeof(Pixel),
            cudaMemcpyDeviceToHost));

    for (unsigned int y = 0; y < outputHeight; ++y) {
        for (unsigned int x = 0; x < outputWidth; ++x) {
            pixels[y][x] = flattenedPixels[y * outputWidth + x];
        }
    }

    // Free device memories
    checkCuda(cudaFree(d_originalData));
    checkCuda(cudaFree(d_pixels));
    checkCuda(cudaFree(d_kernelWeights));

    return std::make_unique<Image>(outputWidth, outputHeight, pixels);
}


std::unique_ptr<Image> ImageProcessing::extendEdge(const Image &image, const unsigned int padding) {
    const auto originalData = image.getData();
    const unsigned int height = image.getHeight();
    const unsigned int width = image.getWidth();

    const unsigned int extendedHeight = height + 2 * padding;
    const unsigned int extendedWidth = width + 2 * padding;

    std::vector pixels(extendedHeight, std::vector<Pixel>(extendedWidth));
    // copy image main data
    for (unsigned int j = 0; j < height; j++) {
        for (unsigned int i = 0; i < width; i++) {
            pixels[j + padding][i + padding] = originalData[j][i];
        }
    }

    // fill left internal new columns
    for (unsigned int j = 0; j < height; j++) {
        for (unsigned int i = 0; i < padding; i++) {
            pixels[j + padding][i] = originalData[j][0];
        }
    }

    // fill right internal new columns
    for (unsigned int j = 0; j < height; j++) {
        for (unsigned int i = 0; i < padding; i++) {
            pixels[j + padding][padding + width + i] = originalData[j][width - 1];
        }
    }

    // fill top internal new rows
    for (unsigned int j = 0; j < padding; j++) {
        for (unsigned int i = 0; i < width; i++) {
            pixels[j][padding + i] = originalData[0][i];
        }
    }

    // fill bottom internal new rows
    for (unsigned int j = 0; j < padding; j++) {
        for (unsigned int i = 0; i < width; i++) {
            pixels[padding + height + j][padding + i] = originalData[height - 1][i];
        }
    }

    // fill corners
    for (unsigned int j = 0; j < padding; j++) {
        for (unsigned int i = 0; i < padding; i++) {
            pixels[j][i] = originalData[0][0];                                                              // top-left
            pixels[extendedHeight - 1 - j][i] = originalData[height - 1][0];                                // bottom-left
            pixels[j][extendedWidth - 1 - i] = originalData[0][width - 1];                                  // top-right
            pixels[extendedHeight - 1 - j][extendedWidth - 1 - i] = originalData[height - 1][width - 1];    // bottom-right
        }
    }

    return std::make_unique<Image>(extendedWidth, extendedHeight, pixels);
}