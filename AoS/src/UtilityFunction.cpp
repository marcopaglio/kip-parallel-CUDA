#include "UtilityFunction.h"

#include <iostream>


void printKernel(const Kernel &kernel) {
    const auto order = kernel.getOrder();
    const auto weights = kernel.getWeights();

    for (int y = 0; y < order; y++) {
        for (int x = 0; x < order; x++) {
            std::cout << weights[x * order + y] << "\t";
        }
        std::cout << std::endl;
    }
}

void printImage(const Image &image) {
    const auto data = image.getData();

    for (auto& row: data) {
        for (auto& pixel: row) {
            std::cout << "(" << static_cast<unsigned int>(pixel.getR()) << ", " <<
                                static_cast<unsigned int>(pixel.getG()) << ", " <<
                                static_cast<unsigned int>(pixel.getB()) << ")" << "\t";
        }
        std::cout << std::endl;
    }
}
