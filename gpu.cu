#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include "exponent.hpp"
#include "image.hpp"
#include "reference.hpp"
#include "systems.hpp"
#include "timer.hpp"

void check(cudaError_t result, const char* what) {
	if (result != cudaSuccess) {
		std::cerr << what << " failed: " << cudaGetErrorString(result) << "\n";
		std::exit(1);
	}
}

__global__ void logistic_kernetl(const double* r_values, double* exponents, int count, int steps) {
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= count) {
		return;
	}

	const double r = r_values[i];
	double x = 0.3;
	for (int n = 0; n < 1000; ++n) {
		x = r * x * (1.0 - x);
	}

	double sum = 0.0;
	for (int n = 0; n < steps; ++n) {
		sum += log(fabs(r * (1.0 - 2.0 * x)));
		x = r * x * (1.0 - x);
	}
	exponents[i] = sum / steps;
}

__global__ void henon_point_kernel(double a, double b, int steps, double* exponent) {
	*exponent = plane_exponent(Henon{ a, b }, steps);
}

__global__ void henon_map_kernel(Grid grid, int steps, double* exponents) {
	const int px = blockIdx.x * blockDim.x + threadIdx.x;
	const int py = blockIdx.y * blockDim.y + threadIdx.y;
	if (px >= grid.width || py >= grid.height) {
		return;
	}
	exponents[py * grid.width + px] = plane_exponent(Henon{ grid.a_at(px), grid.b_at(py) }, steps);
}

bool write_png(const char* filename, Grid grid, const std::vector<double>& exponents) {
	std::vector<unsigned char> image(exponents.size() * 3);
	for (std::size_t i = 0; i < exponents.size(); ++i) {
		const Rgb colour = exponent_colour(exponents[i]);
		image[3 * i] = colour.r;
		image[3 * i + 1] = colour.g;
		image[3 * i + 2] = colour.b;
	}
	return stbi_write_png(filename, grid.width, grid.height, 3, image.data(), grid.width * 3) != 0;
}

int main() {
	int count = 0;
	check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
	std::cout << "devices " << count << "\n";

	cudaDeviceProp props;
	check(cudaGetDeviceProperties(&props, 0), "cudaGetDeviceProperties");
	std::cout << "name " << props.name << "\n";
	std::cout << "compute capability " << props.major << ", " << props.minor << "\n";
	std::cout << "memory " << props.totalGlobalMem / (1024 * 1024) << "\n";
	std::cout << "warp size " << props.warpSize << "\n";

	const int samples = 1024;
	const int steps = 100000;
	std::vector<double> r_values(samples);
	for (int i = 0; i < samples; ++i) {
		r_values[i] = 2.5 + 1.5 * i / (samples - 1);
	}

	double* device_r = nullptr;
	double* device_exponents = nullptr;
	check(cudaMalloc(&device_r, samples * sizeof(double)), "cudaMalloc r");
	check(cudaMalloc(&device_exponents, samples * sizeof(double)), "cudaMalloc exponents");
	check(cudaMemcpy(device_r, r_values.data(), samples * sizeof(double), cudaMemcpyHostToDevice), "copy r");

	const int threads = 256;
	const int blocks = (samples + threads - 1) / threads;
	logistic_kernetl <<<blocks, threads >>> (device_r, device_exponents, samples, steps);
	check(cudaGetLastError(), "kernel launch");
	check(cudaDeviceSynchronize(), "kernel run");

	std::vector<double> exponents(samples);
	check(cudaMemcpy(exponents.data(), device_exponents, samples * sizeof(double), cudaMemcpyDeviceToHost), "copy exponents");
	check(cudaFree(device_r), "cudaFree r");
	check(cudaFree(device_exponents), "cudaFree exponents");

	// compare with CPU
	double worst = 0.0;
	double worst_r = 0.0;
	int sign_differs = 0;
	for (int i = 0; i < samples; ++i) {
		const double cpu = logistic_exponent(r_values[i], steps);
		const double difference = std::abs(exponents[i] - cpu);
		if (difference > worst) {
			worst = difference;
			worst_r = r_values[i];
		}
		if ((exponents[i] > 0.0) != (cpu > 0.0)) {
			++sign_differs;
		}
	}
	std::cout << "gpu r==4 " << exponents[samples - 1] << "\n";
	std::cout << "largest difference " << worst << " at " << worst_r << "\n";
	std::cout << "sign differs at " << sign_differs << " of " << samples << "\n";

	// Henon
	double* device_point = nullptr;
	check(cudaMalloc(&device_point, sizeof(double)), "cudaMalloc point");
	henon_point_kernel<<<1, 1 >>> (1.4, 0.3, 100000, device_point);
	check(cudaGetLastError(), "point launch");
	double point = 0.0;
	check(cudaMemcpy(&point, device_point, sizeof(double), cudaMemcpyDeviceToHost), "copy pont");
	check(cudaFree(device_point), "cudaFree point");
	std::cout << "henon 1.4 0.3 gpu " << point << " cpu " << plane_exponent(Henon{1.4, 0.3}, 100000) << "\n";
	// The same plane as henon_map
	const Grid plane{ 0.0, 2.0, -0.5, 0.5, 768, 384 };
	const int pixels = plane.width * plane.height;
	double* device_map = nullptr;
	check(cudaMalloc(&device_map, pixels * sizeof(double)), "cudaMallc map");

	const dim3 tile(16, 16);
	const dim3 tiles((plane.width + tile.x - 1) / tile.x, (plane.height + tile.y - 1) / tile.y);
	const auto gpu_start = seconds_start();
	henon_map_kernel <<<tiles, tile >>> (plane, 1000, device_map);
	check(cudaGetLastError(), "map launch");
	check(cudaDeviceSynchronize(), "map run");
	const double gpu_time = seconds_since(gpu_start);
	
	std::vector<double> gpu_map(pixels);
	check(cudaMemcpy(gpu_map.data(), device_map, pixels * sizeof(double), cudaMemcpyDeviceToHost), "copy map");
	check(cudaFree(device_map), "cudaFree map");

	const auto cpu_start = seconds_start();
	std::vector<double> cpu_map(pixels);
	for (int py = 0; py < plane.height; ++py) {
		for (int px = 0; px < plane.width; ++px) {
			cpu_map[py * plane.width + px] = plane_exponent(Henon{ plane.a_at(px), plane.b_at(py) }, 1000);
		}
	}
	const double cpu_time = seconds_since(cpu_start);
	std::cout << "map gpu " << gpu_time << " cpu " << cpu_time << "\n";

	// Px by px
	int identical = 0;
	int escape_differs = 0;
	int map_sign_differs = 0;
	double map_worst = 0.0;
	std::vector<double> mismatch(pixels, 0.0);
	for (int i = 0; i < pixels; ++i) {
		const double gpu = gpu_map[i];
		const double cpu = cpu_map[i];
		if (std::isnan(gpu) != std::isnan(cpu)) {
			++escape_differs;
			mismatch[i] = std::numeric_limits<double>::quiet_NaN();
			continue;
		}
		if (std::isnan(gpu)) {
			++identical;
			continue;
		}
		if (gpu == cpu) {
			++identical;
		}
		if ((gpu > 0.0) != (cpu > 0.0)) {
			++map_sign_differs;
			mismatch[i] = 1.0;
		}
		if (std::abs(gpu - cpu) > map_worst) {
			map_worst = std::abs(gpu - cpu);
		}
	}
	std::cout << "pixels " << pixels <<" identical " << identical << "\n";
	std::cout << "escape differs " << escape_differs << " sign differs " << map_sign_differs << "\n";
	std::cout << "largest difference " << map_worst << "\n";
	if (!write_png("henon_map_gpu.png", plane, gpu_map) || !write_png("henon_mismatch.png", plane, mismatch)) {
		std::cerr << "could not write the PNGs\n";
		return 1;
	}
	std::cout << "wrote_henon_map_gpu.png and henon_mismatch.png\n";
	return 0;
}