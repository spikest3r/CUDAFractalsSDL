
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
#include <SDL3/SDL.h>
#include "kernel.h"

constexpr int width = 1920;
constexpr int height = 1080;

constexpr double original_x_range = 3.0;
constexpr double real_center = -0.5;
constexpr double scale_factor = 1.0;
constexpr double x_range_new = original_x_range * scale_factor;
constexpr double x_min = real_center - x_range_new / 2.0; 
constexpr double x_max = real_center + x_range_new / 2.0; 
constexpr double aspect_ratio = double(height) / double(width);
constexpr double y_range = x_range_new * aspect_ratio;
constexpr double y_mid = 0.0;
constexpr double y_min = y_mid - y_range / 2.0;
constexpr double y_max = y_mid + y_range / 2.0;


__global__ void juliaSet_kernel(int w, int h, double c_real, double c_imag, int max_iter, Uint32* pixels) {
	int x = threadIdx.x + blockDim.x * blockIdx.x;
	int y = threadIdx.y + blockDim.y * blockIdx.y;

	if (x >= w || y >= h) return;
	
	double real = x_min + (double)x / width * (x_max - x_min);
	double imag = y_min + (double)y / height * (y_max - y_min);
	
	double zr = real;
	double zi = imag;
	int iter = 0;
	while (zr * zr + zi * zi <= 4 && iter < max_iter) {
		double temp = zr * zr - zi * zi + c_real;
		zi = 2.0 * zr * zi + c_imag;
		zr = temp;
		iter++;
	}

	Uint8 c = (Uint8)(255 * iter / max_iter);
	Uint32 pixel_value = (255 << 24)        
		| (c << 16)          
		| (c << 8)           
		| c;                 

	pixels[y * w + x] = pixel_value;
}

void juliaSet(int w, int h, double c_real, double c_imag, int max_iter, Uint32* pixels) {
	dim3 block(16, 16);  
	dim3 grid((w + block.x - 1) / block.x,
		(h + block.y - 1) / block.y);
	juliaSet_kernel << <grid, block >> > (w, h, c_real, c_imag, max_iter, pixels);
}

__global__ void mandelbrot_kernel(int w, int h, int max_iter, Uint32* pixels) {
	int x = threadIdx.x + blockDim.x * blockIdx.x;
	int y = threadIdx.y + blockDim.y * blockIdx.y;

	if (x >= w || y >= h) return;

	double real = x_min + (double)x / width * (x_max - x_min);
	double imag = y_min + (double)y / height * (y_max - y_min);

	double zr = 0;
	double zi = 0;
	int iter = 0;
	while (zr * zr + zi * zi <= 4 && iter < max_iter) {
		double temp_zr = zr * zr - zi * zi + real;
		zi = 2.0 * zr * zi + imag;
		zr = temp_zr;
		iter++;
	}

	Uint8 c = (Uint8)(255 * iter / max_iter);
	Uint32 pixel_value = (255 << 24)        
		| (c << 16)          
		| (c << 8)           
		| c;                 

	pixels[y * w + x] = pixel_value;
}

void mandelbrot(int w, int h, int max_iter, Uint32* pixels) {
	dim3 block(16, 16);  
	dim3 grid((w + block.x - 1) / block.x,
		(h + block.y - 1) / block.y);
	mandelbrot_kernel << <grid, block >> > (w, h, max_iter, pixels);
}

__global__ void newtons_kernel(int w, int h, int max_iter, Uint32* pixels) {
	int x = threadIdx.x + blockDim.x * blockIdx.x;
	int y = threadIdx.y + blockDim.y * blockIdx.y;

	if (x >= w || y >= h) return;

	double real = x_min + (double)x / width * (x_max - x_min);
	double imag = y_min + (double)y / height * (y_max - y_min);

	double zr = real;
	double zi = imag;
	int iter = 0;
	while (iter < max_iter) {
		double p_prime_r = 3.0 * (zr * zr - zi * zi);
		double p_prime_i = 6.0 * zr * zi; 

		double z_cubed_r = zr * (zr * zr - 3.0 * zi * zi);
		double z_cubed_i = zi * (3.0 * zr * zr - zi * zi);

		double p_r = z_cubed_r - 1.0;
		double p_i = z_cubed_i;

		double denominator = p_prime_r * p_prime_r + p_prime_i * p_prime_i;

		if (denominator < 1e-6) {
			iter = max_iter;
			break;
		}

		double step_r = (p_r * p_prime_r + p_i * p_prime_i) / denominator;
		double step_i = (p_i * p_prime_r - p_r * p_prime_i) / denominator;

		zr -= step_r;
		zi -= step_i;
		iter++;

		if (step_r * step_r + step_i * step_i < 1e-12) {
			break;
		}
	}

	Uint8 c = (Uint8)(255 * iter / max_iter);
	Uint32 pixel_value = (255 << 24)        
		| (c << 16)          
		| (c << 8)           
		| c;                 

	pixels[y * w + x] = pixel_value;
}

void newtons(int w, int h, int max_iter, Uint32* pixels) {
	dim3 block(16, 16);  
	dim3 grid((w + block.x - 1) / block.x,
		(h + block.y - 1) / block.y);
	newtons_kernel << <grid, block >> > (w, h, max_iter, pixels);
}