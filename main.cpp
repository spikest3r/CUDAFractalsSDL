#include <SDL3/SDL.h>
#include "Windows.h"
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "kernel.h"
#include <stdio.h>
#include <iostream>

#define WIDTH 1920
#define HEIGHT 1080

int main() {
	int choice;
	std::cout << "1. Julia Set\n2. Mandelbrot\n3. Newtons\nChoose an option (1-3): ";
	std::cin >> choice;

	if (choice < 1 || choice > 3) {
		return -1;
	}

	SDL_Init(SDL_INIT_VIDEO);

	SDL_Window* win = SDL_CreateWindow(
		"Fractals",
		WIDTH, HEIGHT, 0
	);

	if (!win) {
		MessageBoxA(NULL, "Failed to create window!", "Fatal error", MB_OK | MB_ICONERROR);
		SDL_Quit();
		return -1;
	}

	SDL_Renderer* renderer = SDL_CreateRenderer(win, NULL);
	if (!renderer) {
		MessageBoxA(NULL, SDL_GetError(), "Renderer fail", MB_OK | MB_ICONERROR);
		SDL_DestroyWindow(win);
		SDL_Quit();
		return -1;
	}

	SDL_Surface* surf = SDL_CreateSurface(
		WIDTH,
		HEIGHT,
		SDL_PIXELFORMAT_ARGB8888
	);
	SDL_LockSurface(surf);

	Uint32* pix = (Uint32*)surf->pixels;
	int pitch = surf->pitch / 4;

	const SDL_PixelFormatDetails* fmt = SDL_GetPixelFormatDetails(surf->format);

	Uint64 start = SDL_GetPerformanceCounter();
	Uint32* host_pixels;
	Uint32* device_pixels;
	size_t size = WIDTH * HEIGHT * sizeof(Uint32);
	cudaHostAlloc(&host_pixels, size, cudaHostAllocMapped);
	surf->pixels = host_pixels;
	cudaHostGetDevicePointer(&device_pixels, host_pixels, 0);

	switch (choice) {
	case 1:
		juliaSet(WIDTH, HEIGHT, -0.7, 0.27015, 256, device_pixels);
		break;
	case 2:
		mandelbrot(WIDTH, HEIGHT, 256, device_pixels);
		break;
	case 3:
		newtons(WIDTH, HEIGHT, 256, device_pixels);
		break;
	default:
		std::cout << "Invalid option.\n";
		return -1;
	}

	cudaDeviceSynchronize();
	Uint64 end = SDL_GetPerformanceCounter();

	double elapsed_ms = (double)(end - start) * 1000.0 / SDL_GetPerformanceFrequency();
	printf("Execution time: %.3f ms\n", elapsed_ms);
	SDL_UnlockSurface(surf);

	SDL_Texture* tex = SDL_CreateTextureFromSurface(renderer, surf);

	SDL_Event e;
	bool running = true;
	while (running) {
		while (SDL_PollEvent(&e)) {
			if (e.type == SDL_EVENT_QUIT) {
				running = false;
			}
		}

		SDL_SetRenderDrawColor(renderer, 20, 20, 20, 255);
		SDL_RenderClear(renderer);
		SDL_RenderTexture(renderer, tex, NULL, NULL);

		SDL_RenderPresent(renderer);
	}

	cudaFreeHost(host_pixels);
	SDL_DestroyTexture(tex);
	SDL_DestroyRenderer(renderer);
	SDL_DestroyWindow(win);
	SDL_Quit();
	return 0;
}