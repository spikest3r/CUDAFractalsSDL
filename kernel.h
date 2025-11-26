#pragma once
#include <SDL3/SDL.h>

void juliaSet(int w, int h, double c_real, double c_imag, int max_iter, Uint32* pixels);
void mandelbrot(int w, int h, int max_iter, Uint32* pixels);
void newtons(int w, int h, int max_iter, Uint32* pixels);