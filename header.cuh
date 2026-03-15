#pragma once
#include <iostream>
#include <string>
#include <sstream>
#include <memory>
#include <mpi.h>
#include <initializer_list>
#include <cufft.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <type_traits>



// --- FFT Handles ---
extern cufftHandle planR2C, planC2R; // 'extern' if defined in another .cu file

// --- Grid Parameters ---
extern int64 Nx, Ny, Nz;
extern double pi, dx, dy, dz;

// --- CUFFT Configuration ---
extern int n_r2c[3]; // Changed size to 3 for 3D FFT
extern int rank_r2c; // Should be 3
extern int BATCH_r2c;
extern size_t worksize; // No longer a pointer

// --- CUFFT TYPES ---
extern cufftType_t cufft_type_r2c; // Will be CUFFT_D2Z
extern cufftType_t cufft_type_c2r; // Will be CUFFT_Z2D