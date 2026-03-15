#include "header.cuh"

void initialize_gpu_data()
{
    // Use the complex grid size for the normalization/show kernels
    int64 total_complex_points = Nx * Ny * (Nz / 2 + 1);
    grid_slab = {(unsigned int)((total_complex_points + 255) / 256), 1, 1};
    block_slab = {256, 1, 1};

    cudaMemcpyToSymbol(x_gpu, &Nx, sizeof(int64));
    cudaMemcpyToSymbol(y_gpu, &Ny, sizeof(int64));
    cudaMemcpyToSymbol(z_gpu, &Nz, sizeof(int64));
    cudaMemcpyToSymbol(dx_gpu, &dx, sizeof(double));
    cudaMemcpyToSymbol(dy_gpu, &dy, sizeof(double));
    cudaMemcpyToSymbol(dz_gpu, &dz, sizeof(double));
}


template <typename T3>
__global__ void Normalize_single(T3 *data, double factor)
{
    int64 i = threadIdx.x + (blockDim.x * blockIdx.x);
    // Multiply by the factor (e.g., 1/N^3 or N^3)
    data[i].x *= factor;
    data[i].y *= factor;
}

template <typename T3>
__global__ void results_show(T3 *data)
{
    int64 i = threadIdx.x + (blockDim.x * blockIdx.x);
    // Simplify indexing for single GPU (no rank/process math)
    if (abs(data[i].x) > 1e-1 || abs(data[i].y) > 1e-1)
    {
        printf("\nIndex %lld: Value = %f + i%f", i, data[i].x, data[i].y);
    }
}

// Instantiate ONLY double precision to save compile time
template __global__ void Normalize_single<cufftDoubleComplex>(cufftDoubleComplex* data, int64 Normalization_size);
template __global__ void results_show<cufftDoubleComplex>(cufftDoubleComplex *data);