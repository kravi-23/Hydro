#include "header.cuh"

void FFT(cufftDoubleReal *inp, cufftDoubleComplex *outp)
{
    cufft_call_r2c(inp, outp);

    // Normalize: Divide by N^3 to match your CuPy rfft
    double norm_factor = 1.0 / (double)(Nx * Ny * Nz); 
    Normalize_single<<<grid_slab, block_slab>>>(outp, norm_factor);
    
    cudaDeviceSynchronize();
}

void IFFT(cufftDoubleComplex *inp, cufftDoubleReal *outp)
{
    // First, Multiply by N^3 to match your CuPy irfft logic
    double scaling_factor = (double)(Nx * Ny * Nz);
    Normalize_single<<<grid_slab, block_slab>>>(inp, scaling_factor);

    cufft_call_c2r(inp, outp);
    
    cudaDeviceSynchronize();
}