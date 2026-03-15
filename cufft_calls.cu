#include "header.cuh"
#pragma once
#include <cufft.h>

/**
 * R2C: Real-to-Complex Transform
 * Uses planR2C (MakePlanMany) to correctly map the 
 * Nx * Ny * Nz real grid to the Nx * Ny * (Nz/2 + 1) complex grid.
 */
void cufft_call_r2c(cufftDoubleReal *input_data, cufftDoubleComplex *output_data)
{
    // D2Z is the double-precision version of R2C
    gpuerrcheck_cufft(cufftExecD2Z(planR2C, input_data, output_data), __LINE__);
}

/**
 * C2R: Complex-to-Real Transform
 * Uses planC2R (MakePlanMany) to transform the Hermitian symmetric 
 * Fourier data back to the physical velocity field.
 */
void cufft_call_c2r(cufftDoubleComplex *input_data, cufftDoubleReal *output_data)
{
    // Z2D is the double-precision version of C2R
    gpuerrcheck_cufft(cufftExecZ2D(planC2R, input_data, output_data), __LINE__);
}