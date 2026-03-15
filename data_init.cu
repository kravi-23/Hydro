// --- Move these ABOVE your functions ---
#include <header.cuh>
#include <cmath>

void initialize_parameters( Nx_get,  Ny_get,  Nz_get)
{
    Nx = Nx_get;
    Ny = Ny_get;
    Nz = Nz_get;
    n_r2c[0] = Nx;
    n_r2c[1] = Ny;
    n_r2c[2] = Nz;
    rank_r2c = 3;  // 3D FFT
    BATCH_r2c = 1; // Transforming 1 field at a time (e.g., just 'u')

    pi = 2 * asin(1.0);
    dx = (2 * pi) / Nx;
    dy = (2 * pi) / Ny;
    dz = (2 * pi) / Nz;

    // Total data size for a single GPU is just the full cube
     Total_data_size_real_per_gpu = Nx * Ny * Nz;
}

void initialize_cufft_variables()
{
    // 1. Define 3D dimensions (Row-major: X, Y, Z)
    n_r2c[0] = Nx;
    n_r2c[1] = Ny;
    n_r2c[2] = Nz;

    rank_r2c = 3;  // 3D FFT
    BATCH_r2c = 1; // Transforming 1 field at a time (e.g., just 'u')

    // // 2. Set  Precision Types
    cufft_type_r2c = CUFFT_D2Z;
    cufft_type_c2r = CUFFT_Z2D;

    // 3. Create Plans
    size_t worksize; // Stack variable, much safer

    gpuerrcheck_cufft(cufftCreate(&planR2C), __LINE__);
    gpuerrcheck_cufft(cufftCreate(&planC2R), __LINE__);

    // 4. Initialize with MakePlanMany to handle R2C padding
    // Note: Use &worksize to let cuFFT populate the memory requirement
    gpuerrcheck_cufft(cufftMakePlanMany(planR2C, rank_r2c, n_r2c,
                                        NULL, 1, 0, // Input embed
                                        NULL, 1, 0, // Output embed
                                        cufft_type_r2c, BATCH_r2c, &worksize),
                      __LINE__);

    gpuerrcheck_cufft(cufftMakePlanMany(planC2R, rank_r2c, n_r2c,
                                        NULL, 1, 0,
                                        NULL, 1, 0,
                                        cufft_type_c2r, BATCH_r2c, &worksize),
                      __LINE__);
}