#include "header.cuh"
#include "data_init.cu"
#include "gpu_data.cu"
#include "cufft_calls.cu"
#include "FFT.cu"
#include <pybind11/pybind11.h>


// Forward FFT (Double)
extern "C" void FFT_d(long in, long out)
{
    // Reinterpret the memory address from Python/CuPy as a CUDA pointer
    cufftDoubleReal *inp = reinterpret_cast<cufftDoubleReal*>(in);
    cufftDoubleComplex *outp = reinterpret_cast<cufftDoubleComplex*>(out);

    FFT(inp, outp); // Calling your simplified double-precision FFT
}

// Inverse FFT (Double)
extern "C" void iFFT_d(long in, long out)
{
    cufftDoubleComplex *inp = reinterpret_cast<cufftDoubleComplex*>(in);
    cufftDoubleReal *outp = reinterpret_cast<cufftDoubleReal*>(out);

    IFFT(inp, outp);
}


extern "C" void FFT_initialize(int N1, int N2, int N3)
{
    // 1. Set the grid parameters
    initialize_parameters(N1, N2, N3);

    // 2. Setup the Plans (Double precision by default now)
    initialize_cufft_variables();

    // 3. Move constants to GPU
    initialize_gpu_data();

    // 4. Allocate any required work arrays on GPU
    Mem_allocation_gpu();

    std::cout << "\n[CUDA] Single-GPU Double Precision FFT Initialized for " 
              << N1 << "x" << N2 << "x" << N3 << std::endl;
}



PYBIND11_MODULE(my_fft, m) {
    m.doc() = "cufft single gpu double precision binding"; 

    // The function you call once at the start
    m.def("fft_init", &FFT_initialize, "Initialize 3D FFT plans and GPU data");

    // The functions you call in your time-stepping loop
    m.def("fft",  &FFT_d, "Forward 3D R2C (Double Precision)");
    m.def("ifft", &iFFT_d, "Inverse 3D C2R (Double Precision)");
}