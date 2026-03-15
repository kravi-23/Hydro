#include <cuda_runtime.h>
#include <cuComplex.h>


extern "C"{

# define BLOCK_SIZE  256
__global__ void ARRAY_MULT(const double* __restrict__ u, const double* __restrict__ v, const double* __restrict__ w, 
                                           double* __restrict__ uu, double* __restrict__ vv, double* __restrict__ ww, 
                                           double* __restrict__ uv, double* __restrict__ uw, double* __restrict__ vw, int N_total) {
        
        // 1. Declare Shared Memory (The 'Workbench')
        // Size should match your thread_per_block (e.g., 256)
        __shared__ double s_u[BLOCK_SIZE];
        __shared__ double s_v[BLOCK_SIZE];
        __shared__ double s_w[BLOCK_SIZE];

        int tid = threadIdx.x; // Thread index within the block
        int idx = blockIdx.x * blockDim.x + tid; // Global index

        if (tid < BLOCK_SIZE) {
        s_u[tid] = u[idx];
        s_v[tid] = v[idx];
        s_w[tid] = w[idx];
    }   
    __syncthreads();
        
        if (idx < N_total) {
            double val_u = s_u[tid];
            double val_v = s_v[tid];
            double val_w = s_w[tid];

            uu[idx] = val_u * val_u;
            vv[idx] = val_v * val_v;
            ww[idx] = val_w * val_w;
            uv[idx] = val_u * val_v;
            uw[idx] = val_u * val_w;
            vw[idx] = val_v * val_w;
        }}



// __global__ void TOTAL_FLUX(cuDoubleComplex*uk2,cuDoubleComplex*vk2,cuDoubleComplex*wk2,cuDoubleComplex*uvk,cuDoubleComplex*uwk,cuDoubleComplex*vwk,
//                     cuDoubleComplex* uk,cuDoubleComplex* vk,cuDoubleComplex* wk,
//                     double* K_sq, double* KX,double* KY,double* KZ,double nu,
//                     cuDoubleComplex* rhsx, cuDoubleComplex* rhsy, cuDoubleComplex* rhsz, int N_total){
   

//     int glb_idx = blockIdx.x*blockDim.x + threadIdx.x;
    
//     if (glb_idx < N_total){
//         cuDoubleComplex factor1 = make_cuDoubleComplex(0.0, KX[glb_idx]);
//         cuDoubleComplex factor2 = make_cuDoubleComplex(0.0, KY[glb_idx]);
//         cuDoubleComplex factor3 = make_cuDoubleComplex(0.0, KZ[glb_idx]);
        
//         cuDoubleComplex factor4 = make_cuDoubleComplex(-nu*((KX[glb_idx]*KX[glb_idx]) + (KY[glb_idx]*KY[glb_idx]) + (KZ[glb_idx]*KZ[glb_idx])), 0.0);
//         cuDoubleComplex k_sq = make_cuDoubleComplex(K_sq[glb_idx],0.0);
//         // ###### ADVECTIVE TERM  ###########
//         cuDoubleComplex adv_term_x = cuCadd(cuCadd(cuCmul(factor1,uk2[glb_idx]),cuCmul(factor2,uvk[glb_idx])),cuCmul(factor3,uwk[glb_idx]));
//         cuDoubleComplex adv_term_y = cuCadd(cuCadd(cuCmul(factor1,uvk[glb_idx]),cuCmul(factor2,vk2[glb_idx])),cuCmul(factor3,vwk[glb_idx]));
//         cuDoubleComplex adv_term_z = cuCadd(cuCadd(cuCmul(factor1,uwk[glb_idx]),cuCmul(factor2,vwk[glb_idx])),cuCmul(factor3,wk2[glb_idx]));
        
        
//         // ####### PRESSURE TERM  ###########
//         cuDoubleComplex t1 = cuCmul(factor1,adv_term_x);
//         cuDoubleComplex t2 = cuCmul(factor2,adv_term_y);
//         cuDoubleComplex t3 = cuCmul(factor3,adv_term_z);
//         cuDoubleComplex tem = cuCadd(t1,cuCadd(t2,t3));
//         cuDoubleComplex pres = cuCdiv(tem,k_sq);
       
//         cuDoubleComplex pres_x = cuCmul(factor1,pres);
//         cuDoubleComplex pres_y = cuCmul(factor2,pres);
//         cuDoubleComplex pres_z = cuCmul(factor3,pres);
   
//         // ###### DIFFUSIVE TERM   #########
//         cuDoubleComplex diff_term_x =  cuCmul(factor4,uk[glb_idx]);
//         cuDoubleComplex diff_term_y =  cuCmul(factor4,vk[glb_idx]);
//         cuDoubleComplex diff_term_z =  cuCmul(factor4,wk[glb_idx]);
    
//         // ###### TOTAL RIGHT HAND SIDE TERM ( DIFFUSIVE + PRESSURE + NON-LINEAR)  ########
//         rhsx[glb_idx] = cuCsub(cuCsub(diff_term_x , adv_term_x),pres_x);
//         rhsy[glb_idx] = cuCsub(cuCsub(diff_term_y , adv_term_y),pres_y);
//         rhsz[glb_idx] = cuCsub(cuCsub(diff_term_z , adv_term_z),pres_z);
        
//     }}





__global__ void TOTAL_FLUX_Double(cuDoubleComplex*uk2,cuDoubleComplex*vk2,cuDoubleComplex*wk2,cuDoubleComplex*uvk,cuDoubleComplex*uwk,cuDoubleComplex*vwk,
                    cuDoubleComplex* uk,cuDoubleComplex* vk,cuDoubleComplex* wk,
                    double* K_sq, double* KX,double* KY,double* KZ,
                    cuDoubleComplex* rhsx, cuDoubleComplex* rhsy, cuDoubleComplex* rhsz, int N_total){
   

    int glb_idx = blockIdx.x*blockDim.x + threadIdx.x;
    
    if (glb_idx < N_total){
        cuDoubleComplex factor1 = make_cuDoubleComplex(0.0, KX[glb_idx]);
        cuDoubleComplex factor2 = make_cuDoubleComplex(0.0, KY[glb_idx]);
        cuDoubleComplex factor3 = make_cuDoubleComplex(0.0, KZ[glb_idx]);
        cuDoubleComplex unity = make_cuDoubleComplex(-1.0, 0.0);
        // cuDoubleComplex factor4 = make_cuDoubleComplex(-nu*((KX[glb_idx]*KX[glb_idx]) + (KY[glb_idx]*KY[glb_idx]) + (KZ[glb_idx]*KZ[glb_idx])), 0.0);
        cuDoubleComplex k_sq = make_cuDoubleComplex(K_sq[glb_idx],0.0);
        // ###### ADVECTIVE TERM  ###########
        cuDoubleComplex adv_term_x = cuCadd(cuCadd(cuCmul(factor1,uk2[glb_idx]),cuCmul(factor2,uvk[glb_idx])),cuCmul(factor3,uwk[glb_idx]));
        cuDoubleComplex adv_term_y = cuCadd(cuCadd(cuCmul(factor1,uvk[glb_idx]),cuCmul(factor2,vk2[glb_idx])),cuCmul(factor3,vwk[glb_idx]));
        cuDoubleComplex adv_term_z = cuCadd(cuCadd(cuCmul(factor1,uwk[glb_idx]),cuCmul(factor2,vwk[glb_idx])),cuCmul(factor3,wk2[glb_idx]));
        
        
        // ####### PRESSURE TERM  ###########
        cuDoubleComplex t1 = cuCmul(factor1,adv_term_x);
        cuDoubleComplex t2 = cuCmul(factor2,adv_term_y);
        cuDoubleComplex t3 = cuCmul(factor3,adv_term_z);
        cuDoubleComplex tem = cuCadd(t1,cuCadd(t2,t3));
        cuDoubleComplex pres = cuCdiv(tem,k_sq);
       
        cuDoubleComplex pres_x = cuCmul(factor1,pres);
        cuDoubleComplex pres_y = cuCmul(factor2,pres);
        cuDoubleComplex pres_z = cuCmul(factor3,pres);
   
        // ###### DIFFUSIVE TERM   #########
        // cuDoubleComplex diff_term_x =  cuCmul(factor4,uk[glb_idx]);
        // cuDoubleComplex diff_term_y =  cuCmul(factor4,vk[glb_idx]);
        // cuDoubleComplex diff_term_z =  cuCmul(factor4,wk[glb_idx]);
    
        // ###### TOTAL RIGHT HAND SIDE TERM ( DIFFUSIVE + PRESSURE + NON-LINEAR)  ########
        rhsx[glb_idx] = cuCmul(cuCadd(adv_term_x,pres_x),unity);
        rhsy[glb_idx] = cuCmul(cuCadd(adv_term_y,pres_y),unity);
        rhsz[glb_idx] = cuCmul(cuCadd(adv_term_z,pres_z),unity);
        
    }}




// __global__ void TOTAL_FLUX_Single(cuFloatComplex*uk2,cuFloatComplex*vk2,cuFloatComplex*wk2,cuFloatComplex*uvk,cuFloatComplex*uwk,cuFloatComplex*vwk,
//                     cuFloatComplex* uk,cuFloatComplex* vk,cuFloatComplex* wk,
//                     float* K_sq, float* KX,float* KY,float* KZ,
//                     cuFloatComplex* rhsx, cuFloatComplex* rhsy, cuFloatComplex* rhsz, int N_total){
   

//     int glb_idx = blockIdx.x*blockDim.x + threadIdx.x;
    
//     if (glb_idx < N_total){
//         cuFloatComplex factor1 = make_cuFloatComplex(0.0, KX[glb_idx]);
//         cuFloatComplex factor2 = make_cuFloatComplex(0.0, KY[glb_idx]);
//         cuFloatComplex factor3 = make_cuFloatComplex(0.0, KZ[glb_idx]);
//         cuFloatComplex unity = make_cuFloatComplex(-1.0, 0.0);
//         // cuDoubleComplex factor4 = make_cuDoubleComplex(-nu*((KX[glb_idx]*KX[glb_idx]) + (KY[glb_idx]*KY[glb_idx]) + (KZ[glb_idx]*KZ[glb_idx])), 0.0);
//         cuFloatComplex k_sq = make_cuFloatComplex(K_sq[glb_idx],0.0);
//         // ###### ADVECTIVE TERM  ###########
//         cuFloatComplex adv_term_x = cuCadd(cuCadd(cuCmul(factor1,uk2[glb_idx]),cuCmul(factor2,uvk[glb_idx])),cuCmul(factor3,uwk[glb_idx]));
//         cuFloatComplex adv_term_y = cuCadd(cuCadd(cuCmul(factor1,uvk[glb_idx]),cuCmul(factor2,vk2[glb_idx])),cuCmul(factor3,vwk[glb_idx]));
//         cuFloatComplex adv_term_z = cuCadd(cuCadd(cuCmul(factor1,uwk[glb_idx]),cuCmul(factor2,vwk[glb_idx])),cuCmul(factor3,wk2[glb_idx]));
        
        
//         // ####### PRESSURE TERM  ###########
//         cuFloatComplex t1 = cuCmul(factor1,adv_term_x);
//         cuFloatComplex t2 = cuCmul(factor2,adv_term_y);
//         cuFloatComplex t3 = cuCmul(factor3,adv_term_z);
//         cuFloatComplex tem = cuCadd(t1,cuCadd(t2,t3));
//         cuFloatComplex pres = cuCdiv(tem,k_sq);
       
//         cuFloatComplex pres_x = cuCmul(factor1,pres);
//         cuFloatComplex pres_y = cuCmul(factor2,pres);
//         cuFloatComplex pres_z = cuCmul(factor3,pres);
   
//         // ###### DIFFUSIVE TERM   #########
//         // cuDoubleComplex diff_term_x =  cuCmul(factor4,uk[glb_idx]);
//         // cuDoubleComplex diff_term_y =  cuCmul(factor4,vk[glb_idx]);
//         // cuDoubleComplex diff_term_z =  cuCmul(factor4,wk[glb_idx]);
    
//         // ###### TOTAL RIGHT HAND SIDE TERM ( DIFFUSIVE + PRESSURE + NON-LINEAR)  ########
//         rhsx[glb_idx] = cuCmul(cuCadd(adv_term_x,pres_x),unity);
//         rhsy[glb_idx] = cuCmul(cuCadd(adv_term_y,pres_y),unity);
//         rhsz[glb_idx] = cuCmul(cuCadd(adv_term_z,pres_z),unity);
        
//     }}







__global__ void EULER(cuDoubleComplex* kx1,cuDoubleComplex* ky1,cuDoubleComplex* kz1, 
                                   cuDoubleComplex* uk, cuDoubleComplex* vk, cuDoubleComplex* wk,
                                   cuDoubleComplex* exp_factor_array,
                                   double dt,int N_total) {
                             
    int glb_idx = blockIdx.x*blockDim.x + threadIdx.x;
 
    if (glb_idx < N_total) {
        
        cuDoubleComplex factor = make_cuDoubleComplex(dt, 0.0);
        
        uk[glb_idx] = cuCmul(cuCadd(uk[glb_idx], cuCmul(factor, kx1[glb_idx])), exp_factor_array[glb_idx]);
        vk[glb_idx] = cuCmul(cuCadd(vk[glb_idx], cuCmul(factor, ky1[glb_idx])), exp_factor_array[glb_idx]);
        wk[glb_idx] = cuCmul(cuCadd(wk[glb_idx], cuCmul(factor, kz1[glb_idx])), exp_factor_array[glb_idx]);
    }}

__global__ void RK2(cuDoubleComplex* kx1, cuDoubleComplex* kx2, 
                             cuDoubleComplex* ky1, cuDoubleComplex* ky2,
                             cuDoubleComplex* kz1, cuDoubleComplex* kz2,
                             double* mask, double dt,
                             cuDoubleComplex* uk, cuDoubleComplex* vk, cuDoubleComplex* wk,
                             int N_total) {
 
    int glb_idx = blockIdx.x*blockDim.x + threadIdx.x;

    if (glb_idx < N_total) {
        
        cuDoubleComplex factor = make_cuDoubleComplex(0.5 * dt, 0.0);
        cuDoubleComplex dealias = make_cuDoubleComplex(mask[glb_idx],0.0);

        uk[glb_idx] = cuCmul(dealias,cuCadd(uk[glb_idx], cuCmul(factor, cuCadd(kx1[glb_idx], kx2[glb_idx]))));
        vk[glb_idx] = cuCmul(dealias,cuCadd(vk[glb_idx], cuCmul(factor, cuCadd(ky1[glb_idx], ky2[glb_idx]))));
        wk[glb_idx] = cuCmul(dealias,cuCadd(wk[glb_idx], cuCmul(factor, cuCadd(kz1[glb_idx], kz2[glb_idx]))));
    }}
}

  //extern "C"

