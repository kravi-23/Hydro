# import numpy as np 
import cupy as cp
from cupy.cuda import cufft 
import time
device_id = 1

with cp.cuda.Device(device_id):
    ######## N MAX CAN GO UPTO 460 FOR 24GB RAM  ##########
    
    N = 128

    N_total = cp.int64(N**3)

    N_total_k = cp.int64(N**2*(N//2 + 1))

    L = 2*cp.pi
    dx = L/N

    nu = 0.05

    steps = cp.int64(10001)

    dt = cp.float64(0.2*2*dx**2/(nu*cp.pi**2))

    typ = cp.float64
    typ_complex = cp.complex128

    ####### Real Space Arrays
    x = cp.linspace(0,L,N,endpoint = False, dtype=typ)
    X,Y,Z = cp.meshgrid(x,x,x, indexing = 'ij')


    # 2. Wavenumbers with 'ij' indexing
    kx = cp.fft.fftfreq(N, d=L/(2*cp.pi*N)).astype(typ)
    ky = cp.fft.fftfreq(N, d=L/(2*cp.pi*N)).astype(typ)
    kz = cp.fft.rfftfreq(N, d=L/(2*cp.pi*N)).astype(typ)

    KX, KY, KZ = cp.meshgrid(kx, ky, kz, indexing='ij')

    K_sq = KX**2 + KY**2 + KZ**2
    K_sq[0,0,0] = 1.0

    dealiasing_index = cp.where(K_sq > cp.ceil((N**2)//3)+1)
    exp_factor_array = cp.exp(-nu*K_sq*dt).astype(typ_complex)


    ####  !!!  INITIAL VELOCITY FIELD  !!!  ########
    u = (cp.cos(X)*cp.sin(Y)*cp.sin(Z))
    v = (cp.sin(X)*cp.cos(Y)*cp.sin(Z))
    w = (-cp.sin(X)*cp.sin(Y)*cp.cos(Z))    

    uk = cp.fft.rfftn(u)/N_total
    vk = cp.fft.rfftn(v)/N_total
    wk = cp.fft.rfftn(w)/N_total
    
  
    #####  !!!  Read the kernel File   !!!  #######   
    with open("burger.cu","r") as f:
        kernel_code = f.read()
    EULER = cp.RawKernel(kernel_code, "EULER")
    TOTAL_FLUX = cp.RawKernel(kernel_code, "TOTAL_FLUX_Double")
    
    
    #####  !!!  Define Block Dimensions   !!!  ##########
    thread_per_block = (256,1,1)
    blocks_per_grid_real = (cp.int64(N_total + thread_per_block[0] -1) // thread_per_block[0],1,1) 
    blocks_per_grid_fourier = (cp.int64(N_total_k + thread_per_block[0] -1) // thread_per_block[0],1,1)  
     
    #####  !!! Initialising the Arrays   !!!  #######
 
    temp = cp.zeros((N, N, N), dtype=typ)
    temp_k = cp.zeros((N, N, N//2+1), dtype=typ_complex)
    
    rhs_x1 = cp.zeros((N, N, N//2+1), dtype=typ_complex)
    rhs_y1 = cp.zeros((N, N, N//2+1), dtype=typ_complex)
    rhs_z1 = cp.zeros((N, N, N//2+1), dtype=typ_complex) 

    
    def dealias(Ak):
        Ak[dealiasing_index] = complex(0, 0)
        return Ak
    
 
    cp.cuda.Device().synchronize() 
    begin = time.perf_counter()
    ####### RK2 ########
    for step in range(steps):
  
        #### !!!!   GET REAL VELOCITY FIELD   !!!!!!!!   ####
        temp_k = uk.copy()
        temp_k = dealias(temp_k)
        u = cp.fft.irfftn(temp_k, s = (N,N,N)).real*N_total
        
        temp_k = vk.copy()
        temp_k = dealias(temp_k)
        v = cp.fft.irfftn(temp_k, s = (N,N,N)).real*N_total
        
        temp_k = wk.copy()
        temp_k = dealias(temp_k)
        w = cp.fft.irfftn(temp_k, s = (N,N,N)).real*N_total
        
        if step%1000 ==0:
        
            energy_fourier = cp.sum((cp.abs(uk)**2 + cp.abs(vk)**2 + cp.abs(wk)**2))
            print(f"Itr = {step}/{steps}  dt = {dt}   energy_complex = {energy_fourier*1e3}")
          
            
        temp = u*u
        uk2 = cp.fft.rfftn(temp)/N_total
    
        temp = u*v
        uvk = cp.fft.rfftn(temp)/N_total
   
        temp = u*w
        uwk = cp.fft.rfftn(temp)/N_total
   
        temp = v*v
        vk2 = cp.fft.rfftn(temp)/N_total

        temp = v*w
        vwk = cp.fft.rfftn(temp)/N_total
            
        temp = w*w
        wk2= cp.fft.rfftn(temp)/N_total


        #### !!!!!! LAUNCH THE KERNELS !!!!!!!  ####
        
        args =(uk2,vk2,wk2,uvk,uwk,vwk,uk,vk,wk,K_sq,KX,KY,KZ,rhs_x1,rhs_y1,rhs_z1, cp.int64(N_total_k))
        TOTAL_FLUX(blocks_per_grid_fourier, thread_per_block,args)
      
        args = (rhs_x1,rhs_y1,rhs_z1,uk,vk,wk,exp_factor_array,cp.float64(dt),cp.int64(N_total_k))
        EULER(blocks_per_grid_fourier, thread_per_block,args)
          
    cp.cuda.Device().synchronize()   
    end = time.perf_counter()
    
    # cufft.destroy(plan_inv)
    print(f"\n\n Total time taken = {((end - begin)*1e3):.4f} ms")
    print(f"\n\n time taken per step = {((end - begin)*1e3/steps):.4f} ms")
    
        

        
