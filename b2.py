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

    # RK2 = cp.RawKernel(kernel_code,"RK2")
    EULER = cp.RawKernel(kernel_code, "EULER")
    # TOTAL_FLUX = cp.RawKernel(kernel_code, "TOTAL_FLUX_Double")
    # ARRAY_MULT = cp.RawKernel(kernel_code, "ARRAY_MULT")
    

  


    temp = cp.zeros((N, N, N), dtype=typ)
    temp_k = cp.zeros((N, N, N//2+1), dtype=typ_complex)
    nlinx = cp.zeros((N, N, N//2+1), dtype=typ_complex)
    nliny = cp.zeros((N, N, N//2+1), dtype=typ_complex)
    nlinz = cp.zeros((N, N, N//2+1), dtype=typ_complex)

    #####  !!!  Define Block Dimensions   !!!  ##########
    thread_per_block = (256,1,1)
    blocks_per_grid_real = (cp.int64(N_total + thread_per_block[0] -1) // thread_per_block[0],1,1) 
     
    blocks_per_grid_fourier = (cp.int64(N_total_k + thread_per_block[0] -1) // thread_per_block[0],1,1)  
    def dealias(Ak):
        Ak[dealiasing_index] = complex(0, 0)
        return Ak
    
    def pressure(nlinx,nliny,nlinz):
        div_nlin = 1j*(KX*nlinx + KY*nliny + KZ*nlinz)
        p_k = div_nlin/K_sq
       
        return p_k
   
  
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
        temp_k = cp.fft.rfftn(temp)/N_total
        nlinx = 1j*KX*temp_k
        
        temp = u*v
        temp_k = cp.fft.rfftn(temp)/N_total
        nlinx += 1j*KY*temp_k
        nliny += 1j*KX*temp_k
       
   
        temp = u*w
        temp_k = cp.fft.rfftn(temp)/N_total
        nlinx += 1j*KZ*temp_k
        nlinz += 1j*KX*temp_k
   
        temp = v*v
        temp_k = cp.fft.rfftn(temp)/N_total
        nliny += 1j*KY*temp_k

        temp = v*w
        temp_k = cp.fft.rfftn(temp)/N_total
        nliny += 1j*KZ*temp_k
        nlinz += 1j*KY*temp_k

        temp = w*w
        temp_k = cp.fft.rfftn(temp)/N_total
        nlinz += 1j*KZ*temp_k
        
        pressure_k = pressure(nlinx,nliny,nlinz)
        nlinx += 1j*KX*pressure_k
        nliny += 1j*KY*pressure_k
        nlinz += 1j*KZ*pressure_k
        nlinx *= -1
        nliny *= -1
        nlinz *= -1
        
        args = (nlinx,nliny,nlinz,uk,vk,wk,uk,vk,wk,exp_factor_array,cp.float64(dt),cp.int64(N_total_k))
        EULER(blocks_per_grid_fourier, thread_per_block,args)        

        # uk = (uk + dt*nlinx)*exp_factor_array
        # vk = (vk + dt*nliny)*exp_factor_array   
        # wk = (wk + dt*nlinz)*exp_factor_array


  
       
      
    end = time.perf_counter()
   
    # cufft.destroy(plan_inv)
    print(f"\n\n Total time taken = {((end - begin)*1e3):.4f} ms")
    print(f"\n\n time taken per step = {((end - begin)*1e3/steps):.4f} ms")
    
        

        
