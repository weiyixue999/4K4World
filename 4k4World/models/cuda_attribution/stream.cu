#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#ifndef TILE_SIDE
#define TILE_SIDE 16
#endif
constexpr int TS=TILE_SIDE;
constexpr int BS=(TS*TS<32?32:TS*TS);
// Semantics match installed gsplat classic 3DGS rasterization: tile=16,
// alpha>=1/255, alpha<=.999, next_T<=1e-4 excluded from composition.
__device__ __forceinline__ float get_alpha(float3 xy,float3 q,float px,float py){
 float dx=xy.x-px,dy=xy.y-py;
 float sigma=.5f*(q.x*dx*dx+q.z*dy*dy)+q.y*dx*dy;
 float a=fminf(.999f,xy.z*__expf(-sigma));
 return (sigma<0.f || a<1.f/255.f)?0.f:a;
}
__global__ void visibility(const float2* means,const float3* conics,const float* op,
 const int* offsets,const int* ids,int ni,int tw,int th,int w,int h,float* alpha,int* last){
 int tid=threadIdx.x,tile=blockIdx.x,tx=tile%tw,ty=tile/tw;
 int x=tx*TS+tid%TS,y=ty*TS+tid/TS,p=y*w+x;
 bool inside=tid<TS*TS&&x<w&&y<h,done=!inside;float T=1;int latest=0;
 int begin=offsets[tile],end=tile==tw*th-1?ni:offsets[tile+1];
 __shared__ float3 xy[BS],q[BS];
 for(int b=begin;b<end;b+=BS){
  if(__syncthreads_count(done)==BS)break;
  if(b+tid<end){int g=ids[b+tid];float2 m=means[g];xy[tid]=make_float3(m.x,m.y,op[g]);q[tid]=conics[g];}
  __syncthreads();
  for(int j=0;j<min(BS,end-b)&&!done;++j){
   float a=get_alpha(xy[j],q[j],x+.5f,y+.5f);if(a==0)continue;
   float next=T*(1-a);if(next<=1e-4f){done=true;break;}T=next;latest=b+j;
  }
 }
 if(inside){alpha[p]=1-T;last[p]=latest;}
}
template<int K>
__global__ void accumulate(const float2* means,const float3* conics,const float* op,
 const int64_t* gids,const int* offsets,const int* ids,int ni,int tw,int th,int w,int h,
 const float* alpha,const int* last,const float* error,const float* mask,int C,float threshold,float* out){

 int tid=threadIdx.x,lane=tid%32,tile=blockIdx.x,chunk=blockIdx.y;
 int x=(tile%tw)*TS+tid%TS,y=(tile/tw)*TS+tid/TS,p=y*w+x;
 bool inside=tid<TS*TS&&x<w&&y<h;float valid=inside&&alpha[p]>threshold?mask[p]:0.f;
 bool active=inside&&valid!=0;float T=active?1-alpha[p]:0;
 int final=active?last[p]:-1,warp_final=final;
 for(int d=16;d;d/=2)warp_final=max(warp_final,__shfl_xor_sync(0xffffffff,warp_final,d));
 float signal[K];
 #pragma unroll
 for(int c=0;c<K;++c){int k=chunk*K+c;signal[c]=active?(k<C?error[k*w*h+p]*valid:(k==C?valid:0)):0;}
 int begin=offsets[tile],end=tile==tw*th-1?ni:offsets[tile+1];
 __shared__ float3 xy[BS],q[BS];__shared__ int gs[BS];
 for(int b=end-1;b>=begin;b-=BS){
  __syncthreads();int count=min(BS,b-begin+1);
  if(tid<count){int g=ids[b-tid];gs[tid]=g;float2 m=means[g];xy[tid]=make_float3(m.x,m.y,op[g]);q[tid]=conics[g];}
  __syncthreads();
  for(int j=max(0,b-warp_final);j<count;++j){
   float a=active&&b-j<=final?get_alpha(xy[j],q[j],x+.5f,y+.5f):0;
   if(!__any_sync(0xffffffff,a>0))continue;
   float weight=0;if(a>0){T*=1.f/(1.f-a);weight=a*T;}
   int64_t g=gids[gs[j]];
   #pragma unroll
   for(int c=0;c<K;++c){int k=chunk*K+c;
    if(k<=C){float s=signal[c]*weight;
     for(int d=16;d;d/=2)s+=__shfl_down_sync(0xffffffff,s,d);
     if(lane==0)atomicAdd(out+g*(C+1)+k,s);
    }
   }
  }
 }
}
// When threshold < 1/255, every contributing pixel passes the alpha gate:
// its first accepted Gaussian alone contributes alpha >= 1/255.
// This permits one forward traversal with immediate weighted accumulation.
template<int K>
__global__ void fused_accumulate(const float2* means,const float3* conics,const float* op,
 const int64_t* gids,const int* offsets,const int* ids,int ni,int tw,int th,int w,int h,
 const float* error,const float* mask,int C,float* out){
 int tid=threadIdx.x,lane=tid%32,tile=blockIdx.x,chunk=blockIdx.y;
 constexpr int GROUP=(TS==4?16:32); int pixel_tid=(TS==4?tid%16:tid);
 int x=(tile%tw)*TS+pixel_tid%TS,y=(tile/tw)*TS+pixel_tid/TS,p=y*w+x;
 bool inside=pixel_tid<TS*TS&&x<w&&y<h;float valid=inside?mask[p]:0;bool done=!inside||valid==0;float T=1;
 float signal[K];
 #pragma unroll
 for(int c=0;c<K;++c){int k=(chunk*(TS==4?2:1)+(TS==4?tid/16:0))*K+c;signal[c]=!done?(k<C?error[k*w*h+p]*valid:0):0;}
 int begin=offsets[tile],end=tile==tw*th-1?ni:offsets[tile+1];
 __shared__ float3 xy[BS],q[BS];__shared__ int gs[BS];
 for(int b=begin;b<end;b+=BS){
  if(__syncthreads_count(done)==BS)break;
  int count=min(BS,end-b);
  if(tid<count){int g=ids[b+tid];gs[tid]=g;float2 m=means[g];xy[tid]=make_float3(m.x,m.y,op[g]);q[tid]=conics[g];}
  __syncthreads();
  for(int j=0;j<count;++j){
   if(__all_sync(0xffffffff,done))break;
   float a=!done?get_alpha(xy[j],q[j],x+.5f,y+.5f):0;
   float weight=0;
   if(a>0){float next=T*(1-a);if(next<=1e-4f)done=true;else{weight=a*T;T=next;}}
   if(!__any_sync(0xffffffff,weight>0))continue;
   int64_t g=gids[gs[j]];
   #pragma unroll
   for(int c=0;c<K;++c){int k=(chunk*(TS==4?2:1)+(TS==4?tid/16:0))*K+c;if(k<C){float s=signal[c]*weight;
    for(int d=GROUP/2;d;d/=2)s+=__shfl_down_sync(TS==4?(tid<16?0x0000ffff:0xffff0000):0xffffffff,s,d,GROUP);
    if(lane%GROUP==0)atomicAdd(out+g*(C+1)+k,s);
   }}
   if(chunk==0 && (TS!=4 || tid<16)){float s=valid*weight;
    for(int d=GROUP/2;d;d/=2)s+=__shfl_down_sync(TS==4?(tid<16?0x0000ffff:0xffff0000):0xffffffff,s,d,GROUP);
    if(lane%GROUP==0)atomicAdd(out+g*(C+1)+C,s);
   }
  }
 }
}

std::vector<torch::Tensor> direct(torch::Tensor means,torch::Tensor conics,torch::Tensor op,
 torch::Tensor gids,torch::Tensor offsets,torch::Tensor ids,torch::Tensor error,torch::Tensor mask,
 int64_t n,double threshold,int64_t chunk){
 c10::cuda::CUDAGuard guard(means.device());
 for(auto t:{means,conics,op,error,mask})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.scalar_type()==at::kFloat,"Expected contiguous CUDA fp32");
 TORCH_CHECK(gids.is_cuda()&&gids.is_contiguous()&&gids.scalar_type()==at::kLong,"gids must be CUDA int64");
 for(auto t:{offsets,ids})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.scalar_type()==at::kInt,"indices must be CUDA int32");
 int C=error.size(0),h=error.size(1),w=error.size(2),tw=(w+TS-1)/TS,th=(h+TS-1)/TS;
 TORCH_CHECK(means.dim()==2&&means.size(1)==2&&conics.size(0)==means.size(0)&&conics.size(1)==3,"projection shape");
 TORCH_CHECK(offsets.numel()==tw*th&&mask.numel()==w*h&&op.numel()==means.size(0)&&gids.numel()==means.size(0),"shape mismatch");
 auto alpha=torch::empty({h,w},means.options());auto last=torch::empty({h,w},ids.options());
 auto out=torch::zeros({n,C+1},means.options());
 auto stream=at::cuda::getCurrentCUDAStream();
 visibility<<<tw*th,BS,0,stream>>>(reinterpret_cast<float2*>(means.data_ptr<float>()),reinterpret_cast<float3*>(conics.data_ptr<float>()),op.data_ptr<float>(),offsets.data_ptr<int>(),ids.data_ptr<int>(),ids.numel(),tw,th,w,h,alpha.data_ptr<float>(),last.data_ptr<int>());
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 switch(chunk){
case 4: { accumulate<4><<<dim3(tw*th,(C+1+3)/4),BS,0,stream>>>(reinterpret_cast<float2*>(means.data_ptr<float>()),reinterpret_cast<float3*>(conics.data_ptr<float>()),op.data_ptr<float>(),gids.data_ptr<int64_t>(),offsets.data_ptr<int>(),ids.data_ptr<int>(),ids.numel(),tw,th,w,h,alpha.data_ptr<float>(),last.data_ptr<int>(),error.data_ptr<float>(),mask.data_ptr<float>(),C,threshold,out.data_ptr<float>()); break;}
case 8: { accumulate<8><<<dim3(tw*th,(C+1+7)/8),BS,0,stream>>>(reinterpret_cast<float2*>(means.data_ptr<float>()),reinterpret_cast<float3*>(conics.data_ptr<float>()),op.data_ptr<float>(),gids.data_ptr<int64_t>(),offsets.data_ptr<int>(),ids.data_ptr<int>(),ids.numel(),tw,th,w,h,alpha.data_ptr<float>(),last.data_ptr<int>(),error.data_ptr<float>(),mask.data_ptr<float>(),C,threshold,out.data_ptr<float>()); break;}
case 16: { accumulate<16><<<dim3(tw*th,(C+1+15)/16),BS,0,stream>>>(reinterpret_cast<float2*>(means.data_ptr<float>()),reinterpret_cast<float3*>(conics.data_ptr<float>()),op.data_ptr<float>(),gids.data_ptr<int64_t>(),offsets.data_ptr<int>(),ids.data_ptr<int>(),ids.numel(),tw,th,w,h,alpha.data_ptr<float>(),last.data_ptr<int>(),error.data_ptr<float>(),mask.data_ptr<float>(),C,threshold,out.data_ptr<float>()); break;}
case 32: { accumulate<32><<<dim3(tw*th,(C+1+31)/32),BS,0,stream>>>(reinterpret_cast<float2*>(means.data_ptr<float>()),reinterpret_cast<float3*>(conics.data_ptr<float>()),op.data_ptr<float>(),gids.data_ptr<int64_t>(),offsets.data_ptr<int>(),ids.data_ptr<int>(),ids.numel(),tw,th,w,h,alpha.data_ptr<float>(),last.data_ptr<int>(),error.data_ptr<float>(),mask.data_ptr<float>(),C,threshold,out.data_ptr<float>()); break;}
case 64: { accumulate<64><<<dim3(tw*th,(C+1+63)/64),BS,0,stream>>>(reinterpret_cast<float2*>(means.data_ptr<float>()),reinterpret_cast<float3*>(conics.data_ptr<float>()),op.data_ptr<float>(),gids.data_ptr<int64_t>(),offsets.data_ptr<int>(),ids.data_ptr<int>(),ids.numel(),tw,th,w,h,alpha.data_ptr<float>(),last.data_ptr<int>(),error.data_ptr<float>(),mask.data_ptr<float>(),C,threshold,out.data_ptr<float>()); break;}
case 128: { accumulate<128><<<dim3(tw*th,(C+1+127)/128),BS,0,stream>>>(reinterpret_cast<float2*>(means.data_ptr<float>()),reinterpret_cast<float3*>(conics.data_ptr<float>()),op.data_ptr<float>(),gids.data_ptr<int64_t>(),offsets.data_ptr<int>(),ids.data_ptr<int>(),ids.numel(),tw,th,w,h,alpha.data_ptr<float>(),last.data_ptr<int>(),error.data_ptr<float>(),mask.data_ptr<float>(),C,threshold,out.data_ptr<float>()); break;}
default: TORCH_CHECK(false,"unsupported chunk");
}
 C10_CUDA_KERNEL_LAUNCH_CHECK();return {out,alpha};
}
std::vector<torch::Tensor> fused(torch::Tensor means,torch::Tensor conics,torch::Tensor op,
 torch::Tensor gids,torch::Tensor offsets,torch::Tensor ids,torch::Tensor error,torch::Tensor mask,
 int64_t n,double threshold,int64_t chunk,torch::Tensor out){
 c10::cuda::CUDAGuard guard(means.device());
 for(auto t:{means,conics,op,error,mask})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.scalar_type()==at::kFloat,"Expected contiguous CUDA fp32");
 TORCH_CHECK(gids.is_cuda()&&gids.is_contiguous()&&gids.scalar_type()==at::kLong,"gids must be CUDA int64");
 for(auto t:{offsets,ids})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.scalar_type()==at::kInt,"indices must be CUDA int32");
 int C=error.size(0),h=error.size(1),w=error.size(2),tw=(w+TS-1)/TS,th=(h+TS-1)/TS;
 TORCH_CHECK(means.dim()==2&&means.size(1)==2&&conics.size(0)==means.size(0)&&conics.size(1)==3,"projection shape");
 TORCH_CHECK(offsets.numel()==tw*th&&mask.numel()==w*h&&op.numel()==means.size(0)&&gids.numel()==means.size(0),"shape mismatch");
 auto alpha=torch::empty({0},means.options());
 TORCH_CHECK(threshold>=0 && threshold < 1.f/255.f,"Fused alpha gate requires threshold below 1/255");
 TORCH_CHECK(out.is_cuda() && out.device()==means.device() && out.is_contiguous() && out.scalar_type()==at::kFloat && out.size(0)==n && out.size(1)==C+1,"output shape/type/device mismatch");
 auto stream=at::cuda::getCurrentCUDAStream();
 switch(chunk){
case 4: { fused_accumulate<4><<<dim3(tw*th,(C+4*(TS==4?2:1)-1)/(4*(TS==4?2:1))),BS,0,stream>>>(reinterpret_cast<float2*>(means.data_ptr<float>()),reinterpret_cast<float3*>(conics.data_ptr<float>()),op.data_ptr<float>(),gids.data_ptr<int64_t>(),offsets.data_ptr<int>(),ids.data_ptr<int>(),ids.numel(),tw,th,w,h,error.data_ptr<float>(),mask.data_ptr<float>(),C,out.data_ptr<float>()); break;}
case 8: { fused_accumulate<8><<<dim3(tw*th,(C+8*(TS==4?2:1)-1)/(8*(TS==4?2:1))),BS,0,stream>>>(reinterpret_cast<float2*>(means.data_ptr<float>()),reinterpret_cast<float3*>(conics.data_ptr<float>()),op.data_ptr<float>(),gids.data_ptr<int64_t>(),offsets.data_ptr<int>(),ids.data_ptr<int>(),ids.numel(),tw,th,w,h,error.data_ptr<float>(),mask.data_ptr<float>(),C,out.data_ptr<float>()); break;}
case 16: { fused_accumulate<16><<<dim3(tw*th,(C+16*(TS==4?2:1)-1)/(16*(TS==4?2:1))),BS,0,stream>>>(reinterpret_cast<float2*>(means.data_ptr<float>()),reinterpret_cast<float3*>(conics.data_ptr<float>()),op.data_ptr<float>(),gids.data_ptr<int64_t>(),offsets.data_ptr<int>(),ids.data_ptr<int>(),ids.numel(),tw,th,w,h,error.data_ptr<float>(),mask.data_ptr<float>(),C,out.data_ptr<float>()); break;}
case 32: { fused_accumulate<32><<<dim3(tw*th,(C+32*(TS==4?2:1)-1)/(32*(TS==4?2:1))),BS,0,stream>>>(reinterpret_cast<float2*>(means.data_ptr<float>()),reinterpret_cast<float3*>(conics.data_ptr<float>()),op.data_ptr<float>(),gids.data_ptr<int64_t>(),offsets.data_ptr<int>(),ids.data_ptr<int>(),ids.numel(),tw,th,w,h,error.data_ptr<float>(),mask.data_ptr<float>(),C,out.data_ptr<float>()); break;}
case 64: { fused_accumulate<64><<<dim3(tw*th,(C+64*(TS==4?2:1)-1)/(64*(TS==4?2:1))),BS,0,stream>>>(reinterpret_cast<float2*>(means.data_ptr<float>()),reinterpret_cast<float3*>(conics.data_ptr<float>()),op.data_ptr<float>(),gids.data_ptr<int64_t>(),offsets.data_ptr<int>(),ids.data_ptr<int>(),ids.numel(),tw,th,w,h,error.data_ptr<float>(),mask.data_ptr<float>(),C,out.data_ptr<float>()); break;}
case 128: { fused_accumulate<128><<<dim3(tw*th,(C+128*(TS==4?2:1)-1)/(128*(TS==4?2:1))),BS,0,stream>>>(reinterpret_cast<float2*>(means.data_ptr<float>()),reinterpret_cast<float3*>(conics.data_ptr<float>()),op.data_ptr<float>(),gids.data_ptr<int64_t>(),offsets.data_ptr<int>(),ids.data_ptr<int>(),ids.numel(),tw,th,w,h,error.data_ptr<float>(),mask.data_ptr<float>(),C,out.data_ptr<float>()); break;}
default: TORCH_CHECK(false,"unsupported chunk");
}
 C10_CUDA_KERNEL_LAUNCH_CHECK();return {out,alpha};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("direct",&direct);m.def("fused",&fused);}
