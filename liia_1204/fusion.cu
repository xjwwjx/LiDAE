#include <cuda_runtime.h>
__device__ float mix(float a,float b,float w){
 return w<0.5f? fmaf(w,b-a,a):fmaf(w-1.f,b-a,b);
}
__device__ float sat(float v){return fminf(1.f,fmaxf(v,0.f));}
__global__ void process(const float*x,const float*d,const float*g,const float*o,const float*s,const float*wb,const float*gam,const float*w,const float*c,float*y,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 float v[3],a[3],dark=1e20f;
 #pragma unroll
 for(int k=0;k<3;k++){
  v[k]=x[i+k*n];a[k]=sat(d[i+k*n]+g[k]);
  dark=fminf(dark,v[k]/fmaxf(a[k],1e-6f));
 }
 float t=fminf(.99f,fmaxf(.1f,1.f-__fmul_rn(*o,dark)));
 #pragma unroll
 for(int k=0;k<3;k++){
  float z=(v[k]-__fmul_rn(a[k],1.f-t))/t;
  z=mix(v[k],z,s[0])*wb[k];
  z=mix(z,powf(fmaxf(z,1e-4f),*gam),s[1]);
  float p=sat(z)*8.f;
  int j=min((int)p,7);
  y[i+k*n]=sat((c[j]+__fmul_rn(p-j,w[j]))/fmaxf(c[8],1e-6f));
 }
}
extern "C" int run(const float*x,const float*d,const float*g,const float*o,const float*s,const float*wb,const float*gam,const float*w,const float*c,float*y,int n,cudaStream_t stream){
 process<<<(n+255)/256,256,0,stream>>>(x,d,g,o,s,wb,gam,w,c,y,n);
 return cudaGetLastError();
}
