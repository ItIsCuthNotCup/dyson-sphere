#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>
#define D __device__ __forceinline__
#define PI 3.141592653589793238462643383279502884
#define OK(call) {cudaError_t err=(call);if(err!=cudaSuccess){fprintf(stderr,"%s line %d\n",cudaGetErrorString(err),__LINE__);return 1;}}
D float sq(float x){return x*x;}
D float sat(float x){return fminf(1.f,fmaxf(0.f,x));}
D float ease(float a,float b,float x){x=sat((x-a)/(b-a));return x*x*(3-2*x);}
D float fract(float x){return x-floorf(x);}
D float3 rgb(float a){return make_float3(a,a,a);}
D float3 operator+(float3 a,float3 b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
D float3 operator-(float3 a,float3 b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
D float3 operator-(float3 a){return rgb(0)-a;}
D float3 operator*(float3 a,float x){return make_float3(a.x*x,a.y*x,a.z*x);}
D float3 operator*(float3 a,float3 b){return make_float3(a.x*b.x,a.y*b.y,a.z*b.z);}
D float dot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
D float3 cross(float3 a,float3 b){return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
D float3 norm(float3 v){return v*rsqrtf(dot(v,v));}
D float3 vec(float4 a){return make_float3(a.x,a.y,a.z);}
D float3 vec(const float* a){return make_float3(a[0],a[1],a[2]);}
D float3 mix3(float3 a,float3 b,float u){return a+(b-a)*u;}
D float lum(float3 a){return dot(a,make_float3(.2126f,.7152f,.0722f));}
D unsigned rng(unsigned n){n=(n^(n>>16))*0x7feb352du;n=(n^(n>>15))*0x846ca68bu;return n^(n>>16);}
D float hash(int x,int y=0,int z=0){return float(rng(x*33193313u+y*40503u+z*919349u)>>8)/16777216.f;}
// Mild barrel optics in frame-height units. Convert a sensor sample to
// its ideal image plane before tracing, retaining an undistorted axial ray.
D float2 optical(float x,float y){
    float r2=x*x+y*y;
    float s=1.f+r2*(.091f+.013f*r2);
    return make_float2(x*s,y*s);
}
D float2 sensor(float x,float y){
    float k=1.f,rr=x*x+y*y;
    #pragma unroll
    for(int i=0;i<3;i++){
        float r=rr*k*k;
        k-=(k*(1.f+r*(.091f+.013f*r))-1.f)/(1.f+r*(.273f+.065f*r));
    }
    return make_float2(x*k,y*k);
}
struct Shot{float cam[64];};
D float3 operator/(float3 a,float x){return a*(1.f/x);}
D float3 operator-(float3 a,float b){return a-rgb(b);}
D float3 operator+(float3 a,float b){return a+rgb(b);}
D float mx(float3 a){return fmaxf(a.x,fmaxf(a.y,a.z));}
D float mn(float3 a){return fminf(a.x,fminf(a.y,a.z));}
D float expn(float x){return __expf(-x);}
D float bell(float x){return expn(x*x);}
D float h1(int id){return hash(id,3579);}
D float sgn(float x){return copysignf(1.f,x);}
D float line(float x,float w){return sat((w-fabsf(x))*1500.f+.5f);}
D float3 turn(const float* p,float3 a){return make_float3(dot(vec(p),a),dot(vec(p+3),a),dot(vec(p+6),a));}
D float period(float x){return fabsf(fract(x+.5f)-.5f);}
struct Maps{cudaTextureObject_t sun,sky,next;int sw,sh,mw,mh;};
D float noise(float x,float y){
    int i=(int)floorf(x),j=(int)floorf(y);x-=i;y-=j;
    x=x*x*(3-2*x);y=y*y*(3-2*y);
    return (hash(i,j)*(1-x)+hash(i+1,j)*x)*(1-y)+(hash(i,j+1)*(1-x)+hash(i+1,j+1)*x)*y;
}
#include <optix.h>
struct Body{ float4 x,y,z,info; };
struct Cone{float4 start,axis;};
struct Scene{
    float3* pixels;
    float3* stellar;
    float3* direct;
    Maps atlas;
    Shot c;
    int w,h,first,cones;
    float dx,dy,weight;
    OptixTraversableHandle top;
    Body* bodies;
    float4* shape[16];
    Cone jet[64];
};
