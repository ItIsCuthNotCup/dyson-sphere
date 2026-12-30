// Linear-light photographic optics. Scattering uses the radiance actually in the lens.
struct Lens {
    float3 *p[12];
    int w[12],h[12];
    cudaTextureObject_t grade;
};
static Lens lens;
static float3* directBuffer;
static size_t directSpace=0;
static void sunlight(int w,int h){
    if(directSpace<w*h){
        if(directBuffer)cudaFree(directBuffer);
        directSpace=w*h;cudaMalloc(&directBuffer,directSpace*sizeof(float3));
    }
}
static size_t lensCapacity=0;
extern "C" int lensdata(void *color){
    cudaChannelFormatDesc fmt=cudaCreateChannelDesc<ushort4>();
    fmt.f=cudaChannelFormatKindFloat;
    cudaArray_t ar;
    cudaExtent sz=make_cudaExtent(97,97,97);
    OK(cudaMalloc3DArray(&ar,&fmt,sz));
    cudaMemcpy3DParms q={};q.srcPtr=make_cudaPitchedPtr(color,97*8,97,97);
    q.dstArray=ar;q.extent=sz;q.kind=cudaMemcpyHostToDevice;
    OK(cudaMemcpy3D(&q))
    cudaTextureDesc t={};t.normalizedCoords=1;t.filterMode=cudaFilterModeLinear;
    t.readMode=cudaReadModeElementType;for(int i=0;i<3;i++)t.addressMode[i]=cudaAddressModeClamp;
    cudaResourceDesc r={};r.resType=cudaResourceTypeArray;r.res.array.array=ar;
    OK(cudaCreateTextureObject(&lens.grade,&r,&t,nullptr));
    return 0;
}
D float3 at(const Lens& s,int k,int i,int j){
    int w=s.w[k],h=s.h[k];
    return s.p[k][max(0,min(h-1,j))*w+max(0,min(w-1,i))];
}
D float3 box(const Lens& s,int k,float x,float y){
    x=x*s.w[k]-.5f;y=y*s.h[k]-.5f;
    int i=__float2int_rd(x),j=__float2int_rd(y);
    x-=i;y-=j;
    return mix3(mix3(at(s,k,i,j),at(s,k,i+1,j),x),mix3(at(s,k,i,j+1),at(s,k,i+1,j+1),x),y);
}
__global__ void shrink(Lens s,int k){
    int x=blockDim.x*blockIdx.x+threadIdx.x,y=blockDim.y*blockIdx.y+threadIdx.y;
    if(x>=s.w[k]||y>=s.h[k])return;
    float3 c=rgb(0);
    // Symmetric binomial filter with half-sample offset.
    for(int j=-1;j<=2;j++)for(int i=-1;i<=2;i++)
        c=c+at(s,k-1,x*2+i,y*2+j)*float((i==0||i==1?3:1)*(j==0||j==1?3:1));
    s.p[k][y*s.w[k]+x]=c*(1.f/64);
}
#include "glare.cuh"
D float3 grade(Lens s,float3 col){
    float r=log2f(fmaxf(2e-6f,col.x)),g=log2f(fmaxf(2e-6f,col.y)),b=log2f(fmaxf(2e-6f,col.z));
    float m=(96.f/(97.f*23.f)),n=15.f*m+.5f/97;
    return vec(tex3D<float4>(s.grade,r*m+n,g*m+n,b*m+n));
}
D float ga(float x,float sig){return expf(-sq(x/sig));}
D unsigned hash32(unsigned x){
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;return x;
}
D float rand11(unsigned x){return (float(hash32(x)>>8)/16777216.f)-.5f;}
__global__ void photograph(Lens s,Lens sun,Shot c,float gain,int frameId,ushort3* dst,int style){
    int i=blockDim.x*blockIdx.x+threadIdx.x,j=blockDim.y*blockIdx.y+threadIdx.y;
    int w=s.w[0],h=s.h[0]; if(i>=w||j>=h)return;
    float u=(i+.5f)/w,v=(j+.5f)/h;
    float dx=u-.5f,dy=v-.5f;
    float d2=4.f*(dx*dx+.3164f*dy*dy);
    // Lateral chromatic aberration from slightly different magnifications.
    // Extremes differ by 3.1 samples across the full 8K diagonal corner.
    float3 a=at(s,0,i,j);
    float rsq=3.160493827f*dx*dx+dy*dy;
    float ca=.00033f*rsq*ease(.054f,.864f,rsq);
    if(rsq>.054f){
        a.x=box(s,0,u+ca*dx,v+ca*dy).x;
        a.z=box(s,0,u-ca*dx,v-ca*dy).z;
    }
    float3 core=box(s,1,u,v),soft=box(s,2,u,v),b=box(s,3,u,v);
    float3 c1=box(s,4,u,v),c2=box(s,5,u,v),c3=box(s,6,u,v),c4=box(s,7,u,v),broad=box(s,8,u,v);
    // Neutral scatter in the optics. No independent gains on RGB channels.
    float3 col=a*.802f+core*.095f+soft*.034f+b*.020f;
    col=col+c1*.014f+c2*.010f+c3*.009f+c4*.009f+broad*.007f;
    // Scatter depends on unobscured illumination. In particular the upper
    // levels of this pyramid react to moving eclipses behind the shaded craft.
    int shift=w>=6000?0:(w>=3000?1:2);
    float3 scatter=box(s,8-shift,u,v)*.33f+box(s,9-shift,u,v)*.4f+box(s,10-shift,u,v)*.22f+box(s,11-shift,u,v)*.05f;
    float t=c.cam[1];
    col=mix3(col,scatter,.031f+.045f*ease(38,43,t));
    col=col+(c1*.03f+c2*.04f+c3*.05f+c4*.05f)*ease(37.f,41.f,t);
    if(frameId<1584||frameId>1872){
        float crossfade=ease(6.f,11.4f,t);
        float flush=crossfade*(1.f-ease(30.86f,32.81f,t))+.56f*ease(39.06f,40.44f,t);
        float3 trail=box(sun,9,u,v);
        int k=4-shift;
        float3 flare=box(sun,k,u,v)*.228f+box(sun,k+1,u,v)*.27f+box(sun,k+2,u,v)*.32f+box(sun,k+3,u,v)*.18f;
        float3 fold=box(sun,k-1,u,v);
        float local=lum(at(sun,0,i,j));
        float bright=lum(flare);
        float ghost=lum(box(sun,k+3,.5f-.921f*dx,.5f-.921f*dy));
        float grazing=ease(.018f,.38f,bright)*ease(.071f,.004f,local);
        float3 hot=make_float3(1.f,.501f,.179f);
        float3 penumbra=hot*(grazing*(.39f*lum(fold)+.234f*bright));
        col=col+(penumbra+trail*2.41f+make_float3(.15f,.44f,.57f)*(ghost*.006f))*flush;
    }
    float stop=1.f/(1.f+.11f*rsq+.39f*sq(rsq)+.33f*sq(rsq)*rsq);
    col=col*(.84f*stop/(1.f+.033f*d2));
    float3 out=grade(s,col);
    unsigned seed=(i+j*w)*32498737u+frameId*12344537u;
    float grain=rand11(seed)+rand11(seed+13u);
    out=out+rgb(grain*.0018f);
    dst[i+j*w]=make_ushort3(sat(out.x)*65535.f+.5f,sat(out.y)*65535.f+.5f,sat(out.z)*65535.f+.5f);
}
static ushort3 *display=nullptr;
extern "C" int finish(float *cam,unsigned short *dest,int w,int h,int f){
    if(lensCapacity<w*h){
        for(int k=0;k<12;k++){
            if(lens.p[k])cudaFree(lens.p[k]);
            lens.w[k]=(w+(1<<k)-1)>>k;lens.h[k]=(h+(1<<k)-1)>>k;
            OK(cudaMalloc(&lens.p[k],lens.w[k]*lens.h[k]*sizeof(float3)));
        }
        if(display)cudaFree(display);

        OK(cudaMalloc(&display,w*h*sizeof(ushort3)));
        lensCapacity=w*h;
    }
    OK(cudaMemcpy(lens.p[0],frame,w*h*sizeof(float3),cudaMemcpyDeviceToDevice));
    for(int k=1;k<=11;k++)
        shrink<<<dim3((lens.w[k]+31)/32,(lens.h[k]+7)/8),dim3(32,8)>>>(lens,k);
    if(spread(cam,w,h,f))return 1;
    visible.p[9]=streak;visible.w[9]=w/scaleFor(w);visible.h[9]=h/scaleFor(w);
    photograph<<<dim3((w+31)/32,(h+7)/8),dim3(32,8)>>>(lens,visible,*(Shot*)cam,1.f,f,display,0);
    if(dest)OK(cudaMemcpy(dest,display,w*h*sizeof(ushort3),cudaMemcpyDeviceToHost));return 0;
}
// Encode the two outputs from the same 16-bit display values. Rec.709 narrow range.
static unsigned short *py10=nullptr,*puv10=nullptr;
static ushort3 *quarter=nullptr;
static size_t packarea=0;
D unsigned short p010(float v){
    return (unsigned short)(__float2int_rn(v)<<6);
}
__global__ void downconvert(ushort3* src,int width,int height,ushort3* dst,unsigned short* Y,unsigned short* UV){
    int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    if(i>=width/2||j>=height/2)return;
    int index=i*2+j*2*width;
    float3 acc=rgb(0.f);
    for(int l=0;l<2;l++)for(int k=0;k<2;k++){
        int off=index+width*l+k;
        ushort3 p=src[off];
        float3 v=make_float3(p.x,p.y,p.z)*(1.f/65535.f);
        acc=acc+v;
        Y[off]=p010(64.f+876.f*lum(v));
    }
    acc=acc*.25f;
    float y=lum(acc);
    UV[j*width+2*i]=p010(512.f+(448.f/.9278f)*(acc.z-y));
    UV[j*width+2*i+1]=p010(512.f+(448.f/.7874f)*(acc.x-y));
    dst[j*(width/2)+i]=make_ushort3(acc.x*65535.f+.5f,acc.y*65535.f+.5f,acc.z*65535.f+.5f);
}
extern "C" int outputs(int w,int h,void* y,void* uv,void* rgb4k){
    size_t area=w*h;
    if(packarea<area){
        if(packarea){cudaFree(py10);cudaFree(puv10);cudaFree(quarter);}
        OK(cudaMalloc(&py10,area*2));OK(cudaMalloc(&puv10,area));OK(cudaMalloc(&quarter,area/4*sizeof(ushort3)));
        packarea=area;
    }
    downconvert<<<dim3((w/2+31)/32,(h/2+7)/8),dim3(32,8)>>>(display,w,h,quarter,py10,puv10);
    OK(cudaMemcpy(y,py10,area*2,cudaMemcpyDeviceToHost));
    OK(cudaMemcpy(uv,puv10,area,cudaMemcpyDeviceToHost));
    OK(cudaMemcpy(rgb4k,quarter,area/4*sizeof(ushort3),cudaMemcpyDeviceToHost));
    return 0;
}
