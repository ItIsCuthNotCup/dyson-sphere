#pragma once
#include "light.cuh"
namespace plasma {
// Trilinear 3D value field, Hermite derivatives at lattice boundaries.
D float field(float3 p){
    int i=__float2int_rd(p.x), j=__float2int_rd(p.y), k=__float2int_rd(p.z);
    float3 f=p-make_float3(i,j,k);
    f=f*f*(rgb(3.f)-f*2.f);
    float a=hash(i,j,k),b=hash(i+1,j,k),c=hash(i,j+1,k),d=hash(i+1,j+1,k);
    float e=hash(i,j,k+1),g=hash(i+1,j,k+1),h=hash(i,j+1,k+1),q=hash(i+1,j+1,k+1);
    float ab=a+f.x*(b-a),cd=c+f.x*(d-c),eg=e+f.x*(g-e),hq=h+f.x*(q-h);
    float lo=ab+f.y*(cd-ab);
    return lo+f.z*(eg+f.y*(hq-eg)-lo)-.5f;
}
D float3 turbulence(float3 p){
    return make_float3(field(p),field(p+17.3f),field(p-51.17f));
}
}
#include "surface.cuh"
namespace plasma {
// Transport texture detail with the moving plasma. Small cells turn over
// independently of the slower motion of whole active regions.
D float3 continuum(float3 p,float mu,Shot shot,Maps m){
    const float* o=shot.cam;float t=o[1];
    float3 n=spin(p,-angle(t));
    float3 flow=turbulence(n*10.8f+t*.131f);
    float3 wave=turbulence(n*35.f+flow*1.41f-t*.244f);
    float3 advected=norm(n+flow*.0355f+wave*.013f);
    float k=f0/(1.f-invD0*advected.z);
    float x=advected.x*k,y=advected.y*k;
    float R=sqrtf(x*x+y*y);
    float raw=aia(m,o,x,y);
    // Suppress the original line-of-sight limb brightening near the seam.
    float bridge=ease(.57f,.39f,advected.z);
    float alt=aia(m,o,x*.908f+flow.x*.052f,y*.921f+flow.y*.052f);
    float F=raw+(alt-raw)*bridge*.87f;
    float3 f=advected*64.f+flow*3.4f;
    float a=field(f+wave*1.9f+t*.22f);
    float b=field(f*2.77f+1.3f*a-t*.25f);
    float c=field(f*5.68f+1.35f*b+t*.62f);
    float gran=field(f*14.23f+1.23f*c-t*.86f);
    float heat=1.f+.114f*flow.x+.18f*wave.z+.23f*a+.17f*b+.155f*c+.139f*gran;
    float val=fmaxf(.052f,F-.027f);
    float fire=val*val*1.32f*heat;
    float3 low=make_float3(2.17f,.058f,.005f);
    float3 high=make_float3(3.33f,1.08f,.103f);
    float3 hot=mix3(low,high,ease(.27f,1.19f,F))*fire;
    hot=hot+make_float3(1.09f,.97f,.63f)*sq(fmaxf(0.f,F-.956f))*11.2f;
    float3 base=make_float3(.071f,.006f,.00076f)*heat;
    // Photospheric continuum darkens towards grazing angles. The gas
    // above it is integrated separately, and brightens at tangency.
    float limb=.43f+.57f*mu;
    float bright=1.f+.28f*field(n*8.f+t*.12f);
    float cavity=ease(.29f,.03f,F)*ease(.09f,.27f,flow.y-.24f*wave.z);
    // Finely broken transition region above the cooler looking limb.
    float surf=1.f+.12f*field(advected*256.f+t*.49f);
    float3 core=(hot*(.46f+.54f*limb)+base*limb)*bright*.93f*surf;
    core=core+make_float3(1.24f,.811f,.427f)*(bell(mu*12.6f)*(.8f+.7f*wave.z));
    core=mix3(core,make_float3(.054f,.183f,.267f)*heat,.58f*cavity);
    return convection(n,t,mu,F,core,a,b);
}
// Integrate an optically thin atmosphere in solar radius units. Integrate
// only in front of the photosphere. Both limbs of the corona are visible
// where the ray misses the surface. Magnetic structures co-rotate.
D float3 volume(float3 ro,float3 rd,float b,float rad2,float t,float jitter,bool solid){
    float3 scatter=rgb(0.f);
    float len=sqrtf(fmaxf(0,1.3924f-rad2));
    float front=fmaxf(0.f,b-len);
    float stop=solid?b-sqrtf(fmaxf(0,1.f-rad2)):b+len;
    int count=solid?13:48;
    float step=(stop-front)/count;
    float3 seed=ro+rd*stop;
    for(int j=0;j<count;j++){
        float q=(float(j)+1.f-jitter)/count;
        float3 p=seed-rd*((stop-front)*q*(solid?q:1.f));
        float weight=solid?2.f*q:1.f;
        float inv=rsqrtf(dot(p,p)),h=1.f/inv-1.f;
        float3 n=spin(p*inv,-angle(t));
        float3 z=n*9.21f;
        float3 bend=make_float3(field(z+t*.096f),field(z+67.f-t*.106f),field(z-93.f+t*.083f));
        float out=h*14.3f-.55f*t;
        float3 u=n+bend*(h*.56f+.031f);
        float a=field(u*17.2f+out*.58f);
        float f=field(u*52.8f+1.23f*a+out*.62f);
        float g=field(u*152.f+f*1.3f+out*.52f);
        float roots=sat(.48f+.69f*bend.x+.55f*bend.z+.83f*a+.72f*f+.61f*g);
        float blue=(.18f+4.12f*sq(roots)*roots)*expn(h*(21.3f+17.f*bend.y));
        float gold=(.19f+1.3f*roots)*expn(h*146.f);
        float3 cool=make_float3(.027f,.235f,.492f);
        float footGlow=.54f+2.98f*sq(sat(.19f+1.27f*bend.z+.79f*a));
        blue*=footGlow;
        float3 warm=make_float3(2.52f,1.66f,1.14f);
        scatter=scatter+(cool*(blue*(solid?.157f:1.82f))+warm*(gold*(solid?2.2f:2.83f)))*(step*weight*ease(.18f,.127f,h));
    }
    return scatter;
}
__global__ void body(float3* pixels,int w,int h,Shot cam,Maps m,int samples){
    int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    if(i>=w||j>=h)return;
    const float* o=cam.cam;
    float u=(i+.5f-.5f*w)/h,v=(.5f*h-j-.5f)/h;
    float3 sum=rgb(0.f);
    if(sq(u-o[3])+sq(v-o[4])<sq(o[6]*1.41f)){
        for(int l=0;l<samples;l++){
            float shutter=(l+.5f)/samples-.5f;
            float3 ro=make_float3(0,0,(o[0]+o[52]*shutter)/RS);
            Shot instant=cam;instant.cam[1]+=o[53]*shutter;
            float dx=(l+.5f)/samples-.5f,dy=((l*3)%samples+.5f)/samples-.5f;
            float2 plane=optical(u+dx/h,v+dy/h);
            float3 rd=norm(make_float3(plane.x-o[3]-o[54]*shutter,plane.y-o[4]-o[55]*shutter,-o[7]));
            float b=-dot(ro,rd);
            float d2=sq(ro.z)*(sq(rd.x)+sq(rd.y));
            float3 result=rgb(0);
            if(d2<1.3924f){
                if(d2<=1.f){
                    float mu=sqrtf(1.f-d2);
                    float3 p=norm(ro+rd*(b-mu));
                    result=continuum(p,mu,instant,m);
                }
                float offset=fract(hash(i,j,83)*.47f+.265f+l*.618034f);
                result=result+volume(ro,rd,b,d2,o[1],offset,d2<=1.f);
            }
            sum=sum+result;
        }
    }
    pixels[j*w+i]=sum*(1.f/samples);
}
// A family of tilted magnetic flux tubes. Each bundle is defined in local
// coordinates, not screen space. The two feet co-rotate with the surface.
// Amplitude, height and strands vary within a bundle. Glowing knots travel
// along it. The photosphere hides descending legs over the far limb.
D float4 foot(int k){
    switch(k){
        case 0:return make_float4(-.988f,-.069f,.158f,.939f);
        case 1:return make_float4(-.975f,-.123f,.083f,1.22f);
        case 2:return make_float4(.947f,.299f,.106f,1.22f);
        case 3:return make_float4(.865f,-.481f,.113f,1.02f);
        case 4:return make_float4(-.584f,.809f,.088f,.25f);
        case 5:return make_float4(.355f,.253f,.093f,.17f);
        case 6:return make_float4(.286f,-.355f,.150f,.18f);
        case 7:return make_float4(-.398f,-.209f,.095f,2.71f);
        case 8:return make_float4(-.254f,.239f,.065f,.94f);
        case 9:return make_float4(.710f,.115f,.086f,1.45f);
        case 10:return make_float4(.11f,-.986f,.104f,.1f);
        case 11:return make_float4(.25f,.966f,.149f,-.15f);
        // Lower loops spanning the emerging magnetic bipole in the first shot.
        case 48:return make_float4(.011f,.063f,.0158f,.26f);
        case 49:return make_float4(.010f,.058f,.0118f,.51f);
        case 50:return make_float4(-.013f,.055f,.0093f,-2.34f);
        case 51:return make_float4(.031f,.062f,.0084f,.72f);
        case 52:return make_float4(.044f,.037f,.017f,1.47f);
        default: {
            float a=6.283185f*hash(k,320);
            float r=.997f-.034f*hash(k,31);
            return make_float4(r*cosf(a),r*sinf(a),.013f+.056f*hash(k,32),a+1.58f+1.22f*(hash(k,34)-.5f));
        }
    }
}
__global__ void loops(float3* pixels,int w,int h,Shot cam,int strands,int steps){
    int k=blockIdx.y,l=blockIdx.x;
    int j=threadIdx.x+blockDim.x*blockIdx.z;
    if(j>=steps)return;
    const float* o=cam.cam;float t=o[1];
    float4 b=foot(k);
    float3 root=reference(b.x,b.y);
    float3 u=make_float3(cosf(b.w),sinf(b.w),0);
    u=norm(u-root*dot(u,root));
    float3 v=norm(cross(root,u));
    float m=hash(l,k,304),phase=k*3.46f;
    float warm=hash(l,k,701);
    float z=(j+.5f)/steps,a=PI*z;
    float f=sinf(a),g=cosf(a);
    float width=b.z;
    float tim=phase+.77f*t;
    float eruption=k==0?.71f*bell((t-3.4f)*.47f):k==2?.6f*bell((t-8.1f)*.82f):0;
    float offset=hash(l,k,211);
    float height=width*(.17f+.68f*m+.31f*offset+eruption*m)*(.87f+.12f*sinf(tim+2.35f*m));
    float leg=width*(.21f+.42f*m+.26f*hash(l,k,111));
    float wav=sinf(a*2.4f+tim+m)*.065f+.033f*sinf(8.3f*a-tim+8.f*m);
    float3 p=norm(root+u*(leg*g+width*(.15f*(m-.5f)+wav*f+.031f*(hash(l,k,845)-.5f)))+
            v*(width*(.49f*(m-.5f)+.33f*f*g+.13f*sinf(3.15f*a+tim*.6f)*f+.116f*(hash(l,k,620)-.5f))));
    float r=1.f+f*height*(1.f+.12f*g+.052f*sinf(3.f*a+tim)+.018f*sinf(13.f*a-tim+2.f*m));
    float3 bend=turbulence(p*73.f+r*11.f-t*.27f);
    float3 twist=turbulence(p*164.f+bend*1.43f+t*.60f+offset);
    if(k>=48){
        bend=turbulence(p*556.f+r*229.f-t*.33f);
        twist=turbulence(p*1992.f+bend*1.37f+t*.59f+offset*.33f);
    }
    if(k==0){
        float drift=eruption*f*width;
        p=p+u*(drift*(.86f+.29f*m))+v*(drift*(.48f+.47f*m));
    }
    p=norm(p+(bend*.065f+twist*.018f)*(width*(1.2f+.68f*f)));
    p=spin(p,angle(t))*(r+width*f*(.089f*bend.y+.044f*twist.x));
    float3 ro=make_float3(0,0,o[0]/RS);
    float3 d=p-ro;
    float3 dir=norm(d);
    float b0=-dot(dir,ro);
    float rr=dot(ro,ro)-b0*b0;
    if(rr<1.f && dot(d,d)>sq(b0-sqrtf(1.f-rr)))return;
    if(d.z>-.002f)return;
    float F=-o[7]*h/d.z;
    float2 point=sensor(p.x*F/h+o[3],p.y*F/h+o[4]);
    float x=point.x*h+w*.5f-.5f,y=h*(.5f-point.y)-.5f;
    if(x< -60||x>w+60||y< -60||y>h+60)return;
    float scale=k>=48?(.046f+.033f*sq(g)+.061f*sq(m)):1.f;
    float sigma=F*scale*(.00035f+.00086f*hash(l,k,333)+.00245f*sq(m)*hash(l,k,231));
    float var=sq(sigma)+.223f;
    float s=sqrtf(var);
    float energy=.17f+.77f*sq(hash(k,l,91))+.31f*sq(sinf(tim*.78f+4.1f*m));
    float pulse=bell((z-fract(.36f*t+.64f*m+phase))*9.f)*f;
    float density=(.044f+.59f*pulse+.14f*sq(g)+.42f*sq(bend.y+.49f)*sq(twist.y+.53f))*(.12f+1.49f*noise(23.f*z-.5f*t,24.f*m+phase));
    if(k>=48)density*=ease(0.f,.13f,f)*(.27f+sq(g)*.63f+2.11f*pulse)*(.86f+.83f*twist.x+.38f*bend.x);
    float amp=k>=48?.36f*ease(3.46f,1.89f,t):(k<5?.29f:k<12?.182f:.058f);
    float flux=(1.f+.65f*eruption)*amp*energy*density*PI*width*F/(steps*strands)*F*.025f*scale/var;
    float3 tint=mix3(make_float3(.19f,.69f,1.37f),make_float3(2.32f,.49f,.074f),
             (k==0||k==2||k==3||k==11||k>=12)?ease(.37f,.69f,warm+.42f*g):.96f);
    if(k>=48)tint=mix3(make_float3(3.f,.68f,.11f),make_float3(2.86f,1.58f,.75f),ease(.27f,.85f,warm+.28f*g));
    float3 col=tint*flux;
    int radius=int(2.38f*s+.5f);
    int x0=__float2int_rn(x),y0=__float2int_rn(y);
    for(int yy=max(0,y0-radius);yy<=min(h-1,y0+radius);yy++)
        for(int xx=max(0,x0-radius);xx<=min(w-1,x0+radius);xx++){
            float r2=(sq(xx-x)+sq(yy-y))/var;
            if(r2>6.25f)continue;
            float3 q=col*expn(.5f*r2);
            float3* dst=pixels+yy*w+xx;
            atomicAdd(&dst->x,q.x);atomicAdd(&dst->y,q.y);atomicAdd(&dst->z,q.z);
        }
}
}
static float3* solarBuffer;
static size_t allocated=0;
extern "C" int star(float *cam,int w,int h,int n){
    if(allocated<w*h){
        if(solarBuffer)OK(cudaFree(solarBuffer));
        allocated=w*h;
        OK(cudaMalloc(&solarBuffer,allocated*sizeof(float3)));
    }
    Shot shot=*(Shot*)cam;
    if(shot.cam[1]>=33.f && shot.cam[1]<=39.f){
        OK(cudaMemset(solarBuffer,0,allocated*sizeof(float3)));
        return 0;
    }
    int samples=w>=3500?4:2;
    if(shot.cam[1]<5.96f)samples=w>=3500?8:4;
    plasma::body<<<dim3((w+31)/32,(h+7)/8),dim3(32,8)>>>(solarBuffer,w,h,shot,maps,samples);
    int strands=w>=3500?160:96;
    int steps=w>=3500?1152:512;
    plasma::loops<<<dim3(strands,shot.cam[1]<3.5f?53:48,(steps+127)/128),128>>>(solarBuffer,w,h,shot,strands,steps);
    OK(cudaGetLastError());return 0;
}
