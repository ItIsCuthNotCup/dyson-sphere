#pragma once
// Optical spread from the unblocked light of the solar disk. This buffer
// excludes the star field, electric lights and metal. Build it after tracing
// the shutter samples to follow even the smallest moving gaps.
static Lens visible;
static float3* streak;
static size_t sizeStreak;
static int scaleFor(int w){return w>=6000?4:2;}
struct Level{
    const float3* a;
    int w,h;
    Level(const Lens &s,int k):a(s.p[k]),w(s.w[k]),h(s.h[k]){}
    D float read(int x,int y) const{return lum(a[max(0,min(h-1,y))*w+max(0,min(w-1,x))]);}
    D float sample(float u,float v) const{
        float x=u*w-.5f,y=v*h-.5f;
        int i=__float2int_rd(x),j=__float2int_rd(y);
        x-=i;y-=j;
        return (read(i,j)*(1-x)+read(i+1,j)*x)*(1-y)+(read(i,j+1)*(1-x)+read(i+1,j+1)*x)*y;
    }
};
// The brightest patches are small enough to resolve individual glints
// in the optics when a ship occults them. Measure the exposed area after
// shutter integration so the glints rise and fall with the transits.
static float4 *points;
__global__ void measure(const float3* direct,const float3* disk,Shot cam,int w,int h,float4* sources){
    int k=threadIdx.x;
    const float* o=cam.cam;
    float4 b=plasma::foot(k);
    float3 p=spin(reference(b.x,b.y),angle(o[1]))*RS;
    float px=o[7]/(o[0]-p.z);
    float2 p0=sensor(p.x*px+o[3],-p.y*px-o[4]);
    float x=p0.x,y=p0.y,radius=.078f*o[6];
    float count=0.f,total=0.f,power=0.f;
    float X=0.f,Y=0.f;
    for(int j=-23;j<=23;j++)for(int i=-23;i<=23;i++){
        float u=x+i*radius/23.f,v=y+j*radius/23.f;
        int ix=__float2int_rd(w*.5f+u*h),iy=__float2int_rd(h*(.5f+v));
        if(ix<0||ix>=w||iy<0||iy>=h)continue;
        float q=expn((i*i+j*j)*.0041f);
        float full=lum(disk[iy*w+ix]);
        if(full<.006f)continue;
        float energy=lum(direct[iy*w+ix]);
        count+=q*sat(energy/full);
        total+=q;
        float a=q*fminf(energy*energy,10.f);
        power+=a;X+=u*a;Y+=v*a;
    }
    float area=count/fmaxf(total,.01f);
    float pass=ease(.015f,.287f,area)*ease(.982f,.407f,area);
    float radiant=power/fmaxf(.1f,total);
    float g=pass*ease(.055f,.89f,radiant)*(.43f+.6f*sat(radiant));
    float den=fmaxf(.00001f,power);
    sources[k]=make_float4(X/den,Y/den,g,radiant);
}
__global__ void diffraction(Level fine,Level mid,Level wide,const float4* sources,float3 *dest,int w,int h,Shot cam){
    int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    if(i>=w||j>=h)return;
    float u=(i+.5f)/w,v=(j+.5f)/h;
    const float* o=cam.cam;

    float2 origin=sensor(o[3],o[4]);
    float x=(u-.5f)*1.7777778f-origin.x, y=(v-.5f)+origin.y;
    float d=sqrtf(sq(x)+sq(y));
    float beam=0.f,across=0.f;
    if(d<o[6]+.522f){

        float R=d/o[6];
        float z=1.f/fmaxf(.038f,d);
        float uw=x*z*.5625f,vw=y*z;
        float f=fract(hash(i,j,321)+.51f)*.71f+.145f;
        // Lens scatter with a long tail along the local radial direction.
        // Sample visible light at smaller radii, preserving fine gaps.
        float coherence=0.f;
        for(int k=0;k<80;k++){
            float a=(k+f)*(1.f/80.f);
            float r=a*(.103f+.32f*a)*fminf(1.f,d*2.85f);
            float X=u-r*uw,Y=v-r*vw;
            float L=fine.sample(X,Y);
            float ratio=mid.sample(X,Y);
            float sharp=fmaxf(0.f,L-.67f*ratio);
            float occl=ease(.28f,.008f,L)*ease(.046f,.35f,ratio);
            coherence+=occl;
            beam+=(sharp*.94f+L*.092f)*(.39f+.82f*ease(1.f,.14f,a));
        }
        beam=(beam/80.f)*(.007f+.208f*ease(.25f,15.f,coherence))*ease(.015f,.18f,R);
        // Anamorphic response to locally compact hot spots. Prevent the full
        // face of the Sun or unlit silhouettes from becoming flare emitters.
        float gate=0.f;
        for(int k=0;k<112;k++){
            float a=(k+f)*(1.f/56.f)-1.f;
            float X=u+.247f*a*fabsf(a);
            float l=fine.sample(X,v),b=wide.sample(X,v);
            float weight=1.f/(1.f+4.57f*a*a);
            float signal=fmaxf(0.f,l-b*1.38f);
            across+=signal*weight;
            gate+=ease(.17f,.002f,l)*ease(.054f,.3f,b);
        }
        across=across*(.13f/112.f)*ease(.24f,13.f,gate);
        float fade=ease(o[6]+.521f,o[6]+.25f,d);
        beam*=fade;across*=fade;
    }
    float3 c=make_float3(1.f,.455f,.158f)*beam+make_float3(1.f,.706f,.447f)*across;
    // Finite stop and weak coating reflections on isolated bright strands.
    for(int k=0;k<12;k++){
        float4 q=sources[k];if(q.z<.001f)continue;
        float du=(u-.5f)*1.7777778f,dv=v-.5f;
        float dx=du-q.x,dy=dv-q.y;
        float r2=dx*dx+dy*dy;
        float r=sqrtf(r2);
        float band=bell(dy*690.f)*expn(8.f*fabsf(dx))+.17f*bell(dy*149.f)*expn(10.5f*fabsf(dx));
        float ix=dx*.8660254f,iy=dy*.5f;
        float forks=(bell((ix-iy)*309.f)+bell((ix+iy)*309.f))*expn(21.f*r);
        float hot=.69f/(1.f+14488.f*r2)+.13f*expn(18.f*r);
        float ghost=bell((sqrtf(sq(du+q.x*.78f)+sq(dv+q.y*.78f))-.053f)*92.f);
        c=c+(make_float3(1.f,.55f,.23f)*(hot+.094f*forks)+make_float3(1.f,.82f,.61f)*(.159f*band)
           +make_float3(.147f,.45f,.74f)*(.006f*ghost))*q.z;
    }
    dest[j*w+i]=c;
}
static int spread(float *cam,int w,int h,int frameId){
    int W=w/scaleFor(w),H=h/scaleFor(w);
    if(sizeStreak<W*H){
        if(streak)OK(cudaFree(streak));
        sizeStreak=W*H;
        OK(cudaMalloc(&streak,W*H*sizeof(float3)));
        for(int k=0;k<9;k++){
            if(k&&visible.p[k])OK(cudaFree(visible.p[k]));
            visible.w[k]=(w+(1<<k)-1)>>k;visible.h[k]=(h+(1<<k)-1)>>k;
            if(k)OK(cudaMalloc(&visible.p[k],visible.w[k]*visible.h[k]*sizeof(float3)))
        }
    }
    visible.p[0]=directBuffer;
    // No direct light during totality.
    if(frameId>=1584&&frameId<=1872)return 0;
    for(int k=1;k<9;k++)
        shrink<<<dim3((visible.w[k]+31)/32,(visible.h[k]+7)/8),dim3(32,8)>>>(visible,k);
    if(frameId<=287){OK(cudaMemset(streak,0,sizeStreak*sizeof(float3)));return 0;}
    int k=w>=6000?3:w>=3000?2:1;
    if(!points)OK(cudaMalloc(&points,12*sizeof(float4)));
    measure<<<1,12>>>(directBuffer,solarBuffer,*(Shot*)cam,w,h,points);
    diffraction<<<dim3((W+31)/32,(H+7)/8),dim3(32,8)>>>(Level(visible,k),Level(visible,k+3),Level(visible,k+4),points,streak,W,H,*(Shot*)cam);
    return 0;
}
