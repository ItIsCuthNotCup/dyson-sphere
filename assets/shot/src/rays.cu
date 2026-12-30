#include "common.cuh"
#include <optix_device.h>
#include "light.cuh"
#include "cosmos.cuh"
extern "C" { __constant__ Scene scene; }
extern "C" __global__ void __miss__space(){optixSetPayload_0(0xffffffffu);}
extern "C" __global__ void __closesthit__hull(){
    optixSetPayload_0(optixGetInstanceId());optixSetPayload_1(optixGetPrimitiveIndex());optixSetPayload_2(__float_as_uint(optixGetRayTmax()));
}
struct Hit{unsigned id,tri;float t;};
D Hit ray(float3 p,float3 d,float lim,bool shadow=false){
    unsigned id=0xffffffffu,k=0,b=__float_as_uint(lim);
    optixTrace(scene.top,p,d,0.000015f,lim,0.f,OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_DISABLE_ANYHIT|(shadow?OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT:0),0,1,0,id,k,b);
    return Hit{id,k,__uint_as_float(b)};
}
D bool clearpath(float3 p,float3 d,float far){return ray(p,d,far,true).id==0xffffffffu;}
D float3 transform(Body a,float3 v){
    return make_float3(dot(vec(a.x),v),dot(vec(a.y),v),dot(vec(a.z),v));}
D float3 local(Body a,float3 p){
    float3 u=make_float3(a.x.x,a.y.x,a.z.x),v=make_float3(a.x.y,a.y.y,a.z.y),w=make_float3(a.x.z,a.y.z,a.z.z);
    float3 h=p-make_float3(a.x.w,a.y.w,a.z.w);
    float3 V=cross(v,w);
    return make_float3(dot(h,V),dot(h,cross(w,u)),dot(h,cross(u,v)))/dot(u,V);
}
D float3 backlight(){return make_float3(1,.393f,.142f);}
D float spec(float3 n,float3 e,float3 l,float r){
    float c=sat(dot(n,norm(e+l)));return 1.f/sq(1.f+(1.f-c*c)/(r*r));}
D float3 alloy(Hit h,float3 p,float3 view,float t,float seed,float seed2){
    Body inst=scene.bodies[h.id];
    float4 *g=scene.shape[int(inst.info.x)]+h.tri*3;
    float4 a=g[0],b=g[1],c=g[2];
    int m=int(a.w),id=int(inst.info.y);
    float3 P=local(inst,p);
    float3 d1=transform(inst,vec(b)-vec(a)),d2=transform(inst,vec(c)-vec(a));
    float3 n=norm(cross(d1,d2));n=n*sgn(dot(n,view));
    float3 radial=norm(p);
    float nv=sat(dot(n,view));
    float f=1.f-nv;
    float rim=f*f*f;
    float slip=inst.info.z;
    float energy=inst.info.w;
    float dawn=ease(39.07f,44.55f,t);
    float night=ease(31.f,32.995f,t)*(1.f-.36f*dawn);
    float blackout=ease(32.78f,33.f,t)*(1.f-ease(39.025f,41.95f,t));
    float running=1.f-ease(31.73f,32.99f,t)+.39f*dawn;
    float3 x=make_float3(.206f,.26f,.32f);
    float3 cold=make_float3(.55f,.718f,.906f);
    float3 copper=make_float3(.854f,.364f,.142f);
    float3 warm=backlight();
    float3 diffuse=m==1?make_float3(.038f,.054f,.069f):
       m==2?make_float3(.368f,.21f,.114f):m==5?make_float3(.32f,.184f,.122f):
       m==6?make_float3(.474f,.509f,.505f):m==7?make_float3(.059f,.081f,.102f):
       make_float3(.19f,.223f,.25f);
    if(m==8)diffuse=make_float3(.026f,.039f,.055f);
    float reg=h1(id+int(87*b.w));
    float tint=hash(id,int(floorf(P.x*25.f+P.z*31.f)),int(floorf(P.y*22.f+P.z*31.f)));
    float s=P.x+P.z*.636f;
    float y=P.y+P.z*.701f;
    float u=s*44.f,v=y*68.f;
    float rib=period(u);
    float channel=period(v);
    float grain=hash(int(floorf(u)),int(floorf(v)),id);
    float rough=.12f+.27f*reg+.084f*tint;
    float ao=c.w;
    float litrow=0.f;
    if(m==7||m==8){
        // Ceramic heat tiles and their recessed mounting grid.
        float hx=P.x*67.f,hy=P.y*77.37f;
        float ax=period(hx),ay=period(hy);
        float cell=fminf(fmaxf(ay*.866f,ax*.75f+ay*.433f),fmaxf((.5f-ay)*.866f,(.5f-ax)*.75f+(.5f-ay)*.433f));
        ao*=.36f+.64f*ease(.319f,.284f,cell);
        ao*=.64f+.28f*grain+.24f*tint;
        rough=.22f+.1f*grain;
    } else {
        ao*=.63f+.46f*b.w+.29f*tint;
        if(m!=6)ao*=.68f+.32f*ease(.009f,.064f,fminf(rib,channel));
        litrow=float(grain>.91f && (m==0||m==1||m==5))*ease(.29f,.43f,rib)*ease(.26f,.12f,channel);
    }
    float3 base=diffuse*ao;
    float3 sun=norm(-p);
    // A point sampled over the solid angle of the extended solar disc.
    float3 tu=norm(cross(sun,make_float3(.152f,1,.079f))),tv=cross(sun,tu);
    float R=.54f*sqrtf(seed)/fmaxf(.96f,sqrtf(dot(p,p)));
    float ss,cc;sincosf(seed2*6.283185f,&ss,&cc);
    float3 tangent=(tu*cc+tv*ss);
    float3 lamp=sun*sqrtf(1.f-R*R)+tangent*R;
    float3 key=norm(make_float3(-.68f,.48f,.31f)+tangent*.042f);
    float3 eye=p+n*.000012f;
    float lam=sat(dot(n,lamp));
    float nl=sat(dot(n,key));
    float env=1.f-night+.26f*dawn;
    if(lam>0.f && !clearpath(eye,lamp,sqrtf(dot(p,p))-.36f))lam=0.f;
    if(nl>0.f && env>.01f && !clearpath(eye,key,3.f))nl=0.f;
    float3 c0=base*(x*(.053f+.119f*rim)+cold*(nl*.33f))*(.87f*env+.00042f);
    c0=c0+cold*(nl*env*(.081f+.55f*rim)*spec(n,view,key,rough)*ao*(m==6?2.f:1.f));
    float graz=sat(dot(n,sun)+.2f);
    float sunward=ease(.00f,.68f,dot(sun,n));
    float absorptive=m==8?.10f:(m==1?.16f:.44f);
    float receiver=1.f-sunward*.885f;
    float distance2=dot(p,p);
    float factor=lam>.0f?incident(scene.atlas,scene.c.cam,p,lamp):1.f;
    float flux=(1.f-blackout)*1.31f*factor/fmaxf(1.f,distance2);
    float3 specular=mix3(make_float3(1,.76f,.445f),diffuse,.56f);
    c0=c0+specular*(lam*flux*spec(n,view,lamp,.062f+.094f*reg)*2.04f*absorptive);
    c0=c0+base*make_float3(1,.416f,.147f)*((lam+.08f*graz)*flux*receiver*2.4f);
    c0=c0+warm*(.032f*rim*ao*(.29f+.71f*reg)*running);
    float seam=energy*(.02f+.56f*dawn)*(.36f+ao)*(.36f+.64f*rim);
    if(inst.info.x>=3.f)c0=c0+warm*seam*(.075f+.6f*graz+float(m==2)*.42f);
    float locks=energy*bell((t-39.53f-1.38f*h1(id))*3.f);
    if(inst.info.x==4.f && t>39.f && t<42.f){
        float l=locks*ease(41.99f,41.71f,t);
        c0=c0+cold*((.5f+reg)*l*.081f*ao);
    }
    if(m==3||m==4){
        float pass=inst.info.x==4?locks:0.f;
        c0=c0+(m==3?make_float3(1.f,.24f,.035f):make_float3(.055f,.66f,1.35f))*
            (running*(.32f+1.21f*reg)+.46f*pass);
    }
    c0=c0+warm*(litrow*(.08f+.74f*reg)*running);
    // Exposed inboard absorbers stay dark. Their backing ribs catch grazing sunlight.
    if(dot(radial,n)<-.6f){
        c0=c0*(.25f+.115f*tint)+cold*diffuse*(.032f+.095f*tint);
        c0=c0+make_float3(1.f,.35f,.084f)*(.8f*lam*flux*spec(n,view,sun,.08f)*absorptive);
    }
    c0=c0+make_float3(.055f,.133f,.21f)*(.013f*slip);
    float approach=ease(3.f,6.65f,t)*ease(12.f,4.f,sqrtf(distance2));
    c0=c0*approach*(1.f-ease(32.96f,33.f,t)+ease(39.02f,39.42f,t));
    return c0;
}
#include "radiance.cuh"
extern "C" __global__ void __raygen__camera(){
    const uint3 ij=optixGetLaunchIndex();
    int x=ij.x,y=ij.y,i=y*scene.w+x;
    const float* o=scene.c.cam;float t=o[1];
    float u=(x+.5f+scene.dx-.5f*scene.w)/scene.h,v=(.5f*scene.h-y-.5f-scene.dy)/scene.h;
    float2 plane=optical(u,v);
    u=plane.x;v=plane.y;
    float U=u-o[3],V=v-o[4];
    float3 ro=make_float3(0,0,o[0]),rd=norm(make_float3(U,V,-o[7]));
    float b=sq(U)+sq(V),R=sqrtf(b)/o[6];
    float3 color=rgb(0),direct=rgb(0);
    {
        // The stellar photosphere is opaque, even with craft behind it.
        float dent=RS*RS-ro.z*ro.z*(rd.x*rd.x+rd.y*rd.y);
        float lim=dent>0.f?-ro.z*rd.z-sqrtf(dent):40.f;
        Hit h=ray(ro,rd,lim);
        if(h.id!=0xffffffffu){
            float3 p=ro+rd*h.t;
            float s=hash(x,y,523),b0=hash(y,x,724);
            color=alloy(h,p,-rd,t,fract(s+scene.dx),fract(b0+scene.dy));
            if(R<1.52f && h.t>-ro.z*rd.z){
                direct=scene.stellar[i];
                color=direct+color*ease(.998f,1.07f,R);
            }
        }else{
            if(R<1.52f)color=direct=scene.stellar[i];
            if(R>1.f)color=color+cosmos(o,u,v,scene.atlas)*ease(1,1.09f,R);
        }
        if(t>=31.23f&&t<33.f){
            float3 pole=vec(o+48);
            float k=o[7]/(ro.z-pole.z);
            float x=U-pole.x*k,y=V-pole.y*k;
            float a=atan2f(y,x),rr=x*x+y*y,r=sqrtf(rr);
            float peak=ease(31.23f,32.13f,t)*(.14f+.86f*ease(33.f,32.11f,t))*ease(33.f,32.925f,t);
            float wing=bell(sinf(3.f*a+.3f)*186.f*r)*expn(17.f*r);
            float flare=.45f*wing+.94f/(1.f+9630.f*rr)+.078f*expn(33.f*r);
            color=color+make_float3(1,.562f,.239f)*((flare+.38f*bell(y*1440.f)*expn(16.f*fabsf(x)))*peak*1.32f);
        }
        if(t>39.f && scene.cones){
            // The instrument comes off its solar exposure setting at totality.
            if(h.id==0xffffffffu&&R<1.2f)color=color*(1.f+ease(39.1f,40.25f,t)*3.7f);
            color=breakout(color,ro,rd,h,U,V,o);
        }
    }
    scene.direct[i]=scene.first?direct*scene.weight:scene.direct[i]+direct*scene.weight;
    scene.pixels[i]=scene.first?color*scene.weight:scene.pixels[i]+color*scene.weight;
}
