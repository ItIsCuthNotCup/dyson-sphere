#pragma once
// The Sun in shell units. The reference camera for the SDO field is fixed.
// The arcs, continuum and shadow rays use a common co-rotating space.
constexpr float RS=1.f/1.83f;
constexpr float invD0=RS/1.373f;
constexpr float f0=.917405f;
D float3 spin(float3 p,float a){
    float3 axis=make_float3(.2040f,.97778f,.0470f);
    axis=norm(axis);
    float h=dot(p,axis);
    float s,c;
    sincosf(a*(1.f-(1.f-25.f/36.f)*h*h),&s,&c);
    return p*c+axis*(h*(1.f-c))+cross(axis,p)*s;
}
D float angle(float t){return .0135f*t;}
D float3 reference(float x,float y){
    float3 ray=norm(make_float3(x,y,-f0/invD0));
    float3 ro=make_float3(0,0,1.f/invD0);
    float b=dot(ro,ray);
    return norm(ro+ray*(-b-sqrtf(fmaxf(0,1.f+b*b-dot(ro,ro)))));
}
D float aia(Maps m,const float* o,float x,float y){
    // Fixed registration of the observed active regions to a tilted solar pole.
    float u=.5f+.390f*(.96852f*x-.24878f*y);
    float v=.5f-.390f*(.24878f*x+.96852f*y);
    float3 l=mix3(vec(tex2D<float4>(m.sun,u,v)),vec(tex2D<float4>(m.next,u,v)),o[17]);
    return dot(l,make_float3(1.f,.32f,.56f));
}
D float activity(Maps m,const float* o,float3 p){
    float k=f0/(1.f-invD0*p.z);
    return aia(m,o,p.x*k,p.y*k);
}
// Evaluate the sampled incident direction at the point it actually reaches the Sun.
D float incident(Maps m,const float* o,float3 ro,float3 rd){
    float b=-dot(ro,rd);
    float3 hit=norm(ro+rd*(b-sqrtf(fmaxf(0.f,b*b-dot(ro,ro)+RS*RS))));
    float3 q=spin(hit,-angle(o[1]));
    float k=activity(m,o,q);
    return 1.f+ease(.12f,.48f,q.z)*(.65f*fminf(3.f,k*k*2.15f)-.63f);
}
