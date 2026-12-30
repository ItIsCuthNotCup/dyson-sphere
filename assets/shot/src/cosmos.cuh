#pragma once
// Inputs are absolute image-plane coordinates in frame heights, y up.
// The distant map is fixed on the celestial sphere. Only the foreground
// bodies have a small depth-dependent parallax in this virtual camera.
namespace umbra_cosmos {

D float3 galaxy(float3 ray, Maps m) {
    // A single orthogonal basis, with Galactic (0,0) projected to (.578,.166).
    const float3 east = make_float3(.84007360f,.37140941f,-.39538765f);
    const float3 pole = make_float3(-.38413722f,.92192932f,.04984902f);
    const float3 core = make_float3(.38303386f,.11000626f,.91716066f);
    float x=dot(east,ray), y=dot(pole,ray), z=dot(core,ray);
    // z stays positive throughout the frame. m.sky spans pi by pi/2.
    float l=atanf(x/z), b=atanf(y*rsqrtf(x*x+z*z));
    float3 f=vec(tex2D<float4>(m.sky,.5f+l*(1.f/PI),.5f-b*(2.f/PI)));
    float I=lum(f);
    // Preserve the map's dust lanes and stellar positions. Warm the bulge
    // and let hot point sources keep their native chromaticity.
    float bulge=expn(3.9f*l*l+16.4f*b*b);
    float warmth=bulge*ease(.0014f,.018f,I);
    float stars=ease(.036f,.16f,I);
    float3 dye=mix3(make_float3(.54f,.866f,1.78f),make_float3(1.36f,1.01f,.88f),warmth);
    float3 sky=f*mix3(dye,make_float3(.95f,1.f,1.12f),stars*.78f);
    return sky*(5.35f+1.55f*warmth+22.f*stars);
}

// Hermite-interpolated 3D lithology with analytic derivatives. Surface
// albedo, roughness and the perturbation of the normal share the same field.
D float stone(float3 p,float3 &slope,float amplitude) {
    int i=__float2int_rd(p.x),j=__float2int_rd(p.y),k=__float2int_rd(p.z);
    float3 f=p-make_float3(float(i),float(j),float(k));
    float3 df=f*(rgb(1.f)-f)*6.f;
    f=f*f*(rgb(3.f)-f*2.f);
    float a=hash(i,j,k),b=hash(i+1,j,k);
    float c=hash(i,j+1,k),d=hash(i+1,j+1,k);
    float e=hash(i,j,k+1),g=hash(i+1,j,k+1);
    float h=hash(i,j+1,k+1),q=hash(i+1,j+1,k+1);
    float z0=a+f.x*(b-a),z1=c+f.x*(d-c);
    float z2=e+f.x*(g-e),z3=h+f.x*(q-h);
    float lo=z0+f.y*(z1-z0),hi=z2+f.y*(z3-z2);
    float gx=(b-a)+f.y*((d-c)-(b-a));
    float hx=(g-e)+f.y*((q-h)-(g-e));
    float dx=gx+f.z*(hx-gx),dy=(z1-z0)+f.z*((z3-z2)-(z1-z0));
    slope=slope+df*make_float3(dx,dy,hi-lo)*amplitude;
    return lo+f.z*(hi-lo)-.5f;
}

D float3 terrain(float3 n,float3 &slope,bool farBody) {
    float3 p=n+make_float3(4.83f,1.28f,3.53f);
    float low=stone(p*3.45f,slope,.051f);
    float mid=stone(p*8.57f+low*.61f,slope,.088f);
    float ridges=stone(p*21.34f+mid*.87f,slope,.086f);
    if(farBody) {
        float lat=dot(n,make_float3(-.294f,.905f,.307f));
        float bands=sinf(42.f*lat+3.2f*mid+1.05f*ridges);
        slope=slope*.24f;
        return mix3(make_float3(.37f,.125f,.055f),make_float3(1.f,.75f,.43f),
                    sat(.49f+.28f*bands+.65f*low+.27f*ridges));
    }
    float fine=stone(p*51.7f+ridges*.95f,slope,.080f);
    float grit=stone(p*134.3f+fine,slope,.065f);
    float flecks=stone(p*291.2f+mid,slope,.031f);
    float mass=low+.67f*mid+.44f*ridges+.24f*fine+.13f*grit;
    float frost=ease(.15f,.275f,mass+.24f*n.y);
    float3 basalt=mix3(make_float3(.104f,.135f,.170f),make_float3(.595f,.421f,.294f),
                        ease(-.31f,.26f,mass));
    float roughness=sat(.49f+.66f*fine+.6f*grit+.46f*flecks);
    return mix3(basalt,make_float3(.63f,.70f,.73f),frost)*(.47f+1.03f*roughness);
}

// The two bodies share the same stellar key. Finite angular size softens
// the terminator. Residual off-axis lighting is art-directed during closure.
// Foreshortened circular arcs. Keep the relief fixed in the spinning coordinates.
D float3 orbit(float t,bool farBody){
    float3 focus=make_float3(0,0,3.08f);
    float3 start=farBody?make_float3(.689f,.204f,1.384f)*1.39f:make_float3(-.773f,-.180f,1.384f);
    float3 r=start-focus;
    float3 e=norm(make_float3(-r.y,r.x,0))*sqrtf(dot(r,r));
    float a,b;
    sincosf(t*(farBody?.00283f:.00217f),&a,&b);
    return focus+r*b+e*a;
}
D float3 spinWorld(float3 n,float a,bool farBody){
    float3 axis=norm(farBody?make_float3(-.294f,.905f,.307f):make_float3(.231f,.958f,-.171f));
    float s,c;sincosf(a,&s,&c);
    return n*c+cross(axis,n)*s+axis*((1.f-c)*dot(axis,n));
}
D float3 world(float3 ray, float3 centre, float radius, bool farBody, float3 sky, float lift,float t) {
    float3 view=norm(ray);
    float3 side=(view*dot(view,centre)-centre)*(1.f/radius);
    float q=dot(side,side);
    if(q>=1.095f)return sky;
    float mu=sqrtf(fmaxf(0.f,1.f-q));
    float3 n=(q<=1.f)?side-view*mu:norm(side);
    float3 L=norm(make_float3(0.f,0.f,3.08f)-centre-n*radius);
    float sun=dot(n,L);
    float3 aerosol=farBody?make_float3(1.f,.49f,.17f):make_float3(.195f,.61f,1.f);
    float gate=ease(-.26f,.36f,sun);
    float glow=gate*(.16f+1.24f*sat(sun));
    // Different paths for the light from the star to each planet to the camera.
    float local=t-(farBody?.96f:.39f);
    float shade=.56f*ease(23.f,31.6f,local)+.44f*ease(31.85f,33.08f,local);
    float reopen=ease(farBody?40.85f:39.72f,farBody?44.6f:43.7f,local);
    float light=1.f-shade+(farBody?.38f:.56f)*reopen;
    float3 night=farBody?make_float3(.018f,.013f,.035f):make_float3(.0034f,.016f,.033f);
    float3 scatter=aerosol*(glow*light)+night*((1.f-light)*(.51f+.49f*gate));
    if(q>=1.f) {
        float h=(q-1.f)*(farBody?47.f:79.f);
        float optical=expn(h);
        return sky*(1.f-.88f*optical)+scatter*((1.18f*optical+.064f*expn(.4f*h))*ease(1.095f,1.06f,q)*lift);
    }
    float3 slope=rgb(0.f);
    float spinT=(farBody?.082f:.047f)*t;
    float3 ground=terrain(spinWorld(n,-spinT,farBody),slope,farBody);
    slope=spinWorld(slope,spinT,farBody);
    float3 normal=norm(n-(slope-n*dot(n,slope)));
    // Approximate a finite solar disk by a quadratic penumbra.
    float width=farBody?.222f:.17f;
    float k=dot(normal,L);
    float irradiance=k>width?k:sq(fmaxf(k+width,0.f))*(.25f/width);
    irradiance*=ease(-width,.065f,sun);
    float3 rock=ground*make_float3(1.04f,.948f,.87f)*(irradiance*1.02f*light);
    float3 fill=ground*make_float3(.006f,.012f,.024f)*(.44f+.52f*mu);
    fill=fill+night*ground*((1.f-light)*.41f);
    float chord=expn((farBody?5.5f:7.7f)*mu);
    float3 haze=scatter*(.028f+1.19f*chord);
    return ((rock+fill)*(1.f-.69f*chord)+haze)*lift;
}

} // namespace umbra_cosmos

D float3 cosmos(const float* o,float u,float v,Maps m) {
    float t=o[1];
    // The sky remains just above the display toe in the opening glare.
    // The gradual reveal follows collection, then the large gap collapses.
    float pre=.023f+.016f*ease(3.f,18.f,t)+.036f*ease(11.f,27.f,t)+.049f*ease(22.f,32.94f,t);
    // Exposure follows the loss of projected light measured on the approach.
    // Roughly 3% of the earlier bright area remains by 28.8 seconds. The
    // sky makes its largest transition here, with a smaller final settle.
    float iris=.092f*ease(21.01f,26.6f,t)+.185f*ease(25.3f,28.32f,t)
              +.482f*ease(27.66f,28.96f,t)+.125f*ease(28.7f,31.86f,t)
              +.116f*ease(31.9f,33.34f,t);
    float returnLight=ease(39.2f,44.f,t);
    float exposure=pre*(1.f-iris)+iris*(1.f-.806f*returnLight);
    // Lift only reflected/scattered light on the two crescent limbs.
    float lift=1.f+(.39f+1.24f*(1.f-ease(4.f,22.f,t)))*(1.f-iris)+.16f*returnLight;
    const float focal=1.384f;
    float3 ray=make_float3(u,v,focal);
    // First-order deflection of distant background light by a solar mass.
    // For a ray originating far away, 4GM/c² = 5.906 km. Scale down
    // slightly for an observer at a finite distance past the lens.
    float x=u-o[3],y=v-o[4],r2=x*x+y*y;
    float lens=1.384f*1.384f+r2;
    float cosTheta=1.384f*rsqrtf(lens);
    float ld= (5.906f/1273131.f)*.5f*(1.f+cosTheta)*lens/(o[0]*fmaxf(r2,.01f)*cosTheta);
    float3 bg=umbra_cosmos::galaxy(make_float3(u-x*ld,v-y*ld,focal),m);
    // Conservative bounds over the full arcs.
    if(u<-.58f&&u>-.90f&&v<-.078f&&v>-.51f){
        bg=umbra_cosmos::world(ray,umbra_cosmos::orbit(t,false),.067f,false,bg,lift,t);
    }else if(u>.54f&&u<.74f&&v>.15f&&v<.43f){
        bg=umbra_cosmos::world(ray,umbra_cosmos::orbit(t,true),.0268f,true,bg,lift,t);
    }
    return bg*exposure;
}
