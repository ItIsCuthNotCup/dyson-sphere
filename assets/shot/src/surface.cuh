#pragma once
// A local patch of granular convection. Bright centers separated by
// narrow, cooler convective lanes. This shader is active for the flyout.
namespace plasma {
D float cells(float x,float y,float t,float& region,float& ridge) {
    int u=__float2int_rd(x),v=__float2int_rd(y);
    float a=9.f,b=9.f;
    #pragma unroll
    for(int j=v-1;j<=v+1;j++)
    #pragma unroll
    for(int i=u-1;i<=u+1;i++){
        float id=hash(i,j,913);
        float dx=i+.07f+.86f*hash(i,j,907)+.141f*sinf(t*2.8f+id*39.f)-x;
        float dy=j+.04f+.91f*hash(i,j,377)+.139f*sinf(t*2.15f+id*97.f)-y;
        float q=dx*dx+dy*dy;
        b=fminf(b,fmaxf(a,q));
        if(q<a){a=q;region=id;}
    }
    float r=sqrtf(a);
    ridge=sqrtf(b)-r;
    return r;
}
D float3 convection(float3 n,float t,float mu,float F,float3 base,float a,float b){
    float fade=ease(3.71f,1.16f,t);
    if(fade<.000001f)return base;
    // Convection and narrow downflows, with coherent small-scale structure
    // attached to the rotating surface instead of the image plane.
    float3 pos=n*890.f;
    float3 swirl=turbulence(pos*.197f+.168f*t);
    float3 w=pos+swirl*1.82f;
    float3 fine=turbulence(w*1.24f-.52f*t);
    float3 s=w+fine*.295f;
    float f=field(s*4.9f+1.83f*t);
    float g=field(s*11.2f+f*1.81f-t*1.18f);
    float z=field(s*25.3f+g*1.38f+t*2.6f);
    float seed=0.f,ridge=0.f;
    float dis=cells(s.x+f*.053f,s.y+g*.043f,t,seed,ridge);
    float depth=ease(-.011f,.26f,ridge+.119f*g+.016f*z);
    float secondary=0.f, vein=0.f;
    cells(1.73f*s.y+.17f*f,1.91f*s.x+g*.06f,t*.56f,secondary,vein);
    depth*=.41f+.59f*ease(.018f,.15f,vein+.085f*f);
    depth=.55f*depth+.45f*ease(-.28f,.445f,fine.x+.79f*swirl.y+.43f*f);
    float flow=.57f+.71f*seed+.53f*sin(t*2.56f+seed*63.f);
    float top=.54f+.46f*expn(2.3f*dis*dis);
    float granule=.057f+.11f*g+.1f*f+depth*(.18f+top*1.02f)*(.47f+.47f*flow);
    float filament=sq(sat(.26f+1.36f*fine.y+.61f*f+.38f*g));
    float hotpoints=(1.f-depth)*sq(filament)*3.87f;
    float shimmer=1.f+.31f*f+.24f*g+.184f*z;
    float big=field(pos*.029f+t*.22f);
    float patch=.71f+.71f*a+.55f*b+.71f*big+.32f*swirl.y;
    float furnace=granule*shimmer*(1.f+.62f*swirl.x+.27f*fine.y);
    float fire=fmaxf(.01f,(furnace+.35f*hotpoints)*(.31f+.89f*patch)*(.54f+F));
    float3 red=make_float3(1.86f,.049f,.002f);
    float3 gold=make_float3(2.26f,.846f,.078f);
    float3 sun=mix3(red,gold,ease(.161f,1.36f,fire))*fire;
    sun=sun+make_float3(1.2f,.97f,.59f)*sq(fmaxf(0.f,fire-1.38f))*.77f;
    float3 leak=make_float3(1.38f,.96f,.53f)*hotpoints*.21f;
    // As the footprint passes the cell size, the active-region signal dominates.
    float3 c=mix3(base,(sun+leak)*(.63f+.48f*mu)+base*(.19f+.39f*depth),fade*.89f);
    // A bipolar active region. Penumbral fibrils spiral out from an
    // irregular cooler core. Flow over the light bridge splits the umbra.
    for(int k=0;k<3;k++){
        float2 off=k==0?make_float2(-.003f,.0388f):k==1?make_float2(.018f,.0438f):make_float2(-.015f,.034f);
        float inv=k==0?99.f:k==1?186.f:322.f;
        float x=(n.x-off.x)*inv, y=(n.y-off.y)*inv;
        x+=.108f*sinf(y*3.7f+1.6f*k)+.071f*swirl.y+.013f*fine.y;
        y+=.113f*sinf(4.1f*x+1.2f*k)+.087f*swirl.x+.018f*fine.z;
        if(k==1){y*=1.27f;x+=y*.51f;}else if(k==2){x*=1.52f;y-=.46f*x;}
        float r2=x*x+y*y;
        if(r2>3.5f)continue;
        float r=sqrtf(r2);
        float angle=atan2f(y*1.21f,x);
        float sx,sy;
        sincosf(angle+.22f*r+.065f*sinf(4.f*angle+3.1f*r-t*.75f)+.056f*swirl.z+.012f*fine.z,&sy,&sx);
        float outer=field(make_float3(sx*3.32f,sy*3.32f,r-t*.071f));
        float coarse=field(make_float3(sx*21.4f,sy*21.4f,r*5.2f-t*.57f));
        float hair=field(make_float3(sx*111.f,sy*111.f,r*9.3f-t*.85f));
        float hot=field(make_float3(sx*212.f,sy*212.f,r*17.3f+t*1.4f));
        float dist=r+.32f*outer+.188f*coarse+.07f*hair+.029f*z+.073f*sinf(3.f*angle+.1f);
        float rate=ease(1.17f,.81f,dist+.24f*coarse+.18f*hair);
        float fil=sat(.48f+.66f*coarse+.89f*hair+.37f*hot+.21f*g);
        float3 mark=make_float3(2.45f,.489f,.043f)*(.039f+.65f*sq(fil)*(.49f+dist));
        float bridge=k==0?expn(sq((x*.44f-y+.089f+.062f*fine.y+.015f*f)*36.f))*ease(.57f,.22f,r):0.f;
        float3 umbra=make_float3(.071f,.0042f,.0006f)*(.79f+f+.34f*fine.z)+make_float3(1.47f,.25f,.031f)*(bridge*(.28f+.66f*depth));
        float3 shade=mix3(umbra,mark,ease(.318f,.53f,dist));
        c=mix3(c,shade,(k==0?1.f:k==1?.95f:.86f)*rate*ease(3.49f,2.05f,t));
    }
    return c;
}
}
