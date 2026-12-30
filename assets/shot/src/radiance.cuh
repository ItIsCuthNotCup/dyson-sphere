// A brief veil of forward-scattering gas leaving each iris. Compute the closest
// point of each viewing ray to the cone in 3D, truncate at opaque geometry,
// integrate the transverse Gaussian there. Broad gradients come from the lens.
D float3 breakout(float3 c,float3 ro,float3 rd,Hit h,float u,float v,const float* o){
    float t=o[1];
    float3 glows=rgb(0);
    // Recover the real orientation of the visible plate for nearby light spill.
    float3 surface=ro+rd*h.t;
    float3 normal=-rd;
    if(h.id!=0xffffffffu){
        Body body=scene.bodies[h.id];
        float4* g=scene.shape[(int)body.info.x]+h.tri*3;
        float3 e=transform(body,vec(g[1])-vec(g[0]));
        float3 f=transform(body,vec(g[2])-vec(g[0]));
        normal=norm(cross(e,f));normal=normal*sgn(dot(normal,-rd));
    }
    for(int j=0;j<scene.cones;j++){
        Cone q=scene.jet[j];
        float lit=q.start.w;
        float3 p=vec(q.start),n=vec(q.axis);
        float3 w=p-ro;
        float F=o[7]/(-w.z),dx=u-w.x*F,dy=v-w.y*F;
        float tr=sq(dx)+sq(dy);
        float ct=dot(rd,n);
        float head=dot(n,-norm(w));
        float v0=ease(-.16f,.34f,head);
        float id=q.axis.w;
        float start=o[1]-o[19+int(id)];
        float burst=bell((start-.63f)*3.85f);
        float amp=(.52f+1.29f*hash(j,858))*(1+.85f*burst);
        float pass=lit*amp*v0;
        // Reflecting aperture stops around a bright, unresolved first crack.
        float flare=ease(.13f,.57f,start)*ease(3.4f,.62f,start);
        if(j==0){
            // The first lock uncovers a pinhole ahead of the three leaves.
            float gain=.94f*flare+.167f*lit;
            float core=.05f/(tr+.000042f);
            float radial=sqrtf(tr);
            float blades=bell(sinf(3.f*atan2f(dy,dx)+.3f)*117.f*radial);
            float hline=bell(dy*1020.f)*expn(4.6f*fabsf(dx));
            float hline2=bell(dy*238.f)*expn(8.4f*fabsf(dx));
            float hot=core*.0041f+(.62f*blades+.145f)*expn(radial*14.2f);
            float sig=gain*(1.13f+.92f*bell((start-.49f)*6.7f));
            glows=glows+make_float3(1.f,.55f,.236f)*(hot*sig);
            glows=glows+make_float3(.685f,.652f,.583f)*((.68f*hline+.086f*hline2)*sig);
            float d=sqrtf(sq(u+2.16f*w.x*F)+sq(v+2.16f*w.y*F));
            float ghost=.012f*bell((d-.097f)*164.f)*ease(-.05f,.18f,u-v)+.004f*ease(.116f,.056f,d);
            glows=glows+make_float3(.19f,.56f,.88f)*(ghost*sig);
        }
        if(pass<=.0001f)continue;
        if(tr<.09f){
            float glint=1.f/(1.f+tr*48920.f);
            glows=glows+make_float3(1.f,.451f,.141f)*(pass*(glint*.33f+.006f/(1.f+360.f*tr)));
            if(tr<.008f&&h.id!=0xffffffffu){
                float3 from=p+n*.034f-surface;
                float d2=dot(from,from);
                float3 l=norm(from);
                float shaped=sat(dot(l,normal)+.04f);
                float bounce=shaped*(.49f+1.56f*spec(normal,-rd,l,.223f))/(1.f+738.f*d2);
                glows=glows+make_float3(1.f,.314f,.078f)*((.36f+2.8f*amp)*lit*bounce);
            }
        }
        if(j==0||j==6||j==7||j==8||j==13||j==15||j==16||j==17||j==19)continue;
        bool leading=j==2||j==3||j==5||j==9||j==14;
        float disperse=ease(.68f,3.35f+hash(j,9)*2.4f,start);
        pass*=leading?(1.35f+.84f*(1.f-disperse)):(.29f+.59f*(1.f-disperse));
        float co=dot(rd,w);
        float s=(co*ct-dot(n,w))/fmaxf(.00015f,1.f-ct*ct);
        float reach=leading?1.34f:.41f+hash(j,840)*.52f;
        float rad=.012f+lit*.0135f+fmaxf(s,0.f)*(.066f+.10f*hash(j,96))*(leading?.76f:1.63f);
        if(s<-.125f||s>3.4f*reach)continue;
        float l=co+s*ct;
        float3 delta=rd*l-w-n*s;
        float r2=dot(delta,delta)/(rad*rad);
        if(r2>14.f||l<.03f||l>h.t+rad*2.f)continue;
        float occlusion=ease(-1.5f,1.21f,(h.t-l)/(rad+.0001f));
        float z=fmaxf(0,s);
        float proj=dot(delta,norm(cross(rd,n)))/rad;
        float falloff=expn(z*1.2f/reach)*ease(3.25f*reach,1.85f*reach,s);
        float wisps= .47f+.94f*noise(proj*5.2f,id*15.3f+.64f*z)+.44f*noise(proj*41.f,5.f*id+.41f*z);
        float streak=proj*(.76f+.22f*lit)+.034f*sinf(z*5.25f-t+id);
        float t1=bell((streak-.245f)*6.5f)+.66f*bell((streak+.19f)*14.3f)+.56f*bell((streak+.46f)*6.8f);
        float profile=.35f+noise(z*3.3f-start*.7f,streak*1.96f+id*68.f);
        float tube=expn(1.16f*r2)*(.34f+.36f*wisps)*profile+.086f*expn(.54f*r2);
        tube+=t1*(.31f+.48f*noise(streak*35.6f,id+.38f*start));
        float core=expn(13.2f*r2)*(.125f+.52f*noise(z*5.f-t,id));
        float launch=ease(-.39f,.04f,start*2.35f-s);
        float scattering=pass*launch*occlusion*ease(-.031f,.054f,s)*falloff*(tube*.32f+core*.36f)/(.64f+z*1.81f);
        float3 hue=mix3(make_float3(1.f,.226f,.055f),make_float3(1.25f,.925f,.64f),.21f+.79f*expn(3.f*z));
        float veil=.78f+.21f*noise(z*4.4f-start,streak*27.f+id);
        glows=glows+hue*(scattering*veil);
    }
    return c+glows;
}
