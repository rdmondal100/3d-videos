// Desert look: replaces the engine's snow palette and winter sky.
const vec3 desertAir=vec3(1.,.872,.69);
#define air desertAir
vec3 desertSky(vec3 d){
    float h=d.y;
    vec3 col=mix(vec3(1.,.895,.70),vec3(.50,.83,.92),smoothstep(-.02,.33,h));
    col=mix(col,vec3(.09,.47,.80),smoothstep(.26,.95,h));
    vec2 p=d.xz/max(h,.03);
    float a=noise(p*.06+tm*.001)*.7+noise(p*.17)*.3;
    col=mix(col,vec3(1.06,1.02,.95),smoothstep(.60,.70,a)*smoothstep(.06,.2,h)*.55);
    float l=length(d-light);
    return col+gold*(.22*exp(-l*2.4)+.9*exp(-l*9.)+1.3*(1.-smoothstep(.075,.079,l)));
}
#define sky desertSky

void deform(inout vec3 p,inout vec3 n){}

void paint(inout vec3 col,int k,vec3 p,vec3 n,float nl,float a,float grit){
    vec3 V=normalize(eye-p);
    if(k==20){
        // The engine mixes shadow to light by warmth, so red recovers the shadow map.
        float lit=smoothstep(.36,1.06,col.r);
        float street=1.-smoothstep(3.9,6.2,abs(p.x)+1.4*(a-.5));
        float ripple=sin(p.z*3.1+p.x*.7+9.*noise(p.xz*.013))*(1.-street);
        vec3 bright=mix(vec3(1.05,.765,.43),vec3(.985,.72,.455),street);
        vec3 dark=mix(vec3(.60,.36,.37),vec3(.55,.345,.37),street);
        col=mix(dark,bright,lit)*(1.+.045*ripple+.16*(a-.5)+.20*grit);
        col*=1.-.10*smoothstep(.58,.80,noise(p.xz*vec2(.05,.016)))*street;
    }
    if(k>=76){
        vec3 L=max((col-.067*grit)/ink,vec3(0.));
        float spec=pow(sat(dot(normalize(V+light),n)),48.);
        float edge=pow(1.-sat(dot(n,V)),3.);
        if(k>=100000){
            int c=k-100000;
            vec3 base=vec3(float(c/2500),float((c/50)%50),float(c%50))/49.;
            col=base*L*(1.+.16*(a-.5)+.10*grit)+.05*edge*gold;
        }
        if(k==80){
            // Tomato soup: glossy, with lighter oily streaks.
            float s=noise(p.xz*.035+vec2(0.,-.21*tm))*.6+noise(p.xy*.09+vec2(tm*.12,0.))*.4;
            vec3 base=mix(vec3(.80,.115,.035),vec3(1.,.36,.085),smoothstep(.50,.72,s));
            col=base*mix(vec3(.62,.55,.66),vec3(1.12,1.05,.98),sat((L.r-.38)/.79));
            col+=.75*spec+vec3(.35,.13,.03)*edge;
        }
        if(k==81){
            vec3 r=reflect(-V,n);
            float h=r.y+.10*sin(r.x*9.+p.y*1.3);
            vec3 env=mix(vec3(.80,.62,.46),vec3(.60,.70,.80),smoothstep(-.16,.02,h));
            env=mix(env,vec3(.97,1.,1.03),smoothstep(.02,.42,h));
            env*=.975+.025*sin(p.y*70.);
            col=env*mix(vec3(.55,.55,.70),vec3(1.05),sat((L.r-.38)/.79))+.8*spec;
        }
        if(k==82)col=mix(vec3(.72,.42,.07),vec3(1.12,.80,.22),sat((L.r-.38)/.79))+.9*spec+.25*edge*gold;
    }
    if(k==50||k==51){
        float letter=smoothstep(.40,.80,col.g/max(col.r,.01));
        float lum=col.r/mix(k==50?.739:.435,1.,letter);
        col=mix(k==50?vec3(.05,.36,.62):vec3(.80,.13,.07),vec3(1.,.97,.88),letter)*lum;
    }
}
