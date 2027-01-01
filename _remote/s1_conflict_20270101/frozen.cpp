// Deterministic, front-to-back native pixel integration for frozen scene geometry.
// Input columns: centre, Z, opacity, extent, conic, local target index (-1 otherwise).
#include <algorithm>
#include <cmath>
extern "C" void trace(int n,int width,int height,const float *in,const unsigned char *m,
                      const unsigned char *drop,float *out,double *mass){
    for(int i=0;i<n;i++){
        const float *p=in+10*i;
        const float u=p[0],v=p[1],base=p[3];
        const int id=(int)p[9];
        if(id>=0 && drop[id])continue;
        const int x0=std::max(0,(int)std::floor(u-3.4f*p[4])),x1=std::min(width-1,(int)std::ceil(u+3.4f*p[4]));
        const int y0=std::max(0,(int)std::floor(v-3.4f*p[5])),y1=std::min(height-1,(int)std::ceil(v+3.4f*p[5]));
        for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
            const int j=y*width+x;
            if(!m[j])continue;
            float *o=out+2*j;
            if(o[0]<=0)continue;
            float dx=x-u,dy=y-v;
            float a=std::min(.99f,base*std::exp(-.5f*(p[6]*dx*dx+2*p[7]*dx*dy+p[8]*dy*dy)));
            if(a<1.f/255.f)continue;
            float r=o[0]*a;
            if(o[0]-r<1.e-4f){o[0]=-o[0];continue;}
            o[0]-=r;
            if(id>=0){
                o[1]+=r;
                mass[id*3+m[j]-1]+=r;
            }
        }
    }
}
