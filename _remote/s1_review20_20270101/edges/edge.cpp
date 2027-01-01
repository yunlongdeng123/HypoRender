// Front-to-back reference on a native sensor crop. Inputs sorted by depth.
#include <algorithm>
#include <cmath>
extern "C" void trace(int n,int w,int h,const float *in,float *out){
    for(int i=0;i<n;i++){
        auto p=in+16*i;
        const float u=p[0],v=p[1],base=p[3];
        const int x0=std::max(0,(int)std::floor(u-3.4f*p[4])),x1=std::min(w-1,(int)std::ceil(u+3.4f*p[4]));
        const int y0=std::max(0,(int)std::floor(v-3.4f*p[5])),y1=std::min(h-1,(int)std::ceil(v+3.4f*p[5]));
        const int kind=(int)p[9];
        for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++){
            float *o=out+20*(y*w+x);
            if(o[0]<0 && (kind==1 || o[7]<0))continue;
            const float dx=x-u,dy=y-v;
            const float a=std::min(.99f,base*std::exp(-.5f*(p[6]*dx*dx+2*p[7]*dx*dy+p[8]*dy*dy)));
            if(a<1.f/255.f)continue;
            if(o[0]>0){
                float r=o[0]*a;
                if(o[0]-r<1.e-4f)o[0]=-o[0];
                else {
                    o[0]-=r;
                    o[1+kind]+=r;
                    o[16]+=r*p[2]; // joint depth numerator
                    for(int j=0;j<3;j++)o[4+j]+=p[11+j]*r;
                    if(kind==1){
                        o[11]+=p[10]*r; // center outside silhouette
                        o[12]+=p[2]*r;  // target depth
                        o[13]+=p[14]*r; // major axis in pixels
                        o[14]+=p[15]*r; // minor axis
                        o[15]+=r*r;
                        o[17]+=r*dy;
                    }
                }
            }
            if(kind!=1 && o[7]>0){
                float r=o[7]*a;
                if(o[7]-r<1.e-4f)o[7]=-o[7];
                else {
                    o[7]-=r;
                    for(int j=0;j<3;j++)o[8+j]+=p[11+j]*r;
                    o[18]+=p[2]*r;
                    if(kind==2)o[19]+=r;
                }
            }
        }
    }
}
