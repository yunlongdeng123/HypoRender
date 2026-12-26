// Sum per-splat optical thickness only on previously measured visible road pixels.
#include <algorithm>
#include <cmath>
extern "C" void accumulate_road(int count,const double* f,const double* alpha,
     const int* start,const int* col,const double *z,double *s){
    const double cut=1./255.;
    for(int j=0;j<count;j++,f+=6){
        double x=f[0],y=f[1],xx=f[2],xy=f[3],yy=f[4],zc=f[5],a=alpha[j];
        if(a<cut || zc<=.2)continue;
        double det=xx*yy-xy*xy,q=2*std::log(a/cut);
        if(det<=0)continue;
        double u=std::sqrt(q*xx),v=std::sqrt(q*yy);
        int i0=std::max(0,int(std::ceil(y-v))),i1=std::min(319,int(std::floor(y+v)));
        if(x+u<0||x-u>479||i0>i1||start[i1+1]==start[i0])continue;
        for(int r=i0;r<=i1;r++){
            auto i=std::lower_bound(col+start[r],col+start[r+1],int(std::ceil(x-u)))-col;
            const double dy=r-y;
            for(;i<start[r+1] && col[i]<=x+u;i++){
                if(!(zc<z[i]-.15-.025*z[i]))continue;
                double dx=col[i]-x;
                double e=(yy*dx*dx-2*xy*dx*dy+xx*dy*dy)/det;
                if(e<=q)s[j]-=std::log1p(-std::min(.99,a*std::exp(-.5*e)));
            }
        }
    }
}
