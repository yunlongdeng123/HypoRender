// Per-ray upper bounds on changing actor-only transmission at any optical depth.
#include <cmath>
#include <algorithm>
#include <vector>
struct Hit { double z,a; int id; };
extern "C" void bounds(int n,int count,int rays,const double* p,const double* opacity,
        const int* start,const int* col,float* out){
    const int total=n+3*count;
    std::vector<std::vector<Hit>> groups(rays);
    for(int j=0;j<total;j++,p+=6){
        double x=p[0],y=p[1],xx=p[2],xy=p[3],yy=p[4],z=p[5],a=opacity[j];
        if(a<1./255.||z<=.2)continue;
        double det=xx*yy-xy*xy,q=2*std::log(a*255);
        if(det<=0)continue;
        double u=std::sqrt(q*xx),v=std::sqrt(q*yy);
        int i0=std::max(0,int(std::ceil(y-v))),i1=std::min(319,int(std::floor(y+v)));
        if(x+u<0||x-u>479||i0>i1||start[i1+1]==start[i0])continue;
        for(int r=i0;r<=i1;r++){
            auto i=std::lower_bound(col+start[r],col+start[r+1],int(std::ceil(x-u)))-col;
            const double dy=r-y;
            for(;i<start[r+1] && col[i]<=x+u;i++){
                double dx=col[i]-x;
                double e=(yy*dx*dx-2*xy*dx*dy+xx*dy*dy)/det;
                if(e<=q)groups[i].push_back({z,std::min(.99,a*std::exp(-.5*e)),j-n});
            }
        }
    }
    // Factoring out fixed splats, the difference between products of transmissions
    // in [0,1] is bounded by the sum of their absolute differences. At intervening
    // fixed hits the bound can only decrease. Evaluate it at all child/parent hits.
    std::vector<double> orig(count),split(count);
    for(int i=0;i<rays;i++){
        auto &hits=groups[i];
        std::sort(hits.begin(),hits.end(),[](const Hit& a,const Hit& b){
            if(a.z!=b.z)return a.z<b.z;
            return a.id>b.id;
        });
        std::fill(orig.begin(),orig.end(),1.);
        std::fill(split.begin(),split.end(),1.);
        double fixed=1.;
        for(const auto& h:hits){
            if(h.id<0){fixed*=1.-h.a;continue;}
            int idx=h.id/3;
            if(h.id%3==0)orig[idx]*=1.-h.a;
            else split[idx]*=1.-h.a;
            float &cur=out[i*count+idx];
            cur=std::max(cur,float(fixed*std::abs(orig[idx]-split[idx])));
        }
    }
}
