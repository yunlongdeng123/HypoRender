// Actor-only diagnostic. Each output is optical thickness (-log transmittance).
#include <cmath>
#include <algorithm>
extern "C" void project(int n,const double *p,double *out) {
  const int W=480,H=320;
  for(int j=0;j<n;j++,p+=9){
    const double u=p[0],v=p[1],xx=p[2],xy=p[3],yy=p[4],opacity=p[5];
    if(opacity<1./255. || p[6]<.2)continue;
    const double det=xx*yy-xy*xy;
    if(det<=0)continue;
    const double q=2*std::log(opacity*255);
    double rx=std::sqrt(q*xx),ry=std::sqrt(q*yy);
    int a=std::max(0,(int)std::ceil(u-rx)), b=std::min(W-1,(int)std::floor(u+rx));
    int c=std::max(0,(int)std::ceil(v-ry)), d=std::min(H-1,(int)std::floor(v+ry));
    for(int y=c;y<=d;y++)for(int x=a;x<=b;x++){
      const double dx=x-u,dy=y-v;
      double e=(yy*dx*dx-2*xy*dx*dy+xx*dy*dy)/det;
      if(e>q)continue;
      double t=-std::log1p(-std::min(.99,opacity*std::exp(-.5*e)));
      int i=y*W+x;
      out[i]+=t;
      out[i+W*H*(1+int(p[7]))]+=t;
      out[i+W*H*(5+int(p[8]))]+=t;
    }
  }
}
