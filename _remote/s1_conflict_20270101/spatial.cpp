// Per-splat derivatives on the rectified 480 grid. Raster support and alpha
// match s1_visibility/prefix.cpp. Hard depths are never differentiated.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
struct S {double x,y,z,a,b,c,g,o; int l,r,u,d;};
extern "C" double differentiate(int n,int w,int h,const float *p,const double *x,
        const float *tag,const float *base,const float *negative,const float *edge,
        const float *limit,double *out,double *votes){
    int len=w*h;
    vector<double> buffer(3*len);
    auto tau=buffer.data(), dd=tau+len, dp=dd+len;
    vector<S> states(n);
    for(int i=0;i<n;++i){
        S &s=states[i];const float *q=p+6*i;
        s.l=1;s.r=0;
        if(q[2]<=.2)continue;
        s.g=exp(2*x[2*i+1]);
        double a=q[3]*s.g+.3,b=q[4]*s.g,c=q[5]*s.g+.3,det=a*c-b*b;
        if(!(det>0))continue;
        s.x=q[0];s.y=q[1];s.z=q[2];
        s.a=c/det;s.b=-b/det;s.c=a/det;
        s.o=1./(1.+exp(-x[2*i]));
        auto rx=3.6*sqrt(a),ry=3.6*sqrt(c);
        s.l=max(0,(int)ceil(s.x-rx));s.r=min(w-1,(int)floor(s.x+rx));
        s.u=max(0,(int)ceil(s.y-ry));s.d=min(h-1,(int)floor(s.y+ry));
    }
    double objective=0.;
    for(int pass=0;pass<2;++pass){
        for(int i=0;i<n;++i){
            auto &s=states[i];
            if(s.l>s.r)continue;
            for(int y=s.u;y<=s.d;++y)for(int x0=s.l;x0<=s.r;++x0){
                int j=y*w+x0;
                if(!(base[j]>0||negative[j]>0))continue;
                if(tag[j]==-1&&!(s.z<limit[j]))continue;
                const double dx=x0-s.x,dy=y-s.y,k=s.a*dx+s.b*dy,m=s.b*dx+s.c*dy;
                double q=dx*k+dy*m;
                if(q>12.96)continue;
                double a=s.o*exp(-.5*q);
                if(!pass){tau[j]-=log1p(-a);continue;}
                if(votes&&tag[j]!=0){
                    double *v=votes+8*i+(tag[j]<0?4:0);
                    // Integrated support, independent of loss saturation. Exclude below-budget rays.
                    if(tag[j]>0||dd[j]>0){
                        v[0]+=a;v[1]+=a*k;v[2]+=a*m;v[3]+=a*q;
                    }
                }
                if(dd[j]==0&&dp[j]==0)continue;
                double factor=a/(1.-a);
                auto add=[&](int group,double coeff){
                    auto b=out+24*i+group*8;
                    double r=factor*coeff;
                    b[0]+=r*(1.-s.o);
                    b[1]+=r*(q-.3*(k*k+m*m));
                    b[2]+=r*k;b[3]+=r*m;
                    b[5]+=.5*r*s.g*k*k;b[6]+=r*s.g*k*m;b[7]+=.5*r*s.g*m*m;
                };
                add(tag[j]<0,dd[j]);
                if(dp[j]!=0)add(2,dp[j]);
            }
        }
        if(pass)break;
        for(int j=0;j<len;++j){
            if(!(base[j]>0||negative[j]>0))continue;
            double trans=exp(-tau[j]),vis=1.-trans;
            if(tag[j]>0){
                double scale=-trans/(vis+1.e-4);
                dd[j]=base[j]*scale;
                if(vis<.98)dp[j]=edge[j]*scale;
                objective-=base[j]*log(vis+1.e-4);
            }else if(tag[j]==0){
                objective+=base[j]*tau[j];dd[j]=base[j];
            }else{
                double allow=tag[j]==-4?.5:(tag[j]==-3?.2:0.);
                if(vis>allow){
                    objective+=negative[j]*log((1.001-allow)/(trans+.001));
                    dd[j]=negative[j]*trans/(trans+.001);
                }
            }
        }
    }
    return objective;
}
