// CPU shape experiment. Exact optical thickness within the finite projected footprint.
// Gaussian states: raw logit, log relative scale. Projection entries use the physical 480 grid.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstring>
using namespace std;
struct Shape {double u,v,z,a,b,c,al; int l,r,t,d;};
extern "C" double run(int n,int w,int h,const float *proj,const double *param,const float *target,
                      const float *weight,const float *depth,double *grad,double *buff){
    const int size=w*h;
    double *tau=buff,*front=buff+size,*dd=buff+2*size;
    // A diluted auxiliary pass keeps highly opaque stacks differentiable.
    const double dilute=16.;
    fill(buff,buff+3*size,0.);
    vector<Shape> shapes(n);
    for(int i=0;i<n;i++){
        const float *p=proj+6*i; Shape &s=shapes[i]; s.l=1;s.r=0;
        if(p[2]<=.2)continue;
        double g=exp(2*param[2*i+1]);
        double a=p[3]*g+.3,b=p[4]*g,c=p[5]*g+.3,det=a*c-b*b;
        if(!(det>0.))continue;
        s.u=p[0];s.v=p[1];s.z=p[2];s.a=c/det;s.b=-b/det;s.c=a/det;
        s.al=1./(1.+exp(-param[2*i]));
        double rx=3.6*sqrt(a),ry=3.6*sqrt(c);
        s.l=max(0,(int)ceil(s.u-rx));s.r=min(w-1,(int)floor(s.u+rx));
        s.t=max(0,(int)ceil(s.v-ry));s.d=min(h-1,(int)floor(s.v+ry));
    }
    double loss=0;
    for(int pass=0;pass<(grad?2:1);pass++){
        for(int i=0;i<n;i++){
            const Shape &s=shapes[i];
            if(s.l>s.r)continue;
            double ga=0,gs=0;
            for(int y=s.t;y<=s.d;y++)for(int x=s.l;x<=s.r;x++){
                int j=y*w+x;
                if(grad && weight[j]==0)continue;
                bool at_front=s.z<(grad?depth[j]:depth[j]-.25-.015*depth[j]);
                if(pass && (dd[j]==0 || ((target[j]==-1||target[j]==-11)&&!at_front)))continue;
                double dx=x-s.u,dy=y-s.v, k=s.a*dx+s.b*dy,m=s.b*dx+s.c*dy;
                double q=k*dx+m*dy;
                if(q>12.96)continue;
                double val=s.al*exp(-.5*q);
                bool thin=grad && target[j]<-10;
                if(thin){
                    if(!pass)tau[j]-=log1p(-val);
                    val/=dilute;
                }
                if(!pass){
                    double a=-log1p(-val);
                    if(!thin)tau[j]+=a;
                    if(at_front || (thin && target[j]!=-11))front[j]+=a;
                }else{
                    double der=dd[j]*val/(1.-val);
                    ga+=der*(1.-s.al);
                    gs+=der*(q-.3*(k*k+m*m));
                }
            }
            if(pass){grad[2*i]+=ga;grad[2*i+1]+=gs;}
        }
        if(pass==0 && grad){
            for(int j=0;j<size;j++)if(weight[j]>0){
                double a=weight[j],t=target[j];
                if(t>0){
                    double vis=1.-exp(-tau[j]);
                    if(t==3 && vis>=.98)continue;
                    loss-=a*log(vis+1.e-4);dd[j]=-a*(1.-vis)/(vis+1.e-4);
                    if(t==2 && vis<.98){
                        loss+=3*a*log(.9801/(vis+1.e-4));
                        dd[j]*=4;
                    }
                }else{
                    double z=(t==-1||t<-10)?front[j]:tau[j];
                    if(t<0){
                        double trans=exp(-z);
                        if(t<-10){
                            double allowed=(t==-14?.5:(t==-13?.2:0.));
                            if(allowed==0. || 1.-exp(-tau[j])>allowed){
                                loss+=a*dilute*log(1.001/(trans+.001));
                                dd[j]=a*dilute*trans/(trans+.001);
                            }
                            continue;
                        }
                        double allowed=(t==-4?.5:(t==-3?.2:0.));
                        if(1.-trans>allowed){
                            loss+=a*log((1.001-allowed)/(trans+.001));dd[j]=a*trans/(trans+.001);
                        }
                    }else{loss+=a*z;dd[j]=a;}
                }
            }
        }
    }
    return loss;
}
