// Simultaneously accumulate ALL overlapping target layers before a depth bound.
// The matrix is transient, with one row per active camera ray.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
struct Entry {int ray,id;float alpha;};
static vector<Entry> entries;
static vector<double> initial,weight,bound;
extern "C" void reset(){
    vector<Entry>().swap(entries);
    initial.clear(); weight.clear(); bound.clear();
}
extern "C" long long observation(int n,const float *proj,const float *type,const float *importance,
                                const float *stop,int off){
    const int w=480,h=320;
    if(entries.empty() && n>3) entries.reserve(180000001);
    vector<int> map(w*h,-1);
    for(int i=0;i<n;++i){
        const float *p=proj+i*10;
        if(p[9]<0)continue;
        int l=max(0,(int)floor((p[0]-3.4f*p[4])/2)),r=min(w-1,(int)ceil((p[0]+3.4f*p[4])/2));
        int u=max(0,(int)floor((p[1]-3.4f*p[5])/2)),d=min(h-1,(int)ceil((p[1]+3.4f*p[5])/2));
        for(int y=u;y<=d;y++)for(int x=l;x<=r;x++){
            int j=y*w+x;
            if(importance[j]<=0||p[2]>=stop[j])continue;
            // Interleave one native pixel per 2x2 source cell across frames.
            float dx=2*x+(off%2)-p[0],dy=2*y+((off/2)%2)-p[1];
            float a=min(.99f,p[3]*expf(-.5f*(p[6]*dx*dx+2*p[7]*dx*dy+p[8]*dy*dy)));
            if(a<1.f/255.f)continue;
            int &q=map[j];
            if(q<0){
                q=(int)weight.size();
                weight.push_back(importance[j]);bound.push_back(type[j]);initial.push_back(0.);
            }
            initial[q]-=log1p(-double(a));
            entries.push_back({q,(int)p[9],a});
            if(entries.size()>180000000)return -1;
        }
    }
    return entries.size();
}
extern "C" int optimize(int n,int steps,double *retain,double *record){
    const int m=weight.size();
    vector<double> sum(m),grad(n),scale(n,1e-6),energy(n),velocity(n);
    vector<double> floor=bound;
    for(int j=0;j<m;j++)if(bound[j]<0)floor[j]=min(-bound[j],initial[j]);
    for(auto e:entries)scale[e.id]+=weight[e.ray]*e.alpha;
    for(int it=0;it<=steps;it++){
        fill(sum.begin(),sum.end(),0.);
        for(auto e:entries)sum[e.ray]-=log1p(-retain[e.id]*e.alpha);
        double loss=0,body=0,free=0;
        for(int j=0;j<m;j++){
            double residual=sum[j]-floor[j];
            residual=bound[j]<0?min(0.,residual):max(0.,residual);
            double r=abs(residual);
            loss+=weight[j]*(r>.5?r-.25:r*r);
            (bound[j]<0?body:free)+=weight[j]*r;
            sum[j]=weight[j]*max(-1.,min(1.,2*residual));
        }
        fill(grad.begin(),grad.end(),0.);
        for(auto e:entries)grad[e.id]+=sum[e.ray]*e.alpha/(1.-retain[e.id]*e.alpha);
        for(int i=0;i<n;i++){
            loss+=.001*scale[i]*(1.-retain[i])*(1.-retain[i]);
            if(it==steps)continue;
            double g=grad[i]/scale[i]+.002*(retain[i]-1.);
            // Bounded, diagonally preconditioned step. No changes to the source weights.
            energy[i]=.9*energy[i]+.1*g*g;
            velocity[i]=.6*velocity[i]+.4*g;
            double lr=.10*(1.-double(it)/steps);
            retain[i]=clamp(retain[i]-lr*clamp(velocity[i]/(sqrt(energy[i])+.0001),-1.,1.),0.,1.);
        }
        record[3*it]=loss;record[3*it+1]=body;record[3*it+2]=free;
    }
    return m;
}
