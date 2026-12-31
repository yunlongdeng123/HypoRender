// CPU front-to-back projection of one rigid node. Keep exact fractional color bases.
// A latent Gaussian coordinate conditional on screen position defines two half-spaces.
// Their weights sum exactly to the original primitive's opacity contribution.
#include <algorithm>
#include <cmath>
#include <vector>
#include <numeric>
extern "C" long splat(int n,int w,int h,int npix,const int *pixel,const float *cloud,
                      float *trans,float *replay,int *row,int *ids,float *weights,float *contrast,long slots) {
    std::vector<int> order(n);
    std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return cloud[15*a+2]<cloud[15*b+2];});
    std::fill(trans,trans+npix,1.f);
    std::fill(replay,replay+3*npix,0.f);
    long count=0;
    for(int i:order) {
        const float *r=cloud+15*i;
        if(r[2]<=.2f || r[3]<1.f/255.f)continue;
        float u=r[0],v=r[1],xlim=3.4f*std::sqrt(r[4]),ylim=3.4f*std::sqrt(r[5]);
        int x0=std::max(0,(int)std::floor(u-xlim)),y0=std::max(0,(int)std::floor(v-ylim));
        int x1=std::min(w-1,(int)std::ceil(u+xlim)),y1=std::min(h-1,(int)std::ceil(v+ylim));
        for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x) {
            int j=pixel[y*w+x];
            if(j<0 || trans[j]<1.e-4f)continue;
            float dx=x-u,dy=y-v;
            float alpha=std::min(.99f,r[3]*std::exp(-.5f*(r[6]*dx*dx+2*r[7]*dx*dy+r[8]*dy*dy)));
            if(alpha<1.f/255.f)continue;
            float val=trans[j]*alpha;
            if(trans[j]-val<1.e-4f){trans[j]=0;continue;}
            trans[j]-=val;
            for(int k=0;k<3;k++)replay[3*j+k]+=val*r[11+k];
            if(val<1.e-3f)continue;
            if(count<slots){
                row[count]=j;ids[count]=i;weights[count]=val;
                contrast[count]=val*std::erf(dx*r[9]+dy*r[10]);
            }
            ++count;
        }
    }
    return count;
}
