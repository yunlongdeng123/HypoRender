"""绘制完整序列的四个分维度指标；不连接缺帧窗口和认可锚点。"""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

def build():
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc');plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':11})
    plt.style.use('dark_background')
    road=read(LOCAL/'metrics/road_pairs.json');actor=read(LOCAL/'metrics/actor_pairs.json');texture=read(LOCAL/'texture_metrics/pairs.json')
    datasets=[([r for r in road if r['stage']=='joint' and not r['anchor_boundary']],'chroma_mae','道路色度差（8位灰阶）'),
        ([r for r in texture if r['stage']=='joint'],'highpass_RGB_mae','道路高频RGB差（8位灰阶）'),
        ([r for r in actor if r['status']=='measured' and not r['anchor_boundary']],'lower_half_alpha128_iou','车辆下半轮廓IoU（代理）'),
        ([r for r in actor if r['status']=='measured' and not r['anchor_boundary']],'premul_rgb_mae','车辆RGB差（预乘α，灰阶）')]
    fig,axes=plt.subplots(4,1,figsize=(13,10),sharex=True,layout='constrained');fig.set_facecolor('#0c111b');counts={}
    for ax,(rows,key,title) in zip(axes,datasets):
        ax.set_facecolor('#101a28')
        for group,color,label in [('C','#5bbdff','固定外观参考C'),('N','#c4cbd5','原生S1')]:
            selected=[r for r in rows if r['group']==group and r.get(key) is not None];counts[key+'_'+group]=len(selected)
            for i,window in enumerate(['opening','removal']):
                points=sorted([r for r in selected if r['window']==window],key=lambda r:r['current'])
                ax.plot([r['current'] for r in points],[r[key] for r in points],color=color,lw=1.25,marker='.',ms=3,label=label if i==0 else None)
        ax.axvline(56.5,color='#f0b660',ls='--',lw=1);ax.grid(alpha=.13);ax.set_ylabel(title);ax.legend(loc='upper left',bbox_to_anchor=(1.005,1),borderaxespad=0,ncol=1,fontsize=10)
        if key=='lower_half_alpha128_iou':ax.set_ylim(0,1.05)
    axes[0].set_title('固定外观参考C与原生S1：同域时序指标 · 虚线为输入路线边界')
    axes[-1].set_xlabel('当前帧编号 raw');axes[-1].set_xlim(0,119)
    target=LOCAL/'analysis/temporal_traces.png';fig.savefig(target,dpi=150,facecolor=fig.get_facecolor());plt.close(fig)
    write(LOCAL/'analysis/temporal_plot_provenance.json',dict(sources=['metrics/road_pairs.json','texture_metrics/pairs.json','metrics/actor_pairs.json'],pair_counts=counts,anchor119_excluded=True,cross_gap_lines=0,new_model_calls=0))
    print('temporal plot saved',counts)

if __name__=='__main__':build()
