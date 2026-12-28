"""Run from this directory in drivingeditor Python. Writes only compressed metrics in memory, JSON summaries on disk."""
from audit import *
def run():
    h,t=logs();cache=loadcache();check={};stats=[]
    train=[i for i in range(199) if i%5!=4]
    focus=sorted(set(sum(sets.values(),[])))
    for j,i in enumerate(focus+[i for i in train if i not in focus],1):
        stats.extend(sample(i,cache,h,check))
        if j%20==0:print('completed',j,'training frames',flush=True)
        if j==len(focus):
            from summarize import report
            report(h,t,check,stats,partial=True)
    from summarize import report
    report(h,t,check,stats,partial=False)
if __name__=='__main__':run()

