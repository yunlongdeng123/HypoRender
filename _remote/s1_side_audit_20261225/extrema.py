from panel import *
def main():
    data=read(D/'quality.json')
    assert sha(D/'quality.json')==S['files']['quality.json']
    right=[r for r in data if r['camera']==g.CAM[3]]
    delta=np.array([r['psnr'][1]-r['psnr'][0] for r in right])
    lo,hi=delta.argmin(),delta.argmax()
    selected=[right[j] for j in [lo,hi]]
    images=[]
    for r in selected:
        i=r['raw'];c=g.CAM[3];name=f'{i:03d}_{c}.png'
        images.append(np.hstack([png(g.V[i,c]['image']),png(PAIRED.parent/'archive5'/name),png(D.parent/'job/holdout/pred'/name)]))
    p=Y/'road_figures/extrema.png'
    Image.fromarray(np.vstack(images)).save(p)
    out=dict(rows=selected,without_best=float(np.delete(delta,hi).mean()),without_extremes=float(np.delete(delta,[lo,hi]).mean()),median=float(np.median(delta)),sha256=sha(p))
    save(HERE/'records/extrema.json',out)
    print(out)
if __name__=='__main__':main()
