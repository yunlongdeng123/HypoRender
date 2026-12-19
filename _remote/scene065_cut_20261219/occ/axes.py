"""Cross-check frame, script footprint and threshold sensitivity. No model launch."""
from pathlib import Path
import ast,gzip,json,sys
import numpy as np, cv2
O=Path(__file__).resolve().parent
J=O.parent
sys.path.insert(0,str(J))
from world import Scene,TRACK,JOB,read,h,write

def load_z():
    sub='data/physics/map_tracks.json.gz'
    root=JOB/'hugsim_alignment_20261206'
    path=root/sub if (root/sub).exists() else root/'restore_assets'/sub
    assert h(path.read_bytes())==TRACK
    frames=json.loads(gzip.decompress(path.read_bytes()))['frames']
    z=[]
    for f in frames:
        b,=[box for box in f['boxes'] if box['track_id']=='YvA59bBZRRmPjWGrqz0zGg']
        z.append(float(b['xyz'][2]+f['map_offset'][2]-.5*b['dimensions'][2]))
    return z

def main():
    sc=Scene()
    z=load_z()
    src=ast.parse((J/'uniad/serve.py').read_text())
    node,=[n for n in src.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='L2E']
    l2e=np.array(ast.literal_eval(node.value.args[0]))
    assert np.array_equal(l2e[:3,:3]@[1.,0.,0.],[0.,-1.,0.])
    assert np.array_equal(l2e[:3,:3]@[0.,1.,0.],[1.,0.,0.])
    grid=np.arange(200)*.5-49.75
    points=np.stack(np.meshgrid(grid,grid),-1)
    overlay=read(O/'overlay.json')
    err_uv=[];xy_err=[];all_cases={}
    for key,steps in overlay.items():
        stats={}
        for tick,sample in steps.items():
            i=int(tick)
            p=read(J/'work'/key/'L1'/f'raw{i:03}'/'sensor.json')
            e=sc.rear(i,p['actors']['ego'])
            l2g=e@l2e
            with np.load(O/(key+f'_{i:03}.npz')) as saved:mask=saved['mask']
            saved=[]
            for t in range(5):
                j=i+5*t
                a=sc.cut[j]
                length,width=sc.dims[j]['a17'][:2]
                fx=np.array([np.cos(a[2]),np.sin(a[2])])*length*.5
                ly=np.array([-np.sin(a[2]),np.cos(a[2])])*width*.5
                xy=np.array([fx+ly,fx-ly,-fx-ly,-fx+ly])+a[:2]
                xyz1=np.c_[xy,np.full(4,z[j]),np.ones(4)].T
                local=np.linalg.solve(l2g,xyz1)
                if t==0:
                    for lens in p['views'].values():
                        g2c=np.linalg.inv(lens['T_map_camera'])
                        k=np.array(lens['K'])
                        direct=k@(g2c@xyz1)[:3]
                        via=k@(g2c@l2g@local)[:3]
                        front=direct[2]>.5
                        if front.any():
                            err_uv.append(abs((direct[:2]/direct[2]-via[:2]/via[2])[:,front]).max())
                hull=local[:2].T
                if t<2:
                    xy_err.append(np.linalg.norm(hull-sample['frames'][t]['a17'],axis=1).max())
                # Independent 3D bottom corners using the label rasterizer convention.
                idx=np.rint((hull+50.)/.5).astype(np.int32)
                poly=np.zeros((200,200),np.uint8)
                cv2.fillPoly(poly,[idx],1)
                # Recheck exact cell center inclusion without rounding the polygon.
                basis=np.array([hull[0]-hull[3],hull[0]-hull[1]])
                inside=(abs((points-hull.mean(0))@np.linalg.inv(basis))<=.5).all(2)
                saved.append([int(mask[t][inside].sum()),int(inside.sum()),int((poly*mask[t]).sum()),int(poly.sum())])
            stats[tick]=saved
            if i>=60:print(key,i,saved)
        all_cases[key]=stats
    result=dict(axis='virtual LiDAR x right y forward',L2E=l2e.tolist(),reprojection_px=float(max(err_uv)),
      maximum_planar_vs_bottom_corner_m=float(max(xy_err)),sensitivity='Use logged bottom z for the translated scripted a17, retaining yaw edits.',
      columns=['centers_hit','centers_total','fillPoly_hit','fillPoly_total'],rows=all_cases)
    print(result['maximum_planar_vs_bottom_corner_m'],result['reprojection_px'])
    assert result['reprojection_px']<1e-5 and result['maximum_planar_vs_bottom_corner_m']<.15
    write(O/'axes.json',result)
if __name__=='__main__':main()
