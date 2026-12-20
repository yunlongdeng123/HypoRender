"""Exercise the official ST-P3 transforms with static rays and exaggerated future motion."""
from types import SimpleNamespace
from net import D, STP3, torch, np, json, sha, rss, load_model
from views import inputs,source,flat
from stp3.utils.geometry import cumulative_warp_features,cumulative_warp_features_reverse

def apply(T,x):
    return x@T[:3,:3].T+T[:3,3]

def main():
    torch.set_num_threads(1)
    rows,rear=source()
    model,_=load_model()
    # One optical ray in each of the three real cameras. Use the official method
    # without constructing an entire feature volume or changing its weights.
    probe=SimpleNamespace(frustum=torch.tensor([[[[240.,112.,12.]]]]))
    out=[]
    with torch.inference_mode():
        for raw in [45,60,75,95]:
            (img,k,e,motion),digest=inputs(rows,rear,'actual',raw,3,model.cfg,'cpu')
            geom=STP3.get_geometry(probe,k[0],e[0])
            assert geom.shape==(3,3,1,1,1,3)
            largest=0.
            for j in range(3):
                row=rows[raw//5-2+j]
                for i,name in enumerate(('front_left','front','front_right')):
                    rig=row['rig'][name]
                    # Invert independent crop/resize from output pixel to source.
                    uv=np.array([240.,112.+46])/.3
                    uv=(uv+.5)/np.array([1600/480,900/320])-.5
                    expected_cam=np.linalg.solve(rig['K'],np.r_[uv,1.])*12
                    expected=apply(np.linalg.inv(flat(row)),apply(np.array(rig['T_map_camera']),expected_cam))
                    largest=max(largest,float(np.linalg.norm(expected-geom[j,i,0,0,0].numpy())))
            assert largest<1e-4
            # A fixed world point represented at t-2, t-1 and t in a stationary world.
            # High-contrast per-time one-hot channels reveal which frame was moved.
            xyz=np.array([[12.25,-.25,1.],[25.25,4.75,1.],[25.25,-4.75,1.]])
            world=apply(flat(rows[raw//5]),xyz)
            history=np.stack([apply(np.linalg.inv(flat(r)),world) for r in rows[raw//5-2:raw//5+1]])
            g=torch.tensor(history,dtype=torch.float32).reshape(1,3,3,1,1,1,3)
            x=torch.eye(9).reshape(1,3,3,1,1,1,9)
            def project(flow):
                return model.projection_to_birds_eye_view(x,g.clone(),flow)
            bev=project(motion)
            counter=motion.clone()
            counter[0,-1,:3]=torch.tensor([25.,-18.,2.])
            assert torch.equal(bev,project(counter))
            expected=torch.tensor(np.floor((xyz[:,:2]+50)/.5),dtype=torch.long)
            for j in range(9):
                hit=torch.nonzero(bev[0,2,j])
                assert hit.shape==(1,2) and torch.equal(hit[0],expected[j%3])
                assert bev[0,2,j,hit[0,0],hit[0,1]].item()==model.discount**(2-j//3)
            # Mirrors trainer.py prepare_future_labels, including past[:, :-1].
            labels=torch.zeros(1,9,1,200,200)
            labels[0,:,0,124,99]=torch.arange(1.,10.)
            flow=torch.zeros(1,9,6)
            flow[:,:3]=counter
            past=cumulative_warp_features(labels[:,:3],flow[:,:3],mode='nearest',spatial_extent=(50,50))
            future=cumulative_warp_features_reverse(labels[:,2:],flow[:,2:],mode='nearest',spatial_extent=(50,50))
            joined=torch.cat([past[:,:-1],future],dim=1)
            assert torch.equal(joined[:,2],labels[:,2])
            out.append(dict(raw=raw,input=digest,max_ray_error_m=largest,static_points_checked=9,
                            last_input_flow_changed_m=[25,-18,2],bev_identical=True,current_label_identical=True))
    rec=dict(code=sha(D/'validate_warp.py'),official={p:sha(D/'official/stp3'/p) for p in
             ['models/stp3.py','utils/geometry.py','trainer.py','datas/NuscenesData.py']},
             peak_MiB=rss(),steps=out)
    (D/'warp_check.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(rec)

if __name__=='__main__':
    main()
