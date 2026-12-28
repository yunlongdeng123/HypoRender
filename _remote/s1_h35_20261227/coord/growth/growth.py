"""Join UID survival, native/SGCM calendars, early training-only screens and withheld-ray labels."""
from evidence import *
hires=Q/'s1_d_hires_20261227'
fine=W/hires.name/'15k/job/formal_SH'
logs=[R.parent/'job/formal_R',R.parent/'job/formal_SH',W/'s1_d_scale_20261227/10k/job/formal_SH',fine]
readlines=lambda p:[json.loads(s) for s in p.read_text().splitlines()]
pct=lambda x:np.quantile(x,[.1,.5,.9]).round(6).tolist() if len(x) else None
def source_check():
    g=R/'engine/scene/gaussian_model.py'
    h=R/'engine/scene/hybrid_sgcm_helpers.py'
    p=R/'engine/scene/paper_sgcm.py'
    m=R/'base_code/train_pair.py';c=R/'base_code/confidence.py'
    e=R/'base_code/editable_models.py';r=R/'code/train.py';u=R/'code/models.py'
    files=[g,h,p,m,c,e,r,u,hires/'extend.py',hires/'dual.py',R/'config_C.json',R/'inputs/transform_matrix.txt']
    for path in logs:files.extend([path/'sgcm.jsonl',path/'steps.jsonl'])
    files.extend([A/'probes.py',A/'evidence.py',A/'growth.py',A/'probes.json',A/'evidence.json',B/'plan.json'])
    text=g.read_text()
    assert 'self.no_time_split=True' in e.read_text() and 'self.t_grad=False' in e.read_text()
    assert 'decay_factor = N * 0.8' in text and 'N=2, time_split=False' in text
    assert 'self.max_radii2D = torch.zeros' in text[text.index('def densification_postfix'):text.index('def densify_and_split')]
    assert text.index('self.densify_and_clone(')<text.index('self.densify_and_split(')<text.index('big_points_vs = self.max_radii2D')
    assert 'self._sgcm_clone_blocked' not in text and 'mark_clone_lineages_spent' in p.read_text()
    assert 'step<until' in m.read_text() and 'step%args.opacity_reset_interval==0' in m.read_text()
    assert 'self.research_next_uid+=count' in u.read_text() and 'birth = torch.full((count,), self.abc_step' in c.read_text()
    assert 'low.grad[:ns]=direct[-2][:ns]+direct[-1][:ns]' in (hires/'dual.py').read_text()
    assert cfg['densification_interval']==cfg['sgcm_interval']==100 and cfg['sgcm_offset']==50 and cfg['percent_dense']==.01
    assert cfg['ablation_spatial'] and cfg['contract'] and cfg['densify_until_iter']==15000
    loc={'train':'code/train.py:202-223','uid':'code/models.py:19-30','sampling':'base_code/confidence.py:122-168,207-233',
        'regular':'base_code/train_pair.py:156-177','static_no_time_split':'base_code/editable_models.py:162-166',
        'stats_reset':'engine/scene/gaussian_model.py:550-580','clone_split_prune':'engine/scene/gaussian_model.py:582-739',
        'sgcm':'engine/scene/paper_sgcm.py:251-328','sgcm_guard':'engine/scene/hybrid_sgcm_helpers.py:223-269',
        'H15_RGB_grad':'s1_d_hires_20261227/dual.py:106-123'}
    return dict(locations=loc,sha={str(f):sha(f) for f in files},meters_per_model=1/fac,
        min_native_split_parent_sigma_m=cfg['percent_dense']/fac,min_native_split_newborn_sigma_m=cfg['percent_dense']/fac/1.6,
        native_static_cap=3000000-2048,opacity_prune=cfg['thresh_opa_prune'],screen_cut_px=cfg['size_threshold']//cfg['resolution_scales'][0],
        native_clone_score=cfg['densify_grad_threshold'],opacity_resets=list(range(cfg['opacity_reset_interval'],15000,cfg['opacity_reset_interval'])),
        screen_prune_read='In the ordinary non-prune-only path the clone and split appends reset max_radii2D before big_points_vs reads it, even when zero rows were appended. World-size and opacity tests are separate. Static SGCM uses direct radii at offset steps.',
        native_birth_test='Current ordinary event only. Static t_grad=False, no_time_split=True, N=2. Contract lower bound: split parent largest sigma >0.01 model units, newborn divided by 1.6. All current newborns through the final UID below this physical split floor are ordinary clones because clone append precedes split. Numerical tolerance 1e-5. Independently compare raw xyz/log-scale/quaternion/opacity to a prior live UID of same lineage. No historical clone count inferred from lineage alone.',
        config_source='Original D through step 10000 then H dual RGB. Screen gradients change after D10. Same two topology calendars.')
def fresh_check(u,l,b,x,s,q,op,step):
    newborn=(b==step)
    low=np.zeros_like(newborn);equal=low.copy()
    if not newborn.any():return low,equal
    stop=u[newborn&(np.exp(s.max(1))<cfg['percent_dense']/1.6*(1.-1.e-5))].max(initial=-1)
    low=newborn&(u<=stop)
    # No optimizer update to detached replacement parameters between append and this snapshot.
    a=np.flatnonzero(newborn)
    select=np.zeros(l.max()+1,bool);select[l[a]]=True
    prev=np.flatnonzero((b<step)&select[l])
    fields=np.c_[x,s,q,op]
    assert fields.dtype==np.float32
    match={(int(l[r]),fields[r].tobytes()) for r in a}
    same={(int(l[r]),fields[r].tobytes()) for r in prev if (int(l[r]),fields[r].tobytes()) in match}
    equal[a]=[(int(l[r]),fields[r].tobytes()) in same for r in a]
    return low,equal

def snapshot_report():
    source=source_check()
    stages={}
    signals={}
    pt,eligible,raw,groups=seeds()
    plan=np.zeros(len(pt),bool);plan[read(B/'plan.json')['ids']]=True
    terrain=read(A/'evidence.json')
    probes=read(A/'probes.json')
    assert probes['source']==sha(A/'probes.py') and terrain['algorithm']==sha(A/'evidence.py')
    sgcm=sum((readlines(folder/'sgcm.jsonl') for folder in logs),[])
    updates=sum((readlines(folder/'steps.jsonl') for folder in logs),[])
    assert [v['step'] for v in updates]==list(range(1,15001))
    assert [v['step'] for v in sgcm]==list(range(550,15000,100))
    assert all(v['static_points']<source['native_static_cap'] for v in updates)
    probe_keys=[394304,408900,149140,220120,286173,443819]
    prior=np.flatnonzero(eligible);previous=0;next_uid=len(pt)
    roots_before=prior
    s0=np.load(Z/'seeds.npz');details={}
    for k in probe_keys:
        row=dict(raw=int(raw[k]),ordinary=not bool(groups['supplement'][k]),road_core_no_pole=bool(groups['core'][k]),
            in_232=bool(plan[k]),D02_evidence=terrain['core_roots'].get(str(k)))
        if row['ordinary']:
            ix,=np.flatnonzero(s0['ids']==k)
            row.update(initial_3nn_m=float(s0['sigma'][ix]),initial_z_above_proxy_road_m=float(s0['delta'][ix]))
        details[k]=row
    counts={}
    for tag in tags:
        view=probes['tags'][tag]
        with np.load(N/(tag+'.npz')) as z:
            u,l,x,s,q,op,b,block=[z[k] for k in ('uid','lineage','xyz','sd','q','op','birth','blocked')]
            end=int(z['step']);nxt=int(z['next_uid'])
            assert sha(N/(tag+'.npz'))==view['snap']
        assert np.all(np.diff(u)>0) and np.all(np.diff(b)>=0) and u.max()<nxt
        assert np.all(eligible[l]) and np.array_equal(u<next_uid,b<=previous)
        assert np.array_equal(u==l,b==0)
        assert np.isin(b%100,[0,50]).all() and np.all(b<=end)
        assert len(u)==updates[end-1]['static_points']
        assert np.all(expit(op)>0)
        nc=np.bincount(l,minlength=len(pt));counts[tag]=nc
        cur=(b>previous)
        # Prove lineage identity for every UID shared with the preceding snapshot.
        retained=u[~cur];old_ids=np.searchsorted(prior,retained)
        assert np.array_equal(prior[old_ids],retained) and np.array_equal(roots_before[old_ids],l[~cur])
        survived=np.bincount(l[~cur],minlength=len(pt))
        oldcount=np.bincount(roots_before,minlength=len(pt))
        ns=np.bincount(l[cur],minlength=len(pt))
        bc=np.bincount(l[block],minlength=len(pt))
        assert np.all((bc==0)|(bc==nc))
        spent=(bc>0)
        sg=[v for v in sgcm if previous<v['step']<=end]
        total_sg=sum(v['cloned']+2*v['split_parents'] for v in sg)
        sg_add=int(np.sum(cur&(b%100==50)))
        n_reg=int(cur.sum())-sg_add
        spawned=nxt-next_uid
        lost=spawned-(len(u)-len(prior))
        assert lost>=0 and total_sg>=sg_add and spawned-total_sg>=n_reg
        alpha=expit(op);sigma=np.exp(s.max(1))/fac
        allfresh=b==end;low,equal=fresh_check(u,l,b,x,s,q,op,end)
        root_index=np.isin(l,probe_keys)
        row_pos=world(x[root_index]);ll=l[root_index];dz=row_pos[:,2]-pt[ll,2]
        total=sum(w for _,w in view['roots'])
        mass_prev={int(i):float(m) for i,m in view['roots']}
        def event(sel):
            return dict(count=int(allfresh[sel].sum()),uid_bound_clone=int(low[sel].sum()),same_parent_signature=int(equal[sel].sum()),
                bound_and_match=int((low[sel]&equal[sel]).sum()))
        for k in probe_keys:
            i=l==k
            row=dict(alive=int(nc[k]),alive_original=bool(np.any(u==k)),prev_surviving=int(survived[k]),prev_disappeared=int(oldcount[k]-survived[k]),
                fresh_alive=int(ns[k]),born_sgcm_alive=int(np.sum((b[i]%100)==50)),spent_sgcm_clone=bool(spent[k]),
                current_event=event(i),sigma_max_m=pct(sigma[i]),z_minus_seed_m=pct(dz[ll==k]),opacity=pct(alpha[i]),
                opacity_lt_01=int((alpha[i]<.01).sum()),rank=1+int((nc>nc[k]).sum()),ray_mass_share=mass_prev.get(k,0.)/total)
            details[k][tag]=row
        cases=view['records']
        stages[tag]=dict(step=end,active=len(u),active_sources=int((nc>0).sum()),sources_ge1000=int((nc>=1000).sum()),
            initial=previous,pre_count=len(prior),prev_uid_lost=len(prior)-len(retained),all_appended=spawned,
            removed_including_split_and_reject=lost,appended_then_missing=spawned-int(cur.sum()),
            sgcm_appends=total_sg,sgcm_clones=sum(v['cloned'] for v in sg),sgcm_split_parents=sum(v['split_parents'] for v in sg),
            sgcm_pruned=sum(v['pruned'] for v in sg),sgcm_appends_still_alive=sg_add,
            native_appends=spawned-total_sg,native_appends_still_alive=n_reg,
            current_event=event(slice(None)),sum_group_means=total,mean_near_static_alpha=total/len(cases),
            groups_gt_10pct=sum(r['mass']>.1 for r in cases),groups=len(cases),rays=sum(r['n'] for r in cases),
            worst=max(cases,key=lambda r:r['mass']),top_by_number=[[int(k),int(nc[k]),mass_prev.get(k,0.)/total] for k in np.argsort(-nc)[:10]])
        print(tag,'instant',stages[tag]['current_event'],'394304',details[target][tag]['current_event'],flush=True)
        prior=u;roots_before=l;previous=end;next_uid=nxt
    h15=counts['H15']
    d02=counts['D02']
    arrays={}
    for field in ('all','center_evidence','expanded_veto_evidence','born2000_center_evidence'):
        arr=np.zeros(len(pt),int)
        for k,v in terrain['core_roots'].items():arr[int(k)]=v[field]
        arrays[field]=arr
    risk=arrays['center_evidence']
    def evaluate(sel):
        assert not np.any(sel&~eligible)
        def later(tag):
            masses=probes['tags'][tag]['roots']
            total=sum(w for _,w in masses)
            positive=[i for i,w in masses if sel[i]]
            beyond=sum(w for i,w in masses if i!=target)
            share=sum(w for i,w in masses if sel[i])/total
            return dict(hit_roots=len(positive),active_roots=len(masses),share=share,
                share_without_394304=sum(w for i,w in masses if i!=target and sel[i])/beyond)
        return dict(roots=int(sel.sum()),active_h15=int((h15[sel]>0).sum()),h15_ge1000=int((h15[sel]>=1000).sum()),
            h15_descendants=int(h15[sel].sum()),covered_core_evidence=int(risk[sel].sum()),status={tag:later(tag) for tag in tags})
    signals={'all':evaluate(eligible),'supplement':evaluate(groups['supplement']),'core':evaluate(groups['core']),
        'plan232':evaluate(plan),'core_lift':evaluate(arrays['all']>=1),'expanded_evidence':evaluate(arrays['expanded_veto_evidence']>=1)}
    for threshold in (1,2,4,8,16):
        n=int((risk>=threshold).sum())
        signals[f'D02_training_evidence_ge{threshold}']=evaluate(risk>=threshold)
        for name,eligible0,score in [('global',eligible,d02),('core',groups['core'],d02),('lift',groups['core'],arrays['all'])]:
            top=np.argsort(-np.where(eligible0,score,-1),kind='stable')[:n]
            mask=np.zeros(len(pt),bool);mask[top]=True
            signals[f'D02_{name}_top{n}']=evaluate(mask)
    ranked=[dict(seed=int(k),support=int(risk[k]),at2k=int(d02[k]),at5k=int(counts['D05'][k]),at15k=int(h15[k]),in232=bool(plan[k]),
        h15_share=dict(probes['tags']['H15']['roots']).get(int(k),0.)/stages['H15']['sum_group_means']) for k in np.argsort(-risk,kind='stable') if risk[k]>=2]
    return dict(source=source,stages=stages,seed_order=probe_keys,seeds=details,signals=signals,
        quantile_order=[10,50,90],D02_ranked=ranked,
        protocol='Every newly allocated UID is counted once, including immediate rejection. Missing includes pruning, split parent retirement and birth rejection; no per-parent reason code. The root count is a count of surviving family members, not the number of clones. Previous UID intersection validated including lineage. D10 is shared, H14/H15 use the high-resolution objective. Probe totals sum mean near-field static attenuation over 106 nonempty held-out groups. No thresholds fitted by optimization. All group associations are retrospective, not held-out model selection.',
        caveats=['All high near-field groups in H15 lie on one vehicle, a11. The co-vis sample is narrow. Neither all lateral geometry nor generalization is measured.',
          'D02 projection is from archived Gaussians on the common physical camera canvas, not a fresh CUDA render. Only H15 a11 UID and conic mass were compared to previous nearfield ray records.',
          'Beam crossing concerns the Gaussian center. A kernel may still contribute on-road support. Sparse return matches protect poles and surfaces and make stronger criteria conservative.',
          'Saved snapshots do not identify individual deletion reasons or all parent edges; no causal estimate of adding a veto until a matched retraining.',
          'UIDs are scoped to this immutable series. New coordinates change seed order; transfer by original source row and capture time, never by numeric UID.'])
def conclusion(result):
    dec=read(A/'decompose.json')
    assert dec['control']==sha(A/'probes.json') and dec['script']==sha(A/'decompose.py')
    pr=read(A/'probes.json')['tags']
    info=read(A/'evidence.json')
    deep=dec['transitions']['H15']['all']['mean']
    d5=dec['transitions']['D05']['all']['by_packet'][key]
    h14=dec['transitions']['H14']['all']['by_packet'][key]
    assert d5['hit_fresh']==d5['hit_count'][1] and h14['hit_fresh']<h14['hit_count'][1]
    chosen=[394304,408900,149140]
    weight=sum(result['seeds'][k]['H15']['ray_mass_share'] for k in chosen)
    risk=result['signals']['D02_training_evidence_ge2']
    lines=[]
    for tag in tags:
        row=result['seeds'][394304][tag]
        d=dec['transitions'][tag]['all']['by_packet'][key] if tag!='D02' else None
        lines.append(dict(stage=tag,surviving_family=row['alive'],blocked=row['spent_sgcm_clone'],sgcm_new_alive=row['born_sgcm_alive'],
            newborns_at_snapshot=row['current_event'],a11_044_LF=next(v['mass'] for v in pr[tag]['records'] if v['name']==key),
            fresh_hits=None if d is None else d['hit_fresh'],all_hits=0 if d is None else d['hit_count'][1]))
    return dict(
      scripts={p.name:sha(p) for p in A.glob('*.py')},
      records={p.name:sha(p) for p in A.glob('*.json') if p.name!='summary.json'},
      run='CUDA_VISIBLE_DEVICES="" /root/autodl-tmp/envs/hyporender-cpu/bin/python -Bu SCRIPT.py in coord/growth. Order: probes, evidence, decompose, growth.',
      execution=dict(new_optimizer_steps=0,models_changed=False,gpu_used=False,ray_packets=106,excluded_empty=['104_FR_a7_1','104_FR_a7_3'],heldout_rays=sum(v['n'] for v in pr['H15']['records'])),
      interpretation='近场静态遮挡按原始时刻、相机对、车辆和机位分组。每组先求有效共视束的平均值，再对 106 个非空组等权。统计的是深度不超过实测车辆一半且不超过 10 米的静态中心的透射损失，不是车辆配准率或三维距离误差。',
      observations=dict(top3=chosen,top3_share=weight,seed394304=lines,
        a11_all_eight_H14_to_H15_optical_thickness={k:v[1] for k,v in deep.items()},
        D02_training_flags=risk['roots'],H15_beam_hits=risk['status']['H15']['hit_roots'],
        H15_mass_share=risk['status']['H15']['share'],H15_mass_without_394304=risk['status']['H15']['share_without_394304'],
        H15_matched_baselines={k:result['signals'][k]['status']['H15']['share'] for k in ('D02_global_top19','D02_core_top19','D02_lift_top19','plan232')},
        D02_free_center_vs_expanded={name:{k:row[k] for k in ('all','center_evidence','expanded_veto_evidence')} for name,row in info['cohorts'].items()}),
      mechanisms=[
        '普通增密在整百步按累积屏幕梯度筛选，静态无时间分裂，克隆继承原中心和尺度。补充道路几何的 SGCM 分支在偏移 50 步运行，单次克隆限制只约束这个分支。394304 各快照没有 SGCM 克隆封锁标记。特定快照新生 UID 的追加顺序与参数匹配双证据支持普通克隆，缺失父子边不能还原所有历史事件。',
        '普通增密先追加并归零 max_radii2D，后读取屏幕半径执行剪枝。该路径当前屏幕尺寸判据读到零。世界尺度及不透明度约束仍单独生效。每个成员的微小不透明度可在同一束上积累，不能据此调大全局剪枝阈值。',
        'D02 至 D05 目标观测的 103 名新命中成员均为这段新 UID。D10 至 H14 的 515 名命中成员中 505 名是这段新 UID。新增成员对遮挡有贡献，尚不能证明禁用某个克隆后训练会如何重新分配。',
        '上漂量排序已经覆盖相同权重。激光证据用于避免误伤真实表面。高风险来源中许多没有命中本组车辆射线。所有 H15 遮挡均值大于 0.10 的组集中在同一车辆 a11。'],
      proposed_only=dict(
        stage='冻结候选坐标和初始化，按新坐标重建训练证据与种子映射。共享同配置 2K 完整状态，2K 至 5K 做一项开关。原始 UID 不跨初始化复用。',
        single_control='只在普通静态 densify_and_clone 的最终候选掩码加入一个布尔开关。开时跳过有训练束空域冲突的当前中心的复制，关时原样复制。既有粒子不删除，不截断尺度，不改变分裂、SGCM、损失、学习率、采样、剪枝及补充路面。',
        scope='仅普通道路核心来源、来源明确、不含杆灯标志，同源中心相对种子上抬超过既有 0.5 米尺度。复用 evidence.py 逐时刻光束判据和中心/柱状回波否决。每次仅重新核验候选位置；新坐标重算，不对已校正坐标重复减偏移。诊断中的 19 族和 H15 光束结果不作为训练名单。',
        safety='阴性对照包含道路与杆件。放宽到完整核尺度的回波保护时 D02 普通核心路面没有通过者，中心冲突不构成删除证据。启动前核查参数和来源映射；若真实候选零触发，只能报告未检验。',
        logging='逐事件留存源行、当前父 UID、候选与接受数、克隆/分裂类别、新 UID、剪枝原因、屏幕半径重置前后和是否有有效观测。训练束用于筛选，留出共视束只评价。',
        falsification='主终点为 5K 留出车辆近场光学厚度，按上面 106 个组等权。并列 a11 八组和其余组。若确有拦截而主终点未下降，或同位置换族继续遮挡，否定对应机制。若可见路面、删车显露区域的已支持射线覆盖、深度误差或既有车辆配准/共视指标退化，则不纳入底座。保留逐组配对差异及原分母。'))
if __name__=='__main__':
    result=snapshot_report()
    save('analysis.json',result)
    save('summary.json',conclusion(result))
