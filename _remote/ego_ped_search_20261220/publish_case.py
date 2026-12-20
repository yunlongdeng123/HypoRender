"""Collect the paired 692 decision slice plus compact, separate test evidence on Youyun."""
import json,hashlib
from pathlib import Path
from evaluate import safe_dump

def load(file):return json.loads(Path(file).read_bytes())
def main():
    release=Path("report")
    release.mkdir(exist_ok=True)
    d=load('t692/case.json')
    a=load('t692/validation.json')
    b=load('t692/after_stop.json')
    counts=load('screened.json')
    assert len(counts)==12 and [q['number'] for q in counts if q['first_pedestrian_hits']]==[766,692]
    assert a['actor']==d['actor']==b['target'] and len(d['frames'])==a['visibility']['n']==35
    assert not a['visibility']['max_vehicle_overlap'] and not a['visibility']['max_person_overlap']
    assert all(x['target_min_m']>=0 for x in a['contact'].values())
    assert d['hit_raw']==96 and abs(d['hit_s']-2.555)<.002
    assert [t['hit_after_stop_s'] for t in b['trials'][:4]]==[None,None,1.79,None]
    assert all(not t['ego_other_contacts'] and t['ped_other_gap_m']>.2 for t in b['trials'])
    d['stop']=b
    d['notes']=[
        '从 WaymoQA 的 762 段训练记录中选出 12 段，复核原始传感器标签。在 692 和 766 中，自车从部分时刻保持原速行驶，最先接触的是行人。692 是直行单人过街，766 涉及转弯和两人并行。',
        '692 共 198 个实测时刻。raw070–104 的 35 帧均有同一行人的正前视标注和激光雷达关联。框高 246–503 像素，每帧至少 250 个框内激光点，行人框与标注车辆框重叠面积均为零。',
        '初速取前 5 个时间间隔的平均速度。沿实测路线推演，每 10 毫秒及每个实测时刻核对有向框和高度，首次相交按 1 毫秒复核。初速上下浮动 10% 仍会相交。实测后续路线只供离线复核。',
        '下游用同一停车起点、周车与导航指令，对比两种过街时机。给 UniAD 的观测只来自自车相机和自车状态。另行记录行人首次识别、制动时刻、最小间距与通过时间。']
    d['sources']=[dict(label=k,url=v) for k,v in [
        ('Waymo Perception','https://waymo.com/intl/en-ca/open/data/perception/'),
        ('WaymoQA','https://github.com/heesangh/D3VL-and-WaymoQA'),
        ('NavHumans · 可避性','https://arxiv.org/html/2612.24126v1'),
        ('ControlPed · 行人运动与多视角','https://arxiv.org/abs/2610.06171'),
        ('HUGSIM · 闭环','https://xdimlab.github.io/HUGSIM/'),
        ('UniAD · 自车规划','https://github.com/OpenDriveLab/UniAD')]]
    safe_dump(release/'case.json',d)
    for src,dst in [('t692/validation.json','geometry'),('t692/after_stop.json','after_stop'),('t692/rejected_long_delay.json','rejected_long_delay'),
        ('t766/validation.json','alternate766'),('screened.json','screened'),('storage/result.json','storage'),('front/media.json','frames_sha256')]:
        safe_dump(release/(dst+'.json'),load(src))
    for name,expected in load('front/media.json').items():
        assert hashlib.sha256((Path('front')/name).read_bytes()).hexdigest()==expected
    print('READY',d['scene'],d['hit_s'],d['gaps'])
if __name__=='__main__':main()
