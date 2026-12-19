"""Export only paired, same-pose front images consumed by the two frozen-state replays."""
from review import *

folder=ROOT/'work/diff115';out=folder/'export'
data=read(folder/'paired_replay/matched.json')
src=folder/'L1'
timeline=[]
dest=out/'paired_front.mp4'
args=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-video_size','960x320','-framerate','2','-i','-','-an','-threads','2','-c:v','libx264','-crf','13','-g','1','-movflags','+faststart','-pix_fmt','yuv420p',str(dest)]
p=subprocess.Popen(args,stdin=subprocess.PIPE)
for a,b in zip(data['arms']['off'],data['arms']['repaired']):
    i=a['raw']
    if i<60:continue
    assert a['pose_state']==b['pose_state'] and a['raw']==b['raw']
    f=src/f'raw{i:03}'
    views=[cv2.imread(str(f/x)) for x in ('front.png','recam.png','front_right.png','front_left.png')]
    for j,r in enumerate((a,b)):
        assert r['rgb']==h(b''.join(cv2.resize(views[k],(1600,900)).tobytes() for k in [j,2,3]))
    p.stdin.write(np.concatenate(views[:2],axis=1).tobytes())
    timeline.append(i)
p.stdin.close();assert p.wait()==0
v=cv2.VideoCapture(str(dest))
assert all(v.read()[0] for _ in timeline) and not v.read()[0]
write(out/'paired_front.json',dict(file=dest.name,ticks=timeline,bytes=dest.stat().st_size,sha256=h(dest.read_bytes()),count=len(timeline)))
