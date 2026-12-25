from anchor import *
import subprocess,shutil,fcntl
def idle():
    for tool in ['atq','crontab']:
        if shutil.which(tool):
            p=subprocess.run([tool]+(['-l'] if tool=='crontab' else []),text=True,capture_output=True)
            assert not [s for s in p.stdout.splitlines() if s.strip() and not s.lstrip().startswith('#')]
    own=set()
    pid=os.getpid()
    while pid>1:
        own.add(pid);pid=int(Path(f'/proc/{pid}/stat').read_text().split(') ')[1].split()[1])
    others=[]
    for d in Path('/proc').glob('[0-9]*'):
        if int(d.name) in own:continue
        try:
            cmd=(d/'comm').read_text().strip()
            stat=(d/'stat').read_text().split(') ')[1].split()
        except FileNotFoundError:continue
        if cmd in ('tini','sshd','supervisord','jupyter-lab','filebrowser') or stat[0]=='Z':continue
        if cmd in ('sleep','bash') and int(stat[1])<100 and int(d.name)<110:continue
        others.append([d.name,cmd])
    assert not others,others
    if Path('/dev/nvidia0').exists():
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    else:assert sys.argv[1]=='cpu'
    with (W/'scene065_cut_20261219/fullq/.gpu_slot.lock').open('rb') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return others
def check(tag):
    for f in HERE.glob('*.py'):compile(f.read_text(),str(f),'exec')
    if tag=='cpu':
        assert not Path('/dev/nvidia0').exists()
        a=read(REC/'pre.json')
        for path,d in a['inputs'].items():assert sha(path)==d,path
        for key,row in a['views'].items():assert sha(H/'pre'/(key+'.npz'))==row['sha']
        pin()
    elif tag!='idle':
        p=H/tag
        a=read(p/'complete.json')
        assert a['inputs']==sha(REC/'pre.json') and a['source']==sha(HERE/'probe.py') and a['updates']==0 and a['checkpoint']==PIN
        assert a['hardware']['boot']==boot()
        assert subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total','--format=csv,noheader'],text=True).strip()==a['hardware']['gpu']
        assert set(a['views'])=={f'{i:03}_{k}' for i,k in pairs(a['stage'])}
        for key,row in a['views'].items():
            assert sha(p/(key+'.npz'))==row['sha'] and row['delete_a3_max']==0
        save(REC/(tag+'.json'),a)
    others=idle()
    os.sync()
    print('OK',boot(),tag,others)
if __name__=='__main__':check(sys.argv[1])
