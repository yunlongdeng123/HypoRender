"""Pre-push check for the lightweight v91 branch. No network or ref writes."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys

LEGACY = "refs/heads/research/worldsim-v9-layered-diffusion-editing"
REF = "refs/heads/research/worldsim-v91-controllable-scene-editing"
LIMIT = 300_000_000
TEXT = set(("py sh h cu ps1 bat hpp inl cc cpp c patch diff toml ini cfg yaml yml cmake mjs "
            "css tex cls sty bst bib lock md txt rst js cjs html csv json jsonl tsv mmd ts tsx "
            "rs go rb lua xml ipynb proto sql kt").split())
NAMES = {"CMakeLists.txt", ".gitignore", ".gitattributes", "LICENSE", "Makefile", "NOTICE", "Dockerfile"}
PHOTO = ("docs/v9/latest_assets/", "docs/v9/review_samples/")
FORMATS = {"png":"PNG","jpeg":"JPEG","jpg":"JPEG","webp":"WEBP"}
def need(ok,msg):
    if not ok:
        raise ValueError(msg)

def git(*argv, data=None):
    return subprocess.check_output(["git",*argv],input=data,env=dict(os.environ,GIT_NO_LAZY_FETCH="1",
                                   GIT_NO_REPLACE_OBJECTS="1",GIT_TERMINAL_PROMPT="0"))

def still(data, ext):
    from PIL import Image
    with Image.open(BytesIO(data)) as im:
        need(im.format==FORMATS[ext] and getattr(im, "n_frames", 1)==1,
             "Require a single still image in its declared format")
        im.verify()
    with Image.open(BytesIO(data)) as im:
        im.load()
    if ext=="png":
        need(data.endswith(b"\x00\x00\x00\x00IEND\xaeB\x60\x82"), "Trailing PNG data")
    elif ext in ("jpg","jpeg"):
        need(data.endswith(b"\xff\xd9"), "Trailing JPEG data")
    else:
        need(int.from_bytes(data[4:8], "little")+8==len(data), "Trailing WebP data")

def update_tips(lines, dedicated):
    tips=[]
    for line in lines:
        local,sha,remote,old=line.split()
        need(remote!=LEGACY,"v9 is archived. Publish only to "+REF)
        if remote!=REF:
            need(not dedicated, "Wrong destination for the editing project: "+remote)
            continue
        need(re.fullmatch("[0-9a-f]{40}",sha) and sha.strip("0"), "Cannot delete v91 or use a missing tip")
        need(re.fullmatch("[0-9a-f]{40}",old), "Invalid old tip")
        need(git("cat-file","-t",sha).strip()==b"commit", "Direct commit required")
        if old.strip("0"):
            git("merge-base","--is-ancestor",old,sha)
        tips.append(sha)
    return tips

def check(tip):
    head=git("rev-parse","--verify","--end-of-options",tip+"^{commit}").decode().strip()
    frontier=[head]
    commits=set()
    sizes={}
    pics={}
    text_blobs={}
    count=peak=tree_bytes=0
    while frontier:
        commit=frontier.pop()
        if commit in commits:
            continue
        commits.add(commit)
        desc=git("cat-file","commit",commit)
        for line in desc.split(b"\n\n",1)[0].splitlines():
            if line.startswith(b"parent "):
                frontier.append(line[7:].decode())
        objects={commit,desc.splitlines()[0].split()[1].decode()}
        files=[]
        for entry in git("ls-tree","-r","-t","-z",commit).split(b"\0"):
            if not entry:
                continue
            keys,name=entry.split(b"\t",1)
            mode,kind,oid=keys.decode().split()
            objects.add(oid)
            if kind=="tree":
                continue
            path=name.decode()
            need(kind=="blob" and mode in ("100644","100755"),"No submodules or symlinks: "+path)
            ext=Path(path).suffix.lower().lstrip(".")
            if ext in FORMATS:
                need(path.startswith(PHOTO),"Bulk images do not belong in v9: "+path)
                need(pics.setdefault(oid,ext)==ext,"Inconsistent picture extension: "+path)
            else:
                need(ext in TEXT or Path(path).name in NAMES,"Not a lightweight publication type: "+path)
                text_blobs[oid]=path
            files.append((path,oid))
        missing=objects-set(sizes)
        if missing:
            reply=git("cat-file","--batch-check=%(objectname) %(objectsize)",
                      data=("\n".join(sorted(missing))+"\n").encode())
            for row in reply.decode().splitlines():
                oid,n=row.split()
                need(n.isdecimal(),"Unverified object "+oid)
                sizes[oid]=int(n)
        need(objects<=sizes.keys(),"Incomplete object inventory")
        for path,oid in files:
            need(sizes[oid] <= (600_000 if oid in pics else 3_000_000),"Oversized item: "+path)
        need(len(pics)<=12 and sum(sizes[x] for x in pics)<=4_000_000,"Reduce illustrative samples")
        snapshot=sum(sizes[o] for p,o in files)
        peak=max(snapshot,peak)
        if commit==head:
            tree_bytes,count=snapshot,len(files)
        need(peak<=LIMIT and sum(sizes.values())<=LIMIT,"v91 exceeds 300,000,000 bytes")
    for oid,ext in pics.items():
        still(git("cat-file","blob",oid),ext)
    # Check all historical versions, including deleted files and renamed payloads.
    batch=git("cat-file","--batch",data=("\n".join(sorted(text_blobs))+"\n").encode()) if text_blobs else b""
    start=0
    for oid in sorted(text_blobs):
        pos=batch.index(b"\n",start)
        need(batch[start:pos].split()==[oid.encode(),b"blob",str(sizes[oid]).encode()],"Missing text")
        data=batch[pos+1:pos+1+sizes[oid]]
        data.decode("utf-8")
        need(b"\0" not in data and not re.search(rb"[A-Za-z0-9+/]{4096}",re.sub(rb"\s+",b"",data))
             and not data.startswith(b"version https://git-lfs.github.com/spec/v1"),
             "Binary or encoded content: "+text_blobs[oid])
        start=pos+2+sizes[oid]
    return dict(tip=head,files=count,tree_bytes=tree_bytes,peak_tree_bytes=peak,
                reachable_bytes=sum(sizes.values()),sample_blobs=len(pics),commits=len(commits),
                video_blobs=0,limit_bytes=LIMIT,verified=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tip",nargs="?",default="HEAD")
    p.add_argument("--pre-push",action="store_true")
    p.add_argument("--dedicated",action="store_true",help="Allow only the v91 ref in this repository")
    args=p.parse_args()
    tips=[args.tip]
    if args.pre_push:
        tips=update_tips(sys.stdin,args.dedicated)
    for tip in tips:
        print(json.dumps(check(tip)),flush=True)

if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,subprocess.CalledProcessError) as exc:
        sys.exit("WorldSim upload blocked: "+str(exc))
