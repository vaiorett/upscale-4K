"""Download the three public checkpoints. No videos or local data are sent."""
import concurrent.futures as futures
import hashlib, os, subprocess, sys, time
from pathlib import Path

FOLDER = Path(__file__).resolve().parent / 'checkpoints'
RELEASE = '9c874580eedeea516f31ee1f7c562a311dbf9cf7'
URL = 'https://huggingface.co/kopper/ReCaVSR/resolve/' + RELEASE + '/'
FILES = {
    'prompt.safetensors': (4194392,'325ee3b5ec7d8bd43bc7ab186be5272dec0877c04e7c01a46fd0893260c9c6a5'),
    'flashdecoder.safetensors': (228723776,'f4feb3e7b0b65f98e15bb709a1ba28dfaada7c06bf7fc0ce4cdbcb58803034e8'),
    'transformer.safetensors': (10603673624,'a43bc91689de37d286bfb1068e90049b2e121bbabb1cf4e6f5e9a801107e23ae')
}
CHUNK = 64 * 1024 * 1024

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def fetch(name, size, sha):
    final = FOLDER / name
    if final.exists() and digest(final) == sha:
        print(name, "verified",flush=True)
        return
    partial = FOLDER / (name + '.partial')
    parts = FOLDER / (name+'.parts')
    parts.mkdir(parents=True,exist_ok=True)
    def get(start):
        end = min(start+CHUNK,size)-1
        part = parts / str(start)
        target = end-start+1
        for attempt in range(16):
            pos = part.stat().st_size if part.exists() else 0
            if pos == target:
                return part
            if pos > target:
                raise ValueError('Invalid range size: '+str(part))
            cmd = ['curl','--proto','=https','--proto-redir','=https','-fsSL','--connect-timeout','25',
                   '--max-time','300','--speed-limit','2048','--speed-time','45',
                   '--range',f'{start+pos}-{end}', URL+name]
            with part.open('ab') as f:
                code = subprocess.call(cmd,stdout=f)
            if not code and part.stat().st_size==target:
                return part
            time.sleep(min(12,1+attempt*2))
        raise RuntimeError(str(part))
    offsets=list(range(0,size,CHUNK))
    t=time.monotonic()
    with futures.ThreadPoolExecutor(max_workers=10) as pool:
        jobs=[pool.submit(get,x) for x in offsets]
        for i,job in enumerate(futures.as_completed(jobs),1):
            job.result()
            if i<=3 or i%8==0 or i==len(offsets):
                print(name,i,'/',len(offsets),round(time.monotonic()-t,1),'s',flush=True)
    with partial.open('wb') as dst:
        for off in offsets:
            with (parts/str(off)).open('rb') as src:
                while block:=src.read(4*1024*1024):
                    dst.write(block)
    if digest(partial)!=sha:
        raise ValueError(name+' SHA-256 mismatch')
    os.replace(partial,final)
    for off in offsets:
        (parts/str(off)).unlink()
    parts.rmdir()
    print(name, 'verified',flush=True)

if __name__=='__main__':
    FOLDER.mkdir(exist_ok=True,parents=True)
    with futures.ThreadPoolExecutor(max_workers=3) as group:
        jobs=[group.submit(fetch,n,*v) for n,v in FILES.items()]
        for job in jobs:
            job.result()
