"""Private, local-only import and GitHub backup for Kaixin."""
from pathlib import Path
import gzip,sys,os,json,hashlib,time,uuid,subprocess as sp,re,datetime as dt,shutil
ROOT=Path(__file__).resolve().parents[1]
PILOT=Path(os.getenv('CRAFTPILOT_ROOT',ROOT.parent)).resolve()
MEM=Path(os.getenv('CRAFTPILOT_INSTANCE',r'D:\H\soft\pcl2\.minecraft\versions\26.2-CraftPilot-Smart'))/'CraftPilotMemory'
REPO='brohellow/Kaixin'
SECRET=re.compile(rb'(?i)(?:sk-[a-zA-Z0-9_-]{20,}|gh[pousr]_[a-zA-Z0-9]{25}|github_pat_[0-9A-Za-z_]{25}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY|bearer\s+[A-Za-z0-9_.-]{16,}|"(?:api[_-]?key|secret|password|authorization|access_token|refresh_token)"\s*:\s*"[^"]+")')
def enabled():
    return (ROOT/'.git/kaixin-private-sync').is_file() and os.getenv('CRAFTPILOT_NO_SYNC')!='1'
def checked(p):
    if p.is_symlink() or p.stat().st_size>45_000_000:raise ValueError('Unsafe file '+p.name)
    b=p.read_bytes()
    if SECRET.search(gzip.decompress(b) if p.suffix=='.gz' else b):raise ValueError('Check sensitive field in '+p.name)
    return b
def ingest():
    if not enabled():return
    def collect(base,pattern,sub,valid):
        for p in sorted(base.glob(pattern)):
            if not p.is_file() or not p.resolve().is_relative_to(base.resolve()) or not re.fullmatch(valid,p.name):continue
            b=checked(p)
            if p.suffix=='.jsonl':
                try:
                    rows=[json.loads(line) for line in b.splitlines() if line.strip()]
                except ValueError:continue
                if not rows:continue
                if sub=='human' and (rows[0].get('data',{}).get('source')!='human' or rows[-1].get('type')!='end'):continue
            else:json.loads(b)
            dest=ROOT/'data'/sub/p.relative_to(base)
            if not dest.resolve().is_relative_to(ROOT/'data'):raise ValueError('invalid destination')
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists() or dest.read_bytes()!=b:
                tmp=dest.with_suffix(dest.suffix+'.tmp')
                tmp.write_bytes(b);tmp.replace(dest)
    collect(MEM/'demonstrations','*.jsonl','human',r'\d+-[a-f0-9-]+\.jsonl')
    records=r'(?:\d+-[a-f0-9-]+(?:-task)?|latency|comparisons)\.jsonl'
    collect(MEM/'records','*.jsonl','sessions',records)
    collect(MEM/'lessons','*.json','experience/lessons',r'[a-f0-9-]+\.json')
    collect(MEM/'runs','*.json','experience/runs',r'[a-f0-9-]+(?:\.quarry|\.furnaces)?\.json')
    collect(MEM,'skill*.json','experience',r'skills?(-proposals)?\.json')
    collect(PILOT/'.build','pilot-sandbox-lab-*/CraftPilotMemory/records/*.jsonl','labs',records)
    collect(PILOT/'.build','pilot-sandbox-lab-*/*.json*','labs',r'(?:observations\.jsonl|holdout\.json)')
def cmd(*args):
    p=sp.run(args,cwd=ROOT,capture_output=True,timeout=120,env={**os.environ,'GIT_TERMINAL_PROMPT':'0'})
    if p.returncode:raise RuntimeError(args[0]+' '+args[1]+' failed '+p.stderr.decode('utf8','replace')[-240:])
    return p.stdout.decode('utf8','replace').strip()
def git(*a):return cmd('git',*a)
def archive(kind,folder):
    suffix=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    tag='train-'+kind+'-'+suffix
    out=ROOT/'models/history'/tag
    if not folder.resolve().is_relative_to(ROOT/'models'):raise ValueError('outside model folder')
    out.mkdir(parents=True)
    meta={'model':'Kaixin','tag':tag,'type':kind,'sha256':{}}
    for p in folder.iterdir():
        if p.name in ('policy.json','stats.json','loss.jsonl','rollouts.json','summary.json','tool_preference.json','sprint_gru.pt','validation_loss.json'):
            b=checked(p);(out/p.name).write_bytes(b);meta['sha256'][p.name]=hashlib.sha256(b).hexdigest()
    if not meta['sha256']:raise ValueError('missing artifacts')
    (out/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
def sync(kind=None,folder=None):
    if not enabled():raise RuntimeError('sync disabled')
    import msvcrt
    with (ROOT/'.git/kaixin.lock').open('a+b') as lock:
        lock.seek(0)
        for _ in range(180):
            try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);break
            except OSError:time.sleep(1)
        else:raise TimeoutError('sync busy')
        if kind:archive(kind,Path(folder))
        ingest()
        if git('branch','--show-current')!='main' or git('diff','--cached','--name-only'):raise RuntimeError('Use main with no staged changes')
        index={}
        for sub in ('data','docs','models','scripts'):
            for p in sorted((ROOT/sub).rglob('*')):
                if not p.is_file() or p.suffix not in ('.py','.md','.html','.json','.jsonl','.pt','.gz','.cmd'):continue
                if not p.resolve().is_relative_to(ROOT):raise ValueError('outside root')
                b=checked(p)
                index[p.relative_to(ROOT).as_posix()]=hashlib.sha256(b).hexdigest()
        (ROOT/'data/index.json.tmp').write_text(json.dumps({k:v for k,v in index.items() if k!='data/index.json'},ensure_ascii=False,indent=2),encoding='utf8')
        (ROOT/'data/index.json.tmp').replace(ROOT/'data/index.json')
        paths=list(set(index)|{'README.md','.gitignore','data/index.json'})
        for p in paths:checked(ROOT/p)
        listing=ROOT/'.git/kaixin-files'
        listing.write_bytes(b''.join(n.encode()+b'\0' for n in sorted(paths)))
        git('add','--pathspec-from-file=.git/kaixin-files','--pathspec-file-nul')
        tags=set(git('tag','-l').splitlines())
        pending=[f.parent.name for f in (ROOT/'models/history').glob('train-*/manifest.json') if f.parent.name not in tags]
        if git('diff','--cached','--name-only'):git('commit','-qm','Kaixin · '+(', '.join(pending) or '更新训练资料和索引'))
        for t in pending:git('tag',t)
        if git('remote','get-url','--push','origin')!='https://github.com/'+REPO+'.git' or cmd('gh','api','repos/'+REPO,'--jq','.visibility')!='private':
            raise RuntimeError('private destination required')
        git('push','--atomic','origin','main',*['refs/tags/'+t for t in git('tag','--merged','main','-l','train-*').splitlines()])
        print('Kaixin GitHub OK',git('rev-parse','--short','HEAD'))
def after(kind,folder):
    if not enabled():return
    try:sync(kind,folder)
    except Exception as e:print('Kaixin sync pending, retry python scripts/kaixin_sync.py',e,file=sys.stderr)
if __name__=='__main__':sync()
