"""Passive learning from a single complete CraftPilot 0.7.5 human demonstration."""
from human_demos import DEFAULT,ROOT,segments
from pathlib import Path
from collections import Counter
import torch, json, hashlib, argparse, math, bisect
from torch import nn

torch.set_num_threads(2)
torch.manual_seed(75)
def dump(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def group(block):
    b=block.removeprefix('minecraft:')
    if b.endswith('_log'):return 'log'
    if b in ('stone','andesite','diorite','granite'):return 'rock'
    return ''
def tools(rows,out):
    bag={};data=[];seen=set()
    for r in rows:
        a=r['data'];t=r['tick']
        if r['type']=='gap':bag={}
        if r['type']=='inventory':bag=a['items']
        if r['type']!='blockGone' or not group(a['block']) or not all(bag.get(k,0) for k in ('stone_axe','stone_pickaxe')):continue
        key=(a['block'],tuple(a['pos']))
        if key in seen:continue
        seen.add(key)
        data.append([t,a['block'],group(a['block']),a['tool']])
    labels=['stone_axe','stone_pickaxe']
    if not data:return {}
    # Fit only a categorical preference conditional on both tools being available.
    cut=round(rows[-1]['tick']*.65)
    counts={g:Counter(x[3] for x in data if x[0]<=cut and x[2]==g) for g in ('log','rock')}
    pref={g:c.most_common(1)[0][0] for g,c in counts.items() if sum(c.values())>=5 and c.most_common(1)[0][0] in labels}
    future=[x for x in data if x[0]>cut]
    bygroup={}
    for g in counts:
        sub=[x for x in future if x[2]==g]
        bygroup[g]=dict(samples=len(sub),matches=sum(x[3]==pref.get(g) for x in sub))
    dump(out/'tool_preference.json',dict(mode='offline-only',requires=labels,cut=cut,counts=counts,learned=pref,holdout=bygroup,targets=sorted(set(x[1] for x in data))))
    dump(out/'tool_events.json',data)
    return dict(events=len(data),cut=cut,train=counts,preferences=pref,holdout=bygroup)
def crafts(rows,out):
    bag=None;active=False;examples=[]
    for r in rows:
        t=r['tick'];d=r['data']
        if r['type']=='gap':bag=None;active=False
        if r['type']=='inventory':
            if d['menu'] and not active and bag is not None:
                start=t;before=bag;active=True;preview={}
            bag=d['items']
        if r['type']=='craftPreview' and active and d['output']:
            preview[d['output'].split('*')[0]]=d
        if r['type']=='frame' and not d['menu'] and active:
            active=False
            gains={i:bag.get(i,0)-before.get(i,0) for i in preview if bag.get(i,0)>before.get(i,0)}
            if gains:examples.append(dict(start=start,end=t,before=before,after=bag,net_gain=gains,previews=[preview[i] for i in gains]))
    dump(out/'craft_examples.json',examples)
    return len(examples)
def windows(rows):
    # Fixed tick grid, carrying forward the last observation only. No bridging GUI or focus gaps.
    runs=[];current=[]
    for r in rows:
        f=r['data']
        if r['type']=='gap' or r['type']=='frame' and (f['menu'] or f['resume']):
            if current:runs.append(current)
            current=[]
        if r['type']=='frame' and not f['menu']:current.append((r['tick'],f))
    if current:runs.append(current)
    samples=[]
    for run in runs:
        times=[a for a,b in run];seq=[]
        for t in range(times[0],times[-1]+1,4):
            f=run[bisect.bisect_right(times,t)-1][1];k=f['keys']
            vec=[float(bool(k&(1<<i))) for i in range(9)]
            vec+=[float(f['ground']),float(f['sprint']),f['pitch']/90,f['hunger']/20,f['light']/15]
            seq.append((t,vec))
        for i in range(7,len(seq)-3):
            start=seq[i-7][0];end=seq[i+3][0]
            if end<=rows[-1]['tick']*.5:split='train'
            elif start>rows[-1]['tick']*.5 and end<=rows[-1]['tick']*.65:split='validation'
            elif start>rows[-1]['tick']*.65:split='test'
            else:continue
            samples.append((split,seq[i][0],[s[1] for s in seq[i-7:i+1]],seq[i+3][1][10]))
    return samples
class Movement(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(14,16,batch_first=True)
        self.head=nn.Linear(16,1)
    def forward(self,x):
        _,h=self.gru(x)
        return self.head(h[-1]).flatten()
def measures(pred,y):
    p=pred.bool();b=y.bool()
    tp=int((p&b).sum());fp=int((p&~b).sum());fn=int((~p&b).sum());tn=int((~p&~b).sum())
    return dict(samples=len(y),actual_sprint=int(b.sum()),tp=tp,fp=fp,fn=fn,tn=tn,
                accuracy=round((tp+tn)/len(y),4),f1=round(2*tp/max(1,2*tp+fp+fn),4))
def move(rows,out):
    seq=windows(rows)
    def batch(tag):
        s=[v for v in seq if v[0]==tag]
        if not s:return None
        return torch.tensor([v[2] for v in s]),torch.tensor([v[3] for v in s])
    batches=[batch(k) for k in ('train','validation','test')]
    if any(b is None or len(b[1])<30 or len(b[1].unique())<2 for b in batches):return dict(status='insufficient')
    (x,y),(vx,vy),(tx,ty)=batches
    model=Movement();opt=torch.optim.AdamW(model.parameters(),lr=.008)
    loss=nn.BCEWithLogitsLoss()
    best=float('inf');history=[]
    for epoch in range(1,41):
        model.train()
        for ids in torch.randperm(len(y)).split(64):
            opt.zero_grad();l=loss(model(x[ids]),y[ids]);l.backward();opt.step()
        with torch.no_grad():
            model.eval();vl=loss(model(vx),vy).item()
            history.append([epoch,vl])
            if vl<best:
                best=vl;chosen=epoch;weights={k:v.clone() for k,v in model.state_dict().items()}
    model.load_state_dict(weights)
    with torch.no_grad():
        prob=torch.sigmoid(model(tx))
    with (out/'sprint_gru.pt').open('wb') as f:torch.save(weights,f)
    with torch.no_grad():
        loaded=Movement().eval();loaded.load_state_dict(torch.load(out/'sprint_gru.pt',weights_only=True))
        torch.testing.assert_close(loaded(tx),model(tx))
    dump(out/'validation_loss.json',history)
    dump(out/'predictions.json',[[v[1],float(p),int(v[3]),int(v[2][-1][10])] for v,p in zip((s for s in seq if s[0]=='test'),prob)])
    return dict(epoch=chosen,train=len(y),validation=len(vy),test=measures(prob>=.5,ty),persist=measures(tx[:,-1,10],ty),horizon_ticks=12)
def main():
    cli=argparse.ArgumentParser();cli.add_argument('--file',type=Path);arg=cli.parse_args()
    p=arg.file or max((DEFAULT if DEFAULT.is_dir() else ROOT/"data/human").glob('*.jsonl'),key=lambda f:f.stat().st_mtime)
    raw=p.read_bytes();id=hashlib.sha256(raw).hexdigest()
    rows=[json.loads(s) for s in raw.decode('utf8').splitlines()]
    count=sum(1 for _ in segments(p))
    if hashlib.sha256(p.read_bytes()).hexdigest()!=id:raise ValueError('recording changed')
    out=ROOT/'models'/'player-v1'/id[:12];out.mkdir(exist_ok=True,parents=True)
    info=dict(sha256=id,topic=rows[0]['data']['topic'],ticks=rows[-1]['tick'],frames=rows[-1]['data']['frames'],windows=count,
              excluded_air=sum(r['type']=='blockGone' and r['data']['block']=='minecraft:air' for r in rows),
              tools=tools(rows,out),movement=move(rows,out),craft_segments=crafts(rows,out))
    dump(out/'summary.json',info)
    print(out);print(json.dumps(info,ensure_ascii=False))
    from kaixin_sync import after
    after('player',out)
if __name__=='__main__':main()
