"""CPU training and frozen replay. Only Qwen outputs may supply game verdicts."""
import collections,hashlib,json,math,random,sys,time
from survival_school import OUT,ROOT,slots,squash,task,GOALS
from mc_basics import lines,load_games,score as oldscore,save
from kaixin_sync import ingest,after
def inputs(s,a):
    v=slots(s)
    f={'goal/'+task(s):1.,'action/'+squash(a):1.}
    for k,n in zip('logs boards stick stone table pick axe furnace fuel torch ore ingot dark dropped'.split(),v):
        f['n/'+k]=min(n,16)/8
        f['has/'+k]=float(n>0)
    for c in s['choices']:f['can/'+squash(c)]=1.
    dist=s.get('distance',{})
    if a in dist:
        f['distance']=min(20,dist[a])/15
        f['closest']=float(dist[a]==min(dist.values()))
    return f
def rank(policy,s):
    choices=s.get('choices',[])
    if not choices or s.get('threat') or s.get('health',0)<14 or s.get('hunger',0)<9:return None
    if task(s) not in policy['tasks'] or any(squash(a) not in policy['actions'] for a in choices):return None
    logs=[a for a in choices if squash(a)=='pickup_log']
    if len(logs)>1 and any(a not in s.get('distance',{}) for a in logs):return None
    if len(choices)==1:return (choices[0],1.)
    scores=[];w=policy['weights']
    for a in choices:
        f=inputs(s,a)
        x=[f.get(k,0.) for k in policy['keys']]
        for i in ('0','2'):
            x=[b+sum(v*y for v,y in zip(row,x)) for b,row in zip(w[i+'.bias'],w[i+'.weight'])]
            if i=='0':x=[max(0.,v) for v in x]
        scores.append(x[0])
    best=max(scores)
    return (list(choices)[scores.index(best)],1/sum(math.exp(x-best) for x in scores))
def identify(r):
    return (task(r['state']),slots(r['state']),tuple(sorted(r['state']['choices'])))
def train(refine=False):
    dest=ROOT/'models'/'survival-v3' if refine else OUT
    import torch
    from torch import nn
    torch.set_num_threads(2);torch.manual_seed(2027)
    ingest()
    data=list(lines(OUT/'planner.jsonl'))
    groups={k:{r['group'] for r in data if r['split']==k} for k in ['train','validation','test']}
    assert not (groups['train']&groups['validation'] or groups['test']&(groups['train']|groups['validation']))
    games,ledger=load_games()
    hold=[r for r in games if r['split']=='probe']
    denied={identify(r) for r in hold}
    prior=list(lines(ROOT/'models/basics-v1/candidate/data.jsonl'))
    prior=[r for r in prior if r['split']=='train' and len(r['state']['choices'])>1 and identify(r) not in denied and task(r['state']) in GOALS]
    rows={k:[r for r in data if r['split']==k and identify(r) not in denied] for k in groups}
    withheld={identify(r) for r in rows['test']+rows['validation']}
    prior=[r for r in prior if identify(r) not in withheld and not any(squash(a)=='pickup_log' for a in r['state']['choices'])]
    # An independent teacher disagreement is retained in the audit, not used as an automatic correction.
    review=list(lines(OUT/'qwen_review.jsonl'))
    rejected={identify(r) for r in review if r['split']=='train' and r['opinion']!=r['action']}
    rows['train']=[r for r in rows['train'] if identify(r) not in rejected]+prior
    if refine:
        examples=list(lines(dest/'on_policy.jsonl'))
        if not examples:raise RuntimeError('Run rollout_school.py before refinement')
        seen={identify(r) for r in rows['train']}
        extra=[]
        for r in examples:
            key=identify(r)
            if key in withheld or key in denied or key in rejected:continue
            copies=(5 if r['deviation'] else 1)-int(key in seen)
            extra.extend([r]*copies)
        rows['train']+=extra
    trainset=rows['train']
    feats=sorted({k for r in trainset for a in r['state']['choices'] for k in inputs(r['state'],a)})
    labels=sorted({squash(r['action']) for r in trainset})
    def encode(batch):
        n=max(len(r['state']['choices']) for r in batch)
        x=[];target=[];counts=[]
        for r in batch:
            s=r['state'];choices=s['choices'];target.append(choices.index(r['action']));counts.append(len(choices))
            vectors=[]
            for a in choices:
                f=inputs(s,a);vectors.append([f.get(k,0.) for k in feats])
            x.append(vectors+[[0.]*len(feats)]*(n-len(choices)))
        return torch.tensor(x,dtype=torch.float32),torch.arange(n)[None,:]>=torch.tensor(counts)[:,None],torch.tensor(target)
    batches={k:encode(b) for k,b in rows.items()}
    x,mask,y=batches['train'];vx,vm,vy=batches['validation']
    net=nn.Sequential(nn.Linear(len(feats),64),nn.ReLU(),nn.Linear(64,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.008)
    criterion=nn.CrossEntropyLoss()
    def logits(x,m):return net(x).squeeze(-1).masked_fill(m,-1e6)
    history=[];best=math.inf
    for epoch in range(1,61):
        total=0
        for idx in torch.randperm(len(y)).split(256):
            opt.zero_grad();loss=criterion(logits(x[idx],mask[idx]),y[idx]);loss.backward();opt.step()
            total+=loss.item()*len(idx)
        with torch.no_grad():
            preds=logits(vx,vm);vl=criterion(preds,vy).item()
            history.append(dict(epoch=epoch,train=total/len(y),validation=vl))
        if vl<best:
            best=vl;chosen=epoch
            policy=dict(name='Kaixin',version=dest.name,mode='candidate',keys=feats,actions=labels,
                        tasks=sorted(GOALS)+['pickup'],epoch=epoch,weights={k:v.tolist() for k,v in net.state_dict().items()})
            tmp=dest/'checkpoint.tmp';tmp.write_text(json.dumps(policy,ensure_ascii=False),encoding='utf8');tmp.replace(dest/'checkpoint.json')
        if epoch%10==0:print(epoch,vl,flush=True)
        if epoch-chosen>=10:break
    policy=json.loads((dest/'checkpoint.json').read_text('utf8'))
    net.load_state_dict({k:torch.tensor(w) for k,w in policy['weights'].items()})
    report=dict(teacher='offline resource planner + local Qwen examples',best_epoch=chosen,epochs=len(history),
                sizes={k:len(v) for k,v in rows.items()},sources=dict(collections.Counter(r['source'] for r in trainset)),
                planner_sha256=hashlib.sha256((OUT/'planner.jsonl').read_bytes()).hexdigest(),
                teacher_review=len(review),train_disagreements=len(rejected))
    def compare(items):
        stats=collections.Counter()
        for r in items:
            z=rank(policy,r['state'])
            stats['total']+=1
            if z:
                stats['compared']+=1;stats['same_script']+=int(z[0]==r['action']);stats['same_qwen']+=int(z[0]==r['opinion'])
        return dict(stats)
    report['distinct_train']=len({identify(r) for r in trainset})
    report['audit_test']=compare([r for r in review if r['split']=='test'])
    with torch.no_grad():
        tx,tm,ty=batches['test'];top=logits(tx,tm).argmax(-1)
        by=collections.defaultdict(collections.Counter)
        for i,r in enumerate(rows['test']):
            s=r['state'];expected=s['choices'][int(top[i])]
            if i<100:assert rank(policy,s)[0]==expected
            a=by[task(s)];a['total']+=1;a['match']+=int(int(top[i])==int(ty[i]))
        report['simulated']=by
    base=json.loads((ROOT/'models/basics-v1/candidate/policy.json').read_text('utf8'))
    version='v3' if refine else 'v2'
    observations=[];game_counts=collections.defaultdict(collections.Counter)
    for r in hold:
        s=r['state'];current=rank(policy,s);old=oldscore(base,s)['suggestion']
        for name,pred in [('v1',old),(version,current[0] if current else None)]:
            c=game_counts[name]
            if len(s['choices'])<2:c['single']+=1
            elif not pred:c['abstain']+=1
            else:c['compared']+=1;c['same_qwen']+=int(pred==r['action'])
        observations.append(dict(file=r['file'],tick=r['tick'],choices=s['choices'],qwen=r['action'],v1=old,**{version:current}))
    report['shadow']=game_counts
    report['worlds']=[dict(case=e['case'],verdict=e['verdict'],file=e['file']) for e in ledger if e['probe']]
    save(dest/'loss.jsonl',history);save(dest/'shadow.jsonl',observations)
    for filename,d in [('policy.json',policy),('stats.json',report)]:
        tmp=dest/(filename+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(dest/filename)
    print(json.dumps({k:v for k,v in report.items() if k!='worlds'},ensure_ascii=False),flush=True)
    if refine:
        from rollout_school import compare
        compare()
    after('survival',dest)
if __name__=='__main__':train('--refine' in sys.argv)
