"""Local Qwen imitation. No Minecraft control, no game verdicts, no network."""
from pathlib import Path
import json, math, hashlib, collections, argparse
from mc_teacher import ROOT,MODEL
BASE=Path(__file__).resolve().parents[1]
TASK={'A09':'砍一整片树林，先准备高效工具','G01':'无煤制作火把并前往暗矿照明','A01':'先捡安全平地上最近的原木'}
SKIP={'review','pause','pass','fail','inconclusive'}
def lines(p):
    if p.is_file():
        for line in p.read_text('utf8').splitlines():
            if line.strip():yield json.loads(line)
def save(p,rows):
    p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf8')
def fingerprint(state):
    return hashlib.sha256(json.dumps(dict(state,choices=sorted(state['choices'])),sort_keys=True).encode()).hexdigest()
def load_games():
    games=[];ledger=[]
    for root in sorted((BASE/'data'/'labs').glob('pilot-sandbox-lab-*/CraftPilotMemory/records')):
        probe=(root.parents[1]/'holdout.json').exists()
        observations={o['request']:o for o in lines(root.parents[1]/'observations.jsonl')}
        for r in lines(root/'comparisons.jsonl'):
            if r['model']!=MODEL or r['case'] not in TASK:continue
            if not probe and r['version'] not in ('0.7.3','0.7.4'):continue
            events=list(lines(root/Path(r['file']).name))
            if not events:continue
            entry=dict(file=r['file'],case=r['case'],scene=r['scene'],model=MODEL,verdict=r['verdict'],probe=probe,source=root.parents[1].name)
            ledger.append(entry)
            if not probe and (r['verdict']!='pass' or any(e['type'] in ('failure','interrupted') for e in events)):continue
            req=None;act=None
            for e in events:
                if e['type']=='request':req=e;act=None
                if e['type']=='decision':act=e['detail']['goal']
                if e['type']!='result' or not req or not act or act in SKIP:continue
                if not str(e['detail']).startswith(act+' · ') or '已结束' not in e['detail']:continue
                choices=sorted(set(req['detail'])-SKIP)
                if act not in choices:continue
                state=dict(goal=TASK[r['case']],choices=choices,inventory=req.get('inventory',{}),
                           health=req['health'],hunger=req['hunger'],light=req['light'])
                obs=observations.get(req.get('request'))
                if obs and abs(obs['tick']-req['tick'])<=1:
                    distance={a:d for a,d in obs['distance'].items() if a in choices}
                    if distance:state['distance']=distance
                games.append(dict(state=state,action=act,scene=r['scene'],file=r['file'],tick=req['tick'],
                                  id=fingerprint(state),split='probe' if probe else 'train',source='game',teacher=MODEL))
                req=None
    return games,ledger
def load_examples():
    labels={r['id']:r['action'] for r in lines(ROOT/'individual.jsonl') if r['teacher']==MODEL}
    paper=list(lines(ROOT/'teacher.jsonl'))
    if len(labels)!=len(paper) or not paper:raise RuntimeError('Wait for both Qwen passes')
    data=[];rejected=[]
    for row in paper:
        y=labels[row['id']]
        if y not in row['state']['choices'] or row['teacher']!=MODEL:raise ValueError('bad teacher record')
        item=dict(row,action=y,batch_action=row['action'])
        if row['split']=='train' and y!=row['action']:rejected.append(item)
        else:data.append(item)
    games,ledger=load_games()
    protected={r['id'] for r in data+games if r['split']!='train'}
    probes={r['scene'] for r in games if r['split']=='probe'}
    history=collections.defaultdict(dict)
    for r in games:
        if r['split']=='probe':data.append(r)
        elif r['scene'] not in probes and r['id'] not in protected:history[r['id']][r['action']]=r
    for options in history.values():
        if len(options)==1:data.extend(options.values())
        else:rejected.extend(options.values())
    for split in ('test','validation','probe'):
        assert not {r['id'] for r in data if r['split']=='train'}&{r['id'] for r in data if r['split']==split}
    return data,rejected,ledger
def action_type(a):return 'pickup_log' if a.startswith('pickup_') and a.endswith('_log') else a
def features(s,a):
    inv=s['inventory'];t=action_type(a);dist=s.get('distance',{})
    v={'a/'+t:1,'health':s['health']/20,'hunger':s['hunger']/20,'light':s['light']/15}
    for k in ('砍','斧','镐','火把','木板','照明','暗','捡','无煤','工具'):
        if k in s['goal']:v['goal/'+k]=1
    for k,n in inv.items():
        category='log' if k.endswith('_log') else 'planks' if k.endswith('_planks') else k
        v['n/'+category]=v.get('n/'+category,0)+math.log1p(n)
    for k in s['choices']:v['can/'+action_type(k)]=1
    if a in dist:
        v['distance']=dist[a]/10
        v['closest']=int(dist[a]==min(dist.values()))
    return v
def abstain(s,known):
    if not s['choices'] or s.get('threat') or s['health']<14 or s['hunger']<9:return '需要 Qwen 处理风险'
    if any(action_type(a) not in known for a in s['choices']):return '有未训练动作'
    drops=[a for a in s['choices'] if action_type(a)=='pickup_log']
    if len(drops)>1 and not all(a in s.get('distance',{}) for a in drops):return '缺少掉落物距离'
    return ''
def score(policy,s):
    reason=abstain(s,policy['actions'])
    if reason:return dict(reason=reason,suggestion=None)
    weights=policy['weights'];scores=[]
    for a in s['choices']:
        v=features(s,a)
        x=[v.get(k,0.) for k in policy['keys']]
        for i in ('0','2'):
            x=[b+sum(w*t for w,t in zip(row,x)) for b,row in zip(weights[i+'.bias'],weights[i+'.weight'])]
            if i=='0':x=[max(0,t) for t in x]
        scores.append(x[0])
    best=max(scores)
    return dict(suggestion=s['choices'][scores.index(best)],score=round(1/sum(math.exp(x-best) for x in scores),4))
def train():
    from kaixin_sync import ingest
    ingest()
    import torch
    from torch import nn
    torch.set_num_threads(2);torch.manual_seed(74)
    data,rejected,ledger=load_examples()
    train=[r for r in data if r['split']=='train' and len(r['state']['choices'])>1]
    valid=[r for r in data if r['split']=='validation']
    keys=sorted({k for r in train for a in r['state']['choices'] for k in features(r['state'],a)})
    actions=sorted({action_type(a) for r in train for a in r['state']['choices']})
    def encode(rows):
        n=max(len(r['state']['choices']) for r in rows)
        x=torch.zeros(len(rows),n,len(keys));mask=torch.zeros(len(rows),n,dtype=torch.bool)
        for i,row in enumerate(rows):
            s=row['state']
            for j,a in enumerate(s['choices']):
                f=features(s,a);mask[i,j]=True
                x[i,j]=torch.tensor([f.get(k,0.) for k in keys])
        return x,mask,torch.tensor([r['state']['choices'].index(r['action']) for r in rows])
    model=nn.Sequential(nn.Linear(len(keys),48),nn.ReLU(),nn.Linear(48,1))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.016,weight_decay=.01)
    tr,va=encode(train),encode(valid)
    def loss(x,mask,y):return nn.functional.cross_entropy(model(x).squeeze(-1).masked_fill(~mask,-1e8),y)
    best=float('inf');history=[]
    for epoch in range(1,121):
        optimizer.zero_grad();l=loss(*tr);l.backward();optimizer.step()
        with torch.no_grad():vl=float(loss(*va))
        history.append(dict(epoch=epoch,loss=float(l.detach()),validation=vl))
        if vl<best:
            best=vl
            policy=dict(schema=1,teacher=MODEL,mode='offline-shadow',keys=keys,actions=actions,
                        weights={k:v.tolist() for k,v in model.state_dict().items()},epoch=epoch,train=len(train))
    dst=ROOT/'candidate';dst.mkdir(exist_ok=True)
    save(dst/'data.jsonl',data);save(dst/'excluded.jsonl',rejected);save(dst/'runs.jsonl',ledger);save(dst/'loss.jsonl',history)
    (dst/'policy.json').write_text(json.dumps(policy,ensure_ascii=False),encoding='utf8')
    model.load_state_dict({k:torch.tensor(v) for k,v in policy['weights'].items()})
    observations=[];summary={}
    for split in ('validation','test','probe'):
        rows=[r for r in data if r['split']==split]
        totals=collections.Counter()
        for r in rows:
            s=r['state'];prediction=score(policy,s)
            if len(s['choices'])==1:totals['only_choice']+=1
            elif not prediction['suggestion']:totals['abstain']+=1
            else:
                totals['compared']+=1
                totals['agreement']+=int(r['action']==prediction['suggestion'])
                x,_,_=encode([r])
                assert s['choices'][model(x)[0,:,0].argmax().item()]==prediction['suggestion']
            observations.append(dict(**r,**prediction))
        summary[split]=dict(total=len(rows),**totals)
    save(dst/'predictions.jsonl',observations)
    stats=dict(teacher=MODEL,epoch=policy['epoch'],training_sources=dict(collections.Counter(r['source'] for r in train)),excluded=len(rejected),decisions=summary,worlds=[r for r in ledger if r['probe']])
    (dst/'stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(stats,ensure_ascii=False))
    from kaixin_sync import after
    after('basics',dst)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--predict',type=Path,help='Read a single local observation JSON and print a shadow suggestion')
    args=cli.parse_args()
    if args.predict:print(json.dumps(score(json.loads((ROOT/'candidate/policy.json').read_text('utf8')),json.loads(args.predict.read_text('utf8'))),ensure_ascii=False))
    else:train()
