"""Fit a small action adapter only from explicitly named, Qwen-approved lab worlds."""
from pathlib import Path
import json,sys,torch
from torch import nn
from survival_school import ROOT
from train_survival import inputs
OUT=ROOT/'night'/'real-pilot'
ACTIONS=('wood','planks','wooden_pickaxe','furnace','charcoal','torch','place_torch','dark_ore')
def state(s):
    return dict(s,choices=[a for a in s['choices'] if a in ACTIONS],goal='开局升级石镐' if s['test'].startswith('A09 空手') else '矿前照明')
def train(paths):
    torch.set_num_threads(2);torch.manual_seed(1207)
    base=ROOT/json.loads((ROOT/'night/best.json').read_text())['policy']
    p=json.loads(base.read_text('utf8'));data=[];sources=[]
    for path in paths:
        d=Path(path).resolve()
        if d.parent!= (ROOT.parent/'.build').resolve() or not d.name.startswith('pilot-sandbox-lab-'):raise ValueError(d)
        records=[json.loads(x) for x in (d/'kaixin.jsonl').read_text('utf8').splitlines()]
        comparison=json.loads((d/'CraftPilotMemory/records/comparisons.jsonl').read_text('utf8').splitlines()[-1])
        if comparison['verdict']!='pass' or records[-1]['source']!='qwen3:8b' or records[-1]['action']!='pass':raise ValueError('unapproved run')
        if not (records[0]['state']['test'].startswith('A09 空手') or 'lab-light' in d.name):raise ValueError('unsupported task')
        sources.append(d.name)
        for r in records[:-1]:
            s=state(r['state']);a=r['action']
            if len(s['choices'])>=2 and a in s['choices']:
                data.append((s,a))
    if not data:raise ValueError('No choices')
    net=nn.Sequential(nn.Linear(len(p['keys']),64),nn.ReLU(),nn.Linear(64,1))
    net.load_state_dict({k:torch.tensor(v) for k,v in p['weights'].items()})
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=0.)
    def loss():
        scores=[]
        for s,a in data:
            f=[inputs(s,k) for k in s['choices']]
            x=torch.tensor([[row.get(k,0.) for k in p['keys']] for row in f])
            scores.append(nn.functional.cross_entropy(net(x).T,torch.tensor([s['choices'].index(a)])))
        return torch.stack(scores).mean()
    start=loss().item()
    for _ in range(60):
        opt.zero_grad();l=loss();l.backward();opt.step()
    p.update(weights={k:v.tolist() for k,v in net.state_dict().items()},sources=sources,version='real-pilot',training_rows=len(data),before=start,after=loss().item())
    OUT.mkdir(exist_ok=True);tmp=OUT/'policy.tmp';tmp.write_text(json.dumps(p),'utf8');tmp.replace(OUT/'policy.json')
    print(sources,len(data),start,p['after'])
if __name__=='__main__':train(sys.argv[1:])
