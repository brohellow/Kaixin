"""Offline imitation prototype. Never calls an endpoint or controls a player."""
import json, pathlib, math, hashlib
from collections import Counter
import torch
from torch import nn
torch.set_num_threads(2)
torch.manual_seed(74)
root=pathlib.Path(__file__).resolve().parents[1]
out=root/'models'/'policy-v0'
out.mkdir(exist_ok=True,parents=True)
def rows(path):
 if path.is_file():
  for line in path.read_text(encoding='utf8').splitlines():
   if line.strip():yield json.loads(line)
from kaixin_sync import ingest
ingest()
data={}
exclude={'pass','fail','pause','inconclusive','review','inspect','observe'}
for folder in sorted((root/'data'/'labs').glob('pilot-sandbox-lab-*/CraftPilotMemory/records')):
 if (folder.parents[1]/'holdout.json').exists():continue
 for summary in rows(folder/'comparisons.jsonl'):
  if summary.get('model')!='qwen3:8b' or summary.get('verdict')!='pass' or summary.get('case') not in ('A01','A09','G01'):continue
  events=list(rows(folder/pathlib.Path(summary['file']).name))
  if any(e['type'] in ('failure','interrupted') for e in events):continue
  req=None
  action=None
  for e in events:
   if e['type']=='request':req=e;action=None
   if e['type']=='decision':action=e['detail']['goal']
   if e['type']!='result' or not req or not action or action in exclude:continue
   if not str(e['detail']).startswith(action+' · ') or '已结束' not in e['detail']:continue
   choices=sorted(set(req['detail'])-exclude)
   if action not in choices:continue
   state=dict(case=summary['case'],choices=choices,inventory=req.get('inventory',{}),light=req.get('light',0),health=req.get('health',20),hunger=req.get('hunger',20))
   key=json.dumps(state,sort_keys=True)
   data[key]=dict(state=state,action=action,scene=summary['scene'])
   req=None
samples=list(data.values())
if not samples:raise SystemExit('No eligible Qwen decisions')
(out/'examples.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in samples),encoding='utf8')
def features(s):
 v={'case/'+s['case']:1,'light':s['light']/15,'health':s['health']/20,'food':s['hunger']/20}
 for k,n in s['inventory'].items():v['bag/'+k]=math.log1p(n)
 for k in s['choices']:v['allowed/'+k]=1
 return v
actions=sorted({s['action'] for s in samples})
xs=[features(s['state']) for s in samples]
keys=sorted(set().union(*(x.keys() for x in xs)))
x=torch.tensor([[f.get(k,0) for k in keys] for f in xs],dtype=torch.float32)
y=torch.tensor([actions.index(s['action']) for s in samples])
model=nn.Sequential(nn.Linear(len(keys),32),nn.ReLU(),nn.Linear(32,len(actions)))
optim=torch.optim.AdamW(model.parameters(),lr=.008)
for i in range(100):
 optim.zero_grad()
 loss=nn.functional.cross_entropy(model(x),y)
 loss.backward()
 optim.step()
result=dict(samples=len(samples),scenes=len(set(s['scene'] for s in samples)),actions=actions,features=keys,teacher='qwen3:8b',deployment='offline-only',weights={k:v.tolist() for k,v in model.state_dict().items()})
(out/'policy.json').write_text(json.dumps(result),encoding='utf8')
print(len(samples),result['scenes'],actions)
from kaixin_sync import after
after('policy',out)
