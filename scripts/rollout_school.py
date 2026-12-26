"""Offline on-policy collection and sequence comparison. No Minecraft controls or game judgments."""
import json,hashlib,collections,sys
import numpy as np
from survival_school import OUT,ROOT,moves,plan,scenario,observation,complete,task,slots
from train_survival import inputs
from mc_basics import lines,save
V3=ROOT/'models/survival-v3'
def predictor(path):
    p=json.loads(path.read_text('utf8'))
    w={k:np.asarray(v) for k,v in p['weights'].items()}
    def pick(s):
        vectors=[]
        for a in s['choices']:
            f=inputs(s,a);vectors.append([f.get(k,0.) for k in p['keys']])
        z=np.maximum(0,np.array(vectors)@w['0.weight'].T+w['0.bias'])@w['2.weight'].T+w['2.bias']
        return s['choices'][int(np.argmax(z))]
    return pick
def split(v):return int(hashlib.sha256(str(v).encode()).hexdigest()[:8],16)%10
def simulate(fn,g,v,seed):
    seen=set()
    for t in range(18):
        if v in seen or not moves(v):break
        seen.add(v)
        s=observation(g,v,seed);a=fn(s)
        cost,nxt=moves(v)[a]
        yield v,s,a,cost,complete(g,nxt,a)
        if complete(g,nxt,a):break
        v=nxt
def collect():
    V3.mkdir(exist_ok=True,parents=True)
    fn=predictor(OUT/'policy.json')
    chosen={};visited=set()
    for seed in range(9000,14500):
        g,v=scenario(seed)
        if split(v)<2:continue
        for v,s,a,c,done in simulate(fn,g,v,seed):
            if (g,v) in visited or split(v)<2:continue
            visited.add((g,v))
            route=plan(g,v)
            if not route or len(s['choices'])<2:continue
            missed=route[0]!=a
            if missed or seed%3==0:
                chosen[g,v]=dict(state=s,action=route[0],student=a,source='on_policy',seed=seed,split='train',deviation=missed)
    save(V3/'on_policy.jsonl',chosen.values())
    print('Collected',len(chosen),'disagreements',sum(r['deviation'] for r in chosen.values()))
def compare():
    policies={name:predictor(d/'policy.json') for name,d in [('v2',OUT),('v3',V3)]}
    held={(task(r['state']),slots(r['state'])) for r in lines(OUT/'planner.jsonl')}
    held.update((task(r['state']),slots(r['state'])) for r in lines(V3/'on_policy.jsonl'))
    # Initial states have never appeared as labelled examples. Later states can converge.
    for row in lines(ROOT/'models/basics-v1/candidate/data.jsonl'):held.add((task(row['state']),slots(row['state'])))
    totals={k:collections.defaultdict(collections.Counter) for k in policies}
    counts=collections.Counter();traces=[]
    for seed in range(70000,120000):
        g,v=scenario(seed)
        if (g,v) in held or counts[g]>=150 or split(v)!=0:continue
        teacher=plan(g,v)
        if not teacher:continue
        counts[g]+=1;held.add((g,v))
        item={'seed':seed,'task':g,'planner':teacher}
        for name,fn in policies.items():
            result=list(simulate(fn,g,v,seed))
            reached=bool(result and result[-1][-1])
            item[name]=dict(actions=[a for _,_,a,_,_ in result],reached=reached)
            for label in (g,'all'):
                c=totals[name][label]
                c['starts']+=1;c['end_state_reached']+=int(reached);c['actions']+=len(result)
                c['same_first']+=int(bool(result and result[0][2]==teacher[0]))
        traces.append(item)
        if sum(counts.values())==750:break
    save(V3/'trajectories.jsonl',traces)
    (V3/'rollouts.json').write_text(json.dumps(totals,indent=2),encoding='utf8')
    print({k:v['all'] for k,v in totals.items()})
if __name__=='__main__':
    if '--compare' in sys.argv:compare()
    else:collect()
