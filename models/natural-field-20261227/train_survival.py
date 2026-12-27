"""Frozen inference functions. No training or network access."""
import math
from survival_school import slots,squash,task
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
