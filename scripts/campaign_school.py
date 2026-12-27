"""Offline hierarchical planning lab. Actions are abstractions, not game commands."""
from pathlib import Path
import random,json,math,sys,collections
import torch
from torch import nn
# output batch, consumed resources, persistent requirements
R={}
def add(k,n=1,use='',need=''):
    R[k]=(n,{x.split(':')[0]:int(x.split(':')[1]) for x in use.split()},need.split())
add('logs',4);add('planks',4,'logs:1');add('sticks',4,'planks:2')
add('bench',1,'planks:4');add('woodpick',1,'planks:3 sticks:2','bench')
add('stone',6,'','woodpick');add('stonepick',1,'stone:3 sticks:2','bench')
add('furnace',1,'stone:8','bench');add('coal',4,'','woodpick')
add('torches',4,'coal:1 sticks:1');add('food',6)
add('rawiron',4,'torches:1','stonepick');add('iron',4,'rawiron:4 coal:1','furnace')
add('ironpick',1,'iron:3 sticks:2','bench');add('shield',1,'iron:1 planks:6','bench')
add('bucket',1,'iron:3','bench');add('flint');add('lighter',1,'flint:1 iron:1')
add('lava_pool',1,'food:1','ironpick');add('portal',1,'','lava_pool bucket lighter')
add('fortress',1,'food:2','portal shield');add('rods',3,'food:1','fortress shield')
add('pearls',4,'food:2','shield');add('powder',2,'rods:1')
add('eyes',1,'powder:1 pearls:1');add('stronghold',1,'eyes:2 food:2','ironpick')
add('end',1,'eyes:12','stronghold');add('bow',1,'sticks:3 string:3','bench')
add('string',3,'','shield');add('arrows',16,'flint:1 sticks:1 feathers:1');add('feathers',4)
add('crystals',1,'arrows:16 food:2','end bow');add('sword',1,'iron:2 sticks:1','bench')
add('dragon',1,'food:3','crystals sword shield')
keys=list(R)
# coal is the shared fuel slot. Without a seam, smelt logs using planks.
CHAR=dict(R,coal=(1,{'logs':1,'planks':1},['furnace']))
def ordering(recipes):
    def visit(k,seen,order):
        if k in seen:return
        seen.add(k)
        for x in [*recipes[k][1],*recipes[k][2]]:visit(x,seen,order)
        order.append(k)
    result={}
    for g in keys:
        o=[];visit(g,set(),o);result[g]=o[::-1]
    return result
orders=ordering(R);char_orders=ordering(CHAR)
def equipped(bag,k):
    return bag[k] or (k=='woodpick' and (bag['stonepick'] or bag['ironpick'])) or (k=='stonepick' and bag['ironpick'])
def demands(bag,goal,recipes=R):
    # Aggregate all consumers before rounding to recipe batches.
    want=collections.Counter({goal:1});depth={goal:0}
    for k in (char_orders if recipes['coal']==CHAR['coal'] else orders)[goal]:
        n,use,need=recipes[k];count=max(0,(want[k]-bag[k]+n-1)//n)
        if not count:continue
        for x,q in use.items():want[x]+=q*count
        for x in need:
            if not equipped(bag,x):want[x]=max(1,want[x])
        for x in [*use,*need]:depth[x]=max(depth.get(x,0),depth[k]+1)
    return want,depth
def ready_for_end(bag):
    return all(bag[k]>=q for k,q in dict(food=5,arrows=16,bow=1,sword=1,shield=1).items())

def choices(bag,g,recipes=R,preflight=True):
    want,dep=demands(bag,g,recipes)
    actions=[];features=[];scores=[]
    for k,(n,use,need) in recipes.items():
        if not all(bag[x]>=q for x,q in use.items()) or not all(equipped(bag,x) for x in need):continue
        if preflight and bag['end'] and k not in ('crystals','dragon'):continue
        if preflight and g=='dragon' and k=='end' and not ready_for_end(bag):continue
        missing=max(0,want[k]-bag[k])
        actions.append(k)
        features.append([min(32,want[k])/32,min(32,bag[k])/32,min(12,missing)/12,
                         dep.get(k,0)/16,n/16,len(use)/4,len(need)/4,float(k==g),float(k in dep)])
        scores.append((missing>0,dep.get(k,0),missing/n,-keys.index(k)))
    if not actions:return [],[],None
    return actions,features,max(range(len(actions)),key=scores.__getitem__)
def apply(bag,k,recipes=R):
    n,use,need=recipes[k]
    for x,q in use.items():bag[x]-=q
    bag[k]+=n
def start(seed):
    rng=random.Random(seed);b=collections.Counter()
    if seed%3:
        for k in rng.sample(keys[:17],rng.randrange(1,7)):b[k]=rng.randint(1,R[k][0])
    return b
def episode(seed,g,model=None,samples=None,trace=None,interrupt=False,no_coal=False,nested=False,portal_variant=False,fuel_switch=False,gear_loss=False,salvage=False,variable_drops=False,wear=False,preflight=True):
    b=start(seed);losses=[];last='start';waste=0;urgent=None
    recipes=CHAR if no_coal else R
    if portal_variant:
        recipes=recipes.copy()
        search_cost=1+seed%5
        recipes['stronghold']=(1,{'eyes':search_cost,'food':2},['ironpick'])
        recipes['end']=(1,{},['stronghold'])
        inspected=False
    if no_coal:b.pop("coal",None)
    # Partial saves and recovered supplies: keep existing achievements and stock.
    supplies=random.Random(seed+17239)
    if salvage:
        kits=[dict(ironpick=1,bench=1,iron=5),dict(portal=1,shield=1),
              dict(fortress=1,rods=4),dict(stronghold=1,eyes=5),
              dict(end=1,bow=1,arrows=16,shield=1,sword=1,food=5),
              dict(end=1,crystals=1,shield=1,sword=1,food=3)]
        b.update(kits[seed%len(kits)])
        if trace is not None:trace.append(dict(resumed_from=dict(+b)))
    stack=[]
    rng=random.Random(seed+785)
    at=rng.randrange(4,14)
    events={at:rng.choice(['ironpick','shield','bucket']),at+1:'food',rng.randrange(32,46):'torches'} if nested else {}
    lost_kit=False
    # Per-resource random streams keep paired comparisons independent of action order.
    drop_rng={k:random.Random(seed*13+j) for j,k in enumerate(('pearls','rods'))}
    # Synthetic remaining mining batches, independent of actual in-game durability.
    picks=('woodpick','stonepick','ironpick')
    uses={tool:1+(seed+j)%3 for j,tool in enumerate(picks)}
    budget=180 if variable_drops or wear else 125
    for t in range(budget):
        if salvage and t==3 and not b['end']:
            found={x:supplies.randint(1,4) for x in supplies.sample(['iron','sticks','food','pearls','rods','arrows'],3)}
            b.update(found)
            if trace is not None:trace.append(dict(step=t,supplies=found))
        if gear_loss and b['portal'] and not lost_kit:
            lost_kit=True
            removed={k:b[k] for k in ('woodpick','stonepick','ironpick','shield','furnace','bench','food','bucket','sword','bow','torches') if b[k]}
            for k in removed:b[k]=0
            losses.append('kit')
            if trace is not None:trace.append(dict(step=t,lost_kit=removed))

        if fuel_switch and t in (3+seed%8,21+seed%9):
            # A seam disappears or is discovered. Existing fuel stays usable.
            no_coal=not no_coal
            recipes=dict(recipes,coal=(CHAR if no_coal else R)['coal'])
            if trace is not None:trace.append(dict(step=t,seam_available=not no_coal,stored_fuel=b['coal']))
        if portal_variant and b['stronghold'] and not inspected:
            inspected=True
            # Portal occupancy becomes visible only after reaching the room.
            filled=(seed//5)%13
            recipes['end']=(1,{'eyes':12-filled} if filled<12 else {},['stronghold'])
            if trace is not None:trace.append(dict(filled=filled,remaining=12-filled,search_cost=search_cost))
        while urgent and b[urgent]:
            finished=urgent
            urgent=stack.pop() if stack else None
            if trace is not None:trace.append(dict(resume=urgent or g,completed=finished))
        if b[g] and not urgent:return True,t,last,waste,len(losses)
        if preflight and b['end'] and not urgent:
            events.clear()
        if t in events:
            if trace is not None:trace.append(dict(suspended=urgent or g,urgent=events[t]))
            if urgent:stack.append(urgent)
            urgent=events[t];b[urgent]=0
        if interrupt and not urgent and t in (7,26) and not (preflight and b['end']):
            urgent='food' if t==7 else 'ironpick'
            b[urgent]=0
            if trace is not None:trace.append(dict(suspended=g,urgent=urgent))
        if t in (9,25,40) and seed%2 and not (preflight and b['end']):
            available=[x for x in ('sticks','coal','food','iron','stone','eyes','woodpick','furnace') if b[x]]
            if available:
                x=random.Random(seed+t).choice(available);b[x]-=1;losses.append(x)
                if trace is not None:trace.append(dict(lost=x))
        target=urgent or g
        a,f,y=choices(b,target,recipes,preflight)
        if y is None:
            if trace is not None:trace.append(dict(blocked='no_feasible_action',goal=target,stock=dict(+b)))
            return False,t,'blocked',waste,len(losses)
        if samples is not None:samples.append((f,y))
        if model is None:i=y
        else:
            with torch.no_grad():i=int(model(torch.tensor(f)).flatten().argmax())
        k=a[i]
        if not f[i][2]:waste+=1
        if trace is not None:
            want,_=demands(b,target,recipes)
            trace.append(dict(step=t,goal=target,stock=dict(+b),missing=dict(want-b),next='charcoal' if no_coal and k=='coal' else k,requires=recipes[k][2],consume=recipes[k][1]))
        apply(b,k,recipes)
        if wear and k in picks:uses[k]=3 if k=='woodpick' else 4
        if wear and k in ('stone','rawiron','coal') and not (k=='coal' and no_coal):
            tool=next(tool for tool in picks[int(k=='rawiron'):] if b[tool])
            uses[tool]-=1
            if trace is not None:trace[-1].update(mined_with=tool,uses_left=uses[tool])
            if not uses[tool]:
                b[tool]-=1;uses[tool]=3;losses.append(tool)
                if trace is not None:trace.append(dict(step=t,broken=tool))
        if variable_drops and k in drop_rng:
            expected=recipes[k][0]
            got=drop_rng[k].randint(0,expected)
            b[k]+=got-expected
            if trace is not None:trace[-1].update(expected=expected,received=got)

        if k in ('stonepick','ironpick','portal','fortress','stronghold','end','crystals','dragon'):last=k
    return False,budget,last,waste,len(losses)
def network():return nn.Sequential(nn.Linear(9,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
def evaluate(model,offset,n,interrupt=False,no_coal=False,nested=False,portal_variant=False,fuel_switch=False,gear_loss=False,salvage=False,variable_drops=False,wear=False,preflight=True):
    stats=collections.Counter();stuck=collections.Counter()
    for seed in range(offset,offset+n):
        ok,t,stage,waste,loss=episode(seed,'dragon',model,interrupt=interrupt,no_coal=no_coal,nested=nested,portal_variant=portal_variant,fuel_switch=fuel_switch,gear_loss=gear_loss,salvage=salvage,variable_drops=variable_drops,wear=wear,preflight=preflight)
        stats.update(dict(runs=1,completed=int(ok),steps=t,wasted=waste,loss_events=loss,disturbed=int(loss>0),recovered=int(ok and loss>0)))
        if not ok:stuck[stage]+=1
    return dict(stats,stuck=dict(stuck))
def run(folder,it):
    torch.set_num_threads(2);torch.manual_seed(it+543)
    dest=folder/'campaign.json'
    if dest.exists():return
    net=network();previous=None
    for j in range(it-1,0,-1):
        path=folder.parent/f'run-{j:04}'/'campaign.json'
        if path.exists():
            previous=json.loads(path.read_text('utf8'))
            net.load_state_dict({k:torch.tensor(v) for k,v in previous['weights'].items()});break
    rows=[];goals=['dragon','portal','ironpick','end','fortress','dragon','shield','eyes']
    for j in range(128):
        episode(10000000+it*1000+j,goals[j%len(goals)],net if previous and j%4==0 else None,rows)
    for j in range(48):
        episode(30000000+it*1000+j,'dragon',net if previous and j%2 else None,rows,interrupt=True)
    for j in range(32):
        episode(50000000+it*1000+j,"dragon",net if previous and j%2 else None,rows,interrupt=True,no_coal=True)
    for j in range(24):
        episode(65000000+it*1000+j,'dragon',net if previous and j%2 else None,rows,no_coal=True,nested=True)
    for j in range(20):
        episode(81000000+it*1000+j,'dragon',net if previous and j%2 else None,rows,no_coal=True,nested=True,portal_variant=True)
    for j in range(16):
        episode(91000000+it*1000+j,'dragon',net if previous and j%2 else None,rows,
                no_coal=bool(j%4<2),nested=True,portal_variant=True,fuel_switch=True)
    for j in range(16):
        episode(95000000+it*1000+j,'dragon',net if previous and j%2 else None,rows,
                no_coal=bool(j%4<2),nested=True,portal_variant=True,fuel_switch=True,gear_loss=True)
    for j in range(24):
        episode(99000000+it*1000+j,'dragon',net if previous and j%2 else None,rows,
                salvage=True,portal_variant=True,fuel_switch=True)
    # On training seeds only, prefer the shorter successful trajectory when
    # following the fixed recipe priority would regress a known good plan.
    paired=collections.Counter()
    if previous:
        for j in range(32):
            seed=150000000+it*1000+j
            opts=dict(nested=True,portal_variant=True,fuel_switch=bool(j%2))
            if j>=16:
                opts.update(wear=True,gear_loss=True,variable_drops=True)
                paired['wear_pairs']+=1
            teacher=[];student=[]
            ref=episode(seed,'dragon',samples=teacher,**opts)
            trial=episode(seed,'dragon',net,student,**opts)
            if trial[0] and (trial[3],trial[1])<(ref[3],ref[1]):
                paired['student_shorter']+=1
                # Store actual selected indices, never infer them from names.
                for f,y in student:
                    with torch.no_grad():a=int(net(torch.tensor(f)).flatten().argmax())
                    if a!=y and f[a][2]>0:rows.extend([(f,a)]*8)
            elif ref[0] and (not trial[0] or (ref[3],ref[1])<(trial[3],trial[1])):
                paired['planner_shorter']+=1
                rows.extend(teacher)
            else:paired['tie']+=1
    for j in range(24):
        episode(180000000+it*1000+j,'dragon',net if previous and j%2 else None,rows,
                variable_drops=True,nested=True,portal_variant=True,fuel_switch=True)
    for j in range(16):
        episode(210000000+it*1000+j,'dragon',net if previous and j%2 else None,rows,
                wear=True,gear_loss=True,portal_variant=True,variable_drops=True)
    width=max(len(f) for f,y in rows)
    x=torch.tensor([f+[[0.]*9]*(width-len(f)) for f,y in rows])
    y=torch.tensor([i for _,i in rows]);mask=torch.arange(width)[None,:]>=torch.tensor([len(f) for f,_ in rows])[:,None]
    streak=previous.get('rejected_streak',0) if previous else 0
    lr=.003/(2**min(5,streak//2)) if previous else .01
    opt=torch.optim.AdamW(net.parameters(),lr=lr)
    # Preserve proven ordering on genuinely ambiguous steps. Learn hard errors
    # directly from the planner rather than imitating an irrelevant move.
    with torch.no_grad():
        anchor=net(x).squeeze(-1).masked_fill(mask,-1e6).softmax(1) if previous else None
        if previous:
            useful=x[torch.arange(len(y)),anchor.argmax(1),2]>0
            if streak>=4:
                # Train against missing prerequisites without forcing one order
                # when two ready actions both advance the same plan.
                keep=useful & (anchor.amax(1)<.85)
                y=torch.where(keep,anchor.argmax(1),y)
    for epoch in range(5 if previous else 20):
        for ids in torch.randperm(len(y)).split(128):
            out=net(x[ids]).squeeze(-1).masked_fill(mask[ids],-1e6)
            loss=nn.functional.cross_entropy(out,y[ids])
            if previous:
                stable=-(anchor[ids]*out.log_softmax(1)).sum(1)
                loss=loss+(stable*useful[ids]).mean()*(1+min(4,streak))
            opt.zero_grad();loss.backward();opt.step()
    suites={
        'validation':(6000000,48,{}),
        'interrupted':(7200000,32,dict(interrupt=True)),
        'no_coal':(7400000,24,dict(interrupt=True,no_coal=True)),
        'nested':(7600000,24,dict(no_coal=True,nested=True)),
        'portal_variant':(7700000,26,dict(no_coal=True,nested=True,portal_variant=True)),
        'fuel_switch':(7800000,20,dict(nested=True,portal_variant=True,fuel_switch=True)),
        'wear_switch':(7990000,20,dict(wear=True,gear_loss=True,portal_variant=True,variable_drops=True,fuel_switch=True,nested=True)),
        'wear':(7980000,24,dict(wear=True,gear_loss=True,portal_variant=True,variable_drops=True)),
        'variable_drops':(7970000,26,dict(variable_drops=True,nested=True,portal_variant=True,fuel_switch=True)),
        'salvage':(7950000,30,dict(salvage=True,portal_variant=True,fuel_switch=True)),
        'gear_loss':(7900000,20,dict(nested=True,portal_variant=True,fuel_switch=True,gear_loss=True))}
    def score(r):return (r['completed'],-r['wasted'],-r['steps'])
    def test(k):
        offset,n,options=suites[k]
        return evaluate(net,offset,n,**options)
    candidate={k:test(k) for k in suites}
    report=candidate['validation']
    baseline={}
    if previous:
        proposed={k:v.clone() for k,v in net.state_dict().items()}
        net.load_state_dict({k:torch.tensor(v) for k,v in previous['weights'].items()})
        baseline={k:previous[k] if previous.get('preflight_version')==2 and k in previous else test(k) for k in suites}
    regressions=[k for k in baseline if score(candidate[k])<score(baseline[k])]
    accepted=not regressions
    if previous and accepted:net.load_state_dict(proposed)
    trace=[];episode(8000001,'dragon',net,trace=trace,no_coal=True,**suites['gear_loss'][2])
    obj=dict(mode='offline symbolic prerequisites + learned ranking',run=it,examples=len(rows),candidate=report,
             accepted=accepted,regressions=regressions,candidate_metrics=candidate,
             weights={k:v.tolist() for k,v in net.state_dict().items()},trace=trace)
    obj.update(candidate if accepted else baseline)
    obj['preflight_version']=2
    obj['learning_rate']=lr
    obj['paired_training']=dict(paired)
    obj['rejected_streak']=0 if accepted else streak+1
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(obj),encoding='utf8');tmp.replace(dest)
    print('Campaign',len(rows),report,flush=True)
if __name__=='__main__':
    folder=Path(sys.argv[1]);folder.mkdir(exist_ok=True,parents=True)
    run(folder,int(sys.argv[2]))
