"""Small offline curriculum. Costs are relative teaching assumptions, not Minecraft ticks."""
from pathlib import Path
import random,heapq,functools,json,hashlib,itertools
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'models'/'survival-v2'
GOALS={'axe':'制作石斧','pick':'开局升级石镐','light':'无煤制作火把并前往暗矿照明','iron':'熔铁并做铁镐','logs':'用合适的工具采集一批原木'}
def task(s):
    g=s.get('goal') or s.get('stage','')
    if any(x in g for x in ('铁器','铁镐','熔铁')):return 'iron'
    if '石斧' in g:return 'axe'
    if any(x in g for x in ('木板','制板')) and not any(x in g for x in ('火把','照明','矿前')):return 'boards'
    if any(x in g for x in ('砍','伐木','收集原木','采集一批原木')):return 'logs'
    if any(x in g for x in ('矿前','火把','照明','暗矿')):return 'light'
    if '镐' in g or '开局' in g:return 'pick'
    if '捡' in g or '拾取' in g:return 'pickup'
    return 'unknown'
def squash(a):return 'pickup_log' if a.startswith('pickup_') and a.endswith('_log') else a
def slots(s):
    inv=s['inventory']
    L=sum(v for k,v in inv.items() if k.endswith('_log') or k=='log')
    P=sum(v for k,v in inv.items() if k.endswith('_planks') or k=='planks')
    R=sum(inv.get(k,0) for k in ('cobblestone','cobbled_deepslate','blackstone','stone_material'))
    pick=max([i for i,kind in enumerate(('','wooden','stone','iron','diamond','netherite')) if not i or inv.get(kind+'_pickaxe',0)])
    axe=max([i for i,kind in enumerate(('','wooden','stone','iron','diamond','netherite')) if not i or inv.get(kind+'_axe',0)])
    return (L,P,inv.get('stick',0),R,int(bool(inv.get('crafting_table') or s.get('tableNearby'))),min(3,pick),min(2,axe),
            int(bool(inv.get('furnace') or s.get('furnaceNearby'))),inv.get('coal',0)+inv.get('charcoal',0),inv.get('torch',0),
            inv.get('raw_iron',0),inv.get('iron_ingot',0),int(s['light']<=6 and not s.get('openSky',False)),int('pickup_stick' in s['choices']))
@functools.lru_cache(80000)
def moves(state):
    l,p,s,r,t,k,a,f,c,h,u,i,d,z=state
    m={}
    def edge(name,cost,**kw):
        v=list(state)
        for key,num in kw.items():v['lpsrtkafchuidz'.index(key)]=num
        m[name]=(cost,tuple(v))
    if l<8:edge('wood',(25,11,6)[a],l=l+4)
    if l and p<12:edge('planks',1,l=l-1,p=p+4)
    if z and s<3:edge('pickup_stick',3,s=s+1,z=0)
    if k and r<12:edge('mine_stone_material',15 if k==1 else 9,r=r+8)
    # Workshop can produce missing sticks and place one reusable bench within a macro.
    for item,level,amount in [('wooden_pickaxe',1,k),('stone_pickaxe',2,k),('stone_axe',2,a),('wooden_axe',1,a),('iron_pickaxe',3,k),('furnace',0,f)]:
        if amount>=max(1,level) or level==1 and item=='wooden_axe' and r>=3:continue
        stick=2 if level else 0
        wood=(0 if t else 4)+(2 if s<stick else 0)+(3 if level==1 else 0)
        stone=8 if not level else 3 if level==2 else 0
        if wood>p or stone>r or (level==3 and i<3):continue
        out={'p':p-wood,'t':1,'s':s-stick+(4 if s<stick else 0),'r':r-stone}
        if not level:out['f']=1
        elif item.endswith('_axe'):out['a']=level
        else:out['k']=level
        if level==3:out['i']=i-3
        edge(item,2+(not t)+int(s<stick),**out)
    if f and l and p and c<2:edge('charcoal',5,l=l-1,p=p-1,c=c+1)
    if c and (s or p>=2) and h<4:edge('torch',1+(not s),c=c-1,h=h+4,p=p-(0 if s else 2),s=s-1 if s else 3)
    if h and not d:edge('dark_ore',4,d=1)
    if h and d:edge('place_torch',1,h=h-1,d=2)
    if k>=2 and u<3 and i<3:edge('mine_raw_iron',14,u=u+3)
    if f and u>=3 and c and i<3:edge('smelt',7,u=u-3,c=c-1,i=i+3)
    return m
# Non-negative, goal-specific search; do not teach resource loops.
RELEVANT={
 'pick':{'wood','planks','wooden_pickaxe','stone_pickaxe','mine_stone_material','pickup_stick'},
 'axe':{'wood','planks','wooden_pickaxe','stone_axe','mine_stone_material','pickup_stick'},
 'logs':{'wood','stone_axe','wooden_axe','pickup_stick','planks'},
 'light':{'wood','planks','wooden_pickaxe','mine_stone_material','furnace','charcoal','torch','dark_ore','place_torch','pickup_stick'},
 'iron':{'wood','planks','wooden_pickaxe','stone_pickaxe','mine_stone_material','furnace','charcoal','mine_raw_iron','smelt','iron_pickaxe','pickup_stick'}}
def complete(g,v,act):
    if g=='logs':return act=='wood'
    return {'pick':v[5]>=2,'axe':v[6]>=2,'light':v[12]==2,'iron':v[5]>=3}[g]
def plan(g,start):
    seq=itertools.count()
    todo=[(0,0,next(seq),start,())];best={start:0}
    while todo and len(best)<2500:
        cost,_,_,v,path=heapq.heappop(todo)
        if path and complete(g,v,path[-1]):return path
        if cost!=best[v]:continue
        for act,(c,w) in moves(v).items():
            if act not in RELEVANT[g]:continue
            if cost+c>=best.get(w,1e6):continue
            best[w]=cost+c
            heapq.heappush(todo,(cost+c,len(path)+1,next(seq),w,path+(act,)))
    return ()
def scenario(seed):
    r=random.Random(seed);g=list(GOALS)[seed%5]
    k=r.choice([0,1,2] if g!='pick' else [0,1])
    a=0 if g=='axe' else r.choice([0,0,1,2])
    s=(r.choice([0,1,2,4,6]),r.choice([0,1,2,4,6,9]),r.choice([0,0,1,2,4]),r.choice([0,2,3,5,8,11]),r.randrange(2),k,a,
       r.randrange(2),r.choice([0,0,1,3]),r.choice([0,0,0,4]),r.choice([0,3]) if g=='iron' else 0,r.choice([0,0,3]) if g=='iron' else 0,r.randrange(2),r.randrange(2))
    if g=='logs' and s[0]>=4:s=(s[0]%4,)+s[1:]
    return g,s
def observation(g,v,seed):
    r=random.Random(seed);l,p,s,stone,t,k,a,f,c,h,u,i,d,z=v
    species=r.choice(['oak','birch','spruce','jungle','dark_oak','acacia'])
    bag={species+'_log':l,species+'_planks':p,'stick':s,'cobblestone':stone,'charcoal':c,'torch':h,'raw_iron':u,'iron_ingot':i}
    if k:bag[('','wooden','stone','iron')[k]+'_pickaxe']=1
    if a:bag[('','wooden','stone')[a]+'_axe']=1
    choices=list(moves(v));r.shuffle(choices)
    return dict(goal=GOALS[g],choices=choices,inventory={key:n for key,n in bag.items() if n},health=20,hunger=19,tableNearby=bool(t),furnaceNearby=bool(f),light=r.randint(0,5) if d else r.randint(9,15))
def generate(n=7500):
    OUT.mkdir(exist_ok=True,parents=True)
    seen=set();rows=[]
    for seed in range(n):
        g,start=scenario(seed)
        route=plan(g,start)
        if not route:continue
        v=start
        for index,act in enumerate(route):
            key=(g,v)
            if key not in seen and len(moves(v))>1:
                seen.add(key)
                # Group by normalized resources across goals; wood species cannot leak duplicates.
                gid=hashlib.sha256(str(v).encode()).hexdigest()
                split=int(gid[:8],16)%10
                rows.append(dict(state=observation(g,v,seed),action=act,source='planner',group=gid[:16],seed=seed,remaining=len(route)-index,split='test' if split==0 else 'validation' if split==1 else 'train'))
            v=moves(v)[act][1]
    for seed in range(1200):
        rng=random.Random(seed+69000)
        choices=['pickup_'+x+'_log' for x in rng.sample(['oak','spruce','jungle','birch','dark_oak','acacia'],rng.randint(2,5))]
        dist=dict(zip(choices,rng.sample(range(1,16),len(choices))))
        group=hashlib.sha256(str(sorted(dist.values())).encode()).hexdigest()
        split=int(group[:8],16)%10
        rows.append(dict(state=dict(goal='拾取最近的原木',inventory={},choices=choices,distance=dist,health=20,hunger=20,light=12),action=min(dist,key=dist.get),source='flat_ground',group=group[:16],seed=seed,remaining=1,split='test' if split==0 else 'validation' if split==1 else 'train'))
    p=OUT/'planner.jsonl';tmp=p.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in rows),encoding='utf8');tmp.replace(p)
    print('planner',len(rows),p.stat().st_size,flush=True)
if __name__=='__main__':generate()
