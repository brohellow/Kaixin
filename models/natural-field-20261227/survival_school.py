"""Frozen inventory encoding and eligibility masks for field inference."""
import functools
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
