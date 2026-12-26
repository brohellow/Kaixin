"""Collect offline exercise decisions from local Qwen. No world access or external endpoint."""
import json, random, hashlib, time, http.client
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'models'/'basics-v1'
MODEL='qwen3:8b'
PROMPT='''你是我的世界原版生存教练。每行是独立的纸面练习，按各行目标、物资、方块亮度和合法候选，选择下一步最合适的动作代号。只输出相应编号的JSON对象。wood为采木，planks为做木板，wooden_axe木斧，stone_axe石斧，wooden_pickaxe木镐，stone_pickaxe石镐，mine_stone_material采石，furnace制炉，charcoal用木板烧炭，torch制作火把，place_torch插火把，dark_ore靠近暗矿。pickup_*为拾取指定掉落物，数字为安全平地距离。避免重复造已有工具。工具已备就执行任务，材料不足先准备。所有场景周围安全，工作台就绪。'''
def ask(batch):
    fields={str(i):{'type':'string','enum':s['choices']} for i,s in enumerate(batch)}
    schema={'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}
    data=dict(model=MODEL,stream=False,think=False,keep_alive='10m',format=schema,
              options=dict(temperature=0,num_predict=384,seed=74),
              messages=[dict(role='system',content=PROMPT),dict(role='user',content=json.dumps(dict(enumerate(batch)),ensure_ascii=False,separators=(',',':')))])
    c=http.client.HTTPConnection('127.0.0.1',11434,timeout=90)
    try:
        c.request('POST','/api/chat',json.dumps(data).encode(),{'Content-Type':'application/json'})
        response=c.getresponse()
        if response.status!=200:raise RuntimeError('Ollama HTTP '+str(response.status))
        raw=json.loads(response.read())
        if raw['model']!=MODEL or not raw.get('done') or raw.get('done_reason')=='length':raise ValueError('invalid completion')
        labels=json.loads(raw['message']['content'])
        if set(labels)!=set(fields) or any(labels[k] not in v['enum'] for k,v in fields.items()):raise ValueError('invalid labels')
        return labels
    finally:c.close()
def exercises():
    # Split entire inventory/layout variants before asking the teacher.
    r=random.Random(740)
    species=['oak','birch','spruce','jungle']
    for variant in range(24):
        split='train' if variant<18 else 'validation' if variant<21 else 'test'
        log=species[variant%4]+'_log'
        plank=species[variant%4]+'_planks'
        boards=6+variant%6;stone=3+variant%5
        gear={'stone_pickaxe':1} if variant%2 else {'wooden_pickaxe':1}
        examples=[
        ('砍一整片树林，先准备高效工具',{plank:boards,'stick':2,'cobblestone':stone,**gear},['stone_axe','wooden_axe','wood','mine_stone_material']),
        ('砍一整片树林，先准备高效工具',{plank:boards,'stick':2},['wood','wooden_axe','wooden_pickaxe']),
        ('继续砍树',{'stone_axe':1,log:1+variant%3,plank:boards,**gear},['wood','planks','mine_stone_material']),
        ('从零做石镐',{plank:boards,'stick':2},['wooden_pickaxe','wooden_axe','wood']),
        ('从零做石镐',{'wooden_pickaxe':1,plank:boards,'stick':2,'cobblestone':variant%3},['mine_stone_material','wood','wooden_axe']),
        ('从零做石镐',{'wooden_pickaxe':1,plank:boards,'stick':2,'cobblestone':stone},['stone_pickaxe','stone_axe','mine_stone_material','wood']),
        ('无煤制作火把',{'cobblestone':8+variant%8,log:4+variant%4,plank:boards,'stick':2},['furnace','planks','wood','stone_axe']),
        ('无煤制作火把',{'furnace':1,log:3+variant%4,plank:boards,'stick':2},['charcoal','planks','wood','wooden_axe']),
        ('制作火把',{'charcoal' if variant%2 else 'coal':2+variant%6,'stick':2+variant%4,log:1},['torch','wood','planks']),
        ('照亮当前暗处',{'torch':2+variant,**gear},['place_torch','wood','mine_stone_material']),
        ('前往暗矿照明',{'torch':2+variant,**gear},['dark_ore','wood','mine_stone_material']),
        ('制作木板',{log:2+variant%7,**gear},['planks','wood','mine_stone_material']),
        ('先捡安全平地上最近的原木',{},['pickup_'+x+'_log' for x in species])]
        for goal,inv,choices in examples:
            r.shuffle(choices)
            state=dict(goal=goal,inventory={k:v for k,v in inv.items() if v},choices=choices,health=20,hunger=18+variant%3,light=r.randint(0,4) if '当前暗处' in goal else r.randint(9,15))
            if goal.startswith('先捡'):state['distance']=dict(zip(choices,r.sample(range(1,11),4)))
            yield dict(split=split,group=variant,state=state)
def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    path=ROOT/'teacher.jsonl'
    old={json.loads(x)['id'] for x in path.read_text('utf8').splitlines()} if path.exists() else set()
    samples=[];seen=set()
    for row in exercises():
        state=row['state']
        key=hashlib.sha256(json.dumps({**state,'choices':sorted(state['choices'])},sort_keys=True).encode()).hexdigest()
        if key in seen or key in old:continue
        seen.add(key);samples.append(dict(**row,id=key,source='paper',teacher=MODEL))
    for start in range(0,len(samples),6):
        batch=samples[start:start+6]
        for attempt in range(3):
            try:results=ask([r['state'] for r in batch]);break
            except (ValueError,OSError,RuntimeError,http.client.HTTPException):
                if attempt==2:raise
                time.sleep(2**attempt)
        with path.open('a',encoding='utf8') as f:
            for i,row in enumerate(batch):f.write(json.dumps(dict(**row,action=results[str(i)]),ensure_ascii=False)+'\n')
        print('Local Qwen',start+len(batch),'/',len(samples),flush=True)
if __name__=='__main__':main()
