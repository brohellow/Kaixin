"""One local Qwen opinion per sampled state. Keep disagreements for inspection."""
import json,random,hashlib,time
from collections import defaultdict
from survival_school import OUT
import mc_teacher
def main():
    mc_teacher.PROMPT='''你是原版 Minecraft 生存决策老师。仅决定字典中第0项的下一动作。goal是玩家目标、inventory是持有数，tableNearby、furnaceNearby指附近是否可用。light<=6为暗处。只选choices中的一个动作。wood采木、planks转木板、pickup_stick顺手捡一根木棍，(wooden/stone/iron)_(pickaxe/axe)制作对应镐或斧，mine_stone_material挖石，mine_raw_iron采粗铁，smelt熔铁，furnace制炉，charcoal木板烧原木，torch做火把，dark_ore前往暗矿，place_torch插火把。工具制作会补工作台和木棍。不要重复制作已拥有的工具。按目标、当前材料和行动成本选择，不给解释。'''
    pool=defaultdict(list)
    for line in (OUT/'planner.jsonl').read_text(encoding='utf8').splitlines():
        r=json.loads(line)
        if r['source']=='planner' and r['split'] in ('train','test'):pool[r['split'],r['action']].append(r)
    path=OUT/'qwen_review.jsonl'
    seen={json.loads(x)['id'] for x in path.read_text('utf8').splitlines()} if path.exists() else set()
    rng=random.Random(80);items=[]
    for (split,act),rows in sorted(pool.items()):items+=rng.sample(rows,min(8 if split=='train' else 4,len(rows)))
    for i,r in enumerate(items):
        key=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()[:20]
        if key in seen:continue
        for attempt in range(3):
            try:label=mc_teacher.ask([r['state']])['0'];break
            except (OSError,ValueError,RuntimeError):
                if attempt==2:raise
                time.sleep(2)
        with path.open('a',encoding='utf8') as f:f.write(json.dumps(dict(**r,teacher=mc_teacher.MODEL,id=key,opinion=label),ensure_ascii=False)+'\n')
        if i%32==0:print(i,len(items),flush=True)
if __name__=='__main__':main()
