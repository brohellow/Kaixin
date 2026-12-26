"""Independent per-state local teacher pass with reversed choice order."""
import time, json
from mc_teacher import ROOT, MODEL, ask
import mc_teacher
def main():
    mc_teacher.PROMPT += '''
本次只判断一个局面。选择直接推进目标且少消耗的动作，优先检查现有物资。工作台自动制作木棍等中间件；光线暗且有火把时可直接照明。石质工具需要3圆石和2木棍，木质工具需要3木板和2木棍；先采石需要镐。大量伐木工具效率石斧高于木斧，镐不能替代斧。无煤可用8圆石制炉，再用熔炉、原木和木板烧木炭，木炭或煤和棍制火把。若目标是前往暗处且已有火把，考虑已知暗矿位置。不要为已有材料重复采集。'''
    target=ROOT/'individual.jsonl'
    seen={json.loads(s)['id'] for s in target.read_text('utf8').splitlines()} if target.exists() else set()
    for k,line in enumerate((ROOT/'teacher.jsonl').read_text('utf8').splitlines()):
        item=json.loads(line)
        if item['id'] in seen:continue
        state=item['state']
        for attempt in range(3):
            try:
                goal=ask([{**state,'choices':state['choices'][::-1]}])['0']
                break
            except (ValueError,RuntimeError,OSError):
                if attempt==2:raise
                time.sleep(2)
        with target.open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(id=item['id'],teacher=MODEL,action=goal))+'\n')
        if k%25==0:print('Reviewed',k+1,flush=True)
if __name__=='__main__':main()
