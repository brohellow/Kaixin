"""Local, stateful natural-world Kaixin policy; no game launch, model replacement or service writes."""
from pathlib import Path
import hashlib,json,sys
BASE=Path(__file__).resolve().parent
config=json.loads((BASE/'policy-manifest.json').read_text(encoding='utf8'))
def load_file(name):
    raw=(BASE/name).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=config['sha256'][name]:raise ValueError('Unexpected model file: '+name)
    return raw
for name in config["sha256"]:load_file(name)
sys.path.insert(0,str(BASE))

from natural_field import FieldProgression
from score import estimate
class KaixinField:
    def __init__(self,seed):
        self.seed=int(seed)
        self.agent=FieldProgression(self.seed,json.loads(load_file("opening.json")),json.loads(load_file("upgrade.json")),"field")
        self.last=0
    def decide(self,s):
        if not isinstance(s,dict) or s.get('requestId')!=self.last+1:
            raise ValueError('需要同一真实世界按顺序传入的请求，首次 requestId 应为 1')
        if not s.get('choices') or 'pause' not in s['choices'] or not all(k in s for k in ("health","hunger","inventory","position","tick","threat","lastOutcome")):
            raise ValueError("请求缺少安全状态或合法动作")
        a,src,m=self.agent.choose(s)
        if a not in s["choices"]:raise ValueError("无法核实动作合法性")
        self.last=s["requestId"]
        r=dict(world="normal-natural",natural_policy="progression-v1",action=a,state=s,**m)
        prediction=estimate(r) if a=="wood" else None
        return dict(requestId=self.last,goal=a,source=src,reason=m["goal_reason"],shadow=prediction,metadata=m)
if __name__=="__main__":
    directory=Path(sys.argv[1]) if len(sys.argv)>1 else BASE.parents[2]/'.build'/config['example']
    if len(sys.argv)==1 and not directory.is_dir():
        print('模型校验成功。演示轨迹留在训练电脑，请指定已完成的普通自然局目录。');sys.exit(0)
    if directory.is_file():directory=directory.parent
    h=json.loads((directory/'holdout.json').read_text(encoding='utf8'))
    s=json.loads((directory/'natural-summary.json').read_text(encoding='utf8'))
    inputs=(directory/'kaixin.jsonl').read_bytes()
    if not (h['seed']==s['seed'] and h['world']=='normal-natural' and h['goal']=='ordinary_survival' and h['empty_start'] and not h['fixtures'] and not h['bonus_chest']
            and s['record_complete'] and s['evidence_sha256']['decisions']==hashlib.sha256(inputs).hexdigest()
            and s['evidence_sha256']['holdout']==hashlib.sha256((directory/'holdout.json').read_bytes()).hexdigest()):
        raise ValueError('无法核对该局来源')
    agent=KaixinField(h['seed']);actual=0;count=0
    print('真实轨迹只读回放，观察模型在已记录状态中选择的动作。不运行游戏，不把回放当成新成绩。')
    for line in inputs.splitlines():
        g=json.loads(line)
        if g.get('request_replayed'):continue
        decision=agent.decide(g['state']);count+=1
        match=decision["goal"]==g['action'];actual+=match
        print('%3d 刻%5d  %-20s  %s  %s'%(count,g['state']['tick'],decision['goal'],decision['source'],
            '采木预计完成概率 %.1f%%'%(100*decision['shadow']['wood_completion_probability']) if decision['shadow'] else ''))
        if not match:
            print('与历史动作发生分歧，停止回放以免把原动作结果归给新选择。');break
    print('种子',h['seed'],'已核对',count,'次请求，其中',actual,'次与原动作相同。')
