"""Local-only Kaixin field model. Reads a saved real request or trajectory, never starts a game."""
import hashlib,json,sys,math,argparse
from pathlib import Path
BASE=Path(__file__).resolve().parent
def verified(name):
    p=BASE/name
    raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=manifest['sha256'][name]:raise ValueError("文件校验失败 "+name)
    return raw
manifest=json.loads((BASE/'manifest.json').read_text(encoding='utf-8'))
verified("field_forecast.py")
import field_forecast as net
wood=json.loads(verified('wood.json'))
terrain=json.loads(verified('terrain.json'))
assert wood['inference_sha256']==manifest['sha256']['field_forecast.py']
assert tuple(wood['heads']['wood']['feature_names'])==net.FEATURES
def estimate(record):
    s=record.get('state',{})
    meta=record.get('progression')
    if (record.get('world')!='normal-natural' or record.get('natural_policy')!='progression-v1'
            or not isinstance(meta,dict) or record.get('request_replayed')
            or not isinstance(s.get('choices'),(list,dict)) or 'wood' not in s['choices']
            or s.get('threat') or s.get('hazard') or s.get('health',0)<14 or s.get('hunger',0)<9):
        return None
    if not all(k in s for k in ('groundBlock','biome','safeLocalNeighbors','safeLocalLowestStep','inventory','directReachCoverage','position','requestId','tick','light','openSky','onGround','inWater','daylight')):return None
    if record.get("outcome_model_used"):
        meta=dict(meta,explore_attempts=dict(meta['explore_attempts']))
        meta['explore_attempts'][record['explore_group']]-=1
    f=net.features(s,meta,'wood')
    if f is None or not all(math.isfinite(v) for v in f):return None
    z=[f[net.FEATURES.index(k)] for k in terrain['feature_names']]
    return {'request':s['requestId'],'tick':s['tick'],'actual_choice':record['action'],
            'wood_completion_probability':net.predict(wood['heads']['wood'],f),
            'terrain_only_score':net.predict(terrain,z),'mode':'shadow_only'}
def run(path):
    p=Path(path).resolve(strict=True)
    if p.is_dir():p=p/'kaixin.jsonl'
    if p.name!='kaixin.jsonl':raise ValueError("请指定真实自然生存局目录或 kaixin.jsonl")
    h=json.loads((p.parent/'holdout.json').read_text(encoding="utf8"))
    s=json.loads((p.parent/'natural-summary.json').read_text(encoding="utf8"))
    if not (h.get('world')=='normal-natural' and h.get('goal')=='ordinary_survival' and h.get('empty_start') and h.get('fixtures') is False and h.get('bonus_chest') is False
            and h['seed']==s.get('seed') and s.get('record_complete') and hashlib.sha256(p.read_bytes()).hexdigest()==s['evidence_sha256']['decisions']
            and hashlib.sha256((p.parent/'holdout.json').read_bytes()).hexdigest()==s['evidence_sha256']['holdout']):
        raise ValueError('缺少完整、可核验的普通生存决策证据')
    count=0
    for line in p.read_text(encoding='utf8').splitlines():
        if not line.strip():continue
        out=estimate(json.loads(line))
        if out is not None:
            print(json.dumps(out,ensure_ascii=False));count+=1
    print(f"种子 {h['seed']}，可评分请求 {count}。只读预测，不会代替游戏决策。")
if __name__=="__main__":
    parser=argparse.ArgumentParser(description="开心自然生存候选，读取一局已完成的真实轨迹")
    parser.add_argument('world',nargs='?',help='自然局目录或 kaixin.jsonl')
    args=parser.parse_args()
    if args.world:run(args.world)
    else:
        examples=manifest['local_examples']
        print('只读演示，使用已归档的真实局。输入其他局可用 python -B -X utf8 score.py 目录')
        d=BASE.parents[2]/'.build'/examples[0]
        if d.is_dir():run(d)
        else:print('权重校验成功。请指定本机已有的真实自然局目录。')
