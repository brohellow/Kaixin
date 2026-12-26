"""Evaluate the already frozen local candidate on observations. Never executes actions."""
from mc_basics import ROOT, TASK, json, lines, load_games, score, save
import hashlib
def main():
    from kaixin_sync import ingest
    ingest()
    folder=ROOT/'candidate'
    model=(folder/'policy.json').read_bytes()
    policy=json.loads(model)
    seen=set(r['id'] for r in lines(folder/'data.jsonl') if r['split']=='train')
    rows,worlds=load_games()
    observations=[]
    for row in rows:
        if row['split']!='probe':continue
        s=row['state'];result=score(policy,s)
        if row['id'] in seen:tag='重复观察'
        elif len(s['choices'])==1:tag='单一选项'
        elif result['suggestion'] is None:tag='交回 Qwen'
        else:tag='可比较'
        observations.append(dict(**row,**result,tag=tag))
    comparable=[o for o in observations if o['tag']=='可比较']
    same=sum(o['suggestion']==o['action'] for o in comparable)
    save(folder/'replay.jsonl',observations)
    lines_out=['# 本机小模型 · 实机旁路回放','','模型只给建议。实机决策、游戏动作验收均来自本地 qwen3:8b。数字比较两者的选择，一致率不代表通关率。原木距离为请求附近一刻的空间直线距离，未计障碍。','','权重 SHA256 '+hashlib.sha256(model).hexdigest(),'',
        f'记录 {len(observations)} 次动作。可比较 {len(comparable)} 次，其中 {same} 次与 Qwen 一致。单一选项、缺少输入和训练集中已出现的状态单独记录。','',
        '|回合|Qwen 实机判定|动作记录|单一选项|交回 Qwen|重复观察|可比较|其中一致|','|---|---|---|---|---|---|---|---|']
    for game in worlds:
        if not game['probe']:continue
        items=[r for r in observations if r['file']==game['file']]
        values=[sum(r['tag']==tag for r in items) for tag in ('单一选项','交回 Qwen','重复观察','可比较')]
        values.append(sum(r['suggestion']==r['action'] and r['tag']=='可比较' for r in items))
        lines_out.append('|'+game['case']+' · '+game['file'][:13]+'|'+game['verdict']+'|'+str(len(items))+'|'+'|'.join(map(str,values))+'|')
    lines_out+=['','## 逐次对照','','|回合|刻|Qwen|小模型建议|分类|','|---|---|---|---|---|']
    for o in observations:
        lines_out.append('|{}|{}|{}|{}|{}|'.format(o['file'][:13],o['tick'],o['action'],o['suggestion'] or o.get('reason',''),o['tag']))
    (folder/'replay.md').write_text('\n'.join(lines_out)+'\n',encoding='utf8')
    print('\n'.join(lines_out[:15]))
if __name__=='__main__':main()
