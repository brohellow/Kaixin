"""Ephemeral isolated lab endpoint. Kaixin selects actions, Ollama judges evidence."""
import json,threading,http.client,traceback,hashlib
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from survival_school import ROOT,squash
from train_survival import rank
import collections

def natural_explore_needed(state,attempts):
    """Only recover a real, evidenced wood-search failure in a healthy ordinary-world opening."""
    legal=list(state.get("choices",[]))
    if attempts>=4 or "explore" not in legal or "wood" in legal:
        return False
    if state.get("threat") or state.get("health",0)<16 or state.get("hunger",0)<14:
        return False
    if any(a in legal for a in ("return","recover","shore","douse","retreat","thaw","retrieve")):
        return False
    inv=state.get("inventory",{})
    if any(inv.get(k+"_pickaxe",0) for k in ("wooden","stone","iron","diamond","netherite")):
        return False
    logs=sum(v for k,v in inv.items() if k.endswith("_log") or k=="log")
    boards=sum(v for k,v in inv.items() if k.endswith("_planks") or k=="planks")
    required=3+(0 if state.get("tableNearby") or inv.get("crafting_table") else 4)+(0 if inv.get("stick",0)>=2 else 2)
    if logs*4+boards>=required:
        return False
    recent=state.get("recent",[])
    if recent and isinstance(recent[0],str):recent=[recent]
    failures=[r[1] for r in recent if isinstance(r,(list,tuple)) and len(r)>=2 and r[0]=="failure" and isinstance(r[1],str)]
    wood_fails=sum(x.startswith("wood · ") and "没有可达的带树冠原木" in x for x in failures)
    return wood_fails>=2 and not any(x.startswith("explore · ") for x in failures)

def start_lab(work,scene,empty,trained=False,natural=False,natural_policy="baseline",natural_seed=None):
    if natural_policy not in ("baseline","explore-v1","progression-v1") or not natural and natural_policy!="baseline":
        raise ValueError("Invalid natural policy")
    night=ROOT/'night'
    latest=next((d.parent for d in sorted(night.glob('run-*/done'),reverse=True) if (d.parent/'campaign.json').exists()),None)
    package=ROOT/'models'/'natural-field-20261227'
    packaged=natural and trained and not all(p.is_file() for p in (night/'best.json',night/'real-pilot/policy.json'))
    path=package/'upgrade.json' if packaged else ROOT/json.loads((night/'best.json').read_text())['policy']
    original=path
    upgrade=json.loads(original.read_text("utf8"))
    if trained:
        path=package/'opening.json' if packaged else night/'real-pilot/policy.json'
    policy=json.loads(path.read_text('utf8'))
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (original,path)} if natural else {}
    if not natural and not trained and empty:
        from campaign_school import network,choices,torch
        net=network();net.load_state_dict({k:torch.tensor(v) for k,v in json.loads((latest/'campaign.json').read_text())['weights'].items()})
    progression=None
    if natural_policy=="progression-v1":
        if natural_seed is None:raise ValueError("Progression requires a real natural world seed")
        from natural_progression import NaturalProgression
        import os
        arm=os.environ.get("KAIXIN_TRIAL_ARM","base")
        if arm=="base":
            progression=NaturalProgression(natural_seed,policy,upgrade)
        else:
            from natural_field import FieldProgression
            # For the terrain-only trial both arms run the same Python controller. The
            # experimental arm changes only the choice among already verified BFS nodes.
            effective="field" if arm=="learned" and os.environ.get("KAIXIN_TERRAIN_ONLY")=="1" else arm
            progression=FieldProgression(natural_seed,policy,upgrade,effective)
    progression_lock=threading.Lock()
    progression_cache=None
    record_lock=threading.Lock()
    explore_attempts=0
    def decide(s):
        nonlocal explore_attempts
        opts=list(s['choices']);bag=s.get('inventory',{})
        if s.get('health',0)<14 or s.get('hunger',0)<9 or s.get('threat'):return 'pause','safety'
        if natural:
            # Ordinary SurvivalRun supplies live inventory/stage/legal choices, not fixture test fields.
            # Hold the initial stone-pick objective explicitly; this is a model ranker, not an oracle.
            from survival_school import RELEVANT,moves,slots
            if any(a in opts for a in ('return','recover','shore','douse','retreat','thaw','retrieve')):
                return 'pause','natural-safety-abstain'
            selected=upgrade if bag.get('wooden_pickaxe') else policy
            view=dict(s,goal='开局升级石镐',choices=opts)
            allowed=RELEVANT['pick'].intersection(moves(slots(view)))
            view['choices']=[a for a in opts if squash(a) in allowed and squash(a) in selected['actions']]
            result=rank(selected,view)
            source='natural-survival-upgrade' if selected is upgrade else 'natural-real-pilot'
            if result:return result[0],source
            if natural_policy=="explore-v1" and natural_explore_needed(s,explore_attempts):
                explore_attempts+=1
                return "explore","natural-explore-rule-v1"
            return 'pause','natural-abstain'
        if trained:
            from train_lab import state
            adapted=state(s)
            if s['test'].startswith('A09 空手升级') and bag.get('wooden_pickaxe'):
                adapted['choices']=[a for a in opts if a in ('mine_stone_material','stone_pickaxe','wood','planks')]
                result=rank(upgrade,adapted)
                return (result[0],'survival-upgrade') if result else ('pause','abstain')
            result=rank(policy,adapted)
            return (result[0],'real-pilot') if result else ('pause','abstain')
        if empty:
            b=collections.Counter(logs=sum(v for k,v in bag.items() if k.endswith('_log')),
                planks=sum(v for k,v in bag.items() if k.endswith('_planks')),sticks=bag.get('stick',0),
                bench=int(bool(s.get('tableNearby') or bag.get('crafting_table'))))
            act,feat,_=choices(b,'woodpick')
            mapping={'logs':'wood','planks':'planks','woodpick':'wooden_pickaxe','bench':'wooden_pickaxe','sticks':'wooden_pickaxe'}
            candidates=[(mapping[a],f) for a,f in zip(act,feat) if a in mapping and mapping[a] in opts and f[2]>0]
            if candidates:
                with torch.no_grad():idx=int(net(torch.tensor([f for _,f in candidates])).flatten().argmax())
                return candidates[idx][0],'campaign'

        goal={'1':'拾取原木','2':'矿前照明','6':'伐木'}[scene]
        allowed={'1':{'pickup_log'},'6':{'wood','stone_axe'},'2':{'wood','planks','furnace','charcoal','torch','dark_ore','place_torch'}}[scene]
        sub=[k for k in opts if squash(k) in allowed]
        obs=dict(s,goal=goal,choices=sub)
        if scene=='1':
            p=work/'observations.jsonl'
            if p.exists():obs['distance']=json.loads(p.read_text('utf8').splitlines()[-1])['distance']
        if sub:
            result=rank(policy,obs)
            if result:return result[0],'survival'
        return ('review' if 'review' in opts else 'pause'),'abstain'
    class Gateway(BaseHTTPRequestHandler):
        def do_POST(self):
            nonlocal progression_cache
            try:
                if self.path!='/api/chat':raise ValueError()
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                s=json.loads(body['messages'][-1]['content']);opts=s['choices']
                if not opts:raise ValueError("missing legal actions")
                progression_meta=None
                if set(opts)<={'pass','fail','inconclusive'}:
                    body.update(model='qwen3:8b',stream=False,think=False)
                    c=http.client.HTTPConnection('127.0.0.1',11434,timeout=80)
                    try:
                        c.request('POST','/api/chat',json.dumps(body),{'Content-Type':'application/json'})
                        reply=json.loads(c.getresponse().read())
                        if reply.get('model')!='qwen3:8b' or not reply.get('done') or reply.get('done_reason')=='length':raise ValueError('incomplete verdict')
                        action=json.loads(reply['message']['content'])['goal'];source='qwen3:8b'
                    finally:c.close()
                elif progression is not None:
                    request_id=s.get("requestId")
                    if not isinstance(request_id,int) or request_id<1:raise ValueError("Missing valid progression request ID")
                    state_hash=hashlib.sha256(json.dumps(s,sort_keys=True,separators=(",",":")).encode()).hexdigest()
                    with progression_lock:
                        if progression_cache and request_id<=progression_cache[0]:
                            if request_id==progression_cache[0] and state_hash==progression_cache[1]:
                                action,source,meta=progression_cache[2:]
                                progression_meta=dict(meta,request_replayed=True)
                            else:
                                with (work/"progression-transport.jsonl").open('a',encoding='utf8') as rejected:
                                    rejected.write(json.dumps(dict(requestId=request_id,state=s,reason="stale_or_changed_request",accepted=False),ensure_ascii=False)+'\n')
                                raise ValueError("Stale or changed progression request")
                        else:
                            action,source,meta=progression.choose(s)
                            progression_cache=(request_id,state_hash,action,source,meta)
                            progression_meta=dict(meta,request_replayed=False)
                else:action,source=decide(s)
                with record_lock,(work/'kaixin.jsonl').open('a',encoding='utf8') as f:
                    use_best=source in ('survival-upgrade','natural-survival-upgrade') or progression_meta is not None and progression_meta.get("model_key")=="best"
                    policy_id=str((original if use_best else path).relative_to(ROOT))
                    record=dict(run=latest.name if latest and not packaged else package.name,policy=policy_id,source=source,state=s,action=action)
                    if natural:
                        is_rank=source in ("natural-real-pilot","natural-survival-upgrade")
                        is_explore=source=="natural-explore-rule-v1"
                        record.update(world="normal-natural",policy_sha256=hashes[policy_id],natural_policy=natural_policy,
                            decision_kind="rule_fallback" if is_explore else "model_rank" if is_rank else "safety_or_abstain",
                            model_used_for_action=is_rank)
                        if is_explore:record.update(rule_reason="wood_unreachable_twice_and_insufficient_timber",explore_attempts=explore_attempts)
                    if progression_meta is not None:
                        record.update(progression_meta)
                        key=progression_meta.get("model_key")
                        used=progression_meta["model_used_for_action"]
                        prior=policy_id if key in ("real","best") else None
                        record.update(prior_policy=prior,prior_policy_sha256=hashes.get(prior),
                                      actual_policy=policy_id if used else None,actual_policy_sha256=hashes[policy_id] if used else None,
                                      decision_strategy="progression-v1")
                        if not used:record.update(policy=None,policy_sha256=None)
                    f.write(json.dumps(record,ensure_ascii=False)+'\n')
                if action not in opts:raise ValueError('unknown option')
                out=json.dumps(dict(model='Kaixin-lab',done=True,done_reason='stop',message=dict(role='assistant',content=json.dumps(dict(goal=action))))).encode()
                self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(out)));self.end_headers();self.wfile.write(out)
            except Exception:
                traceback.print_exc();self.send_error(422)
    server=ThreadingHTTPServer(('127.0.0.1',0),Gateway)
    if progression is not None:
        server.progression_metadata=dict(prior_weights_sha256=hashes,
            trial_arm=arm,trial_batch=os.environ.get("KAIXIN_TRIAL_BATCH"),
            canopy_trial=os.environ.get("KAIXIN_CANOPY_TRIAL")=="1",
            terrain_only=os.environ.get("KAIXIN_TERRAIN_ONLY")=="1",controller_arm=getattr(progression,"arm","base"),
            field_source_sha256=hashlib.sha256(Path(__file__).with_name("natural_field.py").read_bytes()).hexdigest() if arm!="base" else None,
            outcome_sha256=getattr(progression,"model_digest",None),
            controller_sha256=hashlib.sha256((Path(__file__).parent/"natural_progression.py").read_bytes()).hexdigest(),
            gateway_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    threading.Thread(target=server.serve_forever,daemon=True).start()
    return server
