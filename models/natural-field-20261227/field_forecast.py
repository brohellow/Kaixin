"""Inference for isolated Kaixin field trials only. No network, self-training or save writes."""
from pathlib import Path
import os, math, json, hashlib

FEATURES=("direct_target_count_log","direct_target_distance","target_distance_known","safe_neighbors","lowest_step",
          "open_sky","on_ground","in_water","daylight","light","health","hunger","forest_type",
          "prior_action_failures","recent_same_action_failure","recent_explore_recovery_count",
          "suitable_held_tool","held_durability","held_durability_known","current_target_stock_log")
EPS=1e-8

def count_bag(b,action):
    if action=="wood":return sum(n for k,n in b.items() if k.endswith("_log") or k=="log")
    return sum(b.get(k,0) for k in ("cobblestone","cobbled_deepslate","blackstone","stone_material"))
def clamp(x,lo,hi):return max(lo,min(hi,x))
def numeric(v,default=0.):
    if isinstance(v,(int,float)) and math.isfinite(v):return float(v)
    return default
def old_features(state,meta,action):
    # Every predictive value existed in the request before executing the selected macro.
    # Absolute position/seed/tick, terminal outcomes/deltas, Qwen judgments, and unselected options are excluded.
    prefix="Log" if action=="wood" else "Stone"
    dc=state.get("directReach"+prefix+"Blocks")
    dd=state.get("directReach"+prefix+"Distance")
    if not isinstance(dc,(int,float)) or not state.get("directReachCoverage"):
        return None # old/partial telemetry is not silently converted into a fabricated zero
    fmem=meta.get("failure_memory",{})
    recent=state.get("recent",[])
    old_failure=any(isinstance(x,(list,tuple)) and len(x)>=2 and x[0]=="failure" and str(x[1]).startswith(action+" ·") for x in recent)
    held=str(state.get("heldItem",""))
    du=state.get("heldRemaining")
    biome=str(state.get("biome",""))
    explore_group="wood" if action=="wood" else "stone"
    return [math.log1p(clamp(numeric(dc),0,30))/math.log(31),
            clamp(numeric(dd),0,8)/8,float(isinstance(dd,(int,float))),
            clamp(numeric(state.get("safeLocalNeighbors")),0,4)/4,clamp(numeric(state.get("safeLocalLowestStep")),-1,1),
            float(bool(state.get("openSky"))),float(bool(state.get("onGround"))),float(bool(state.get("inWater"))),float(bool(state.get("daylight"))),
            clamp(numeric(state.get("light")),0,15)/15,clamp(numeric(state.get("health")),0,20)/20,clamp(numeric(state.get("hunger")),0,20)/20,
            float(any(k in biome for k in ("forest","taiga","jungle","grove"))),
            clamp(numeric(fmem.get(action)),0,3)/3,float(old_failure),
            clamp(numeric(meta.get("explore_attempts",{}).get(explore_group)),0,8)/8,
            float(held.endswith("_axe") if action=="wood" else held.endswith("_pickaxe")),
            math.log1p(clamp(numeric(du),0,2000))/math.log(2001),float(isinstance(du,(int,float))),
            math.log1p(clamp(count_bag(state.get("inventory",{}),action),0,64))/math.log(65)]

def sigmoid(x):
    return 1/(1+math.exp(-clamp(x,-40,40)))
def predict(model,x):
    z=[clamp((v-m)/s,-3,3) for v,m,s in zip(x,model["mean"],model["scale"])]
    return sigmoid(model["bias"]+sum(w*v for w,v in zip(model["weights"],z)))

FEATURES=FEATURES+("on_canopy","loose_sand","dry_biome","snow_ice","air_below","prior_partial_gain","near_previous_failure")

def features(state,meta,action):
    base=old_features(state,meta,action)
    if base is None:return None
    floor=state.get("groundBlock","")
    biome=state.get("biome","")
    last=state.get("lastOutcome",{})
    origin=last.get("actionStart",{})
    gain=count_bag(last.get("inventory",{}),action)-count_bag(origin.get("inventory",{}),action)
    same=last.get("type")=="failure" and origin.get("actionCode")==action
    a=state.get("position");b=origin.get("position")
    near=bool(same and a and b and (a[0]-b[0])**2+(a[2]-b[2])**2<=16 and abs(a[1]-b[1])<=2)
    return base+[float(floor.endswith("_leaves")),float(floor.endswith("sand")),
                 float(any(x in biome for x in ("desert","badlands","beach"))),
                 float(any(x in floor for x in ("ice","snow"))),float(floor=="minecraft:air"),
                 float(same and gain>0),float(near)]

def forecast(bundle,action,state,meta):
    values=features(state,meta,action)
    if values is None:return None
    return predict(bundle["heads"][action],values)

def load_model():
    path=Path(os.environ["KAIXIN_FORECAST_FILE"]).resolve(strict=True)
    raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    if digest!=os.environ.get("KAIXIN_FORECAST_SHA"):raise ValueError("Unpinned weights")
    data=json.loads(raw)
    if (data.get("schema")!="kaixin-field-outcome-v2" or not data.get("heads")
            or not 0<data["threshold"]<=.5 or data["inference_sha256"]!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
        raise ValueError("Invalid candidate manifest or feature implementation")
    for a,h in data["heads"].items():
        if a not in ("wood","mine_stone_material") or tuple(h["feature_names"])!=FEATURES:raise ValueError("Feature mismatch")
        if not all(len(h[k])==len(FEATURES) and all(map(math.isfinite,h[k])) for k in ("mean","scale","weights")) or min(h["scale"])<=0 or not math.isfinite(h["bias"]):
            raise ValueError("Invalid forecast values")
    return data,digest
