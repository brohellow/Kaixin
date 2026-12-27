"""Isolated normal-world controller. A learned action forecast never bypasses a safety check."""
import os,hashlib,json
from pathlib import Path
from collections import Counter
from natural_progression import NaturalProgression,moved,material_count

class FieldProgression(NaturalProgression):
    def __init__(self,seed,real_policy,best_policy,arm):
        super().__init__(seed,real_policy,best_policy)
        if arm not in ("route","field","learned"):raise ValueError("Unknown natural trial arm")
        self.arm=arm
        self.full=arm in ("field","learned")
        self.wood_sites=[]
        self.relocated=Counter()
        self.emergency=None
        self.evades=0
        self.last_recovery=None
        self.reconsidered=set()
        self.model=None
        self.model_digest=None
        if arm=="learned":
            from field_forecast import load_model,forecast
            self.model,self.model_digest=load_model()
            self.forecast=forecast

    def observe(self,s):
        n=self.transitions
        super().observe(s)
        out=s.get("lastOutcome",{})
        if n==self.transitions or not out.get("actionStarted") or not self.previous:return
        a=self.previous["action"]
        started=out.get("actionStart",{})
        if started.get("request")!=self.previous["request"] or started.get("actionCode")!=a:return
        pos=out.get("position",s.get("position"))
        reason=str(out.get("detail",""))
        if out["type"]=="interrupted" and a not in {"evade","explore","pause"}:
            self.emergency=dict(action=a,original_request=out["request"],tick=out["tick"],reason=reason,inventory=out.get("inventory",{}))
        if self.emergency and a==self.emergency["action"] and out["type"]=="result":
            self.last_recovery=dict(self.emergency,resumed_request=out["request"],end_tick=out["tick"],status="action_result",inventory_after=out.get("inventory",{}))
            self.emergency=None
        if a=="wood" and out["type"]=="failure" and pos and self.last_credit.get("actual_material_delta",0)==0:
            self.wood_sites.append(list(pos))
        if a=="wood" and self.last_credit.get("actual_material_delta",0)>0:
            self.wood_sites.clear()
        if self.full and out["type"]=="failure" and any(k in reason for k in ("没有可放工作台","没有可见且平整","没有可放置","没有空地","周围没有可放")):
            self.placement=a
        if a=="explore" and out["type"]=="result" and pos:
            if getattr(self,"placement",None) and moved(started.get("position"),pos)>=4:
                self.rule_failures[self.placement]=0
                self.placement=None
            if self.wood_sites and not s.get("directReachLogBlocks") and any(moved(pos,q)<25 and abs(pos[1]-q[1])<=2 for q in self.wood_sites):
                self.failures["wood"]=max(2,self.failures["wood"])

    def choose(self,s):
        a,src,meta=super().choose(s)
        opts=s.get("choices",{})
        p=meta["progression"]
        p.update(trial_arm=self.arm,wood_failure_sites=self.wood_sites[-8:],suspended_task=self.emergency,recovery=self.last_recovery)
        p["wood_failure_sites"]=list(p["wood_failure_sites"])
        original=a
        def use(action,reason,group=None,kind="rule_recovery"):
            assert action in opts
            if original=="explore" and action!="explore" and meta.get("explore_group"):
                self.explore_attempts[meta["explore_group"]]-=1
            if action=="explore":
                self.explore_attempts[group]+=1
                p["explore_attempts"]=dict(self.explore_attempts)
            self.previous=dict(request=s.get("requestId"),action=action,position=s.get("position"),
                               material=material_count(s.get("inventory",{}),action),explore_group=group)
            p["prior_proposal"]=dict(action=original,kind=meta["decision_kind"],reason=meta["goal_reason"],
                                     model_key=meta.get("model_key"),probabilities=meta.get("action_probabilities"))
            return action,"natural-progression-"+kind,dict(progression=p,goal_reason=reason,
                decision_kind=kind,model_used_for_action=False,model_key=None,candidate_actions=[action],
                selection_probability=1.,explore_group=group,outcome_model_used=kind=="outcome_recovery")
        def can_move(group):
            return ("explore" in opts and not s.get("hazard") and not s.get("threat") and s.get("health",0)>=16
                    and s.get("hunger",0)>=14 and s.get("onGround") and not s.get("inWater")
                    and not any(k in opts for k in ("return","retrieve","recover","shore","douse","thaw","retreat"))
                    and self.explore_attempts[group]<8 and sum(self.explore_attempts.values())<24
                    and self.explore_failures[group]<2 and self.explore_displacement[group]<96)
        if s.get("hazard"):return a,src,meta
        if s.get("threat"):
            if self.full and "evade" in opts and self.evades<1 and s.get("health",0)>=18 and s.get("hunger",0)>=15:
                self.evades+=1
                return use("evade","verified_flat_exit_away_from_visible_threat",kind="safety")
            return a,src,meta
        if a in ("return","recover","retrieve","eat","shore","retreat","douse","thaw"):return a,src,meta
        if a=="pause" and meta["goal_reason"] not in ("repeated_real_rule_macro_failure","no_safe_recovery_or_exploration_budget","unsupported_or_unsafe_stage_choice"):
            return a,src,meta
        if a!="explore" and s.get("edgeSupport") and can_move("edge") and self.explore_attempts["edge"]<2:
            return use("explore","recenter_on_existing_foot_support","edge")
        if self.full and a!="explore" and getattr(self,"placement",None) and can_move("workshop") and self.explore_attempts["workshop"]<2:
            return use("explore","relocate_after_obstructed_crafting_surface","workshop")
        if self.full and self.emergency and a==self.emergency["action"]:
            p["resume_attempt"]=dict(request=s.get("requestId"),original_request=self.emergency["original_request"],
                                     delay_ticks=s["tick"]-self.emergency["tick"])
        if self.full and a=="explore" and meta.get("explore_group") in ("food","iron","maintenance"):
            edible=[k for k in opts if k in ("pickup_apple","pickup_bread","pickup_beef","pickup_porkchop","pickup_mutton","pickup_carrot")]
            if edible and self.rule_failures[edible[0]]<2:return use(edible[0],"reachable_food_drop_before_roaming")
        if self.model and a in self.model["heads"]:
            score=self.forecast(self.model,a,s,p)
            p["forecast"]=dict(action=a,probability=score,sha256=self.model_digest,applied=False)
            if a in ("wood","mine_stone_material") and score is not None:
                group="wood" if a=="wood" else "stone"
                direct=s.get("directReachLogBlocks" if a=="wood" else "directReachStoneBlocks")
                key=(a,tuple(s.get("position",[])))
                if (self.model["heads"][a]["enabled"] and score<self.model["threshold"] and direct==0 and
                        self.failures[a]>=1 and key not in self.reconsidered and can_move(group)
                        and s.get("daylight") and not self.emergency):
                    self.reconsidered.add(key)
                    p["forecast"]["applied"]=True
                    return use("explore","learned_low_likelihood_after_real_failure",group,"outcome_recovery")
        return a,src,meta
