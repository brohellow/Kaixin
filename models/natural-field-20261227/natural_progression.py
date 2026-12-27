"""Progression-v1: explicit ordinary-world curriculum; no synthetic/external teacher calls.

Existing rankers are priors. Unsupported recovery/food/maintenance decisions are transparent
rules; stochastic alternatives are real, safe model-supported action experiments, not labels.
"""
import math
import random
from collections import Counter
from survival_school import RELEVANT,moves,slots,squash
from train_survival import rank

FOOD={"apple","bread","cooked_beef","cooked_porkchop","cooked_mutton","cooked_chicken","cooked_rabbit",
      "cooked_salmon","cooked_cod","carrot","baked_potato","melon_slice","sweet_berries","golden_carrot",
      "beef","porkchop","mutton","rabbit","cod","salmon"}
SWORDS={"stone_sword","iron_sword","diamond_sword","netherite_sword"}
AXES={"stone_axe","iron_axe","diamond_axe","netherite_axe"}
PICKS={"stone_pickaxe","iron_pickaxe","diamond_pickaxe","netherite_pickaxe"}
IRON_PICKS={"iron_pickaxe","diamond_pickaxe","netherite_pickaxe"}
RESOURCE_ACTIONS={"wood","mine_stone_material","mine_raw_iron","mine_coal","food"}

def inventory_count(b,keys):
    return sum(b.get(k,0) for k in keys)

def material_count(b,action):
    if action=="wood":return sum(v for k,v in b.items() if k.endswith("_log") or k=="log")
    if action=="mine_stone_material":return inventory_count(b,("cobblestone","cobbled_deepslate","blackstone","stone_material"))
    if action=="mine_raw_iron":return b.get("raw_iron",0)
    if action=="mine_coal":return b.get("coal",0)
    if action=="food":return inventory_count(b,FOOD)
    return 0

def moved(a,b):
    return (a[0]-b[0])**2+(a[2]-b[2])**2 if isinstance(a,list) and isinstance(b,list) and len(a)==len(b)==3 else 0

class NaturalProgression:
    def __init__(self,seed,real_policy,best_policy):
        self.rng=random.Random(int(seed)^0x50494C4F54)
        self.real=real_policy
        self.best=best_policy
        self.failures=Counter()
        self.rule_failures=Counter()
        self.last_credit=None
        self.previous=None
        self.seen_outcome=None
        self.explore_attempts=Counter()
        self.explore_failures=Counter()
        self.explore_displacement=Counter()
        self.shelter_completed=False
        self.transitions=0

    def observe(self,s):
        out=s.get("lastOutcome",{})
        key=(out.get("request"),out.get("tick"),out.get("type"))
        if not self.previous or key==self.seen_outcome or out.get("request")!=self.previous["request"]:
            return
        self.seen_outcome=key;self.transitions+=1
        a=self.previous["action"];begun=out.get("actionStart",{})
        if out.get("actionStarted") is not True or begun.get("request")!=self.previous["request"] or begun.get("actionCode")!=a:
            # Cancelled/stale requests are not resource-action failures or reward labels.
            return
        b=out.get("inventory",{});before=begun.get("inventory",{})
        typename=out.get("type")
        self.last_credit=dict(request=out["request"],action=a,terminal_type=typename,
            source_tick=begun.get("tick"),terminal_tick=out.get("tick"))
        if a in RESOURCE_ACTIONS:
            gain=material_count(b,a)-material_count(before,a)
            self.last_credit.update(actual_material_delta=gain,partial_gain=gain>0 and typename!="result")
            if gain>0:
                self.failures[a]=0
            elif typename=="failure" or a=="food" and typename=="interrupted":
                # Planning suppression only; interrupted food is not a supervised negative reward.
                self.failures[a]+=1
        elif a=="explore":
            group=self.previous.get("explore_group","maintenance")
            distance=math.sqrt(moved(begun.get("position"),out.get("position")))
            self.explore_displacement[group]+=distance # real macro endpoint span, NOT exact path or resource discovery
            self.last_credit.update(explore_horizontal_displacement_lower_bound=distance,move_complete=typename=="result",resource_discovered=None)
            if typename=="result" and distance>=4:
                for resource in RESOURCE_ACTIONS:self.failures[resource]=0
                self.explore_failures[group]=0
            elif typename=="failure" or typename=="result" and distance<1.5:
                self.explore_failures[group]+=1
        else:
            if typename=="failure":self.rule_failures[a]+=1
            elif typename=="result":self.rule_failures[a]=0
            if a=="shelter" and typename=="result":
                # Executor result, not verification of a habitable house.
                self.shelter_completed=True

    def choose(self,s):
        self.observe(s)
        opts=list(s.get("choices",[]));b=s.get("inventory",{})
        health=s.get("health",0);hunger=s.get("hunger",0);threat=s.get("threat",False)
        progression=dict(stage=s.get("stage",""),failure_memory=dict(self.failures),rule_failure_memory=dict(self.rule_failures),last_executed_credit=self.last_credit,
                         explore_attempts=dict(self.explore_attempts),explore_failures=dict(self.explore_failures),
                         explore_horizontal_displacement_lower_bound=dict(self.explore_displacement))
        def output(a,reason,kind="rule",candidate_set=None,model_key=None,probability=None,extra=None):
            if a!="pause" and self.rule_failures[a]>=2:
                a="pause";reason="repeated_real_rule_macro_failure";kind="safety";model_key=None;probability=None;extra=None
            if a not in opts:
                a="pause";reason="proposed_action_not_legal";kind="safety";model_key=None;probability=None
            self.previous=dict(request=s.get("requestId"),action=a,position=s.get("position"),material=material_count(b,a),
                               explore_group=(extra or {}).get("explore_group"))
            meta=dict(progression=progression,goal_reason=reason,decision_kind=kind,
                      model_used_for_action=kind=="model_rank",model_key=model_key,
                      candidate_actions=list(candidate_set or []),selection_probability=probability)
            if extra:meta.update(extra)
            return a,"natural-progression-"+kind,meta

        def action_if(names,reason,kind="rule"):
            for name in names:
                if name in opts:return output(name,reason,kind,[name])
            return None

        def explore(reason,group=None):
            if group is None:
                group=("wood" if "wood" in reason else "stone" if "stone" in reason else
                       "iron" if "iron" in reason else "food" if "food" in reason else "maintenance")
            if ("explore" in opts and health>=16 and hunger>=14 and not threat and not s.get("hazard")
                and self.explore_attempts[group]<8 and sum(self.explore_attempts.values())<24
                and self.explore_failures[group]<2 and self.explore_displacement[group]<96):
                self.explore_attempts[group]+=1
                progression["explore_attempts"]=dict(self.explore_attempts)
                return output("explore",reason,"rule_recovery",["explore"],extra={"explore_group":group})
            return output("pause","no_safe_recovery_or_exploration_budget","safety")

        # Emergency directions are already gated by the current game's legal actions.
        # Never sample a risk response; no automatic global safety bypass.
        if s.get("hazard"):
            for key,condition in (("douse",s.get("burning")),("shore",s.get("airTicks",300)<100),
                                  ("thaw",s.get("frozenTicks",0)>30),("retreat",True)):
                if condition and key in opts:return output(key,"actual_hazard_recovery","safety",[key])
            return output("pause","hazard_without_safe_legal_recovery","safety")
        if threat:
            # Keep the existing conservative threat pause until a separate bounded combat
            # executor is verified. Observe real visible threat context without forcing fights.
            return output("pause","visible_threat_requires_separate_safe_defense_validation","safety")
        if s.get("inWater") and "shore" in opts:return output("shore","leave_water_before_work","safety",["shore"])
        if hunger<=16 and "eat" in opts and s.get("availableFood",0)>0:
            return output("eat","actual_hunger","safety",["eat"])
        if health<14 or hunger<9:return output("pause","too_low_to_continue_without_food","safety")
        for recovery in ("return","retrieve","recover"):
            if recovery in opts and health>=16 and hunger>=14 and not s.get("risk"):
                return output(recovery,"resume_real_suspended_route_or_materials","rule_recovery",[recovery])
        if any(x in opts for x in ("return","retrieve","recover","shore","douse","retreat","thaw")):
            return output("pause","pending_recovery_not_safe","safety")

        food=s.get("availableFood",0);reserve=s.get("returnMeals",0)
        pick=inventory_count(b,PICKS)>0;iron_pick=inventory_count(b,IRON_PICKS)>0
        wood=material_count(b,"wood");boards=sum(v for k,v in b.items() if k.endswith("_planks") or k=="planks")
        stone=material_count(b,"mine_stone_material");fuel=b.get("coal",0)+b.get("charcoal",0);torches=b.get("torch",0)
        daylight=bool(s.get("daylight",True))
        stage=s.get("stage","")
        # Keep positive food reserves before long mining. Only hunt observed natural animals.
        if food<=max(2,reserve) and (pick or hunger<=16):
            edible=[a for a in opts if a.startswith("pickup_") and a[7:] in FOOD]
            if edible:return output(sorted(edible)[0],"visible_edible_drop","rule",edible)
            if "cook" in opts:return output("cook","real_raw_food_available","rule",["cook"])
            if ("food" in opts and s.get("visibleSources",{}).get("food",0)>0 and self.failures["food"]<2
                and health>=16 and hunger>=12):
                return output("food","visible_natural_food_source","rule",["food"])
            if hunger<=14 or (pick and reserve>0 and food<=reserve):
                return explore("need_natural_food_or_return_supply")
        # No fixed prepared structure; only attempt the existing real shelter macro if already legal.
        if not daylight and "shelter" in opts and not self.shelter_completed:
            return output("shelter","night_and_actual_shelter_materials_legal","rule",["shelter"])
        if torches>0 and "place_torch" in opts and s.get("light",15)<=6:
            return output("place_torch","actual_dark_location","rule",["place_torch"])

        # Stone tier -> food/light -> iron, dynamically selected from real inventory rather than fixed fixtures.
        if not pick:
            goal="pick"
            goal_text="开局升级石镐"
            selected=self.real if not b.get("wooden_pickaxe") else self.best
            model_key="real" if selected is self.real else "best"
            need=("mine_stone_material" if b.get("wooden_pickaxe") and stone<3 else
                  "wood" if wood*4+boards<9 and not s.get("tableNearby") else None)
        elif inventory_count(b,SWORDS)==0 and stone>=2 and "stone_sword" in opts:
            return output("stone_sword","actual_stone_available_for_basic_weapon","rule",["stone_sword"])
        elif torches<4:
            goal="light";goal_text="矿前照明";selected=self.best;model_key="best"
            need=("mine_stone_material" if not (b.get("furnace") or s.get("furnaceNearby")) and stone<8 else
                  "wood" if wood*4+boards<8 and fuel==0 else None)
        elif inventory_count(b,SWORDS)==0 and stone<2:
            goal="pick";goal_text="开局升级石镐";selected=self.best;model_key="best";need="mine_stone_material"
            if self.failures[need]>=2:return explore("stone_weapon_material_route_failed")
            if need in opts:return output(need,"need_two_stone_for_basic_weapon","rule",[need])
        elif not iron_pick:
            if food<=max(1,reserve):
                return explore("iron_trip_requires_real_food_reserve")
            goal="iron";goal_text="铁器与铁镐";selected=self.best;model_key="best"
            need=("mine_raw_iron" if b.get("iron_ingot",0)<3 and b.get("raw_iron",0)<3 else None)
            if "iron_pickaxe" in opts and b.get("iron_ingot",0)>=3:
                # Keep the rank candidates; crafting is a true alternative once materials exist.
                need=None
        else:
            # Continue ordinary survival maintenance rather than ending at a tool milestone.
            if "cook" in opts and b.get("furnace",0)+int(bool(s.get("furnaceNearby")))>0 and food<4:
                return output("cook","maintain_food_supply","rule",["cook"])
            if inventory_count(b,AXES)==0 and "stone_axe" in opts:
                return output("stone_axe","actual_wood_gathering_tool","rule",["stone_axe"])
            if food<3 and "food" in opts and s.get("visibleSources",{}).get("food",0)>0 and self.failures["food"]<2:
                return output("food","maintain_food_supply","rule",["food"])
            if daylight and (wood*4+boards<12 or food<4 or self.explore_attempts["maintenance"]<4):
                return explore("ordinary_daylight_resource_exploration")
            return output("pause","maintenance_state_without_new_safe_objective","safety")

        progression["selected_goal"]=goal
        # Preserve actual repeated resource failures across irrelevant successful planks/crafting.
        if need and self.failures[need]>=2:return explore("real_"+need+"_route_rejected_twice")
        if goal=="light" and fuel==0 and "mine_coal" in opts and self.failures["mine_coal"]<2 and daylight and wood==0:
            return output("mine_coal","no_wood_for_charcoal_and_legal_coal_source","rule",["mine_coal"])
        if goal=="iron" and "mine_raw_iron" in opts and (torches<4 or food<=reserve):
            return explore("iron_supply_not_ready")
        view=dict(s,goal=goal_text,choices=opts)
        allowed=RELEVANT[goal].intersection(moves(slots(view)))
        def useful(a):
            if self.failures[a]>=2:return False
            if a=="planks" and boards>=12:return False
            if a=="wood" and wood*4+boards>=24:return False
            if a=="mine_raw_iron" and (torches<4 or food<=reserve):return False
            if a.startswith("mine_") and s.get("light",15)<=4 and torches==0:return False
            return True
        filter_reasons={}
        for a in opts:
            if squash(a) not in RELEVANT[goal]:filter_reasons[a]="outside_current_resource_goal"
            elif squash(a) not in selected["actions"]:filter_reasons[a]="prior_model_does_not_score_action"
            elif squash(a) not in allowed:filter_reasons[a]="prior_prerequisite_mask"
            elif not useful(a):filter_reasons[a]="actual_failure_memory_or_resource_safety"
            else:filter_reasons[a]="eligible"
        subset=[a for a in opts if filter_reasons[a]=="eligible"]
        progression["candidate_filter_reasons"]=filter_reasons
        view["choices"]=subset
        result=rank(selected,view)
        if result:
            best,p=result;choice=best;epsilon=0.0;draw=False
            # Exploration is only among genuinely useful, current legal, model-supported
            # low-risk alternatives; never randomize emergency decisions or entering mines.
            experimental=[a for a in subset if a in {"wood","planks","wooden_pickaxe","stone_pickaxe","furnace","charcoal","torch","iron_pickaxe"}]
            if daylight and health>=18 and hunger>=17 and len(experimental)>=2 and best in experimental:
                epsilon=.12
                draw=self.rng.random()<epsilon
                if draw:choice=self.rng.choice(experimental)
            probabilities={a:(1-epsilon if a==best else 0.0)+(epsilon/len(experimental) if epsilon and a in experimental else 0.0) for a in subset}
            return output(choice,"actual_stage_ranked_legal_alternatives",
                          "bounded_explore" if draw else "model_rank",subset,model_key,probabilities[choice],
                          dict(epsilon=epsilon,epsilon_draw_taken=draw,selection_mechanism="random_draw" if draw else "deterministic_rank",
                               action_probabilities=probabilities,model_baseline_choice=best,model_baseline_probability=p,
                               actual_randomized_candidates=experimental if epsilon else []))
        # Model schemas/masks may omit a real affordance. Record rule origin explicitly.
        if need and need in opts and useful(need):return output(need,"actual_resource_deficit_model_abstained","rule",[need])
        if any(self.failures[a]>=2 for a in RESOURCE_ACTIONS):return explore("real_resource_route_failed",group=next({"mine_stone_material":"stone","mine_raw_iron":"iron","mine_coal":"light","wood":"wood","food":"food"}[a] for a in sorted(RESOURCE_ACTIONS) if self.failures[a]>=2))
        return output("pause","unsupported_or_unsafe_stage_choice","safety")
