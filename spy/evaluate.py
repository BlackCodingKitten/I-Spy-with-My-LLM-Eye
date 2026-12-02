"""Four-level ABM evaluation. Static by default; dynamic code requires reviewed opt-in.

Historical trajectories lack activation order: their Boids micro scores are
explicitly approximate, and native-agent oracle scores establish the protocol's
baseline. New traced trajectories support local observable-state teacher forcing.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import time
from typing import Any
from uuid import uuid4
import numpy as np

from spy.contracts import (ROOT, EXPECTED_CONTRACTS, validate_agent_contract,
                           analyze_ast_metrics, load_inferred_agent_class)
from spy.manifest import describe_simulation, overlap
from spy.prompt import get_simulations, _natural_sort_key


def _mean(values):
    return round(float(np.mean(values)), 6) if len(values) else None


def _ratio(n, d):
    return round(n / d, 6) if d else None


def _binary_metrics(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError('Mismatched binary samples')
    tp = sum(bool(a) and bool(b) for a,b in zip(y_true,y_pred))
    tn = sum(not bool(a) and not bool(b) for a,b in zip(y_true,y_pred))
    fp = sum(not bool(a) and bool(b) for a,b in zip(y_true,y_pred))
    fn = sum(bool(a) and not bool(b) for a,b in zip(y_true,y_pred))
    tpr, tnr = _ratio(tp, tp+fn), _ratio(tn, tn+fp)
    return {'n_samples':len(y_true), 'tp':tp,'tn':tn,'fp':fp,'fn':fn,
        'accuracy':_ratio(tp+tn,len(y_true)), 'precision':_ratio(tp,tp+fp),
        'recall':tpr,'f1':_ratio(2*tp,2*tp+fp+fn),
        'balanced_accuracy':round((tpr+tnr)/2,6) if tpr is not None and tnr is not None else None,
        'specificity':tnr, 'positive_support':tp+fn, 'negative_support':tn+fp}


def _jaccard_similarity(a,b):
    return len(a&b)/len(a|b) if a|b else 1.0


def _toroidal_delta(p1,p2,dims,torus):
    d = np.abs(np.asarray(p1)-np.asarray(p2))
    if torus:
        d = np.mod(d,dims)
        d = np.minimum(d,dims-d)
    return d


def _direction_metrics(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)) or min(np.linalg.norm(a),np.linalg.norm(b))<1e-12:
        raise ValueError('Invalid direction vector')
    c=float(np.clip(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1))
    return c,float(np.degrees(np.arccos(c)))


def _load_raw_jsonl(path):
    with path.open(encoding='utf-8') as f:
        records=[json.loads(line) for line in f if line.strip()]
    if not records or any(r['step']!=i for i,r in enumerate(records)):
        raise ValueError(f'Invalid chronological log: {path}')
    return records


def _records_by_id(record):
    result={int(a['id']):a for a in record['agents']}
    if len(result)!=len(record['agents']):
        raise ValueError('Duplicate agent ID')
    return result


def _order(record, ids):
    order=record.get('activation_order')
    if order is None:
        return None
    if len(order)!=len(ids) or set(map(int,order))!=set(ids):
        raise ValueError('Invalid recorded activation order')
    return list(map(int,order))


def _schelling_state(state, cls, seed, *, native=False, previous_happy=None):
    from mesa import Model
    from mesa.discrete_space import OrthogonalMooreGrid
    m=Model(rng=seed); m.random.seed(seed); m.steps=int(state['step'])
    dims=tuple(map(int,state['parameters']['grid_dimensions']))
    m.grid=OrthogonalMooreGrid(dims,random=m.random,capacity=1)
    m.happy=0
    cells={tuple(c.coordinate):c for c in m.grid.all_cells}
    agents={}
    for aid,r in sorted(_records_by_id(state).items()):
        args=(m,cells[tuple(r['position'])],int(r['type']))
        if native:
            a=cls(*args,homophily=state['parameters']['homophily'],radius=state['parameters']['radius'])
        else:
            a=cls(*args)
        a.happy=bool(r['happy']) if previous_happy is None else bool(previous_happy[aid])
        agents[aid]=a
    if len(m.agents)!=len(agents) or any(tuple(a.cell.coordinate)!=tuple(r['position']) or a.type!=r['type'] for aid,r in _records_by_id(state).items() for a in [agents[aid]]):
        raise ValueError('Constructor changed the teacher-forced observed geometry/type')
    return m,agents


def _schelling_invariants(m, types, agents):
    w,h=map(int,m.grid.dimensions)
    bad=0; positions=[]
    for aid,a in agents.items():
        pos=getattr(getattr(a,'cell',None),'coordinate',None)
        if pos is None or len(pos)!=2:
            bad+=1; continue
        x,y=pos
        if not (0<=x<w and 0<=y<h) or x!=int(x) or y!=int(y) or getattr(a,'type',None)!=types[aid] or type(getattr(a,'happy',None)) not in (bool,np.bool_):
            bad+=1
        positions.append(tuple(pos))
    collision=len(positions)-len(set(positions))
    population_changed=len(m.agents)!=len(agents)
    return bad+collision+int(population_changed)


def evaluate_schelling_one_step(cls, test_sim_paths, seed=42, *, native=False):
    ht=[];hp=[];mt=[];mp=[];sync=[];valid_dest=[]
    errors=[]; total=completed=invalid_steps=violations=0; protocols={'recorded_order':0,'legacy_shuffle':0}
    for path in test_sim_paths:
        records=_load_raw_jsonl(path)
        for idx,(s,t) in enumerate(zip(records,records[1:])):
            total+=1
            try:
                before,after=_records_by_id(s),_records_by_id(t)
                if before.keys()!=after.keys(): raise ValueError('Population changed in reference log')
                local_seed=seed+idx
                m,agents=_schelling_state(t,cls,local_seed,native=native,previous_happy={i:r['happy'] for i,r in before.items()})
                # Teacher-force the next observed geometry but never the target happy label.
                for a in agents.values(): a.assign_state()
                if any(type(a.happy) not in (bool,np.bool_) for a in agents.values()): raise ValueError('Nonboolean happy')
                hp_local=[bool(a.happy) for a in agents.values()]
                ht_local=[bool(after[i]['happy']) for i in agents]
                synced=m.happy==sum(hp_local)
                types={i:int(r['type']) for i,r in before.items()}
                v=_schelling_invariants(m,types,agents)
                if any(tuple(a.cell.coordinate)!=tuple(after[i]['position']) for i,a in agents.items()):
                    # assign_state must not relocate agents under the current interface contract.
                    v+=1
                m,agents=_schelling_state(s,cls,local_seed,native=native)
                m.steps=int(t['step'])
                order=_order(t,agents)
                protocol='recorded_order' if order is not None else 'legacy_shuffle'
                if order is None:
                    order=list(agents);m.random.shuffle(order)
                mt_local=[];mp_local=[];dest_local=[]
                for aid in order:
                    a=agents[aid]
                    origin=tuple(a.cell.coordinate)
                    occupied={tuple(b.cell.coordinate) for b in agents.values() if b is not a}
                    a.step()
                    dest=tuple(a.cell.coordinate)
                    moved=dest!=origin
                    mt_local.append(tuple(after[aid]['position'])!=tuple(before[aid]['position']))
                    mp_local.append(moved)
                    if moved: dest_local.append(dest not in occupied)
                    v+=_schelling_invariants(m,types,agents)
                ht.extend(ht_local);hp.extend(hp_local);sync.append(synced)
                mt.extend(mt_local);mp.extend(mp_local);valid_dest.extend(dest_local)
                completed+=1;violations+=v;invalid_steps+=int(v>0);protocols[protocol]+=1
            except Exception as exc:
                errors.append(f'{path.name}@{idx}: {type(exc).__name__}: {exc}')
    return {'happiness_protocol':'Observed next geometry with previous happy state, never the target label', 'num_test_simulations':len(test_sim_paths),'total_transitions_attempted':total,
            'total_transitions_evaluated':completed,'transition_coverage':_ratio(completed,total),
            'runtime_error_count':len(errors),'runtime_errors':errors[:20],'activation_protocol_counts':protocols,
            'assign_state_happiness':_binary_metrics(ht,hp),'model_happy_counter_sync_rate':_mean(sync),
            'step_move_decision':_binary_metrics(mt,mp),'valid_empty_destination_rate':_mean(valid_dest),
            'predicted_moves':len(valid_dest),'one_step_invariant_violation_rate':_ratio(invalid_steps,completed),
            'invariant_violation_events':violations}


def _boids_state(state, cls, seed, *, native=False, prefix=(), after=None):
    from mesa import Model
    from mesa.experimental.continuous_space import ContinuousSpace
    before=_records_by_id(state)
    m=Model(rng=seed);m.random.seed(seed);m.steps=int(state['step'])+1
    dims=np.asarray(state['space_dimensions'],dtype=float)
    m.space=ContinuousSpace([[0.,float(dims[0])],[0.,float(dims[1])]],torus=bool(state.get('torus',True)),random=m.random,n_agents=len(before))
    prefix=set(prefix);agents={}
    for aid,r in sorted(before.items()):
        observable=after[aid] if aid in prefix else r
        pos=np.array(observable['position'],dtype=float,copy=True)
        direction=np.array(observable['direction'],dtype=float,copy=True)
        if native:
            a=cls(m,m.space,position=pos,direction=direction,speed=r['speed'],vision=r['vision'],
                separation=r['separation'],cohere=r['cohere_factor'],separate=r['separate_factor'],match=r['match_factor'])
        else:
            a=cls(m,m.space,pos,direction)
        agents[aid]=a
    if len(m.agents)!=len(agents):raise ValueError('Constructor changed the population')
    for aid,a in agents.items():
        observed=after[aid] if aid in prefix else before[aid]
        if not np.array_equal(a.position,observed['position']) or not np.array_equal(a.direction,observed['direction']):
            raise ValueError('Constructor changed the teacher-forced observed state')
    return m,agents


def _boid_position(a):
    return np.asarray(a.position,dtype=float)


def _boid_valid(a,dims):
    p=_boid_position(a);d=np.asarray(a.direction,dtype=float)
    return (p.shape==(2,) and d.shape==(2,) and np.all(np.isfinite(p)) and np.all(np.isfinite(d))
            and np.all(p>=0) and np.all(p<=dims) and np.linalg.norm(d)>=1e-12)


def _boid_sample(a,agents,aid,before,after,dims,torus):
    if not _boid_valid(a,dims): raise ValueError('Invalid position/direction')
    obj_ids={id(v):k for k,v in agents.items()}
    raw=a.neighbors
    if any(id(n) not in obj_ids or obj_ids[id(n)]==aid for n in raw): raise ValueError('Invalid neighbor references')
    predicted={obj_ids[id(n)] for n in raw}
    if len(predicted)!=len(raw): raise ValueError('Duplicate neighbor references')
    target=after[aid]; pos=_boid_position(a); direction=np.asarray(a.direction,dtype=float)
    true_pos=np.asarray(target['position'],dtype=float);initial=np.asarray(before[aid]['position'],dtype=float)
    cs,ang=_direction_metrics(target['direction'],direction)
    return {'jaccard':_jaccard_similarity(set(map(int,target['neighbor_ids_at_activation'])),predicted) if 'neighbor_ids_at_activation' in target else None,
            'cos':cs,'angle':ang,'sqpos':float(np.sum(_toroidal_delta(true_pos,pos,dims,torus)**2)),
            'disp':abs(float(np.linalg.norm(_toroidal_delta(true_pos,initial,dims,torus)))-float(np.linalg.norm(_toroidal_delta(pos,initial,dims,torus))))}


def _boid_micro_report(samples, attempted, completed, invalid_steps, errors, transitions, mode):
    def vals(key): return [r[key] for r in samples if r[key] is not None]
    sq=vals('sqpos')
    return {'activation_protocol':mode,'total_transitions_attempted':transitions,'total_transitions_evaluated':completed,
        'transition_coverage':_ratio(completed,transitions),'agent_predictions_attempted':attempted,
        'valid_agent_predictions':len(samples),'prediction_coverage':_ratio(len(samples),attempted),
        'runtime_error_count':len(errors),'runtime_errors':errors[:20],
        'neighbor_jaccard_mean':_mean(vals('jaccard')),'neighbor_samples':len(vals('jaccard')),
        'direction_cosine_similarity_mean':_mean(vals('cos')),'direction_angular_error_deg_mean':_mean(vals('angle')),
        'position_step_rmse':round(math.sqrt(float(np.mean(sq))),6) if sq else None,
        'step_displacement_mae':_mean(vals('disp')),'one_step_invariant_violation_rate':_ratio(invalid_steps,transitions)}


def evaluate_boids_one_step(cls,test_sim_paths,seed=42,*,native=False):
    """Recorded order: teacher-force local state from true activation prefix.

    Assumes reference updates own position/direction only, which holds for the
    current native code. Hidden state is cold-started; not an exact replay of
    arbitrary latent-memory agents. Old logs: separate global one-step proxy.
    """
    cohorts={}
    for path in test_sim_paths:
        records=_load_raw_jsonl(path)
        for idx,(s,t) in enumerate(zip(records,records[1:])):
            before,after=_records_by_id(s),_records_by_id(t)
            if before.keys()!=after.keys(): raise ValueError('Reference population changed')
            order=_order(t,before)
            mode='recorded_order_local_teacher_forcing' if order is not None else 'legacy_global_step_proxy'
            c=cohorts.setdefault(mode,dict(samples=[],attempted=0,completed=0,invalid=0,errors=[],transitions=0))
            c['transitions']+=1;c['attempted']+=len(before)
            dims=np.asarray(s['space_dimensions'],dtype=float);torus=bool(s.get('torus',True))
            local=[];bad=False;error_count=len(c['errors'])
            try:
                if order is None:
                    m,agents=_boids_state(s,cls,seed+idx,native=native)
                    order=list(agents);m.random.shuffle(order)
                    for aid in order: agents[aid].step()
                    for aid,a in agents.items():
                        try: local.append(_boid_sample(a,agents,aid,before,after,dims,torus))
                        except Exception as exc:
                            bad=True;c['errors'].append(f'{path.name}@{idx}/agent{aid}: {type(exc).__name__}: {exc}')
                else:
                    prefix=[]
                    for aid in order:
                        # Reinitialize independently for every focal activation; true prefix only.
                        try:
                            m,agents=_boids_state(s,cls,seed+idx,native=native,prefix=prefix,after=after)
                            a=agents[aid];a.step()
                            local.append(_boid_sample(a,agents,aid,before,after,dims,torus))
                        except Exception as exc:
                            bad=True;c['errors'].append(f'{path.name}@{idx}/agent{aid}: {type(exc).__name__}: {exc}')
                        prefix.append(aid)
            except Exception as exc:
                bad=True;c['errors'].append(f'{path.name}@{idx}: {type(exc).__name__}: {exc}')
            c['samples'].extend(local);c['invalid']+=int(bad)
            c['completed']+=int(len(local)==len(before) and len(c['errors'])==error_count)
    reports={k:_boid_micro_report(v['samples'],v['attempted'],v['completed'],v['invalid'],v['errors'],v['transitions'],k) for k,v in cohorts.items()}
    primary=reports.get('recorded_order_local_teacher_forcing') or reports.get('legacy_global_step_proxy') or _boid_micro_report([],0,0,0,[],0,'unavailable')
    return dict(primary,num_test_simulations=len(test_sim_paths),cohorts=reports,
                interpretation='Legacy shuffled-step scores are not exact local teacher forcing; compare to the native oracle. Recorded-order scores condition on observed state only, not latent memory.')


def _tcrit95(n):
    # Student-t two-sided 95% critical values, df 1..30; large-n normal limit.
    table=(12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228,2.201,2.179,2.160,2.145,2.131,2.120,2.110,2.101,2.093,2.086,2.080,2.074,2.069,2.064,2.060,2.056,2.052,2.048,2.045,2.042)
    df=n-1
    if df<1: return None
    if df<=30: return table[df-1]
    # Conservative df=30 critical value for larger finite samples.
    return table[-1]


def _compare_curves(gt_runs,pred_runs):
    gt=np.asarray(gt_runs,dtype=float);pred=np.asarray(pred_runs,dtype=float)
    if gt.ndim!=2 or pred.ndim!=2 or gt.shape[1]!=pred.shape[1] or not gt.size or not pred.size:
        raise ValueError('Missing curves or unequal horizons')
    if not (np.all(np.isfinite(gt)) and np.all(np.isfinite(pred))): raise ValueError('Nonfinite curves')
    gm=gt.mean(axis=0);pm=pred.mean(axis=0);diff=pm-gm
    tail=max(0,len(diff)-max(1,math.ceil(.2*len(diff))))
    overlap_rate=None
    if len(gt)>1 and len(pred)>1:
        gh=_tcrit95(len(gt))*gt.std(axis=0,ddof=1)/math.sqrt(len(gt));ph=_tcrit95(len(pred))*pred.std(axis=0,ddof=1)/math.sqrt(len(pred))
        overlap_rate=_mean((gm-gh<=pm+ph)&(pm-ph<=gm+gh))
    return {'curve_mae':_mean(np.abs(diff)),'curve_rmse':round(float(np.sqrt(np.mean(diff**2))),6),
        'asymptotic_bias':_mean(diff[tail:]),'asymptotic_mae':_mean(np.abs(diff[tail:])),
        'ci95_overlap_rate':overlap_rate,'gt_final_mean':float(gm[-1]),'inferred_final_mean':float(pm[-1]),
        'n_gt':len(gt),'n_inferred':len(pred),'num_timepoints':len(diff),
        'interpretation':'Descriptive pointwise mean/CI comparison, not a statistical equivalence test or proof of stationarity.'}


def _boids_observables(m):
    n=len(m.agents)
    if not n: raise ValueError('Empty population')
    total=dist=0.
    population=set(map(id,m.agents))
    for a in m.agents:
        neighbors=a.neighbors
        if len(set(map(id,neighbors)))!=len(neighbors) or any(id(b) not in population or b is a for b in neighbors):
            raise ValueError('Invalid neighbors observable')
        total+=len(neighbors)
        if neighbors:
            centroid=np.mean([np.asarray(b.pos,dtype=float) for b in neighbors],axis=0)
            distances,_=m.space.calculate_distances(centroid,[a])
            dist+=float(distances[0])
    return {'avg_distance_from_centroid':dist/n,'avg_visible_neighbours':total/n}


def _schelling_observables(m):
    n=len(m.agents)
    if not n: raise ValueError('Empty population')
    return {'avgHappy':float(m.happy)/n}


def _rollout(system,scenario_kwargs,seeds,num_steps,cls=None):
    if system=='schelling':
        from schelling.model import Schelling as ModelClass,SchellingScenario as Scenario
        obs=_schelling_observables
    else:
        from boids.model import BoidFlockers as ModelClass,BoidsScenario as Scenario
        obs=_boids_observables
    curves={};errors=[];step_count=invalid_steps=violations=0;elapsed=0.;counter_checks=[]
    for seed in seeds:
        try:
            scenario=Scenario(**scenario_kwargs)
            m=ModelClass(scenario=scenario,seed=seed,agent_cls=cls)
            agents={int(a.unique_id):a for a in m.agents}
            types={i:int(a.type) for i,a in agents.items()} if system=='schelling' else None
            series={k:[v] for k,v in obs(m).items()}
            run_valid=True
            for _ in range(num_steps):
                start=time.perf_counter()
                try: m.step()
                finally: elapsed+=time.perf_counter()-start
                step_count+=1
                if system=='schelling':
                    v=_schelling_invariants(m,types,agents)
                    synced=m.happy==sum(bool(a.happy) for a in m.agents)
                    counter_checks.append(synced);v+=int(not synced)
                else:
                    v=sum(not _boid_valid(a,np.asarray(m.space.size,dtype=float)) for a in m.agents)+int(len(m.agents)!=len(agents))
                violations+=v;invalid_steps+=int(v>0)
                if v: run_valid=False
                current=obs(m)
                if not all(math.isfinite(x) for x in current.values()): raise ValueError('Nonfinite observables')
                for k,v in current.items():series[k].append(v)
            curves[seed]={'series':series,'invariants_valid':run_valid}
        except Exception as exc:
            errors.append(f'seed={seed}: {type(exc).__name__}: {exc}')
    return {'completed_runs':len(curves),'valid_runs':sum(v['invariants_valid'] for v in curves.values()),
        'total_runs':len(seeds),'survival_rate':_ratio(len(curves),len(seeds)),
        'invariant_violation_rate':_ratio(invalid_steps,step_count),'invariant_violation_events':violations,
        'total_steps_run':step_count,'ms_per_step':round(elapsed*1000/step_count,6) if step_count else None,
        'model_happy_counter_sync_rate':_mean(counter_checks),'errors':errors[:20],'runtime_error_count':len(errors), 'curves':curves}


def evaluate_free_run_rollouts(cls,system,seeds,num_steps):
    if system=='boids' and num_steps>=200:
        raise ValueError('Boids native intervention at step 200 requires an explicit experimental protocol; no silent bypass.')
    regimes=({'in_distribution_default':{},'ood_low_density_0.50':{'density':.5},'ood_large_grid_20x20':{'width':20,'height':20}}
        if system=='schelling' else {'in_distribution_default':{},'ood_larger_flock_50':{'population_size':50},'ood_larger_space_80x80':{'width':80,'height':80}})
    results={}
    for name,kwargs in regimes.items():
        gt=_rollout(system,kwargs,seeds,num_steps);pred=_rollout(system,kwargs,seeds,num_steps,cls)
        common=[s for s in seeds if s in gt['curves'] and s in pred['curves'] and gt['curves'][s]['invariants_valid'] and pred['curves'][s]['invariants_valid']]
        comp={}
        if common:
            for k in gt['curves'][common[0]]['series']:
                comp[k]=_compare_curves([gt['curves'][s]['series'][k] for s in common],[pred['curves'][s]['series'][k] for s in common])
        results[name]={'scenario_overrides':kwargs,'ground_truth':gt,'inferred':pred,'comparison':comp,
            'comparison_seeds':common,'comparison_coverage':_ratio(len(common),len(seeds)),
            'comparison_condition':'Only paired, completed, invariant-valid runs; failure/coverage reported separately.'}
    return results


def _resolve_training_manifest(meta,system):
    names=meta.get('included_simulations')
    if not isinstance(names,list) or not names or not all(isinstance(n,str) for n in names):
        raise ValueError('No reliable included_simulations manifest')
    rows=meta.get('observation_manifest')
    if rows:
        by_name={r['name']:r for r in rows}
        if not set(names)<=set(by_name): raise ValueError('Incomplete training manifest')
        train=[by_name[n] for n in names]
        if not all('sha256' in r and 'seed' in r for r in train): raise ValueError('Training manifest lacks provenance')
        return train
    # Historical runs: reconstruct provenance from original files, only if ALL are still present.
    by_name={p.name:p for p in get_simulations(system,meta.get('data_dir'))}
    if not set(names)<=set(by_name): raise ValueError('Cannot resolve historic training files; holdout cannot be verified')
    return [describe_simulation(by_name[n]) for n in names]


def select_test_simulations(meta,system,test_dir,max_test_sims):
    if max_test_sims<=0: raise ValueError('max_test_sims must be positive')
    train=_resolve_training_manifest(meta,system)
    candidates=(sorted(Path(test_dir).glob('simulation_*.jsonl'),key=_natural_sort_key) if test_dir is not None else get_simulations(system,meta.get('data_dir')))
    if test_dir is not None and not Path(test_dir).is_dir(): raise FileNotFoundError(test_dir)
    held=[];rejected=[];selected_desc=[]
    for p in candidates:
        desc=describe_simulation(p)
        if any(overlap(desc,x) for x in train) or any(overlap(desc,x) for x in selected_desc):
            rejected.append(p.name);continue
        held.append(p);selected_desc.append(desc)
    # deterministic spread over sorted files, not a hidden model-dependent choice
    if len(held)>max_test_sims:
        indices=np.linspace(0,len(held)-1,max_test_sims,dtype=int)
        held=[held[i] for i in indices]
    return held,train,rejected


def audit_rules_and_usage(run_dir,meta=None,training_manifest=None):
    path=run_dir/'final_rules.json';audit={'present':path.is_file()}
    if path.is_file():
        data=json.loads(path.read_text(encoding='utf-8'));active=data.get('rules',[])
        evidence_present=[r for r in active if r.get('supporting_evidence')]
        formalized=[r for r in active if str(r.get('formalization','')).strip()]
        artifact_keywords=('sorted by id','ascending order of id','serialization','row order','round((x_t - x_{t-1})')
        hits=[r.get('rule_id') for r in active if any(k in (r.get('description','')+' '+r.get('formalization','')).lower() for k in artifact_keywords)]
        # Structural evidence-reference audit only; does not determine truth of the cited claim.
        references=[];resolved=0
        lookup={int(x['label'].split('_')[-1]):x for x in (training_manifest or []) if x.get('label','').startswith('SIM_')}
        logs={}
        if meta:
            try: logs={p.name:p for p in get_simulations(meta['system'],meta.get('data_dir'))}
            except FileNotFoundError: pass
        cached={}
        for rule in active:
            for text in rule.get('supporting_evidence',[])+rule.get('contradicting_evidence',[]):
                sims=re.findall(r'\bSIM[_ ]?(\d+)\b',text,re.I)
                steps=re.findall(r'\bstep\s*[=: _-]*\s*(\d+)',text,re.I)
                aids=re.findall(r'\bagent(?:\s+id)?\s*[=: #_-]*\s*(\d+)',text,re.I)
                status='unresolved'
                if len(sims)==1 and steps and aids and int(sims[0]) in lookup:
                    item=lookup[int(sims[0])];p=logs.get(item['name'])
                    if p and describe_simulation(p)['sha256']==item.get('sha256'):
                        if p not in cached:cached[p]=_load_raw_jsonl(p)
                        records=cached[p];by_step={r['step']:_records_by_id(r) for r in records}
                        if all(int(s) in by_step for s in steps) and all(any(int(a) in by_step[int(s)] for s in steps) for a in aids):
                            status='references_exist';resolved+=1
                        else:status='invalid_reference'
                references.append({'rule_id':rule.get('rule_id'),'evidence':text,'status':status})
        audit.update(num_active_rules=len(active),num_supported=sum(r.get('status')=='supported' for r in active),
            num_revised=sum(r.get('status')=='revised' for r in active),num_candidate=sum(r.get('status')=='candidate' for r in active),
            num_undetermined_aspects=len(data.get('undetermined_aspects',[])),num_rejected_rules=len(data.get('rejected_rules',[])),
            evidence_presence_rate=_ratio(len(evidence_present),len(active)),formalization_presence_rate=_ratio(len(formalized),len(active)),
            evidence_grounding_rate=None,formalization_rate=_ratio(len(formalized),len(active)),
            evidence_reference_resolution_rate=_ratio(resolved,len(references)),evidence_references=references,suspected_artifact_rule_ids=hits,
            semantic_correctness='not automatically assessed; references_existing is not evidence verification, and formalization presence is not mathematical validity')
    usage={}
    for stage in ('inference','reconstruction'):
        p=run_dir/stage/'usage.json'
        if p.is_file():usage[stage]=json.loads(p.read_text(encoding='utf-8'))
    return {'rules_audit':audit,'usage_audit':usage}


def evaluate_run(run_dir,*,test_dir=None,max_test_sims=10,rollout_seeds=None,rollout_steps=None,execute_reviewed=False):
    run_dir=Path(run_dir);meta=json.loads((run_dir/'run.json').read_text(encoding='utf-8'));system=meta['system']
    code_path=run_dir/'agents_inferred.py'
    level1=validate_agent_contract(code_path.read_text(encoding='utf-8'),system) if code_path.is_file() else {'syntax_valid':False,'contract_compliant':False,'static_security_passed':False,'safe_to_execute':False,'issues':['Missing generated code'],'ast_metrics':None}
    held=[];train=[];rejected=[];split_error=None
    try: held,train,rejected=select_test_simulations(meta,system,test_dir,max_test_sims)
    except (ValueError,FileNotFoundError) as exc:split_error=str(exc)
    level3=audit_rules_and_usage(run_dir,meta,train)
    level2={'skipped':True,'reason':'Dynamic execution not authorized'};level4=dict(level2)
    if execute_reviewed:
        if not (level1['syntax_valid'] and level1['static_security_passed'] and level1['contract_compliant']):
            level2=level4={'skipped':True,'reason':'Failed static syntax/security/contract checks'}
        else:
            cls=load_inferred_agent_class(code_path,system,execute_reviewed=True)
            if held:
                if system=='schelling':
                    from schelling.agents import SchellingAgent as Native
                    micro=evaluate_schelling_one_step
                else:
                    from boids.agents import Boid as Native
                    micro=evaluate_boids_one_step
                level2=micro(cls,held);level2['native_oracle']=micro(Native,held,native=True)
            else: level2={'skipped':True,'reason':split_error or 'No verified unseen simulations; generate independent test logs'}
            seeds=rollout_seeds if rollout_seeds is not None else list(range(101,131))
            if len(seeds)!=len(set(seeds)) or not seeds: raise ValueError('Unique nonempty rollout seeds required')
            forbidden={x['seed'] for x in train}
            if split_error: level4={'skipped':True,'reason':'Training provenance unavailable; cannot verify rollout seed disjointness'}
            elif forbidden.intersection(seeds): level4={'skipped':True,'reason':'Rollout seeds overlap inference seeds'}
            else: level4=evaluate_free_run_rollouts(cls,system,seeds,rollout_steps if rollout_steps is not None else (31 if system=='schelling' else 51))
    report={'evaluation_protocol':'four_level_v2','run_dir':str(run_dir),'model_id':meta.get('model_id'),'system':system,
        'protocol':meta.get('protocol','unknown'),'held_out_test_sims_used':[p.name for p in held] if execute_reviewed and not level2.get('skipped') else [],
        'eligible_test_simulations':[describe_simulation(p) for p in held], 'excluded_overlap_or_duplicates':rejected,'split_error':split_error,
        'training_manifest_verified_from':'recorded_hashes' if meta.get('observation_manifest') else 'current_original_files_for_historical_run',
        'num_included_simulations':len(train),'leakage_warning':bool(split_error or not held),
        'level1_software_and_contract':level1,'level2_micro_one_step':level2,'level3_epistemic_and_usage':level3,
        'level4_macro_and_ood_rollouts':level4,'dynamic_execution_authorized':execute_reviewed,
        'macro_engine':'Mesa fixed-seed rollouts; actual MultiVeStA validation is a separate command'}
    # Never overwrite previously published evaluation reports.
    dest=run_dir/f'evaluation_report_v2_{uuid4().hex[:8]}.json'
    dest.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    return report


def _flatten_summary_row(report):
    l1=report['level1_software_and_contract'];l2=report['level2_micro_one_step'];l3=report['level3_epistemic_and_usage']['rules_audit'];l4=report['level4_macro_and_ood_rollouts']
    row={k:report.get(k) for k in ('run_dir','model_id','system','protocol','num_included_simulations','leakage_warning')}
    row.update({k:l1.get(k) for k in ('syntax_valid','static_security_passed','contract_compliant')})
    row.update({k:v for k,v in (l1.get('ast_metrics') or {}).items() if k.startswith('parsimony_')})
    for k in ('num_supported','num_candidate','num_undetermined_aspects','evidence_presence_rate','evidence_reference_resolution_rate','formalization_presence_rate'):
        row[k]=l3.get(k)
    for k,v in l2.items():
        if isinstance(v,(int,float,str,bool)) or v is None:row['micro_'+k]=v
        elif k in ('assign_state_happiness','step_move_decision'):
            row.update({f'{k}_{metric}':val for metric,val in v.items()})
    for regime,res in l4.items():
        if not isinstance(res,dict) or 'inferred' not in res:continue
        row[f'{regime}_coverage']=res['comparison_coverage']
        for k in ('survival_rate','invariant_violation_rate','ms_per_step'):
            row[f'{regime}_{k}']=res['inferred'].get(k)
        for obs,metrics in res['comparison'].items():
            row.update({f'{regime}_{obs}_{k}':v for k,v in metrics.items() if isinstance(v,(int,float)) or v is None})
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--run-dir',type=Path);g.add_argument('--compare-all',action='store_true')
    p.add_argument('--test-dir',type=Path);p.add_argument('--test-sims',type=int,default=10)
    p.add_argument('--seeds',type=int,default=30);p.add_argument('--seed-start',type=int,default=101);p.add_argument('--steps',type=int)
    p.add_argument('--execute-reviewed',action='store_true',help='Only after independent source review, inside isolated environment; AST is not a sandbox')
    a=p.parse_args()
    if a.seeds<=0 or a.test_sims<=0 or a.steps is not None and a.steps<=0:p.error('Positive counts required')
    dirs=[a.run_dir.resolve()] if a.run_dir else sorted(p.parent for p in (ROOT/'output').rglob('run.json'))
    if not dirs:raise FileNotFoundError('No run directories')
    if a.execute_reviewed and a.compare_all:p.error('Reviewed execution must be authorized for each individual run')
    rows=[]
    for d in dirs:
        try:
            report=evaluate_run(d,test_dir=a.test_dir,max_test_sims=a.test_sims,rollout_seeds=list(range(a.seed_start,a.seed_start+a.seeds)),rollout_steps=a.steps,execute_reviewed=a.execute_reviewed)
            rows.append(_flatten_summary_row(report))
        except Exception as exc:rows.append({'run_dir':str(d),'evaluation_error':f'{type(exc).__name__}: {exc}'})
    base=ROOT/'output'/f'benchmark_summary_v2_{uuid4().hex[:8]}'
    base.with_suffix('.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    with base.with_suffix('.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r}));w.writeheader();w.writerows(rows)
    print(base.with_suffix('.json'))


if __name__=='__main__':main()
