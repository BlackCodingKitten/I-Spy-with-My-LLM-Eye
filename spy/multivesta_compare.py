"""Run actual MultiVeStA for native and reviewed reconstructed models.

Official MultiVeStA results remain in the two output folders. Secondary curve
metrics are computed from the actual traced logs, not substituted for the JAR's
statistical estimates. The adaptive sample sets need not have equal sizes.
"""
import argparse
import csv
import math
import re
import numpy as np
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from uuid import uuid4
from spy.contracts import ROOT, validate_agent_contract
from spy.evaluate import _compare_curves, _load_raw_jsonl, _resolve_training_manifest


def read_official_results(directory, system):
    """Read the final (not intermediate or per-step samples) CSV written by the supplied JAR."""
    candidates=[p for p in (directory/'MultiVeStA_OUTPUT').glob('*.csv')
                if re.fullmatch(r'parametricMultiQuaTExExprResult_\d{8}_\d{2}_\d{2}_\d{2}\.csv',p.name)]
    if len(candidates)!=1:
        raise ValueError(f'Expected exactly one final MultiVeStA CSV, found {len(candidates)}')
    path=candidates[0]
    names=('avgHappy',) if system=='schelling' else ('avg_distance_from_centroid','avg_visible_neighbours')
    times=list(range(1,32 if system=='schelling' else 52,2))
    with path.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    if [float(r['x']) for r in rows]!=times:raise ValueError('Unexpected MultiVeStA time grid')
    out={}
    for name in names:
        column=f'MyProperty(x;{name})'
        data={'mean':[float(r[column]) for r in rows], 'ci_half_width':[float(r[column+'_CI/2']) for r in rows],
              'variance':[float(r[column+'_Var']) for r in rows], 'n_samples':[int(r[column+'_NSamples']) for r in rows]}
        if not all(math.isfinite(x) for seq in data.values() for x in seq) or any(x<0 for x in data['ci_half_width']) or any(x<=0 for x in data['n_samples']):
            raise ValueError('Invalid MultiVeStA estimates')
        out[name]=data
    return {'file':str(path.relative_to(directory)),'query_steps':times,'observables':out}


def compare_official(gt,pred):
    if gt['query_steps']!=pred['query_steps']:raise ValueError('Different MultiVeStA query grids')
    comparison={}
    for name,g in gt['observables'].items():
        p=pred['observables'][name];gm=np.asarray(g['mean']);pm=np.asarray(p['mean']);gh=np.asarray(g['ci_half_width']);ph=np.asarray(p['ci_half_width'])
        d=pm-gm;tail=d[-max(1,math.ceil(.2*len(d))):]
        comparison[name]={'curve_mae':float(np.mean(np.abs(d))),'curve_rmse':float(np.sqrt(np.mean(d*d))),
            'asymptotic_bias':float(np.mean(tail)),'asymptotic_mae':float(np.mean(np.abs(tail))),
            'ci95_overlap_rate':float(np.mean((gm-gh<=pm+ph)&(pm-ph<=gm+gh))),
            'n_samples_ground_truth':g['n_samples'],'n_samples_inferred':p['n_samples'],
            'gt_final_mean':float(gm[-1]),'inferred_final_mean':float(pm[-1])}
    return comparison


def collect(directory,system,expected_mode,training_seeds):
    times=list(range(1,32 if system=='schelling' else 52,2))
    names=('avgHappy',) if system=='schelling' else ('avg_distance_from_centroid','avg_visible_neighbours')
    curves={k:[] for k in names};seeds=set();overlap=[];errors=[];completed=[]
    paths=sorted(directory.glob('simulation_*.jsonl'))
    for path in paths:
        try:
            records=_load_raw_jsonl(path);seed=int(records[0]['seed'])
            if seed in seeds: raise ValueError('Repeated simulation seed')
            seeds.add(seed)
            if seed in training_seeds: overlap.append(seed)
            if any(r.get('invariant_violation_count',0)>0 for r in records):
                raise ValueError('Environmental invariant violations in logged trajectory')
            if any(r.get('implementation')!=expected_mode or r['seed']!=seed for r in records):
                raise ValueError('Incorrect provenance')
            by_time={r['step']:r for r in records}
            if any(t not in by_time for t in times): raise ValueError('Incomplete query horizon')
            local={k:[float(by_time[t]['observables'][k]) for t in times] for k in names}
            import math
            if not all(math.isfinite(v) for series in local.values() for v in series): raise ValueError('Nonfinite observable')
            for k,series in local.items():curves[k].append(series)
            completed.append(seed)
        except Exception as exc:errors.append(f'{path.name}: {type(exc).__name__}: {exc}')
    result_files=[str(p.relative_to(directory)) for p in directory.rglob('*') if p.is_file() and p.suffix.lower() not in ('.jsonl','.log')]
    return {'sample_files':len(paths),'complete_samples':len(completed),'sample_coverage':len(completed)/len(paths) if paths else None,
            'completed_seeds':completed,'training_seed_overlap':overlap,'errors':errors,'query_steps':times,'curves':curves,'official_output_files_and_metadata':result_files}


def compare(run_dir,*,execute_reviewed=False,seed_of_seeds=20261202,scenario=None,smoke=False):
    if not execute_reviewed:raise PermissionError('Explicit reviewed-code opt-in inside an isolated environment required')
    run_dir=Path(run_dir).resolve();meta=json.loads((run_dir/'run.json').read_text());system=meta['system']
    code=run_dir/'agents_inferred.py';report=validate_agent_contract(code.read_text(),system)
    if not (report['contract_compliant'] and report['static_security_passed']):raise ValueError('Failed static agent checks')
    train=_resolve_training_manifest(meta,system);train_seeds={r['seed'] for r in train}
    target=run_dir/'multivesta'/f'{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    target.mkdir(parents=True,exist_ok=False)
    scenario=scenario or {}
    result={'engine':'MultiVeStA JAR, original MultiQuaTEx queries','system':system,'seed_of_seeds':seed_of_seeds,'scenario_overrides':scenario,
            'agent_sha256':hashlib.sha256(code.read_bytes()).hexdigest(),'smoke_test':smoke,'status':'started','runs':{},'comparison':{}}
    out=target/'comparison.json'
    try:
        for mode in ('native','inferred'):
            directory=target/mode
            cmd=['bash',str(ROOT/'runAnalyses.sh'),system,'--log-dir',str(directory),'--seed-of-seeds',str(seed_of_seeds),'--scenario-json',json.dumps(scenario)]
            if mode=='inferred':cmd+=['--agent',str(code),'--execute-reviewed']
            if smoke:cmd+=['--smoke']
            completed=subprocess.run(cmd,cwd=ROOT,check=False)
            result['runs'][mode]={'exit_code':completed.returncode,'directory':str(directory),**collect(directory,system,mode,train_seeds)}
            if completed.returncode:raise RuntimeError(f'MultiVeStA {mode} returned {completed.returncode}')
        gt=result['runs']['native'];pred=result['runs']['inferred']
        if gt['training_seed_overlap'] or pred['training_seed_overlap']:
            result['status']='invalid_training_seed_overlap'
        elif not gt['complete_samples'] or not pred['complete_samples']:
            result['status']='no_complete_samples'
        elif gt['errors'] or pred['errors']:
            result['status']='incomplete_or_invalid_sample_logs'
        else:
            gt['official_results']=read_official_results(target/'native',system)
            pred['official_results']=read_official_results(target/'inferred',system)
            result['comparison']=compare_official(gt['official_results'],pred['official_results'])
            result['log_derived_comparison']={k:_compare_curves(gt['curves'][k],pred['curves'][k]) for k in gt['curves']}
            result['status']='completed'
            result['common_logged_seeds']=len(set(gt['completed_seeds'])&set(pred['completed_seeds']))
        result['interpretation']='Primary comparison uses actual MultiVeStA final CSV estimates and CI half-widths. Log-derived metrics are secondary. CI overlap is descriptive, not an equivalence test.'
    except Exception as exc:
        result['status']='failed';result['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        out.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        print(out,flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--execute-reviewed',action='store_true');p.add_argument('--seed-of-seeds',type=int,default=20261202)
    p.add_argument('--scenario-json',default='{}');p.add_argument('--smoke',action='store_true',help='Two-sample infrastructure test, not a scientific benchmark')
    a=p.parse_args();compare(a.run_dir,execute_reviewed=a.execute_reviewed,seed_of_seeds=a.seed_of_seeds,scenario=json.loads(a.scenario_json),smoke=a.smoke)


if __name__=='__main__':main()
