"""CPU qualification of Boolean validation batching on real legal document updates."""
import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import torch

from audit import energy_placement_qualification as original
from audit import native_energy_batch_cpu as cohort
from claims.process_conditions import write_committed
from model import native_placement_batched_checks as active
from model import native_placement_training as base
from model.checked_energy_forecaster import CheckedEnergyForecaster, energy_loss
from model.native_population_training import cpu, fingerprint
from text.constellation_corpus import file_sha, need

REPO = Path(__file__).resolve().parents[1]


def make(bundle, target, architecture, arm):
    need(arm in ('reference', 'candidate'), 'CHECKED_ENERGY_ARM')
    cls = base.NativePlacementForecaster if arm == 'reference' else CheckedEnergyForecaster
    p = bundle['policy']
    model = cls(target, target_pin=bundle['target_ref']['pin'], architecture=architecture,
                seed=p['seed'], placement_seed=p['placement_seed'], cache_bytes=p['cache_bytes'],
                output_bytes=p['output_bytes'])
    return model, base.optimizer_for(model, p)


def restore(bundle, target, architecture, arm, saved, step):
    model, opt = make(bundle, target, architecture, arm)
    model.load_state_dict(saved['model'], strict=True); opt.load_state_dict(saved['optimizer'])
    active.validate_optimizer(model, opt, bundle['policy'], step)
    need(fingerprint((model.state_dict(), opt.state_dict())) ==
         fingerprint((saved['model'], saved['optimizer'])), 'CHECKED_ENERGY_RESTORE')
    return model, opt


def score_controls(probe):
    s, t, v = deepcopy(probe); negative = {}
    def reject(name, *args, **kwargs):
        codes = []
        for fn in (base.energy_loss, energy_loss):
            try: fn(*args, **kwargs)
            except ValueError as exc: codes.append(str(exc))
            else: raise AssertionError('CHECKED_ENERGY_NEGATIVE_ACCEPTED:'+name)
        need(codes[0] == codes[1], 'CHECKED_ENERGY_REFUSAL_DIFFERENT')
        negative[name] = codes[0]
    reject('empty', [], [], v)
    reject('memory', s, t, v, working_bytes=1)
    reject('variance', s, t, {n:float('nan') for n in v})
    reject('missing_slot', [{n:x for n,x in s[0].items() if n != next(iter(v))}], t[:1], v)
    reject('shape', s, t[:-1], v)
    for side, values in (('samples', s), ('targets', t)):
        for row, slots in enumerate(values):
            for lane, tensor in slots.items():
                index = (0,)*tensor.ndim; saved = tensor[index].item()
                tensor[index] = float('nan')
                reject(f'nonfinite/{side}/{row}/{lane}', s, t, v)
                tensor[index] = saved
    return negative


def isolated(probe):
    records = []
    for empirical in (False, True):
        for arm, fn in (('reference', base.energy_loss), ('candidate', energy_loss)):
            samples, targets, variances = deepcopy(probe)
            for row in samples:
                for x in row.values(): x.requires_grad_(True)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                out = fn(samples, targets, variances, empirical=empirical)
                out['loss'].backward()
            records.append(dict(arm=arm, empirical=empirical, output=cpu(out),
                gradients=cpu([{n:x.grad for n,x in row.items()} for row in samples]),
                isfinite_calls=sum(e.count for e in prof.key_averages() if e.key == 'aten::isfinite')))
    return records


def code():
    pins = cohort.code()
    pins['audit/checked_energy_readback.py'] = file_sha(REPO/'audit/checked_energy_readback.py')
    return pins


def run(a):
    began = tick = time.perf_counter(); cpu0 = time.process_time()
    a.output.mkdir(parents=True, exist_ok=False); original.configure('cpu')
    source, bundle, target, items = cohort.sources(a.root)
    policy = dict(bundle['policy'], device='cpu'); frozen = fingerprint(target.state_dict())
    pins = code(); phases = dict(authentication=time.perf_counter()-tick); tick=time.perf_counter()
    for name, pin in pins.items():
        path=a.output/'source'/name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((REPO/name).read_bytes()); need(file_sha(path)==pin, 'CHECKED_ENERGY_SOURCE_COPY')
    phases['source_capture']=time.perf_counter()-tick; tick=time.perf_counter()
    files={}; cases={}; timings=[]; probes=[]; first_probes={}
    for architecture in base.ARCHITECTURES:
        models={arm:make(bundle,target,architecture,arm) for arm in ('reference','candidate')}
        need(fingerprint((models['reference'][0].state_dict(),models['reference'][1].state_dict())) ==
             fingerprint((models['candidate'][0].state_dict(),models['candidate'][1].state_dict())),
             'CHECKED_ENERGY_INITIAL')
        states=[]
        for step,item in enumerate(items):
            outputs={}
            for arm in (('reference','candidate') if step%2==0 else ('candidate','reference')):
                model,opt=models[arm]; handle=None
                if architecture=='shared' and step==0:
                    def capture(module, args, output):
                        if arm not in first_probes:
                            first_probes[arm]=cpu((output,item['frames'][1:1+len(output)],module.variances()))
                            if arm=='candidate': probes.append(first_probes[arm])
                    handle=model.placement['assembled'].register_forward_hook(capture)
                start=time.perf_counter()
                try: record,gradients,noise=active.update(model,opt,item,step,policy,target=target)
                finally:
                    if handle is not None: handle.remove()
                timings.append(dict(architecture=architecture,arm=arm,step=step+1,seconds=time.perf_counter()-start))
                need(record==bundle['cpu_reference'][architecture]['updates'][step]['record'],
                     'CHECKED_ENERGY_PRIOR_CPU')
                value=original.payload(model,opt,record,gradients,noise)
                name=f'{architecture}-{arm}-{step+1}.pt'
                files[name]=cohort.save(a.output/name,value); outputs[arm]=value
            need(fingerprint(outputs['reference'])==fingerprint(outputs['candidate']), 'CHECKED_ENERGY_UPDATE_DIFFERENT')
            saved=original.checked(a.output,f'{architecture}-candidate-{step+1}.pt',files[f'{architecture}-candidate-{step+1}.pt'])
            models['candidate']=restore(bundle,target,architecture,'candidate',saved,step+1)
            states.append(fingerprint(outputs['candidate']))
        model,opt=models['candidate']; held=next(i for i in bundle['items'] if i['side']=='query')
        controls=original.controls(model,opt,items[-1],held,target,len(items),policy)
        cases[architecture]=dict(states=states,controls=controls)
        print(json.dumps(dict(architecture=architecture,paired_updates=5,exact=True)),flush=True)
        del models,model,opt,outputs,saved,value; gc.collect()
    phases['updates_persistence_controls']=time.perf_counter()-tick; tick=time.perf_counter()
    need(fingerprint(first_probes['reference'])==fingerprint(first_probes['candidate']), 'CHECKED_ENERGY_PROBE_DIFFERENT')
    probe=probes[0]; files['probe.pt']=cohort.save(a.output/'probe.pt',probe)
    scores=isolated(probe); files['scores.pt']=cohort.save(a.output/'scores.pt',scores)
    for i in (0,2):
        need(fingerprint((scores[i]['output'],scores[i]['gradients'])) ==
             fingerprint((scores[i+1]['output'],scores[i+1]['gradients'])), 'CHECKED_ENERGY_ISOLATED_DIFFERENT')
    negatives=score_controls(probe)
    phases['isolated_scores_controls']=time.perf_counter()-tick; tick=time.perf_counter()
    need(fingerprint(target.state_dict())==frozen, 'CHECKED_ENERGY_TARGET_CHANGED')
    need(all(file_sha(REPO/n)==pin for n,pin in pins.items()), 'CHECKED_ENERGY_CODE_CHANGED')
    need(not torch.cuda.is_initialized(), 'CHECKED_ENERGY_UNEXPECTED_GPU')
    phases['final_readback']=time.perf_counter()-tick
    seconds=time.perf_counter()-began
    need(.9<=sum(phases.values())/seconds<=1.000001, 'CHECKED_ENERGY_PHASE_COVERAGE')
    result=dict(schema='checked-energy-qualification-v1',complete=True,device='cpu',code=pins,
        source=cohort.source.SOURCE,source_state=source['bundle_state'],policy=policy,cases=cases,files=files,timings=timings,
        scope=dict(documents=5,targets=66,architectures=3,paired_updates=15,executed_updates=30,restarts=15,
            dimensions=bundle['dimensions'],probe_rows=len(probe[0]),
            probe_values=sum(x.numel() for collection in probe[:2] for row in collection for x in row.values())),
        controls=negatives,isfinite_calls=[{k:v for k,v in row.items() if k in ('arm','empirical','isfinite_calls')} for row in scores],
        all_updates_exact=True,gpu_qualified=False,promoted=False,phases=phases,seconds=seconds,
        cpu_seconds=time.process_time()-cpu0,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        acceptance='author-checked only')
    write_committed(a.output/'report.json',result)
    print(json.dumps(dict(pin=file_sha(a.output/'report.json'),seconds=seconds,scope=result['scope'],isfinite_calls=result['isfinite_calls'])),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try: run(args)
    except BaseException as error:
        if args.output.exists():write_committed(args.output/'failure.json',dict(error=type(error).__name__,detail=str(error)))
        raise
