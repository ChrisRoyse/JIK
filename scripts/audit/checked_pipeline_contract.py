"""Versioned execution scope for the nine-owner checked-energy successor."""
from pathlib import Path

from audit import checked_pipeline_authority as binding
from audit import energy_pipeline_contract as original
from audit import checked_pipeline_followons as followons
from audit.surface_device_queue import identity, need, sha, stamp

ROOT = binding.P; REPO = binding.REPO; answer = original.answer
ANSWER = original.ANSWER; DECODER = original.DECODER
read = original.read
OWNER = dict(path=str(ROOT/'checked-pipeline-authority-v4-20261025/authority.json'),
    pin='a3e1a9cd0207df18756584efd6ca2088c4d6f73f12f3c01b92f251a5d52a91e0')
OWNER_BACK = dict(path=str(ROOT/'checked-pipeline-authority-back-v5-20261025/report.json'),
    pin='73ae923918c61d8e1aae66eb94d333bdc19690b04a9d83d35eaedcfb172fdeaa')
NEW = tuple('audit/'+n+'.py' for n in (
    'checked_pipeline_contract', 'checked_pipeline_followons', 'checked_pipeline', 'checked_placement_program',
    'checked_pipeline_seal', 'checked_pipeline_seal_readback', 'checked_pipeline_retirement',
    'checked_pipeline_proof', 'checked_pipeline_readback'))


def base():
    owner = read(OWNER); expected, inputs, inherited_fresh = binding.derive()
    binding.scope(owner, expected)
    back = read(OWNER_BACK)
    need(back['complete'] and back['authority'] == OWNER['pin'], 'CHECKED_EXEC_OWNER_READBACK')
    parent_ref = owner['authorities']['coordinator']
    parent, old, decoder, prior_fresh = original.authenticate(Path(parent_ref['path']), parent_ref['pin'])
    code = dict(owner['code'])
    for name in NEW:
        need(name not in code, 'CHECKED_EXEC_NEW_SOURCE_CONFLICT')
        code[name] = sha(REPO/'scripts'/name)
    def fresh():
        inputs.fresh(); inherited_fresh(); prior_fresh()
        need(sha(OWNER['path']) == OWNER['pin'] and sha(OWNER_BACK['path']) == OWNER_BACK['pin'],
             'CHECKED_EXEC_OWNER_CHANGED')
        for name, pin in code.items(): need(sha(REPO/'scripts'/name) == pin, 'CHECKED_EXEC_CODE_CHANGED')
    fresh()
    return owner, parent, old, decoder, code, fresh


def expected(owner, parent, old, decoder, code):
    return dict(schema='checked-complete-pipeline-v1', owner=OWNER, owner_readback=OWNER_BACK,
        owners=owner['owners'], protected=owner['protected'], stop_order=owner['stop_order'],
        source_job=owner['current_job'], completed_stages=owner['completed_stages'], code=code,
        answer=ANSWER, decoder=DECODER, answer_stages=parent['answer_stages'], decoder_stages=parent['decoder_stages'],
        counts=old['counts'], evaluation=old['evaluation'], decoder_train=decoder['train'], decoder_updates=decoder['updates'],
        followon_groups=list(followons.GROUPS), followon_stages={k:list(v) for k,v in followons.STAGES.items()},
        followon_authorities={k:owner['authorities'][k] for k in followons.GROUPS},
        original_scopes=owner['original_scopes'], candidate_qualifications=owner['candidate_qualifications'],
        cuda_boundary=original.CUDA_BOUNDARY, cuda_reference=original.previous.CUDA_REFERENCE,
        reference=original.REFERENCE, reference_cpu=read(original.PARENT)['cpu']['batched'],
        execution=dict(serial=True, automatic_retry=False, subset=None, length_limit=None, best_of_proposals=False,
            device='cuda', modes=['qualify', 'reference'], numerical_equality='exact',
            candidate='checked_energy', original_sources_unchanged=True),
        retention_owner='ChrisRoyse/MNLM#29')


def scope(cfg, wanted):
    need(set(cfg) == set(wanted), 'CHECKED_EXEC_FIELDS')
    for key in wanted:
        need(cfg[key] == wanted[key], 'CHECKED_EXEC_SCOPE:'+key)
    need(len(cfg['owners']) == 9 and len(cfg['protected']) == 3
         and len(cfg['answer_stages']) + len(cfg['decoder_stages'])
             + sum(map(len, cfg['followon_stages'].values())) == 43, 'CHECKED_EXEC_CLOSURE')


def prepare():
    owner, parent, old, decoder, code, fresh = base()
    cfg = expected(owner, parent, old, decoder, code)
    binding.live(owner); fresh(); return cfg


def authenticate(path, pin):
    cfg = read(dict(path=str(path), pin=pin))
    owner, parent, old, decoder, code, fresh = base()
    scope(cfg, expected(owner, parent, old, decoder, code)); before = stamp(Path(path))
    def current():
        fresh(); need(stamp(Path(path)) == before, 'CHECKED_EXEC_AUTHORITY_CHANGED')
    return cfg, old, decoder, current


def live(cfg):
    return binding.live(read(cfg['owner']))['owners']


def terminal(cfg):
    for value in cfg['owners'].values():
        now = identity(value['pid'])
        need(now in (None, value['starttime']), 'CHECKED_EXEC_PID_REUSED')
        need(now is None, 'CHECKED_EXEC_LIVE_PREDECESSOR')


def cpu_ref(cfg, name):
    ref = cfg['candidate_qualifications'][name]
    return dict(path=str(Path(ref['path']).parent), pin=ref['pin'])


def answer_complete(root, outputs, cfg):
    """Keep original completion gates while explicitly accepting the retained receipt."""
    need(tuple(outputs) == answer.STAGES, 'CHECKED_ANSWER_COMPLETION_STAGES')
    values = {}
    for name in answer.STAGES:
        ref = outputs[name]
        if name == 'prior-readback':
            saved = cfg['completed_stages'][name]
            need(ref == saved['result'] and read(saved['receipt']) == ref, 'CHECKED_ANSWER_RETAINED_RECEIPT')
            values[name] = original.previous.decoder.stage(ref, name, Path(ref['path']).parent)
        else:
            values[name] = original.previous.decoder.stage(ref, name, root)
        need(read(dict(path=str(root/f'completed-{name}.json'), pin=sha(root/f'completed-{name}.json'))) == ref,
             'CHECKED_ANSWER_RECEIPT')
    t, b, e = (values[n] for n in ('training', 'training-readback', 'evaluation'))
    need(t['full_population_trained'] and t['gpu_used'] and t['mode'] == 'full'
         and t['optimizer_updates'] == b['optimizer_updates'] == 3*91540 and b['full_population_trained']
         and b['training']['pin'] == outputs['training']['pin'], 'CHECKED_ANSWER_COMPLETION_TRAINING')
    need(e['full_population_trained'] and e['full_population_evaluated'] and e['scored']['cases'] == 23513,
         'CHECKED_ANSWER_COMPLETION_EVALUATION')
    return {n:r['pin'] for n,r in outputs.items()}
