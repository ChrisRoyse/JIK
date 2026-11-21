"""Bind all scientific stages and current owners to the bounded replay candidate."""
from copy import deepcopy
from pathlib import Path

from audit import past_pipeline_contract as previous
from audit.checked_pipeline_authority import Inputs
from audit.surface_device_queue import identity, need, sha, stamp
from claims import process_handoff as process

ROOT = previous.ROOT; REPO = previous.REPO; answer = previous.answer
ANSWER = previous.ANSWER; DECODER = previous.DECODER
read = previous.read; answer_complete = previous.answer_complete
PARENT = dict(path=str(ROOT/'past-executable-authority-v1-20261025/authority.json'),
    pin='01f56dc17d47b564ce5fef12c3c6db2d4fafbd7bddb8dbf9c1e9fe9d9fad46e9')
OBSERVATION = dict(path=str(ROOT/'phase231-owner-observation.json'),
    pin='c7b0011dcf6cd4cb457c27ea877a8ab90cdd2c63f61c021f3274504afdcc45d9')
RETAINED = dict(path=str(ROOT/'past-executable-cold-v1-20261025/report.json'),
    pin='5443afdc28a8da236507e9832a9b78f8eb2483997934567160ede9f608b797a1')
CPU_TERMINAL = dict(path=str(ROOT/'phase231-cpu-terminal-observation.json'),
    pin='b5faf5e2109ba08d8c10593a0c5e09f9adf8684f6f77089a3f3d459705679917')
CPU = {
    'device': ('replayed-energy-device-cpu-v1-20261025', 'bdfe2b3e137187c4fbf791d2bc5072176d8e906b2ac5d547d926e01376afc950'),
    'device_cold': ('replayed-energy-device-cold-v1-20261025', '5a635cf9ff2a6be80f67dec9837f9fcec866e031c23e97444b468e2c45d71738'),
    'continuation': ('replayed-continuation-cpu-v1-20261025', '978bc760324883dab86d9891375d22591b3fc8f08ec813a712676999a9c090b5'),
    'continuation_cold': ('replayed-continuation-cold-v1-20261025', 'd6035d239c624607ebfdee49ea0d1647b44cb9c4ee7540a2e34c83e98bb021d5'),
    'match': ('replayed-continuation-readback-v1-20261025', '3b8fc6ea3a1dde6aae9185084e9c50f27a071b609c1211ede55deb1b43276e85'),
}
REFERENCE = {name:dict(path=str(ROOT/'checked-complete-pipeline-v1-20261025/placement'/folder),pin=pin)
    for name,folder,pin in (
    ('runtime','checked-runtime','eff30ce86f395948ab46152a560255315bc3f617749b8f1a442b13cda3ea4eeb'),
    ('runtime-cold','checked-runtime-cold','bfdc3481f4a24ce14dab646c36897e632681464c51fe69b3c154af1b6c6ad1d0'),
    ('qualification','resumed','f98c4d0a64bfb98b8ebb1093991ef900b4c879b9a66911438cdd0846e05f98f9'),
    ('qualification-cold','cold','c93825c70862660c2f6ef51a62479143416901ed1645b600571aba3aca15ad36'),
    ('match','match','866c9f7eb4feba19c05ed7ea09a4ddfc2828e0bb3c60411c65c638daea35fc52'))}
NEW = tuple('audit/'+n+'.py' for n in (
    'replayed_pipeline_contract','replayed_pipeline','replayed_placement_program','replayed_pipeline_seal',
    'replayed_pipeline_seal_readback','replayed_pipeline_retirement','replayed_pipeline_proof','replayed_pipeline_readback'))


def base():
    parent,old,d,parent_fresh = previous.authenticate(Path(PARENT['path']),PARENT['pin'])
    inputs = Inputs(); obs = inputs.read(OBSERVATION); retained = inputs.read(RETAINED)
    need(obs['parent']==PARENT and obs['stage_count']==43 and obs['process_signals']==obs['jobs_started']==0
         and obs['readiness']=='observation_only' and not obs['retirement_ready'], 'REPLAYED_PIPELINE_OBSERVATION')
    need(retained['complete'] and retained['cold_readback_exact'] and retained['authority']==PARENT['pin']
         and retained['code']==parent['code'], 'REPLAYED_PIPELINE_RETAINED_PROOF')
    reports={}; refs={}; code=dict(parent['code'])
    for name,(folder,pin) in CPU.items():
        ref=dict(path=str(ROOT/folder/'report.json'),pin=pin); value=inputs.read(ref)
        inputs.physical(ROOT/folder,value['files']); reports[name]=value; refs[name]=ref
    a,b,u,c,m=(reports[n] for n in CPU)
    need(a['complete'] and b['complete'] and a['device']==b['device']=='cpu' and a['all_exact'] and b['all_exact']
         and a['schema']=='replayed-energy-device-v1' and b['schema']=='replayed-energy-device-cold-v1'
         and a['executed_updates']==b['replayed_updates']==12 and a['candidate_restarts']==6 and b['restart_count']==3
         and b['source_pin']==CPU['device'][1] and a['code']==b['code'], 'REPLAYED_PIPELINE_CPU_DEVICE')
    need(u['complete'] and c['complete'] and m['complete']
         and u['schema']==c['schema']=='replayed-continuation-v1' and m['schema']=='replayed-continuation-readback-v1'
         and u['device']==c['device']==m['device']=='cpu' and m['same_complete_comparison']
         and m['implementation']=='replayed_energy' and m['mixed_branch_roles']==['completed','partial','fresh']
         and m['candidate_pin']==CPU['continuation'][1] and m['cold_pin']==CPU['continuation_cold'][1]
         and c['previous_pin']==m['candidate_pin'] and u['results_pin']==c['results_pin']==m['results_pin']
         and u['code']==c['code']==m['code'] and u['constructions']==c['constructions']==m['constructions']
         and all(not v['promoted'] for v in (a,b,u,c,m)), 'REPLAYED_PIPELINE_CPU_CONTINUATION')
    for v in (u,c):
        ref=v['experiment']; inner=inputs.read(dict(path=str(Path(ref['path'])/'report.json'),pin=ref['pin']))
        need(inner['complete'] and inner['execution']['code']==v['code']
             and inner['results_pin']==v['results_pin'], 'REPLAYED_PIPELINE_INNER_BINDING')
        inputs.physical(ref['path'],inner['files'])
    ended=inputs.read(CPU_TERMINAL)
    need(all(v is None for v in ended['processes'].values()) and
         set(ended['processes'])=={str(v['pid']) for v in obs['protected'].values()},'REPLAYED_PIPELINE_CPU_TERMINAL')
    for ref in ended['receipts'].values():
        need(inputs.read(ref)['complete'], 'REPLAYED_PIPELINE_CPU_RECEIPT')
    for name,h in {**a['code'],**m['code']}.items():
        need(name not in code or code[name]==h, 'REPLAYED_PIPELINE_SOURCE_CONFLICT')
        inputs.add(REPO/'scripts'/name,h); code[name]=h
    for name in NEW:
        need(name not in code, 'REPLAYED_PIPELINE_NEW_CONFLICT'); code[name]=sha(REPO/'scripts'/name)
    for name,ref in REFERENCE.items():
        value=inputs.read(dict(path=str(Path(ref['path'])/'report.json'),pin=ref['pin']))
        need(value['complete'], 'REPLAYED_PIPELINE_REFERENCE_INCOMPLETE')
        inputs.physical(ref['path'],value['files'])
    for ref in obs['launches'].values():
        need(inputs.read(ref)==ref['value'] and ref['value']['authority']==PARENT['pin'], 'REPLAYED_PIPELINE_LAUNCH_PIN')
    cfg=deepcopy(parent)
    cfg.update(schema='replayed-complete-pipeline-v1',parent=PARENT,observation=OBSERVATION,retained_proof=RETAINED,
        boot=obs['boot'],owners=obs['owners'],protected=obs['protected'],stop_order=obs['stop_order'],
        launches=obs['launches'],source_job=obs['source_job'],code=code,candidate_qualifications=refs,
        reference_proofs=REFERENCE,reference_cpu_qualification=parent['reference_cpu_qualification'],
        protected_terminal_observation=CPU_TERMINAL)
    cfg['execution'].update(candidate='replayed_energy',reference='checked_energy')
    need(obs['stages']==dict(answer=cfg['answer_stages'],decoder=cfg['decoder_stages'],followons=cfg['followon_stages']),
         'REPLAYED_PIPELINE_STAGE_INHERITANCE')
    def fresh():
        parent_fresh(); inputs.fresh()
        for name,h in code.items(): need(sha(REPO/'scripts'/name)==h, 'REPLAYED_PIPELINE_CODE_CHANGED')
    fresh(); return cfg,old,d,fresh


def scope(cfg,wanted):
    need(set(cfg)==set(wanted),'REPLAYED_PIPELINE_FIELDS')
    for key in wanted: need(cfg[key]==wanted[key],'REPLAYED_PIPELINE_SCOPE:'+key)
    need(set(cfg['owners'])=={'coordinator','placement','worker'} and len(cfg['protected'])==3
         and cfg['stop_order']==['coordinator','placement','worker']
         and len(cfg['answer_stages'])+len(cfg['decoder_stages'])+sum(map(len,cfg['followon_stages'].values()))==43,
         'REPLAYED_PIPELINE_CLOSURE')


def protected(cfg):
    result={}
    for name,row in cfg['protected'].items():
        now=process.process(row['pid'])
        need(now is None or (now['starttime']==row['starttime'] and now['command']==row['command']),
             'REPLAYED_PIPELINE_PROTECTED_IDENTITY')
        result[name]=now
    return result


def live(cfg):
    need(Path('/proc/sys/kernel/random/boot_id').read_text().strip()==cfg['boot'],'REPLAYED_PIPELINE_BOOT')
    rows=process.capture(list(cfg['owners'].values()),[cfg['owners'][n]['pid'] for n in cfg['stop_order']])
    expected={v['pid']:v for v in cfg['owners'].values()}
    need(all(process.binding(v)==process.binding(expected[v['pid']]) for v in rows),'REPLAYED_PIPELINE_PROCESS_CLOSURE')
    for name,ref in cfg['launches'].items():
        value=read(ref); owner=cfg['owners'][name]
        need(value==ref['value'] and value['pid']==owner['pid'] and value['starttime']==owner['starttime']
             and not any((Path(ref['path']).parent/n).exists() for n in ('report.json','failure.json')),
             'REPLAYED_PIPELINE_LAUNCH_CHANGED')
    need(not any((Path(cfg['source_job'])/n).exists() for n in ('report.json','failure.json')),
         'REPLAYED_PIPELINE_WORKER_TERMINAL')
    protected(cfg); return rows


def terminal(cfg):
    for row in cfg['owners'].values():
        now=identity(row['pid']); need(now in (None,row['starttime']),'REPLAYED_PIPELINE_PID_REUSED')
        need(now is None,'REPLAYED_PIPELINE_LIVE_PREDECESSOR')


def prepare():
    cfg,_,_,fresh=base(); scope(cfg,cfg); live(cfg); fresh(); return cfg


def authenticate(path,pin):
    cfg=read(dict(path=str(path),pin=pin)); wanted,old,d,fresh=base(); scope(cfg,wanted); before=stamp(Path(path))
    def current():
        fresh(); need(stamp(Path(path))==before,'REPLAYED_PIPELINE_AUTHORITY_CHANGED')
    return cfg,old,d,current


def cpu_ref(cfg,name):
    ref=cfg['candidate_qualifications'][name]; return dict(path=str(Path(ref['path']).parent),pin=ref['pin'])
