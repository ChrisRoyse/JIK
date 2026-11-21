"""Exact full-pipeline scope for the current three owners and past-mask candidate."""
from copy import deepcopy
from pathlib import Path

from audit import checked_pipeline_contract as previous
from audit.checked_pipeline_authority import Inputs
from audit.surface_device_queue import identity, need, sha, stamp
from claims import process_handoff as process

ROOT = previous.ROOT; REPO = previous.REPO; answer = previous.answer
ANSWER = previous.ANSWER; DECODER = previous.DECODER
read = previous.read; answer_complete = previous.answer_complete
PARENT = dict(path=str(ROOT/'checked-executable-authority-v1-20261025/authority.json'),
    pin='72afbcfbb07732c279b41365894e3d3c4a3767cf3b5dbd6b6dfb7a6b285604a0')
OBSERVATION = dict(path=str(ROOT/'phase223-owner-observation.json'),
    pin='230e70b82cb9f615c42fac5026fbea05e333025515c805b889287137687ec591')
RETAINED = dict(path=str(ROOT/'checked-executable-cold-v1-20261025/report.json'),
    pin='353a19e1e82f944d7d2bf1f55d249bd6ac0a35ed08422614bea081f54ef5c751')
CPU = {
    'device': ('native-past-device-cpu-v1-20261025', '0b0007c9f687a79a6e1fe4db5dd875927330075f6afce54fbfc37904249361f5'),
    'device_cold': ('native-past-device-cold-v1-20261025', '352e3d690cfcd6dbc45dd37bcc8fff24846a280084ffc3a306164202734d4b53'),
    'continuation': ('native-past-continuation-cpu-v1-20261025', '648f711dd7a346ee0b7fe96d12da5c431157f10e006cc1cdc0eb266915d4bcf9'),
    'continuation_cold': ('native-past-continuation-cold-v1-20261025', '871efdaa3c874169d8fa25f089988fcb5272759bb1e56ebc438c1fd235a732ff'),
    'match': ('native-past-continuation-match-v1-20261025', 'a51f14cb2f0c3e5adbbad4f16c6138782bf1362e2d151c5e1be38f57c20e3f54'),
}
REFERENCE = {name:dict(path=str(ROOT/'checked-complete-pipeline-v1-20261025/placement'/folder),pin=pin)
    for name,folder,pin in (
    ('runtime','checked-runtime','eff30ce86f395948ab46152a560255315bc3f617749b8f1a442b13cda3ea4eeb'),
    ('runtime-cold','checked-runtime-cold','bfdc3481f4a24ce14dab646c36897e632681464c51fe69b3c154af1b6c6ad1d0'),
    ('qualification','resumed','f98c4d0a64bfb98b8ebb1093991ef900b4c879b9a66911438cdd0846e05f98f9'),
    ('qualification-cold','cold','c93825c70862660c2f6ef51a62479143416901ed1645b600571aba3aca15ad36'),
    ('match','match','866c9f7eb4feba19c05ed7ea09a4ddfc2828e0bb3c60411c65c638daea35fc52'))}
NEW = tuple('audit/'+n+'.py' for n in (
    'past_pipeline_contract','past_pipeline','past_placement_program','past_pipeline_seal',
    'past_pipeline_seal_readback','past_pipeline_retirement','past_pipeline_proof','past_pipeline_readback'))


def base():
    parent,old,d,parent_fresh = previous.authenticate(Path(PARENT['path']),PARENT['pin'])
    inputs = Inputs(); obs = inputs.read(OBSERVATION); retained = inputs.read(RETAINED)
    need(obs['parent']==PARENT and obs['stage_count']==43 and obs['process_signals']==obs['jobs_started']==0
         and obs['readiness']=='observation_only' and not obs['retirement_ready'], 'PAST_PIPELINE_OBSERVATION')
    need(retained['complete'] and retained['cold_readback_exact'] and retained['authority']==PARENT['pin']
         and retained['code']==parent['code'], 'PAST_PIPELINE_RETAINED_PROOF')
    reports={}; refs={}; code=dict(parent['code'])
    for name,(folder,pin) in CPU.items():
        ref=dict(path=str(ROOT/folder/'report.json'),pin=pin); value=inputs.read(ref)
        inputs.physical(ROOT/folder,value['files']); reports[name]=value; refs[name]=ref
    a,b,u,c,m=(reports[n] for n in CPU)
    need(a['complete'] and b['complete'] and a['device']==b['device']=='cpu' and a['all_exact'] and b['all_exact']
         and a['executed_updates']==b['replayed_updates']==12 and a['candidate_restarts']==6 and b['restart_count']==3
         and b['source_pin']==CPU['device'][1] and a['code']==b['code'], 'PAST_PIPELINE_CPU_DEVICE')
    need(u['complete'] and c['complete'] and m['complete'] and u['binding']==c['binding']
         and m['device']=='cpu' and m['same_complete_comparison'] and m['candidate_class_at_all_boundaries']
         and m['implementation']=='past_mask' and m['mixed_branch_roles']==['completed','partial','fresh']
         and m['candidate_pin']==CPU['continuation'][1] and m['cold_pin']==CPU['continuation_cold'][1]
         and c['previous_pin']==m['candidate_pin'] and u['results_pin']==c['results_pin']==m['results_pin']
         and u['execution']['code']==c['execution']['code']==m['execution'], 'PAST_PIPELINE_CPU_CONTINUATION')
    for name,h in {**a['code'],**m['execution']}.items():
        need(name not in code or code[name]==h, 'PAST_PIPELINE_SOURCE_CONFLICT')
        inputs.add(REPO/'scripts'/name,h); code[name]=h
    for name in NEW:
        need(name not in code, 'PAST_PIPELINE_NEW_CONFLICT'); code[name]=sha(REPO/'scripts'/name)
    for name,ref in REFERENCE.items():
        value=inputs.read(dict(path=str(Path(ref['path'])/'report.json'),pin=ref['pin']))
        need(value['complete'], 'PAST_PIPELINE_REFERENCE_INCOMPLETE')
        inputs.physical(ref['path'],value['files'])
    for ref in obs['launches'].values():
        need(inputs.read(ref)==ref['value'] and ref['value']['authority']==PARENT['pin'], 'PAST_PIPELINE_LAUNCH_PIN')
    cfg=deepcopy(parent)
    cfg.update(schema='past-complete-pipeline-v1',parent=PARENT,observation=OBSERVATION,retained_proof=RETAINED,
        boot=obs['boot'],owners=obs['owners'],protected=obs['protected'],stop_order=obs['stop_order'],
        launches=obs['launches'],source_job=obs['source_job'],code=code,candidate_qualifications=refs,
        reference_proofs=REFERENCE,reference_cpu_qualification=parent['candidate_qualifications']['match'])
    cfg['execution'].update(candidate='past_mask',reference='checked_energy')
    need(obs['stages']==dict(answer=cfg['answer_stages'],decoder=cfg['decoder_stages'],followons=cfg['followon_stages']),
         'PAST_PIPELINE_STAGE_INHERITANCE')
    def fresh():
        parent_fresh(); inputs.fresh()
        for name,h in code.items(): need(sha(REPO/'scripts'/name)==h, 'PAST_PIPELINE_CODE_CHANGED')
    fresh(); return cfg,old,d,fresh


def scope(cfg,wanted):
    need(set(cfg)==set(wanted),'PAST_PIPELINE_FIELDS')
    for key in wanted: need(cfg[key]==wanted[key],'PAST_PIPELINE_SCOPE:'+key)
    need(set(cfg['owners'])=={'coordinator','placement','worker'} and len(cfg['protected'])==3
         and cfg['stop_order']==['coordinator','placement','worker']
         and len(cfg['answer_stages'])+len(cfg['decoder_stages'])+sum(map(len,cfg['followon_stages'].values()))==43,
         'PAST_PIPELINE_CLOSURE')


def protected(cfg):
    result={}
    for name,row in cfg['protected'].items():
        now=process.process(row['pid'])
        need(now is None or (now['starttime']==row['starttime'] and now['command']==row['command']),
             'PAST_PIPELINE_PROTECTED_IDENTITY')
        result[name]=now
    return result


def live(cfg):
    need(Path('/proc/sys/kernel/random/boot_id').read_text().strip()==cfg['boot'],'PAST_PIPELINE_BOOT')
    rows=process.capture(list(cfg['owners'].values()),[cfg['owners'][n]['pid'] for n in cfg['stop_order']])
    expected={v['pid']:v for v in cfg['owners'].values()}
    need(all(process.binding(v)==process.binding(expected[v['pid']]) for v in rows),'PAST_PIPELINE_PROCESS_CLOSURE')
    for name,ref in cfg['launches'].items():
        value=read(ref); owner=cfg['owners'][name]
        need(value==ref['value'] and value['pid']==owner['pid'] and value['starttime']==owner['starttime']
             and not any((Path(ref['path']).parent/n).exists() for n in ('report.json','failure.json')),
             'PAST_PIPELINE_LAUNCH_CHANGED')
    need(not any((Path(cfg['source_job'])/n).exists() for n in ('report.json','failure.json')),
         'PAST_PIPELINE_WORKER_TERMINAL')
    protected(cfg); return rows


def terminal(cfg):
    for row in cfg['owners'].values():
        now=identity(row['pid']); need(now in (None,row['starttime']),'PAST_PIPELINE_PID_REUSED')
        need(now is None,'PAST_PIPELINE_LIVE_PREDECESSOR')


def prepare():
    cfg,_,_,fresh=base(); scope(cfg,cfg); live(cfg); fresh(); return cfg


def authenticate(path,pin):
    cfg=read(dict(path=str(path),pin=pin)); wanted,old,d,fresh=base(); scope(cfg,wanted); before=stamp(Path(path))
    def current():
        fresh(); need(stamp(Path(path))==before,'PAST_PIPELINE_AUTHORITY_CHANGED')
    return cfg,old,d,current


def cpu_ref(cfg,name):
    ref=cfg['candidate_qualifications'][name]; return dict(path=str(Path(ref['path']).parent),pin=ref['pin'])
