#!/usr/bin/env python3
"""Explicit CPU-only controller/numerics stage migration; never starts Kit.

This is NOT strict resume under the parent's old source. It preserves learned
and optimizer state while declaring a new source/controller/full-disturbance
family. Subsequent checkpoints must resume strictly within that new family.
"""
from __future__ import annotations
import argparse,copy,hashlib,importlib.util,json,math,os
from pathlib import Path


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',required=True);p.add_argument('--parent_sha256',required=True)
    p.add_argument('--old_training_root',required=True);p.add_argument('--new_training_root',required=True)
    p.add_argument('--output',required=True);p.add_argument('--controller_json',required=True)
    p.add_argument('--fixed_difficulty',type=float,choices=[1.],default=1.)
    p.add_argument('--new_manifest_sha256')
    return p


def verify_new_sources(root,expected_manifest_sha256=None):
    root=Path(root).resolve();release=root.parents[1];manifest_path=release/'code_manifest.json'
    if not manifest_path.is_file():raise ValueError('New root must belong to a frozen complete bundle')
    manifest_hash=digest(manifest_path)
    if expected_manifest_sha256 is not None and manifest_hash!=expected_manifest_sha256:raise ValueError('New manifest SHA mismatch')
    manifest=json.loads(manifest_path.read_text());files=manifest.get('files')
    if not isinstance(files,dict) or not files:raise ValueError('Nonempty full files manifest required')
    for relative,sha in files.items():
        name=Path(relative)
        if name.is_absolute() or '..' in name.parts:raise ValueError('Invalid new manifest path')
        if digest(release/name)!=sha:raise ValueError('New bundle hash mismatch: '+relative)
    sources={str(path.relative_to(root)):digest(path) for path in sorted((root/'safety_recovery').glob('*.py'))}
    if not sources or 'safety_recovery/env.py' not in sources or 'safety_recovery/train.py' not in sources:raise ValueError('New source family incomplete')
    for relative,sha in sources.items():
        key=str((root/relative).relative_to(release))
        if files.get(key)!=sha:raise ValueError('New top-level source missing from manifest: '+relative)
    return sources,{'path':str(manifest_path),'sha256':manifest_hash,'file_count':len(files),'explicit_manifest_pin_supplied':expected_manifest_sha256 is not None}


def verified_inputs(new_root,metadata):
    root=Path(new_root);candidates=list((root/'safety_recovery/research').glob('*'))+list((root/'safety_recovery/assets').glob('*'));result={}
    for key,sha in metadata['inputs'].items():
        matches=[p for p in candidates if p.is_file() and digest(p)==sha]
        if not matches:raise ValueError('New family input differs/missing: '+key)
        result[key]={'path':str(matches[0].resolve()),'sha256':sha}
    # These are source-exact assets, not remeshed or geometrically migrated.
    snapshot=json.loads(Path(result['snapshot']['path']).read_text())
    for name,entry in snapshot.get('provenance',{}).get('assets',{}).items():
        if isinstance(entry,dict) and 'path' in entry and 'sha256' in entry:
            if digest(entry['path'])!=entry['sha256']:raise ValueError('Pinned physical asset changed: '+name)
    if snapshot.get('time_s')!=49.:raise ValueError('Expected the same original49s initialization input')
    return result


def tensor_map(value,path=()):
    import torch
    if isinstance(value,torch.Tensor):return {path:value}
    result={}
    if isinstance(value,dict):
        for key,item in value.items():result.update(tensor_map(item,path+(key,)))
    elif isinstance(value,(list,tuple)):
        for key,item in enumerate(value):result.update(tensor_map(item,path+(key,)))
    return result


def compare_preserved(old,new):
    """Compare every tensor and all non-metadata state, with two allowed edits."""
    import torch
    allowed={('infos','env_training_state','difficulty'),('infos','env_training_state','bank','bank','canonical','source_strength')}
    before=tensor_map(old);after=tensor_map(new)
    if before.keys()!=after.keys():raise ValueError('Checkpoint tensor tree changed')
    records=[]
    for path,value in before.items():
        other=after[path]
        if value.dtype!=other.dtype or value.shape!=other.shape:raise ValueError('Tensor shape/dtype changed: '+str(path))
        changed=not torch.equal(value,other)
        if changed and path not in allowed:raise ValueError('Protected tensor changed: '+str(path))
        records.append({'path':list(path),'shape':list(value.shape),'dtype':str(value.dtype),'equal':not changed,'allowed_strength_change':changed})
    def same(a,b,path=()):
        if path==('infos','metadata') or path in allowed:return
        if isinstance(a,torch.Tensor):
            if not torch.equal(a,b):raise ValueError('Protected tensor changed: '+str(path))
        elif isinstance(a,dict):
            if not isinstance(b,dict) or a.keys()!=b.keys():raise ValueError('State dictionary changed: '+str(path))
            for key in a:same(a[key],b[key],path+(key,))
        elif isinstance(a,(list,tuple)):
            if type(a)!=type(b) or len(a)!=len(b):raise ValueError('State sequence changed: '+str(path))
            for index,(x,y) in enumerate(zip(a,b)):same(x,y,path+(index,))
        elif type(a)!=type(b) or a!=b:raise ValueError('Protected scalar/counter changed: '+str(path))
    same(old,new)
    return records


def migrate_in_memory(parent,new_metadata):
    """Only explicit full-level strength edits; all other state is deep-copied."""
    import torch
    required={'model_state_dict','optimizer_state_dict','iter','infos','obs_norm_state_dict','privileged_obs_norm_state_dict'}
    if not required<=set(parent):raise ValueError('Complete parent actor/critic/Adam/normalizers required')
    if not isinstance(parent['optimizer_state_dict'],dict) or not {'state','param_groups'}<=set(parent['optimizer_state_dict']):raise ValueError('Adam state/parameter groups missing')
    infos=parent['infos']
    if not {'torch_rng','cuda_rng','env_training_state'}<=set(infos):raise ValueError('RNG and environment training state required')
    state=infos['env_training_state']
    if not isinstance(state,dict) or not isinstance(state.get('difficulty'),torch.Tensor) or tuple(state['difficulty'].shape)!=(2048,):raise ValueError('Expected2048environment difficulty state')
    # Any admitted old state/recipe bank is not transferable across controls.
    def reject_entries(value,path=()):
        if isinstance(value,dict):
            if 'entries' in value and value['entries']:raise ValueError('Nonempty old bank rejected: '+str(path))
            for key,item in value.items():reject_entries(item,path+(key,))
        elif isinstance(value,(list,tuple)):
            for key,item in enumerate(value):reject_entries(item,path+(key,))
    reject_entries(state)
    result=copy.deepcopy(parent);result['infos']['metadata']=copy.deepcopy(new_metadata)
    result['infos']['env_training_state']['difficulty'].fill_(1.)
    runtime=result['infos']['env_training_state'].get('bank');canonical_before=None
    if runtime is not None:
        if not isinstance(runtime,dict) or not isinstance(runtime.get('bank'),dict):raise ValueError('Unexpected RSI bank schema')
        bank=runtime['bank'];canonical=bank.get('canonical')
        if not isinstance(canonical,dict) or 'source_strength' not in canonical:raise ValueError('Canonical RSI source_strength missing')
        canonical_before=copy.deepcopy(canonical['source_strength']);strength=canonical['source_strength']
        if isinstance(strength,torch.Tensor):
            if strength.numel()!=1 or not torch.isfinite(strength).all():raise ValueError('Invalid canonical strength')
            strength.fill_(1.)
        elif type(strength) in (int,float) and math.isfinite(strength):canonical['source_strength']=type(strength)(1)
        else:raise ValueError('Invalid canonical source_strength type')
    return result,canonical_before


def main():
    args=parser().parse_args();old=Path(args.old_training_root).resolve();new=Path(args.new_training_root).resolve();output=Path(args.output).resolve();audit_path=output.with_suffix('.migration.audit.json')
    if old==new:raise ValueError('Migration must create an explicit NEW source family')
    if output.exists() or audit_path.exists():raise FileExistsError('New checkpoint and audit paths must not exist')
    evaluator=module('_migration_old_verifier',Path(__file__).with_name('evaluate_checkpoint.py'))
    parent,metadata,old_inputs,parent_hash=evaluator.verify_bundle(args.parent,old,args.parent_sha256)
    if metadata.get('num_envs')!=2048 or metadata.get('actions')!=43 or metadata.get('observations')!=301:raise ValueError('Only43/301/2048 family supported')
    sources,manifest=verify_new_sources(new,args.new_manifest_sha256);inputs=verified_inputs(new,metadata)
    helper=module('_new_controller_contract',new/'safety_recovery/controller_configuration.py')
    controller=helper.validate_controller_configuration(json.loads(Path(args.controller_json).read_text()))
    # Pure new helper must treat historical missing configuration as exact no-op.
    if 'controller_configuration' not in metadata:
        sentinel=type('HistoricalCfg',(),{})()
        if helper.restore_controller_configuration(sentinel,metadata) is not False or vars(sentinel):raise ValueError('Legacy no-controller metadata must be an exact no-op')
    else:helper.validate_controller_configuration(metadata['controller_configuration'])
    updated=copy.deepcopy(metadata);updated['source']=sources;updated['controller_configuration']=controller;updated['fixed_difficulty']=1.
    dependencies={'runner_source':new/'vendor/WBC-AGILE/agile/algorithms/rsl_rl/rsl_rl/runners/on_policy_runner.py','wrapper_source':new/'vendor/WBC-AGILE/agile/rl_env/rsl_rl/vecenv_wrapper.py','masked_ppo_source':new/'single_bottle/loaded_walk_ppo.py'}
    for key,path in dependencies.items():
        actual=digest(path)
        if actual!=metadata[key]:raise ValueError('Optimizer/runner dependency changed; unsupported migration: '+key)
        updated[key]=actual
    migrated,canonical_before=migrate_in_memory(parent,updated);tensor_audit=compare_preserved(parent,migrated)
    output.parent.mkdir(parents=True,exist_ok=True);temporary=output.with_name(output.name+'.unverified.tmp')
    if temporary.exists():raise FileExistsError(temporary)
    import torch
    try:
        torch.save(migrated,temporary);loaded=torch.load(temporary,map_location='cpu',weights_only=False)
        serialized_audit=compare_preserved(parent,loaded)
        if loaded['infos']['metadata']!=updated:raise ValueError('Serialized new metadata mismatch')
        evaluator.verify_bundle(temporary,new,digest(temporary))
        # Input hashes are rechecked before publishing the new checkpoint.
        verify_new_sources(new,args.new_manifest_sha256);evaluator.verify_bundle(args.parent,old,parent_hash);verified_inputs(new,metadata)
        os.replace(temporary,output)
    except BaseException:
        temporary.unlink(missing_ok=True);raise
    before_diff=parent['infos']['env_training_state']['difficulty'];changed_sources={'added':sorted(set(sources)-set(metadata['source'])),'removed':sorted(set(metadata['source'])-set(sources)),'changed':sorted(k for k in set(sources)&set(metadata['source']) if sources[k]!=metadata['source'][k])}
    report={'status':'MIGRATED_EXPLICIT_NEW_CONTROLLER_STAGE','semantics':'Control/numerical configuration upgrade, NOT old-source strict resume. Future restores must strictly match this new family.','parent':str(Path(args.parent).resolve()),'parent_sha256':parent_hash,'output':str(output),'output_sha256':digest(output),'old_training_root':str(old),'new_training_root':str(new),'new_bundle_manifest':manifest,'controller_json_sha256':digest(args.controller_json),'source_diff':changed_sources,'source_sha256':sources,'same_input_assets_no_geometry_migration':inputs,'controller_and_numerics_change':{'old':metadata.get('controller_configuration','legacy metadata absent; not inferred'),'new':controller},'quarter_to_full_disturbance':{'old_metadata_fixed_difficulty':metadata.get('fixed_difficulty'),'old_env_difficulty_min':float(before_diff.min()),'old_env_difficulty_max':float(before_diff.max()),'new_metadata_fixed_difficulty':1.,'new_all2048_env_difficulty':1.,'old_empty_bank_canonical_source_strength':None if canonical_before is None else (canonical_before.tolist() if isinstance(canonical_before,torch.Tensor) else canonical_before),'new_empty_bank_canonical_source_strength':1. if canonical_before is not None else 'bank absent; no state invented','schedule_sha256_unchanged':metadata['inputs']['schedule'],'explanation':'Same original schedule waveform, full multiplier1 instead of prior quarter/curriculum strength. No old bank trajectories transferred.'},'tensor_value_audit':tensor_audit,'serialized_tensor_audit_matches':tensor_audit==serialized_audit,'preserved':['actor','critic','Adam state and parameter groups','both normalizers','torch/CUDA/bank RNG','iteration and all other counters','empty bank and all other environment state'],'allowed_mutations_only':['infos.metadata source/controller/fixed_difficulty','infos.env_training_state.difficulty all1','empty RSI bank.bank.canonical.source_strength1 if present'],'Kit_started':False,'training_started':False,'native_quality_fix_validation_claimed':False}
    audit_path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':report['status'],'output':str(output),'sha256':report['output_sha256'],'audit':str(audit_path),'tensor_count':len(tensor_audit)},indent=2))


if __name__=='__main__':main()
