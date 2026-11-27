#!/usr/bin/env python3
"""Explicit empty-bank control-memory schema extension; CPU only, never Kit.

Reuses migrate_controller_stage source/model/input verification and publication.
Network/Adam/normalizers/RNG/counters remain exact. This is a NEW controller
family, not old-family strict resume. No real migration is run on import.
"""
from __future__ import annotations
import copy,importlib.util,json
from pathlib import Path

BASE_PATH=Path(__file__).resolve().parents[1]/'migrate_controller_stage.py'
_spec=importlib.util.spec_from_file_location('_base_controller_stage_migration',BASE_PATH)
base=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(base)
_BASE_MIGRATE=base.migrate_in_memory
_BASE_COMPARE=base.compare_preserved
CONTROL_FIELDS={
    'leg_residual_command':('float32',(12,)),
    'recovery_stage':('int64',()),
    'recovery_stable_s':('float32',()),
    'recovery_clear_s':('float32',()),
    'recovery_bimanual_s':('float32',()),
    'recovery_support_seen':('bool',()),
    'recovery_bimanual_seen':('bool',()),
    'recovery_height_command':('float32',()),
}


def signature(value):
    """Same pure schema representation as installed EpisodeRSIRuntime."""
    import torch
    if isinstance(value,torch.Tensor):
        if not torch.isfinite(value).all():raise ValueError('Nonfinite RSI tensor')
        return ('tensor',tuple(value.shape),str(value.dtype))
    if isinstance(value,dict):return {k:signature(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return (type(value).__name__,tuple(signature(v) for v in value))
    return type(value).__name__


def runtime(checkpoint):
    value=checkpoint['infos']['env_training_state'].get('bank')
    if not isinstance(value,dict) or not isinstance(value.get('bank'),dict):raise ValueError('An existing empty canonical RSI bank is required; no bank synthesized')
    bank=value['bank']
    if bank.get('entries'):raise ValueError('Existing RSI entries cannot migrate across control-memory schema')
    canonical=bank.get('canonical')
    if not isinstance(canonical,dict) or not isinstance(canonical.get('task_flags'),dict):raise ValueError('Canonical task_flags dictionary required')
    if value.get('schema')!=signature(canonical):raise ValueError('RSI schema does not describe actual canonical state')
    return value,canonical


def initial_fields(canonical,include_arm_nominal_reference=False):
    import torch
    result={name:torch.zeros(shape,dtype=getattr(torch,dtype)) for name,(dtype,shape) in CONTROL_FIELDS.items()}
    result['recovery_height_command'].fill_(.70)
    if include_arm_nominal_reference:
        names=canonical.get('robot_joint_names');q=canonical.get('joint_pos')
        if not isinstance(names,list) or len(names)!=43 or len(set(names))!=43 or not isinstance(q,torch.Tensor) or tuple(q.shape)!=(43,):raise ValueError('Original49 joint43/name mapping required for optional arm reference')
        indices=[[names.index(side+'_'+part+'_joint') for part in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')] for side in ('left','right')]
        result['arm_nominal_reference']=q.detach().cpu().to(torch.float32)[torch.tensor(indices,dtype=torch.long)].clone()
    return result


def migrate_in_memory(parent,new_metadata,*,include_arm_nominal_reference=False):
    import torch
    runtime(parent)  # Reject absent/inconsistent bank before any change.
    result,canonical_strength_before=_BASE_MIGRATE(parent,new_metadata)
    current=result['infos']['env_training_state']['bank'];canonical=current['bank']['canonical'];flags=canonical['task_flags']
    for name,value in initial_fields(canonical,include_arm_nominal_reference).items():
        if name in flags:
            old=flags[name]
            if not isinstance(old,torch.Tensor) or old.dtype!=value.dtype or old.shape!=value.shape or not torch.equal(old,value):raise ValueError('Existing control memory differs; refusing overwrite: '+name)
        else:flags[name]=value
    current['schema']=signature(canonical)
    compare_extended(parent,result,include_arm_nominal_reference=include_arm_nominal_reference)
    return result,canonical_strength_before


def compare_extended(parent,result,*,include_arm_nominal_reference=False):
    import torch
    old_runtime,old_canonical=runtime(parent);new_runtime,new_canonical=runtime(result)
    expected=initial_fields(old_canonical,include_arm_nominal_reference);old_flags=old_canonical['task_flags'];new_flags=new_canonical['task_flags']
    added=set(new_flags)-set(old_flags)
    if added!=set(expected)-set(old_flags):raise ValueError('Unexpected canonical control-memory additions')
    for name,value in expected.items():
        actual=new_flags.get(name)
        if not isinstance(actual,torch.Tensor) or actual.dtype!=value.dtype or actual.shape!=value.shape or not torch.equal(actual,value):raise ValueError('Wrong new memory initialization: '+name)
    # Strip ONLY declared additions/schema to reuse the base all-state comparator.
    projected=copy.deepcopy(result)
    projected_runtime=projected['infos']['env_training_state']['bank']
    for name in added:del projected_runtime['bank']['canonical']['task_flags'][name]
    projected_runtime['schema']=copy.deepcopy(old_runtime['schema'])
    audit=_BASE_COMPARE(parent,projected)
    for name in sorted(added):
        value=new_flags[name]
        audit.append({'path':['infos','env_training_state','bank','bank','canonical','task_flags',name],
                      'shape':list(value.shape),'dtype':str(value.dtype),'equal':None,
                      'new_empty_bank_control_memory_only':True,'initial_value':value.tolist()})
    return audit


def main():
    parser=base.parser();parser.add_argument('--include_arm_nominal_reference',action='store_true')
    args=parser.parse_args()
    base.parser=lambda:parser
    base.migrate_in_memory=lambda parent,metadata:migrate_in_memory(parent,metadata,include_arm_nominal_reference=args.include_arm_nominal_reference)
    base.compare_preserved=lambda parent,result:compare_extended(parent,result,include_arm_nominal_reference=args.include_arm_nominal_reference)
    # Each immutable family must use its own verifier/helper bytes. The old
    # six-field entry deliberately rejects a new controller-helper hash.
    original_module=base.module
    class PerFamilyVerifier:
        @staticmethod
        def verify_bundle(checkpoint,root,expected_hash=None):
            verifier=original_module('_family_verifier_'+base.digest(Path(root)/'safety_recovery/evaluate_checkpoint.py')[:12],Path(root)/'safety_recovery/evaluate_checkpoint.py')
            return verifier.verify_bundle(checkpoint,root,expected_hash)
    base.module=lambda name,path:PerFamilyVerifier if name=='_migration_old_verifier' else original_module(name,path)
    # Base main verifies pinned parent, frozen new sources, exact inputs/assets,
    #43/301/2048, empty banks, serializes/reloads and re-verifies the new family.
    base.main()
    audit_path=Path(args.output).resolve().with_suffix('.migration.audit.json');audit=json.loads(audit_path.read_text())
    audit['explicit_empty_RSI_memory_schema_upgrade']={'fields':{k:{'dtype':v[0],'shape':list(v[1]),'initialization':'.70' if k=='recovery_height_command' else 'zero'} for k,v in CONTROL_FIELDS.items()},'arm_nominal_reference':{'enabled':args.include_arm_nominal_reference,'shape':[2,7],'dtype':'float32','initialization':'original49 canonical joint_pos, explicit left/right7arm name mapping'},'runtime_schema_recomputed_from_canonical':True,'old_network_optimizer_normalizer_RNG_counters_unchanged':True,'new_family_not_old_source_strict_resume':True,'entry_sha256':base.digest(__file__),'base_migration_sha256':base.digest(BASE_PATH)}
    audit['allowed_mutations_only']+=['declared canonical.task_flags control-memory additions','RSI runtime.schema recomputed from canonical']
    audit_path.write_text(json.dumps(audit,indent=2)+'\n')


if __name__=='__main__':main()
