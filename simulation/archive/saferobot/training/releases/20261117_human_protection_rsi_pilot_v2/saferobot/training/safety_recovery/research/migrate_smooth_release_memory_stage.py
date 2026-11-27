#!/usr/bin/env python3
"""CPU-only NEW task/control-family migration; never runs on import.

Use only after candidate qualification and production bundle freeze. Reuses the
feedback migration's source/hash/model/serialization verification. Existing nine
canonical memories must already match their original49 initialization exactly;
only angular float32 zero, brace/rest bool False and rest arm reference
float32[2,7] zero are added to an EMPTY bank.
Networks, Adam, normalizers, RNG and counters are preserved, not reset.

Semantics change: support_time/support_seen become TABLE-ONLY bimanual under
smooth_support_release; that flag also requires natural hand return for standing.
Humanlike_support_orientation selects orientation weight profile02 only. This is NOT old-family strict resume or learned success.
"""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path

ENTRY=Path(__file__).with_name('migrate_feedback_memory_stage.py')
_spec=importlib.util.spec_from_file_location('_smooth_feedback_migration',ENTRY)
feedback=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(feedback)
_LEGACY_INITIAL=feedback.initial_fields
_MIGRATE=feedback.migrate_in_memory
_OLD_FIELDS=dict(feedback.CONTROL_FIELDS)
NEW_FIELDS={'recovery_angular_unstable_s':('float32',()),
            'recovery_brace_seen':('bool',()),'recovery_rest_seen':('bool',()),
            'recovery_rest_arm_reference':('float32',(2,7))}


def validate_parent(parent):
    import torch
    _,canonical=feedback.runtime(parent)
    flags=canonical['task_flags']
    expected={k:v for k,v in _LEGACY_INITIAL(canonical,True).items()
              if k in _OLD_FIELDS or k=='arm_nominal_reference'}
    if any(k in flags for k in NEW_FIELDS):
        raise ValueError('Parent already contains new recovery memory; not this migration boundary')
    for name,value in expected.items():
        actual=flags.get(name)
        if not isinstance(actual,torch.Tensor) or actual.dtype!=value.dtype or actual.shape!=value.shape or not torch.equal(actual,value):
            raise ValueError('Parent requires exact existing canonical memory: '+name)


def migrate_in_memory(parent,new_metadata,*,include_arm_nominal_reference=False):
    validate_parent(parent)
    config=new_metadata.get('controller_configuration',{})
    if not all(config.get(k) is True for k in ('humanlike_support_orientation','smooth_support_release','recovery_feedback')):
        raise ValueError('Explicit humanlike orientation profile and table-only smooth release feedback configuration required')
    if not include_arm_nominal_reference:
        raise ValueError('--include_arm_nominal_reference is required for existing nine-memory family')
    return _MIGRATE(parent,new_metadata,include_arm_nominal_reference=True)


def main():
    # Extend only this dynamically loaded migration module, never runtime source.
    feedback.CONTROL_FIELDS=dict(_OLD_FIELDS,**NEW_FIELDS)
    feedback.migrate_in_memory=migrate_in_memory
    feedback.main()
    # Base CLI has already atomically published and reloaded/verified output.
    args=feedback.base.parser().parse_args()
    path=Path(args.output).resolve().with_suffix('.migration.audit.json')
    audit=json.loads(path.read_text())
    audit['smooth_release_semantics']={
        'new_family_not_old_strict_resume':True,
        'support_time_support_seen':'TABLE-ONLY actual bilateral load under smooth_support_release',
        'standing':'Original balance gates plus measured natural hand return under smooth_support_release',
        'only_new_canonical_fields':{'recovery_angular_unstable_s':'float32 scalar zero','recovery_brace_seen':'bool scalar False','recovery_rest_seen':'bool scalar False','recovery_rest_arm_reference':'float32[2,7] zero'},
        'brace_semantics':'First same-frame table bilateral>12N latch stops approach XY only; never substitutes continuous .12s bimanual or standing success gates',
        'rest_semantics':'Stage2 natural geometry and original velocity gates latch nominal reference=issued target-current scaled actor; actor residual remains active, fallback clears seen; natural-ready is derived and not migrated',
        'parent_existing_nine_memories_verified_exact':True,
        'networks_Adam_normalizers_RNG_counters_preserved':True,
        'entry_sha256':feedback.base.digest(__file__)}
    path.write_text(json.dumps(audit,indent=2)+'\n')


if __name__=='__main__':main()
