"""Small reset-recipe bank: replay physics, never restore intermediate body state.

A recipe means run canonical natural prefix, then a frozen successful recovery
checkpoint for stop_elapsed_s before handing control to the current learner.
Admission requires measured COMPLETE recovery outcome, not checkpoint existence.
The env must verify the checkpoint hash and execute this recipe physically.
"""
from __future__ import annotations
import copy
import math
import re
import torch


class PolicyReferenceBank:
    SCHEMA='safety_recovery.policy_reference.v1'
    def __init__(self, source_sha256, *, capacity=128, seed=191, training=True):
        self._hash(source_sha256)
        if capacity<1:raise ValueError('Positive capacity required')
        self.source_sha256=source_sha256
        self.capacity=int(capacity);self.training=bool(training)
        self.rng=torch.Generator(device='cpu').manual_seed(seed)
        self.entries=[];self.seen=set()
        self.canonical=dict(kind='canonical_natural_prefix',source_sha256=source_sha256,
                            checkpoint_sha256=None,stop_elapsed_s=0.)
        self.selected_reference_count=0
        self.executed_reference_count=0

    @staticmethod
    def _hash(value):
        if not isinstance(value,str) or re.fullmatch('[0-9a-f]{64}',value) is None:
            raise ValueError('Expected lowercase SHA256')

    def admit(self, unique_id, *, checkpoint_sha256, stop_elapsed_s,
              source_sha256, measured_complete_episode, standing_recovered,
              unsafe, heldout=False, low_impact_fall=False):
        if (not self.training or heldout or not measured_complete_episode
                or not standing_recovered or unsafe or low_impact_fall):return False
        self._hash(checkpoint_sha256)
        if source_sha256!=self.source_sha256:raise ValueError('Reference source changed')
        stop=float(stop_elapsed_s)
        if not math.isfinite(stop) or stop not in (.25,.5,.75,1.):
            raise ValueError('Only bounded early physical-prefix stopping points admitted')
        identity=str(unique_id)
        if not identity or identity in self.seen:return False
        self.seen.add(identity)
        self.entries.append(dict(kind='successful_policy_natural_prefix',
            source_sha256=self.source_sha256,checkpoint_sha256=checkpoint_sha256,
            stop_elapsed_s=stop,measured_success_episode_id=identity))
        self.entries=self.entries[-self.capacity:]
        return True

    def sample(self,count):
        if count<0:raise ValueError('Negative sample count')
        if not self.training or not self.entries:
            # Immutable recipe shared by value; no physical-state tensor copies.
            return [dict(self.canonical) for _ in range(count)]
        canonical_count=(count+1)//2
        result=[dict(self.canonical) for _ in range(canonical_count)]
        for _ in range(count-canonical_count):
            index=int(torch.randint(len(self.entries),(1,),generator=self.rng))
            result.append(copy.deepcopy(self.entries[index]))
        order=torch.randperm(count,generator=self.rng).tolist()
        self.selected_reference_count+=count-canonical_count
        return [result[i] for i in order]

    def mark_executed(self,recipe,*,checkpoint_hash_verified,physically_replayed,
                      reached_stop,unsafe):
        # Selecting a recipe alone must never be reported as an executed RSI.
        if recipe.get('kind')=='canonical_natural_prefix':return False
        if (not self.training or not checkpoint_hash_verified or not physically_replayed
                or not reached_stop or unsafe):return False
        if recipe not in self.entries:raise ValueError('Recipe not admitted to this bank')
        self.executed_reference_count+=1
        return True

    def state_dict(self):
        return copy.deepcopy(dict(schema=self.SCHEMA,source_sha256=self.source_sha256,
            capacity=self.capacity,entries=self.entries,seen=sorted(self.seen),
            rng=self.rng.get_state(),selected_reference_count=self.selected_reference_count,
            executed_reference_count=self.executed_reference_count))

    def load_state_dict(self,state):
        if (state['schema']!=self.SCHEMA or state['source_sha256']!=self.source_sha256
                or state['capacity']!=self.capacity or len(state['entries'])>self.capacity):
            raise ValueError('Reference bank resume schema/source mismatch')
        for recipe in state['entries']:
            self._hash(recipe['checkpoint_sha256'])
            if (recipe['kind']!='successful_policy_natural_prefix'
                    or recipe['source_sha256']!=self.source_sha256
                    or recipe['stop_elapsed_s'] not in (.25,.5,.75,1.)):
                raise ValueError('Invalid restored policy recipe')
        self.entries=copy.deepcopy(state['entries']);self.seen=set(state['seen'])
        self.rng.set_state(state['rng'].cpu())
        self.selected_reference_count=int(state['selected_reference_count'])
        self.executed_reference_count=int(state['executed_reference_count'])

    def audit(self):
        return dict(recipe_count=len(self.entries),active_rsi=self.executed_reference_count,
                    selected_but_not_execution_proof=self.selected_reference_count,
                    intermediate_state_setters=False,training=self.training)
