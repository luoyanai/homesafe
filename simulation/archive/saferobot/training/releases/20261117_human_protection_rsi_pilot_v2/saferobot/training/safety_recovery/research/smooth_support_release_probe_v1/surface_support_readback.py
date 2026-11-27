"""Passive existing single-body normal-contact matrices; no new views/state."""
def read(env):
    import torch
    values={side:{kind:[] for kind in ('table','chair')} for side in ('left','right')}
    for spec in env.contact_channels.layout['sensors']:
        side=spec.get('support_side')
        if side not in values:continue
        pair=env.contact_channels.sensors[spec['key']].data.force_matrix_w[:,0]
        for k,path in enumerate(spec['targets']):
            kind='table' if path.endswith('/Table1/Top/Collider') else 'chair' if path.endswith('/Room/Furniture/Chair1') else None
            if kind:values[side][kind].append(pair[:,k].clone())
    result={'scope':'existing filtered normal-force matrices; table/chair separate; not distances, friction or injury','hand_order':['left','right']}
    for kind in ('table','chair'):
        groups=[]
        for side in ('left','right'):
            if not values[side][kind]:raise RuntimeError('Actual support channel missing: '+side+'/'+kind)
            groups.append(torch.stack(values[side][kind],1))
        vectors=torch.stack([x.sum(1) for x in groups],1)
        result[kind+'_vector_w_N']=vectors.detach().cpu().tolist()
        result[kind+'_resultant_norm_N']=vectors.norm(dim=-1).detach().cpu().tolist()
        result[kind+'_pair_norm_sum_N']=torch.stack([x.norm(dim=-1).sum(1) for x in groups],1).detach().cpu().tolist()
        result[kind+'_upward_N']=torch.stack([x[:,:,2].clamp_min(0).sum(1) for x in groups],1).detach().cpu().tolist()
    return result
