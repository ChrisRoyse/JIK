"""Opt-in energy validation batching; the differentiable arithmetic is unchanged.

Temporary validation buffers do not enter the model representation. All native
slots and every value remain checked. Qualification is device-specific.
"""
from itertools import combinations
import math

import torch

from model.native_batched_validation import finite_tensors
from model.native_placement_training import NativePlacementForecaster
from text.constellation_corpus import need


def energy_loss(samples, targets, variances, *, empirical=False, working_bytes=512<<20):
    need(type(empirical) is bool and type(working_bytes) is int and working_bytes>0,'PLACEMENT_SCORE_POLICY')
    need(isinstance(samples,(tuple,list)) and 0<len(samples)<=64
         and isinstance(targets,(tuple,list)) and len(samples)==len(targets), 'PLACEMENT_SCORE_BATCH')
    roster=tuple(variances);scales={n:float(v) for n,v in variances.items()}
    need(roster and all(math.isfinite(v) and v>0 for v in scales.values()), 'PLACEMENT_SCORE_VARIANCE')
    first=samples[0][roster[0]] if set(samples[0])==set(roster) else None
    need(isinstance(first,torch.Tensor) and first.ndim==3 and 2<=len(first)<=8,'PLACEMENT_SCORE_SAMPLES')
    count=len(first);device=first.device;elements=0;values=[]
    for row,target in zip(samples,targets):
        need(set(row)==set(target)==set(roster),'PLACEMENT_SCORE_ROSTER')
        for n in roster:
            x,y=row[n],target[n]
            need(isinstance(x,torch.Tensor) and isinstance(y,torch.Tensor) and x.ndim==3
                 and x.shape==(count,*y.shape) and y.ndim==2 and y.numel()>0
                 and x.dtype in (torch.float32,torch.float64) and y.dtype in (torch.float32,torch.float64)
                 and x.device==y.device==device and not y.requires_grad,'PLACEMENT_SCORE_LAYOUT')
            elements+=y.numel()
            values.extend((x,y))
    # Reserve the original score allowance before allocating validation workspace.
    # No distance/gradient arrays exist yet; the workspace dies before that work.
    need(4*8*elements*(count+count*(count-1)//2)<=working_bytes,'PLACEMENT_SCORE_MEMORY')
    need(finite_tensors(values,tile_bytes=min(8<<20,working_bytes)),'PLACEMENT_SCORE_LAYOUT')
    # Keep this arithmetic identical to native_stochastic_placement.energy_loss.
    pair_indices=tuple(combinations(range(count),2));rows=[]
    for samples_row,target in zip(samples,targets):
        target_distances,pair_distances={},{}
        for n in roster:
            x=samples_row[n].double();y=target[n].double()
            scale=math.sqrt(y.numel()*scales[n])
            target_distances[n]=torch.linalg.vector_norm((x-y[None]).flatten(1),dim=1)/scale
            pair_distances[n]=torch.stack([torch.linalg.vector_norm(x[a]-x[b])/scale for a,b in pair_indices])
        factor=(count-1)/count if empirical else 1.
        lane={n:target_distances[n].mean()-.5*factor*pair_distances[n].mean() for n in roster}
        td=torch.linalg.vector_norm(torch.stack(list(target_distances.values())),dim=0)/math.sqrt(len(roster))
        pd=torch.linalg.vector_norm(torch.stack(list(pair_distances.values())),dim=0)/math.sqrt(len(roster))
        joint=td.mean()-.5*factor*pd.mean()
        rows.append(dict(lanes=lane,joint=joint,loss=torch.stack(list(lane.values())).mean()+joint))
    return dict(loss=torch.stack([r['loss'] for r in rows]).mean(),
                joint=torch.stack([r['joint'] for r in rows]),
                lanes={n:torch.stack([r['lanes'][n] for r in rows]) for n in roster})


class CheckedEnergyForecaster(NativePlacementForecaster):
    def losses(self, hidden, codes, counts, targets, noise, *, target):
        rows = {}
        for name, (head, context) in self.contexts(hidden).items():
            discrete = head.loss(context, codes, counts)
            samples = self.placement[name](context, codes, counts, noise, target=target)
            native = energy_loss(samples, targets, self.placement[name].variances())
            rows[name] = dict(loss=discrete['loss']+native['loss'], discrete=discrete,
                              native=native, samples=samples)
        return dict(loss=torch.stack([r['loss'] for r in rows.values()]).mean(), proposals=rows)
