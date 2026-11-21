"""RequestedAnswer.rollout with the concatenated-history stream (model/concat_prefix_stream.py).

Line for line the generator of model/native_requested_answer.py: the same
weights-unchanged and frozen-target checks every step, the same stop rule,
sampling, per-trajectory RNG and events. Only the stream binding differs.
"""
import torch

from model.concat_prefix_stream import bind_concat
from model.native_answer_sequence import versions
from model.native_request_input import NativeRequest
from text.constellation_corpus import need


def rollout(self, prefix, *, request, target, proposal, context, seed):
    need(isinstance(request, NativeRequest) and request.observed == len(prefix), 'REQUESTED_ANSWER_CONTEXT')
    need(proposal in self.proposals and isinstance(prefix, (tuple, list)) and prefix
         and type(seed) is int and seed >= 0 and type(context) is str and context, 'ANSWER_REQUEST')
    need(all(set(f) == set(self.roster) for f in prefix), 'ANSWER_PREFIX_ROSTER')
    placement = self.forecaster.placement[proposal]; placement.check_target(target)
    pin = versions(self); original, select, readout = self._stream(proposal)
    stream = bind_concat(original, self.request_projection, request); device = next(self.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed); state = hidden = None; offset = generated = 0
    try:
        with torch.no_grad():
            for frame in prefix:
                hidden, state = stream.step((select(frame),), context=context, offset=offset, state=state, detach_history=True)
                offset += 1
        while True:
            with torch.no_grad():
                need(versions(self) == pin, 'ANSWER_WEIGHTS_CHANGED'); placement.check_target(target)
                head, value = readout(hidden); logits = self.stop_logits(value, proposal).detach().cpu()
                ended = bool(logits.argmax(-1).item())
                if ended:
                    event = dict(kind='end', proposal=proposal, generated=generated, stop_logits=logits.clone(), validity='unassessed')
                else:
                    forecast = head.forecast(value)
                    noise = torch.randn(1, 1, placement.noise_width, generator=rng, device=device)
                    sample = placement(value, forecast['codes'], forecast['counts'], noise, target=target)[0]
                    frame = {n: sample[n][0].detach() for n in self.roster}
                    hidden, state = stream.step((select(frame),), context=context, offset=offset, state=state, detach_history=True)
                    offset += 1
                    event = dict(kind='constellation', proposal=proposal, index=generated,
                        slots={n: x.clone() for n, x in frame.items()}, codes=forecast['codes'].clone(),
                        counts={n: x.clone() for n, x in forecast['counts'].items()}, stop_logits=logits.clone(),
                        feedback_index=offset-1, source='predicted', validity='unassessed')
                    generated += 1
            yield event
            if ended: return
    finally:
        state = hidden = stream = original = None
