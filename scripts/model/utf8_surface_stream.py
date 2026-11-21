"""Opt-in, reference-free UTF-8 atom generation with explicit constrained choices."""
from collections import deque
import codecs
import hashlib

from model.answer_surface_stream import SurfaceStepper
from model.protected_surface_stream import ProtectedSurfaceStepper
from model.stream_surface import BOS, EOS
from model.utf8_surface_selection import Utf8Selection
from text.constellation_corpus import need


def render_atom(model, native, *, protected=False, stride=16, capture_logits=False):
    need(type(protected) is bool and type(stride) is int and
         0 < stride <= model.config.max_prefix and model.config.vocabulary == 258,
         'UTF8_STREAM_CONFIG')
    stepper = ProtectedSurfaceStepper(model, native) if protected else SurfaceStepper(model, native)
    prefix = deque([BOS], maxlen=model.config.max_prefix)
    selector = Utf8Selection(next(model.parameters()).device)
    decoder = codecs.getincrementaldecoder('utf-8')('strict')
    digest = hashlib.sha256(); position = 0
    try:
        while True:
            left = max(0, (position//stride)*stride-(model.config.max_prefix-stride))
            count = position+1-left
            need(0 < count <= len(prefix), 'UTF8_STREAM_HISTORY')
            ids = list(prefix)[-count:]
            logits = stepper.logits(ids, left)
            choice = selector.select(logits)
            token = choice['token']
            record = dict(position=position, token=token, offset=left, prefix=ids,
                          selection=choice, validity='unassessed', serving=False)
            if capture_logits:
                record['logits'] = logits.cpu()
            if token == EOS:
                decoder.decode(b'', final=True)
                valid = position > 0
                yield dict(record, kind='atom_end' if valid else 'refuse',
                           code=None if valid else 'SURFACE_STREAM_EMPTY',
                           bytes=position, sha256=digest.hexdigest())
                return
            raw = bytes([token]); decoder.decode(raw, final=False)
            digest.update(raw); prefix.append(token); position += 1
            yield dict(record, kind='byte', value=token, utf8_prefix_valid=True)
    finally:
        stepper.close()
