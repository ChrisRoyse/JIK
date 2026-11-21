"""Planned answer length for the wide predictor (#29 length-plan pilot).

A small head reads the predictor's state after the observed prefix (one width-vector per
sense, flattened), before any atom is generated, and outputs y, its estimate of the median of
log(answer length + 1). The planned length is n = min(max(round(expm1(y)), 1), cap - 1), computed in float64 on the CPU from y, so a
reader re-derives n from the persisted y. Only the head is trained; the predictor is unchanged.
"""
import json
import math
from pathlib import Path

import torch
from torch import nn

from text.constellation_corpus import file_sha, need

SCHEMA = 'length-plan-winner-v1'


class LengthHead(nn.Module):
    """h: (..., senses, width) -> y (...)."""
    def __init__(self, features, hidden):
        super().__init__()
        self.register_buffer('mean', torch.zeros(features)); self.register_buffer('scale', torch.ones(features))
        self.net = nn.Sequential(nn.Linear(features, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, h):
        return self.net((h.flatten(-2)-self.mean)/self.scale)[..., 0]


def planned_length(output, cap):
    need(type(output) is float and math.isfinite(output) and type(cap) is int and cap > 1, 'LENGTH_PLAN_OUTPUT')
    return min(max(int(math.floor(math.expm1(min(output, 50.))+.5)), 1), cap-1)


def check_plan(plan, cap):
    need(isinstance(plan, dict) and set(plan) == {'output', 'length'} and type(plan['length']) is int
         and plan['length'] == planned_length(plan['output'], cap), 'LENGTH_PLAN_EVENT')
    return plan


class Plan:
    """A pinned length-plan winner directory: report.json (schema length-plan-winner-v1) and its head."""
    def __init__(self, path, pin, full_pin, width, device):
        path = Path(path); need(file_sha(path/'report.json') == pin, 'LENGTH_PLAN_PIN')
        r = json.loads((path/'report.json').read_bytes())
        need(r['schema'] == SCHEMA and r['complete'] and r['full'] == full_pin and r['width'] == width, 'LENGTH_PLAN_REPORT')
        head = Path(r['head']['path']); need(file_sha(head) == r['head']['sha256'], 'LENGTH_PLAN_HEAD_PIN')
        self.head = LengthHead(r['features'], r['hidden']); self.head.load_state_dict(torch.load(head, map_location='cpu', weights_only=True))
        self.head.to(device).eval().requires_grad_(False); self.pin = pin; self.files = (path/'report.json', head)

    def __call__(self, hidden, cap):
        with torch.no_grad(): y = float(self.head(hidden).double().reshape(()))
        return dict(output=y, length=planned_length(y, cap))
