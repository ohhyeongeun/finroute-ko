"""Reload the CPU adapter on the next serialized request."""

from pathlib import Path

import torch

from backbone import REV
from cycle import BASE, status
from experiment import Adapter
from predict_v3 import GuardedRouter


class LiveRouter:
    def __init__(self, root=Path("runtime"), factory=GuardedRouter):
        self.root = root
        self.router = factory()
        self.active = BASE
        self.refresh()

    def refresh(self):
        selected = status(self.root)["active"]
        if self.active == selected:
            return
        if selected != BASE and Path(selected).resolve().parent != self.root.resolve():
            raise ValueError("invalid release path")
        ck = torch.load(selected, weights_only=True)
        if ck["revision"] != REV or ck["mode"] != "fp":
            raise ValueError("incompatible adapter")
        adapter = Adapter()
        adapter.load_state_dict(ck["state"])
        if not all(torch.isfinite(p).all() for p in adapter.parameters()):
            raise ValueError("invalid weights")
        t, g = ck["threshold"], ck["risk_threshold"]
        self.router.adapter = adapter.eval()
        self.router.threshold = t
        self.router.guard_threshold = g
        self.active = selected

    def route(self, s):
        self.refresh()
        return self.router.route(s)
