"""Reload the CPU adapter on the next serialized request."""

from pathlib import Path

import torch

from cycle import BASE, load, status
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
        ck = load(selected)
        adapter = Adapter()
        adapter.load_state_dict(ck["state"])
        if not all(torch.isfinite(p).all() for p in adapter.parameters()):
            raise ValueError("invalid weights")
        # Only the weights change. Cutoffs belong to the policy the gate also used.
        self.router.adapter = adapter.eval()
        self.active = selected

    def route(self, s):
        self.refresh()
        return self.router.route(s)
