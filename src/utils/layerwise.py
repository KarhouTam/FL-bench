"""Layer-wise (partial) model aggregation, shared by PMA, FedLAMA and FedALPA.

Time is counted in aggregation events. Every parameter tensor is a layer with
an interval of k events. A layer is either averaged whole once every k events
(``partial=False``, FedLAMA) or one of k disjoint coordinate subsets is averaged
in every event (``partial=True``, PMA and FedALPA). With ``adaptive=True`` the
intervals are re-assigned from layer discrepancies every ``schedule_every``
events.

Ported from the standalone implementation at
https://github.com/Elhamnazari1372/fedalpa.
"""

from collections import OrderedDict
from collections.abc import Sequence

import torch


def select_high_discrepancy_fedalpa(
    discrepancies: Sequence[float],
    sizes: Sequence[int],
    slowable: Sequence[bool],
) -> list[bool]:
    """FedALPA's rule: layers are sorted by discrepancy in ascending order, and
    a layer is high-discrepancy when its cumulative discrepancy ratio reaches
    one minus its cumulative size ratio. Layers that cannot be slowed are
    always high-discrepancy."""
    weighted = [d * s for d, s in zip(discrepancies, sizes)]
    total_w, total_s = sum(weighted), sum(sizes)
    if total_w <= 0:
        return [True] * len(sizes)
    flags = [False] * len(sizes)
    cum_w = cum_s = 0.0
    for i in sorted(range(len(sizes)), key=lambda i: discrepancies[i]):
        cum_w += weighted[i]
        cum_s += sizes[i]
        flags[i] = cum_w / total_w >= 1.0 - cum_s / total_s
    return [f or not ok for f, ok in zip(flags, slowable)]


def select_high_discrepancy_fedlama(
    discrepancies: Sequence[float],
    sizes: Sequence[int],
    slowable: Sequence[bool],
) -> list[bool]:
    """FedLAMA's rule, as in its reference implementation: slowable layers are
    taken in ascending order of discrepancy and added to the slow set until the
    cumulative discrepancy ratio exceeds one minus the cumulative size ratio;
    the layer that crosses the threshold is still added."""
    weighted = [d * s for d, s in zip(discrepancies, sizes)]
    total_w = sum(weighted)
    total_s = sum(s for s, ok in zip(sizes, slowable) if ok)
    flags = [True] * len(sizes)
    if total_w <= 0 or total_s <= 0:
        return flags
    cum_w = cum_s = 0.0
    candidates = [i for i in range(len(sizes)) if slowable[i]]
    for i in sorted(candidates, key=lambda i: discrepancies[i]):
        cum_w += weighted[i]
        cum_s += sizes[i]
        flags[i] = False
        if 1.0 - cum_s / total_s < cum_w / total_w:
            break
    return flags


SELECTION_RULES = {
    "fedalpa": select_high_discrepancy_fedalpa,
    "fedlama": select_high_discrepancy_fedlama,
}


class LayerwiseAggregator:
    """Plans and applies layer-wise (partial) aggregation of model parameters.

    Args:
        params: the global model parameters (name -> tensor). Defines the layers.
        fast_interval: interval, in events, of high-discrepancy layers.
        slow_interval: interval, in events, of the other layers.
        partial: average 1/k of a layer's coordinates in every event instead of
            the whole layer once every k events.
        adaptive: re-assign intervals from layer discrepancies.
        schedule_every: events between interval re-assignments.
        schedule_after: keep every layer at ``fast_interval`` until more than
            this many events have passed.
        discrepancy_ref: ``"start"`` measures client deviations against the
            global model before aggregation, ``"mean"`` against the clients' mean.
        selection: ``"fedalpa"`` or ``"fedlama"``.
        slowable: names of the parameters that can get the slow interval
            (default: all).
        seed: seed of the coordinate partitions.
    """

    def __init__(
        self,
        params: OrderedDict[str, torch.Tensor],
        fast_interval: int,
        slow_interval: int,
        partial: bool,
        adaptive: bool,
        schedule_every: int,
        schedule_after: int = 0,
        discrepancy_ref: str = "start",
        selection: str = "fedalpa",
        slowable: Sequence[str] | None = None,
        seed: int = 0,
    ):
        self.names = list(params.keys())
        self.sizes = [params[n].numel() for n in self.names]
        self.fast, self.slow = fast_interval, slow_interval
        self.partial, self.adaptive = partial, adaptive
        self.schedule_every, self.schedule_after = schedule_every, schedule_after
        self.discrepancy_ref = discrepancy_ref
        self.select = SELECTION_RULES[selection]
        allowed = set(self.names if slowable is None else slowable)
        self.slowable = [n in allowed for n in self.names]
        self.intervals = [self.fast] * len(self.names)
        self.generator = torch.Generator().manual_seed(seed)
        self.partitions: dict[str, tuple[torch.Tensor, list[int]]] = {}
        for i in range(len(self.names)):
            self._partition(i)
        self.event = 0
        self.uploaded = 0  # parameters uploaded per client, summed over events
        self._sq = [0.0] * len(self.names)
        self._count = [0] * len(self.names)
        self.estimate: list[float | None] = [None] * len(self.names)

    @property
    def model_size(self) -> int:
        return sum(self.sizes)

    def _partition(self, i: int):
        if not self.partial:
            return
        numel, k = self.sizes[i], self.intervals[i]
        perm = torch.randperm(numel, generator=self.generator)
        base, extra = divmod(numel, k)
        bounds = [0]
        for r in range(k):
            bounds.append(bounds[-1] + base + (1 if r < extra else 0))
        self.partitions[self.names[i]] = (perm, bounds)

    def plan(self) -> dict[str, torch.Tensor | None]:
        """Coordinates averaged in the current event: name -> flat indices, or
        None for the whole tensor. Parameters not in the dict are not averaged."""
        plan = {}
        for name, k in zip(self.names, self.intervals):
            if self.partial:
                if k == 1:
                    plan[name] = None
                else:
                    perm, bounds = self.partitions[name]
                    r = self.event % k
                    plan[name] = perm[bounds[r] : bounds[r + 1]]
            elif (self.event + 1) % k == 0:
                plan[name] = None
        return plan

    @torch.no_grad()
    def aggregate(
        self,
        global_params: OrderedDict[str, torch.Tensor],
        client_params: Sequence[OrderedDict[str, torch.Tensor]],
        weights: Sequence[float],
    ) -> dict[str, torch.Tensor | None]:
        """Average the planned coordinates of ``client_params`` into
        ``global_params`` in place, update the discrepancy estimates, advance
        the event counter and re-assign intervals when due.

        Returns:
            The plan of the event that was just applied.
        """
        plan = self.plan()
        w = torch.tensor(weights, dtype=torch.float32)
        w = w / w.sum()
        n = len(client_params)
        for i, name in enumerate(self.names):
            if name not in plan:
                continue
            idx = plan[name]
            g = global_params[name].data.view(-1)
            g_old = g if idx is None else g[idx]
            vals = torch.stack(
                [
                    (
                        p[name].reshape(-1) if idx is None else p[name].reshape(-1)[idx]
                    ).to(g.device, g.dtype)
                    for p in client_params
                ]
            )
            ref = vals.mean(0) if self.discrepancy_ref == "mean" else g_old
            sq = (vals - ref).pow(2).sum().item()
            self._sq[i] += sq / self.intervals[i]
            self._count[i] += vals[0].numel() * n
            avg = (vals * w.to(vals.device, vals.dtype).view(-1, 1)).sum(0)
            if idx is None:
                g.copy_(avg)
            else:
                g[idx] = avg
            self.uploaded += vals[0].numel()

        self.event += 1
        if self.event % self.schedule_every == 0:
            self._schedule()
        return plan

    def _schedule(self):
        for i, c in enumerate(self._count):
            if c > 0:
                self.estimate[i] = self._sq[i] / c
            self._sq[i], self._count[i] = 0.0, 0
        known = [e for e in self.estimate if e is not None]
        if not self.adaptive or not known or self.event <= self.schedule_after:
            return
        fill = max(known)
        d = [fill if e is None else e for e in self.estimate]
        high = self.select(d, self.sizes, self.slowable)
        new = [self.fast if h else self.slow for h in high]
        changed = [i for i, (a, b) in enumerate(zip(self.intervals, new)) if a != b]
        self.intervals = new
        for i in changed:
            self._partition(i)

    @staticmethod
    @torch.no_grad()
    def merge(
        dst: OrderedDict[str, torch.Tensor],
        src: OrderedDict[str, torch.Tensor],
        plan: dict[str, torch.Tensor | None],
    ):
        """Copy the coordinates in ``plan`` from ``src`` into ``dst`` in place."""
        for name, idx in plan.items():
            d, s = dst[name].data, src[name].data.to(dst[name].device)
            if idx is None:
                d.copy_(s)
            else:
                d.view(-1)[idx] = s.reshape(-1)[idx]
