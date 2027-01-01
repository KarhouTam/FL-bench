from argparse import ArgumentParser, Namespace
from collections import OrderedDict
from copy import deepcopy
from typing import Any

import torch
from omegaconf import DictConfig

from src.client.fedlama import FedLAMAClient
from src.server.fedavg import FedAvgServer
from src.utils.layerwise import LayerwiseAggregator


class FedLAMAServer(FedAvgServer):
    """Server implementation for FedLAMA (AAAI'23).

    Every parameter tensor is aggregated either in every event (fast) or once
    every ``phi`` events (slow), by layer discrepancy. One FL-bench global epoch
    is one aggregation event: the same clients train for ``phi`` consecutive
    global epochs (one round), each of ``local_steps`` mini-batches, and keep
    their non-aggregated parameters between events. Set ``global_epoch`` to
    rounds x ``phi``.

    Reference:
        Sunwoo Lee, Tuo Zhang and Salman Avestimehr,
        "Layer-Wise Adaptive Model Aggregation for Scalable Federated Learning," AAAI 2023.
        https://arxiv.org/abs/2110.10302
        Reference implementation: https://github.com/LMLS-Lab/FedLAMA
    """

    algorithm_name: str = "FedLAMA"
    all_model_params_personalized: bool = False
    return_diff: bool = False
    client_cls = FedLAMAClient

    @staticmethod
    def get_hyperparams(args_list=None) -> Namespace:
        parser = ArgumentParser()
        parser.add_argument(
            "--phi", type=int, default=4, help="Slow interval, in aggregation events"
        )
        parser.add_argument(
            "--local_steps",
            type=int,
            default=10,
            help="Local mini-batches between two events (0: use local_epoch)",
        )
        parser.add_argument(
            "--schedule_after",
            type=int,
            default=6,
            help="All layers stay fast for this many events",
        )
        return parser.parse_args(args_list)

    def __init__(self, args: DictConfig):
        super().__init__(args)
        self.hparams = getattr(self.args, self.args.method.lower())
        self.aggregator = self.build_aggregator()
        self.events_per_round = self.get_events_per_round()
        self.round_end_sync = False
        stream = self.client_sample_stream
        self.client_sample_stream = [
            stream[e - e % self.events_per_round] for e in range(len(stream))
        ]
        self.client_local_params: dict[int, OrderedDict[str, torch.Tensor]] = {}

    def build_aggregator(self) -> LayerwiseAggregator:
        phi = self.hparams.phi
        return LayerwiseAggregator(
            self.public_model_params,
            fast_interval=1,
            slow_interval=phi,
            partial=False,
            adaptive=True,
            schedule_every=phi,
            schedule_after=self.hparams.schedule_after,
            discrepancy_ref="mean",
            selection="fedlama",
            slowable=self.kernel_names(),
            seed=self.args.common.seed,
        )

    def get_events_per_round(self) -> int:
        return self.hparams.phi

    def kernel_names(self) -> list[str]:
        """Convolution and linear weights: the only tensors that can be slowed."""
        return [n for n, p in self.public_model_params.items() if p.dim() > 1]

    def package(self, client_id: int) -> dict[str, Any]:
        server_package = super().package(client_id)
        continue_round = (
            not self.testing
            and self.current_epoch % self.events_per_round != 0
            and client_id in self.client_local_params
        )
        if continue_round:
            server_package["regular_model_params"] = deepcopy(
                self.client_local_params[client_id]
            )
        server_package["continue_round"] = continue_round
        server_package["local_steps"] = self.hparams.local_steps
        return server_package

    @torch.no_grad()
    def aggregate_client_updates(
        self, client_packages: OrderedDict[int, dict[str, Any]]
    ):
        client_params = [p["regular_model_params"] for p in client_packages.values()]
        weights = [p["weight"] for p in client_packages.values()]
        plan = self.aggregator.aggregate(
            self.public_model_params, client_params, weights
        )
        last_event = (self.current_epoch + 1) % self.events_per_round == 0
        if last_event:
            if self.round_end_sync:
                w = torch.tensor(weights, dtype=torch.float32)
                w = w / w.sum()
                for name, global_param in self.public_model_params.items():
                    stacked = torch.stack([p[name] for p in client_params], dim=-1)
                    global_param.data = torch.sum(stacked * w, dim=-1)
                self.aggregator.uploaded += self.aggregator.model_size
            self.client_local_params.clear()
        else:
            for client_id, params in zip(client_packages.keys(), client_params):
                self.aggregator.merge(params, self.public_model_params, plan)
                self.client_local_params[client_id] = params
        self.model.load_state_dict(self.public_model_params, strict=False)
        if self.verbose:
            self.log_communication()

    def log_communication(self):
        fast = sum(
            s
            for s, k in zip(self.aggregator.sizes, self.aggregator.intervals)
            if k == self.aggregator.fast
        )
        self.logger.log(
            f"{self.algorithm_name}: uploaded per client "
            f"{self.aggregator.uploaded / self.aggregator.model_size:.2f} full models, "
            f"fast-interval parameters {100 * fast / self.aggregator.model_size:.1f}%"
        )

    def train(self):
        super().train()
        self.log_communication()
