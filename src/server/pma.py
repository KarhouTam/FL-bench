from argparse import ArgumentParser, Namespace

from omegaconf import DictConfig

from src.server.fedlama import FedLAMAServer
from src.utils.layerwise import LayerwiseAggregator


class PMAServer(FedLAMAServer):
    """Server implementation for Partial Model Averaging (ArXiv'22).

    Every parameter tensor averages one of ``tau`` disjoint coordinate subsets
    per event, so the whole model is averaged once every ``tau`` events. One
    FL-bench global epoch is one aggregation event: the same clients train for
    ``round_events`` consecutive global epochs, each of ``local_steps``
    mini-batches, and the whole model is averaged at the end of the round if
    ``round_end_sync`` is 1. Set ``global_epoch`` to rounds x ``round_events``.

    Reference:
        Sunwoo Lee, Anit Kumar Sahu, Chaoyang He and Salman Avestimehr,
        "Partial Model Averaging in Federated Learning: Performance Guarantees and Benefits,"
        arXiv:2201.03789, 2022.
        https://arxiv.org/abs/2201.03789
    """

    algorithm_name: str = "PMA"

    @staticmethod
    def get_hyperparams(args_list=None) -> Namespace:
        parser = ArgumentParser()
        parser.add_argument(
            "--tau", type=int, default=11, help="Averaging period, in events"
        )
        parser.add_argument(
            "--local_steps",
            type=int,
            default=1,
            help="Local mini-batches between two events (0: use local_epoch)",
        )
        parser.add_argument(
            "--round_events",
            type=int,
            default=110,
            help="Events per round (the same clients train for the whole round)",
        )
        parser.add_argument(
            "--round_end_sync",
            type=int,
            default=1,
            choices=[0, 1],
            help="1 to average the whole model at the end of every round",
        )
        return parser.parse_args(args_list)

    def __init__(self, args: DictConfig):
        super().__init__(args)
        self.round_end_sync = bool(self.hparams.round_end_sync)

    def build_aggregator(self) -> LayerwiseAggregator:
        tau = self.hparams.tau
        return LayerwiseAggregator(
            self.public_model_params,
            fast_interval=tau,
            slow_interval=tau,
            partial=True,
            adaptive=False,
            schedule_every=tau,
            seed=self.args.common.seed,
        )

    def get_events_per_round(self) -> int:
        return self.hparams.round_events
