from src.server.fedlama import FedLAMAServer
from src.utils.layerwise import LayerwiseAggregator


class FedALPAServer(FedLAMAServer):
    """Server implementation for FedALPA (Information Sciences'27).

    High-discrepancy parameter tensors are averaged in every event. Every other
    tensor averages one of ``phi`` disjoint coordinate subsets per event, so
    each of its coordinates is averaged once per round of ``phi`` events.
    Discrepancy is measured against the global model the clients started from.
    One FL-bench global epoch is one aggregation event; set ``global_epoch`` to
    rounds x ``phi``.

    Reference:
        Elham Nazari and Mohammad Reza Ahmadzadeh,
        "FedALPA: Federated learning via adaptive layer-wise partial aggregation,"
        Information Sciences, 761 (2027) 124149.
        https://doi.org/10.1016/j.ins.2026.124149
        Standalone implementation: https://github.com/Elhamnazari1372/fedalpa
    """

    algorithm_name: str = "FedALPA"

    def build_aggregator(self) -> LayerwiseAggregator:
        phi = self.hparams.phi
        return LayerwiseAggregator(
            self.public_model_params,
            fast_interval=1,
            slow_interval=phi,
            partial=True,
            adaptive=True,
            schedule_every=phi,
            schedule_after=self.hparams.schedule_after,
            discrepancy_ref="start",
            selection="fedalpa",
            slowable=self.kernel_names(),
            seed=self.args.common.seed,
        )
