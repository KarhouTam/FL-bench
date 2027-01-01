from typing import Any

from src.client.fedavg import FedAvgClient


class FedLAMAClient(FedAvgClient):
    """Client for FedLAMA, FedALPA and PMA.

    Trains for ``local_steps`` mini-batches between two aggregation events
    (``local_epoch`` full passes when ``local_steps`` is 0). Within a round of
    several events the client keeps its optimizer state; a new round starts
    from a fresh optimizer.

    References:
        Sunwoo Lee, Tuo Zhang and Salman Avestimehr,
        "Layer-Wise Adaptive Model Aggregation for Scalable Federated Learning," AAAI 2023.
        https://arxiv.org/abs/2110.10302
    """

    def __init__(self, **commons):
        super().__init__(**commons)
        self.local_steps = 0

    def set_parameters(self, package: dict[str, Any]):
        super().set_parameters(package)
        self.local_steps = package["local_steps"]
        if package["continue_round"] and package["optimizer_state"]:
            self.optimizer.load_state_dict(package["optimizer_state"])
        else:
            self.optimizer.load_state_dict(self.init_optimizer_state)

    def fit(self):
        if self.local_steps <= 0:
            return super().fit()
        self.model.train()
        self.dataset.train()
        steps = 0
        while steps < self.local_steps:
            progressed = False
            for x, y in self.trainloader:
                # Batches of size 1 are skipped, as in FedAvgClient (BatchNorm).
                if len(x) <= 1:
                    continue
                x, y = x.to(self.device), y.to(self.device)
                logit = self.model(x)
                loss = self.criterion(logit, y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                progressed = True
                steps += 1
                if steps == self.local_steps:
                    break
            if not progressed:
                break
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
