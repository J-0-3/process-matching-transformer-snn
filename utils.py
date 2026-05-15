from lightning import Callback


class DimensionalCollapseCallback(Callback):
    def __init__(self, stddev_threshold: float, patience: int):
        self.stddev_threshold = stddev_threshold
        self.patience = patience
        self.counter = patience

    def on_validation_epoch_end(self, trainer, pl_module):
        dim_stddev = trainer.callback_metrics.get("embedding_dim_stddev_mean")
        assert dim_stddev is not None
        if dim_stddev < self.stddev_threshold:
            self.counter -= 1
            print(
                f"Possible dimensional collapse (stddev = {dim_stddev}), {self.counter} epochs remaining till abort"
            )
        elif self.counter < self.patience:
            print("Dimensional collapse averted. Resetting counter.")
            self.counter = self.patience
        if self.counter == 0:
            print("Dimensional collapse confirmed. Aborting run.")
            trainer.should_stop = True
