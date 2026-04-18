import logging
import torch
import torch.nn as nn
from typing import Any
import lightning as pl
from torchmetrics import MeanSquaredError, MeanAbsoluteError, PearsonCorrCoef

log = logging.getLogger(__name__)


class LBAWrapper(pl.LightningModule):
    def __init__(
        self,
        net: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=['net'])
        self.net = net
        self.criterion = nn.MSELoss()

        self.train_mse     = MeanSquaredError()
        self.val_mse       = MeanSquaredError()
        self.test_mse      = MeanSquaredError()

        self.train_mae     = MeanAbsoluteError()
        self.val_mae       = MeanAbsoluteError()
        self.test_mae      = MeanAbsoluteError()

        self.train_pearson = PearsonCorrCoef()
        self.val_pearson   = PearsonCorrCoef()
        self.test_pearson  = PearsonCorrCoef()

    # ──────────────────────────────────────────────────────────────────────────
    def step(self, batch: Any):
        x_prot   = batch['protein'].x
        pos_prot = batch['protein'].pos
        x_lig    = batch['ligand'].x
        pos_lig  = batch['ligand'].pos
        x_glob   = batch['global_node'].x
        pos_glob = batch['global_node'].pos

        def _ea(store):
            """Safely get edge_attr (None if absent)."""
            return store.edge_attr if hasattr(store, 'edge_attr') else None

        edges = {
            # ── topology ───────────────────────────────────────────────────
            'prot_prot':   batch['protein',    'interacts', 'protein'].edge_index,
            'lig_lig':     batch['ligand',     'interacts', 'ligand'].edge_index,
            'lig_prot':    batch['ligand',     'interacts', 'protein'].edge_index,
            'prot_lig':    batch['protein',    'interacts', 'ligand'].edge_index,
            'prot_global': batch['protein',    'to',        'global_node'].edge_index,
            'lig_global':  batch['ligand',     'to',        'global_node'].edge_index,
            'global_prot': batch['global_node','to',        'protein'].edge_index,
            'global_lig':  batch['global_node','to',        'ligand'].edge_index,
            # ── RBF edge attributes (None for virtual global edges) ─────────
            'prot_prot_attr': _ea(batch['protein', 'interacts', 'protein']),
            'lig_lig_attr':   _ea(batch['ligand',  'interacts', 'ligand']),
            'lig_prot_attr':  _ea(batch['ligand',  'interacts', 'protein']),
            'prot_lig_attr':  _ea(batch['protein', 'interacts', 'ligand']),
        }

        preds   = self.net(x_prot, pos_prot, x_lig, pos_lig, x_glob, pos_glob, edges)
        targets = batch.y
        loss    = self.criterion(preds, targets)
        return loss, preds, targets

    # ──────────────────────────────────────────────────────────────────────────
    def training_step(self, batch: Any, batch_idx: int):
        loss, preds, targets = self.step(batch)
        bs = batch.y.size(0)
        self.train_mse(preds, targets)
        self.train_mae(preds, targets)
        self.train_pearson(preds, targets)
        self.log("train/loss",    loss,             on_step=False, on_epoch=True, prog_bar=True,  batch_size=bs)
        self.log("train/mse",     self.train_mse,   on_step=False, on_epoch=True, prog_bar=True,  batch_size=bs)
        self.log("train/mae",     self.train_mae,   on_step=False, on_epoch=True, prog_bar=False, batch_size=bs)
        self.log("train/pearson", self.train_pearson, on_step=False, on_epoch=True, prog_bar=False, batch_size=bs)
        return loss

    def on_train_epoch_end(self):
        m = self.trainer.callback_metrics
        loss    = m.get("train/loss",    float('nan'))
        mse     = m.get("train/mse",     float('nan'))
        mae     = m.get("train/mae",     float('nan'))
        pearson = m.get("train/pearson", float('nan'))
        rmse    = float(mse) ** 0.5
        log.info(
            f"[Train] Epoch {self.current_epoch:>3d} | "
            f"Loss={float(loss):.4f} | MSE={float(mse):.4f} | "
            f"RMSE={rmse:.4f} | MAE={float(mae):.4f} | Pearson={float(pearson):.4f}"
        )

    # ──────────────────────────────────────────────────────────────────────────
    def validation_step(self, batch: Any, batch_idx: int):
        loss, preds, targets = self.step(batch)
        bs = batch.y.size(0)
        self.val_mse(preds, targets)
        self.val_mae(preds, targets)
        self.val_pearson(preds, targets)
        self.log("val/loss",    loss,           on_step=False, on_epoch=True, prog_bar=True,  batch_size=bs)
        self.log("val/mse",     self.val_mse,   on_step=False, on_epoch=True, prog_bar=True,  batch_size=bs)
        self.log("val/mae",     self.val_mae,   on_step=False, on_epoch=True, prog_bar=True,  batch_size=bs)
        self.log("val/pearson", self.val_pearson, on_step=False, on_epoch=True, prog_bar=True, batch_size=bs)

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return
        m = self.trainer.callback_metrics
        loss    = m.get("val/loss",    float('nan'))
        mse     = m.get("val/mse",     float('nan'))
        mae     = m.get("val/mae",     float('nan'))
        pearson = m.get("val/pearson", float('nan'))
        rmse    = float(mse) ** 0.5
        log.info(
            f"[Val]   Epoch {self.current_epoch:>3d} | "
            f"Loss={float(loss):.4f} | MSE={float(mse):.4f} | "
            f"RMSE={rmse:.4f} | MAE={float(mae):.4f} | Pearson={float(pearson):.4f}"
        )

    # ──────────────────────────────────────────────────────────────────────────
    def test_step(self, batch: Any, batch_idx: int):
        loss, preds, targets = self.step(batch)
        bs = batch.y.size(0)
        self.test_mse(preds, targets)
        self.test_mae(preds, targets)
        self.test_pearson(preds, targets)
        self.log("test/loss",    loss,            on_step=False, on_epoch=True, batch_size=bs)
        self.log("test/mse",     self.test_mse,   on_step=False, on_epoch=True, batch_size=bs)
        self.log("test/mae",     self.test_mae,   on_step=False, on_epoch=True, batch_size=bs)
        self.log("test/pearson", self.test_pearson, on_step=False, on_epoch=True, batch_size=bs)

    def on_test_epoch_end(self):
        m = self.trainer.callback_metrics
        mse     = m.get("test/mse",     float('nan'))
        mae     = m.get("test/mae",     float('nan'))
        pearson = m.get("test/pearson", float('nan'))
        rmse    = float(mse) ** 0.5
        log.info("=" * 60)
        log.info("               TEST RESULTS (Final)")
        log.info("=" * 60)
        log.info(f"  MSE     : {float(mse):.4f}")
        log.info(f"  RMSE    : {rmse:.4f}")
        log.info(f"  MAE     : {float(mae):.4f}")
        log.info(f"  Pearson : {float(pearson):.4f}")
        log.info("=" * 60)

    # ──────────────────────────────────────────────────────────────────────────
    def configure_optimizers(self):
        optimizer = self.hparams.optimizer(params=self.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}
