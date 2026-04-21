import logging
import torch
import torch.nn as nn
from typing import Any
import pandas as pd
import matplotlib.pyplot as plt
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

        # Dictionary to store metrics for plotting and CSV later
        self.history = {
            'epoch': [],
            'train_loss': [], 'train_mse': [], 'train_mae': [], 'train_pearson': [],
            'val_loss': [], 'val_mse': [], 'val_mae': [], 'val_pearson': []
        }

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
        
        # Current valid metrics
        v_loss    = float(m.get("val/loss",    float('nan')))
        v_mse     = float(m.get("val/mse",     float('nan')))
        v_mae     = float(m.get("val/mae",     float('nan')))
        v_pearson = float(m.get("val/pearson", float('nan')))
        v_rmse    = v_mse ** 0.5

        # Current train metrics (from previous train epoch)
        t_loss    = float(m.get("train/loss",    float('nan')))
        t_mse     = float(m.get("train/mse",     float('nan')))
        t_mae     = float(m.get("train/mae",     float('nan')))
        t_pearson = float(m.get("train/pearson", float('nan')))

        log.info(
            f"[Val]   Epoch {self.current_epoch:>3d} | "
            f"Loss={v_loss:.4f} | MSE={v_mse:.4f} | "
            f"RMSE={v_rmse:.4f} | MAE={v_mae:.4f} | Pearson={v_pearson:.4f}"
        )

        # Store to history
        self.history['epoch'].append(self.current_epoch)
        self.history['train_loss'].append(t_loss)
        self.history['train_mse'].append(t_mse)
        self.history['train_mae'].append(t_mae)
        self.history['train_pearson'].append(t_pearson)
        
        self.history['val_loss'].append(v_loss)
        self.history['val_mse'].append(v_mse)
        self.history['val_mae'].append(v_mae)
        self.history['val_pearson'].append(v_pearson)

        # Save table and plot automatically
        self.save_plots_and_table()

    def save_plots_and_table(self):
        # 1. Save CSV
        df = pd.DataFrame(self.history)
        df.to_csv("training_metrics.csv", index=False)

        # 2. Plot Curves
        try:
            epochs = self.history['epoch']
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

            # Loss plot
            ax1.plot(epochs, self.history['train_loss'], label='Train Loss', marker='o', markersize=4)
            ax1.plot(epochs, self.history['val_loss'], label='Val Loss', marker='s', markersize=4)
            ax1.set_title('Loss over Epochs')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('MSE Loss')
            ax1.legend()
            ax1.grid(True, linestyle='--', alpha=0.6)

            # Pearson plot
            ax2.plot(epochs, self.history['val_pearson'], label='Val Pearson', color='green', marker='^', markersize=4)
            ax2.set_title('Validation Pearson Correlation')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Pearson R')
            ax2.legend()
            ax2.grid(True, linestyle='--', alpha=0.6)

            plt.tight_layout()
            plt.savefig("training_curves.png", dpi=150)
            plt.close(fig)
        except Exception as e:
            log.warning(f"Could not generate plots: {e}")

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
