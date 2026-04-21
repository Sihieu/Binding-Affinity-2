import json
import logging
import gzip
import io
from pathlib import Path
from typing import Literal
import lmdb

import lightning as pl
import pandas as pd
import torch
from torch_geometric.data import HeteroData, InMemoryDataset
from torch_geometric.loader import DataLoader

log = logging.getLogger(__name__)

# ── Element vocabulary (10-dim one-hot: 9 elements + UNK) ────────────────────
ELEMENTS = ['C', 'O', 'N', 'S', 'P', 'F', 'Cl', 'Br', 'I']

# ── Protein residue chemical properties ──────────────────────────────────────
BACKBONE_ATOMS  = {'CA', 'N', 'C', 'O'}
HYDROPHOBIC_RES = {'ALA', 'VAL', 'ILE', 'LEU', 'MET', 'PHE', 'TRP', 'PRO', 'TYR'}
POLAR_RES       = {'SER', 'THR', 'CYS', 'ASN', 'GLN', 'HIS'}
CHARGED_RES     = {'ASP', 'GLU', 'LYS', 'ARG'}

# ── Approximate max covalent valence per element (for ligand features) ────────
VALENCE_MAP = {'C': 4, 'N': 3, 'O': 2, 'S': 6, 'P': 5,
               'F': 1, 'Cl': 1, 'Br': 1, 'I': 1}

# ── RBF encoding settings ─────────────────────────────────────────────────────
N_RBF   = 16
RBF_MIN = 0.0
RBF_MAX = 8.0   # must match `radius`

# ── Feature dimensions (for reference) ───────────────────────────────────────
PROT_FEAT_DIM = 14   # 10 (element) + 1 (backbone) + 1 (hydrophobic) + 1 (polar) + 1 (charged)
LIG_FEAT_DIM  = 11   # 10 (element) + 1 (valence)


# ─────────────────────────────────────────────────────────────────────────────
def one_hot(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [float(x == s) for s in allowable_set]


def rbf_encode(dist: torch.Tensor,
               num_rbf: int = N_RBF,
               d_min: float = RBF_MIN,
               d_max: float = RBF_MAX) -> torch.Tensor:
    """Radial Basis Function encoding: [E] → [E, num_rbf]."""
    centers = torch.linspace(d_min, d_max, num_rbf, device=dist.device)
    sigma   = (d_max - d_min) / num_rbf
    return torch.exp(-((dist.unsqueeze(-1) - centers) ** 2) / (2 * sigma ** 2))


def protein_atom_features(element: str, atom_name: str, resname: str) -> list:
    """14-dim feature vector for each protein atom."""
    feat = one_hot(element, ELEMENTS + ['UNK'])     # 10
    feat.append(float(atom_name in BACKBONE_ATOMS)) #  1
    feat.append(float(resname in HYDROPHOBIC_RES))  #  1
    feat.append(float(resname in POLAR_RES))        #  1
    feat.append(float(resname in CHARGED_RES))      #  1
    return feat                                      # 14


def ligand_atom_features(element: str) -> list:
    """11-dim feature vector for each ligand atom."""
    feat = one_hot(element, ELEMENTS + ['UNK'])         # 10
    feat.append(VALENCE_MAP.get(element, 0) / 6.0)     #  1 (normalised valence)
    return feat                                          # 11


def build_edges_with_rbf(pos_src: torch.Tensor,
                         pos_dst: torch.Tensor,
                         radius: float,
                         exclude_self: bool = False):
    """Return (edge_index [2,E], edge_attr [E, N_RBF]) for all src→dst pairs within radius."""
    dist_matrix = torch.cdist(pos_src, pos_dst)   # [Ns, Nd]
    mask = dist_matrix < radius
    if exclude_self:
        mask = mask & ~torch.eye(pos_src.size(0), dtype=torch.bool)
    edge_idx  = mask.nonzero(as_tuple=False).t()         # [2, E]
    distances = dist_matrix[edge_idx[0], edge_idx[1]]    # [E]
    edge_attr = rbf_encode(distances)                     # [E, N_RBF]
    return edge_idx, edge_attr


# ─────────────────────────────────────────────────────────────────────────────
class LBADataset(InMemoryDataset):
    def __init__(
        self,
        root: Path,
        label: Literal["train", "val", "test"],
        radius: float = 5.0,
        force_reload: bool = False,
    ):
        self.label  = label
        self.radius = radius
        super().__init__(root, force_reload=force_reload)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def processed_file_names(self):
        return [f"{self.label}_lba_{self.radius}.pt"]

    def process(self):
        db_path = self.root / "data" / self.label
        env = lmdb.open(str(db_path), readonly=True, lock=False)

        data_list = []
        skipped   = 0
        with env.begin() as txn:
            cursor = txn.cursor()
            for key, value in cursor.iternext(keys=True, values=True):
                # Skip LMDB metadata keys (not molecular data)
                if key in [b'id_to_idx', b'num_examples', b'serialization_format']:
                    continue

                try:
                    with gzip.GzipFile(fileobj=io.BytesIO(value)) as f:
                        obj = json.loads(f.read().decode('utf-8'))
                except Exception as e:
                    log.warning(f"Skipping key {key}: {e}")
                    skipped += 1
                    continue

                # ── DataFrames ────────────────────────────────────────────────
                df_pocket = pd.DataFrame(obj['atoms_pocket']['data'],
                                         columns=obj['atoms_pocket']['columns'])
                df_ligand = pd.DataFrame(obj['atoms_ligand']['data'],
                                         columns=obj['atoms_ligand']['columns'])

                affinity = obj['scores']['neglog_aff']

                # ── 3-D positions ─────────────────────────────────────────────
                pos_prot = torch.tensor(df_pocket[['x', 'y', 'z']].values, dtype=torch.float32)
                pos_lig  = torch.tensor(df_ligand[['x', 'y', 'z']].values, dtype=torch.float32)

                # ── Node features ─────────────────────────────────────────────
                # Protein: 14-dim (element + backbone + hydrophobic + polar + charged)
                prot_rows = zip(
                    df_pocket['element'],
                    df_pocket.get('name',    pd.Series([''] * len(df_pocket))),
                    df_pocket.get('resname', pd.Series([''] * len(df_pocket))),
                )
                x_prot = torch.tensor(
                    [protein_atom_features(e, n, r) for e, n, r in prot_rows],
                    dtype=torch.float32
                )

                # Ligand: 11-dim (element + valence)
                x_lig = torch.tensor(
                    [ligand_atom_features(e) for e in df_ligand['element']],
                    dtype=torch.float32
                )

                # ── HeteroData ────────────────────────────────────────────────
                data = HeteroData()
                data['protein'].x   = x_prot
                data['protein'].pos = pos_prot
                data['ligand'].x    = x_lig
                data['ligand'].pos  = pos_lig
                # Virtual global node: zero-init, positioned at ligand centroid
                data['global_node'].x   = torch.zeros((1, PROT_FEAT_DIM), dtype=torch.float32)
                data['global_node'].pos = pos_lig.mean(dim=0, keepdim=True)
                data.y = torch.tensor([affinity], dtype=torch.float32)
                data_list.append(data)

        log.info(
            f"[{self.label}] Loaded {len(data_list)} samples"
            + (f", skipped {skipped}" if skipped else "")
        )

        # ── Build edges with RBF edge attributes ──────────────────────────────
        for data in data_list:
            r = self.radius

            # Protein ↔ Protein (intra, no self-loops)
            ei, ea = build_edges_with_rbf(data['protein'].pos, data['protein'].pos,
                                          r, exclude_self=True)
            data['protein', 'interacts', 'protein'].edge_index = ei
            data['protein', 'interacts', 'protein'].edge_attr  = ea

            # Ligand ↔ Ligand (intra, no self-loops)
            ei, ea = build_edges_with_rbf(data['ligand'].pos, data['ligand'].pos,
                                          r, exclude_self=True)
            data['ligand', 'interacts', 'ligand'].edge_index = ei
            data['ligand', 'interacts', 'ligand'].edge_attr  = ea

            # Protein → Ligand (inter)
            ei_pl, ea_pl = build_edges_with_rbf(data['protein'].pos, data['ligand'].pos, r)
            data['protein', 'interacts', 'ligand'].edge_index = ei_pl
            data['protein', 'interacts', 'ligand'].edge_attr  = ea_pl

            # Ligand → Protein (reverse; same distances)
            data['ligand', 'interacts', 'protein'].edge_index = torch.stack([ei_pl[1], ei_pl[0]])
            data['ligand', 'interacts', 'protein'].edge_attr  = ea_pl

            # ── Virtual global-node edges (no RBF — just topology) ─────────
            num_prot = data['protein'].num_nodes
            data['protein', 'to', 'global_node'].edge_index = torch.stack([
                torch.arange(num_prot), torch.zeros(num_prot, dtype=torch.long)
            ])
            data['global_node', 'to', 'protein'].edge_index = torch.stack([
                torch.zeros(num_prot, dtype=torch.long), torch.arange(num_prot)
            ])

            num_lig = data['ligand'].num_nodes
            data['ligand', 'to', 'global_node'].edge_index = torch.stack([
                torch.arange(num_lig), torch.zeros(num_lig, dtype=torch.long)
            ])
            data['global_node', 'to', 'ligand'].edge_index = torch.stack([
                torch.zeros(num_lig, dtype=torch.long), torch.arange(num_lig)
            ])

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])


# ─────────────────────────────────────────────────────────────────────────────
class LBADataModule(pl.LightningDataModule):
    def __init__(
        self,
        root: str,
        radius: float = 5.0,
        batch_size: int = 16,
        num_workers: int = 0,
        pin_memory: bool = True,
        force_reload: bool = False,
    ):
        super().__init__()
        self.root        = Path(root)
        self.radius      = radius
        self.batch_size  = batch_size
        self.num_workers = num_workers
        self.pin_memory  = pin_memory
        self.force_reload = force_reload

    def _create_dataloader(self, split: Literal["train", "val", "test"],
                           shuffle: bool = False) -> DataLoader:
        dataset = LBADataset(self.root, split, self.radius, self.force_reload)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def train_dataloader(self):
        return self._create_dataloader("train", shuffle=True)

    def val_dataloader(self):
        return self._create_dataloader("val", shuffle=False)

    def test_dataloader(self):
        return [self._create_dataloader("test", shuffle=False)]
