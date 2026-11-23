"""Dataset PyTorch para as imagens de silhueta de mao (Dados_Coletados ou Dados/Mao)."""

from pathlib import Path
from typing import Tuple
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def listar_amostras(pasta_dados: Path) -> list[Tuple[Path, str, int]]:
    """Retorna lista de (caminho, chave_grupo, rotulo_dedos).

    Suporta tanto '<id>_<dedos>.png' quanto '<nome>_<id>_<dedos>.png'.
    """
    amostras = []
    for caminho in sorted(pasta_dados.glob("*.png")):
        partes = caminho.stem.split("_")
        if len(partes) < 2 or not partes[-1].isdigit():
            continue
        label = int(partes[-1])
        if not 0 <= label <= 5:
            continue
        grupo = "_".join(partes[:-1])
        amostras.append((caminho, grupo, label))
    return amostras


class MaoDataset(Dataset):
    """Pre-carrega imagens 128x128 em RAM (uint8) para treino rapido em CPU/GPU."""

    def __init__(
        self,
        amostras: list[Tuple[Path, str, int]],
        espelhar_aleatorio: bool = False,
    ) -> None:
        self.espelhar_aleatorio = espelhar_aleatorio
        n = len(amostras)
        self.imagens = np.empty((n, 128, 128), dtype=np.uint8)
        self.labels = np.empty(n, dtype=np.int64)

        for i, (caminho, _, label) in enumerate(amostras):
            with Image.open(caminho) as img:
                if img.size != (128, 128) or img.mode != "L":
                    img = img.convert("L").resize((128, 128))
                self.imagens[i] = np.asarray(img, dtype=np.uint8)
            self.labels[i] = label

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        arr = self.imagens[idx].astype(np.float32) / 255.0
        if self.espelhar_aleatorio and np.random.rand() < 0.5:
            arr = arr[:, ::-1].copy()
        tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, 128, 128)
        return tensor, int(self.labels[idx])


def dividir_treino_validacao(
    pasta_dados: Path, proporcao_val: float = 0.2, seed: int = 42
) -> Tuple[list[Tuple[Path, str, int]], list[Tuple[Path, str, int]]]:
    """Divide de forma estratificada por classe para treino e validacao."""
    amostras = listar_amostras(pasta_dados)
    rng = np.random.default_rng(seed)

    treino: list[Tuple[Path, str, int]] = []
    validacao: list[Tuple[Path, str, int]] = []

    for classe in range(6):
        da_classe = [a for a in amostras if a[2] == classe]
        indices = np.arange(len(da_classe))
        rng.shuffle(indices)
        n_val = int(len(da_classe) * proporcao_val)
        for idx in indices[:n_val]:
            validacao.append(da_classe[idx])
        for idx in indices[n_val:]:
            treino.append(da_classe[idx])

    return treino, validacao
