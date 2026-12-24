"""Cargadores de datasets REALES estándar (MNIST 60k/10k, Split-MNIST, WikiText-2, Deep-16 Ill-Conditioned).

Sin dependencias de `torchvision`: descarga y verifica los archivos IDX oficiales de MNIST
(o mirror estándar de Google/PyTorch) y WikiText-2 en `data/` local.
"""

from __future__ import annotations

import gzip
import math
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"


def _download_with_mirrors(mirrors: list[str], dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    last_err: Exception | None = None
    for url in mirrors:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "no-backprop-lab/0.1"})
            with urllib.request.urlopen(req, timeout=25) as r:
                data = r.read()
            if len(data) > 1000:
                dst.write_bytes(data)
                return dst
        except Exception as e:
            last_err = e
    raise RuntimeError(f"No se pudo descargar {dst.name}: {last_err}")


def _read_idx_images(path_gz: Path) -> torch.Tensor:
    with gzip.open(path_gz, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"Magic IDX inválido: {magic}"
        arr = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows * cols).astype(np.float32) / 255.0
    # Estandarización estándar de MNIST (media 0.1307, std 0.3081)
    arr = (arr - 0.1307) / 0.3081
    return torch.from_numpy(arr)


def _read_idx_labels(path_gz: Path) -> torch.Tensor:
    with gzip.open(path_gz, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"Magic IDX inválido: {magic}"
        arr = np.frombuffer(f.read(), dtype=np.uint8).copy()
    return torch.from_numpy(arr).long()


def load_mnist() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Carga MNIST real (60.000 entrenamiento, 10.000 prueba, 784 píxeles, 10 clases)."""
    base_urls = [
        "https://storage.googleapis.com/cvdf-datasets/mnist/",
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
    ]
    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ]
    mnist_dir = DATA_DIR / "mnist"
    paths = [
        _download_with_mirrors([b + fn for b in base_urls], mnist_dir / fn)
        for fn in files
    ]
    return (
        _read_idx_images(paths[0]),
        _read_idx_labels(paths[1]),
        _read_idx_images(paths[2]),
        _read_idx_labels(paths[3]),
    )


def load_fashion_mnist() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Carga Fashion-MNIST real (60.000 entrenamiento, 10.000 prueba, 784 píxeles, 10 clases)."""
    base_urls = [
        "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
    ]
    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ]
    fdir = DATA_DIR / "fashion_mnist"
    paths = [
        _download_with_mirrors([b + fn for b in base_urls], fdir / fn)
        for fn in files
    ]
    return (
        _read_idx_images(paths[0]),
        _read_idx_labels(paths[1]),
        _read_idx_images(paths[2]),
        _read_idx_labels(paths[3]),
    )


def load_wikitext2_chars(
    seq_len: int = 8,
    max_train_chars: int = 240_000,
    max_val_chars: int = 40_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Carga WikiText-2 real para predicción de siguiente carácter (ventana `seq_len` one-hot -> vocab)."""
    wt_dir = DATA_DIR / "wikitext2"
    base = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/"
    p_tr = _download_with_mirrors([base + "train.txt"], wt_dir / "train.txt")
    p_va = _download_with_mirrors([base + "valid.txt"], wt_dir / "valid.txt")

    txt_tr = p_tr.read_text(encoding="utf-8", errors="ignore")[:max_train_chars]
    txt_va = p_va.read_text(encoding="utf-8", errors="ignore")[:max_val_chars]

    # Vocabulario de caracteres más frecuentes (top 64 + UNK = 65 clases)
    from collections import Counter
    cnt = Counter(txt_tr)
    vocab = [ch for ch, _ in cnt.most_common(64)]
    ch2i = {ch: i for i, ch in enumerate(vocab)}
    unk_id = len(vocab)
    V = len(vocab) + 1

    def encode_pairs(txt: str, max_n: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = np.array([ch2i.get(c, unk_id) for c in txt], dtype=np.int64)
        n = min(max_n, len(ids) - seq_len - 1)
        # Stride=2 para menor redundancia entre ventanas consecutivas
        starts = np.arange(0, len(ids) - seq_len - 1, 2)[:n]
        X = np.zeros((len(starts), seq_len * V), dtype=np.float32)
        Y = np.zeros(len(starts), dtype=np.int64)
        for row_i, s in enumerate(starts):
            for t in range(seq_len):
                X[row_i, t * V + ids[s + t]] = 1.0
            Y[row_i] = ids[s + seq_len]
        return torch.from_numpy(X), torch.from_numpy(Y)

    X_tr, Y_tr = encode_pairs(txt_tr, 60_000)
    X_va, Y_va = encode_pairs(txt_va, 12_000)
    return X_tr, Y_tr, X_va, Y_va, V


def make_ill_conditioned_deep_dataset(
    seed: int,
    n_train: int = 4096,
    n_test: int = 1024,
    d_in: int = 64,
    d_out: int = 16,
    cond_number: float = 1e3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Regresión no lineal mal condicionada (espectro geométrico con número de condición `cond_number`)."""
    g = torch.Generator(device="cpu").manual_seed(seed + 111)
    # Matriz ortogonal aleatoria + valores singulares geométricos de 1 a 1/cond_number
    A = torch.randn((d_in, d_in), generator=g)
    Q, _ = torch.linalg.qr(A)
    svals = torch.logspace(0.0, -math.log10(cond_number), steps=d_in)
    # Teacher no lineal suave (2 capas) evaluado sobre entradas con covarianza severamente mal condicionada
    W1 = torch.randn((48, d_in), generator=g) / math.sqrt(d_in)
    W2 = torch.randn((d_out, 48), generator=g) / math.sqrt(48)

    def gen(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        Z = torch.randn((n, d_in), generator=g)
        X = (Z * svals.unsqueeze(0)) @ Q.T
        # Etiqueta depende de TODAS las direcciones (incluyendo las de autovalor pequeño -> tortura para 1er orden!)
        Y = torch.tanh(Z @ W1.T) @ W2.T
        return X, Y

    X_tr, Y_tr = gen(n_train)
    X_te, Y_te = gen(n_test)
    return X_tr, Y_tr, X_te, Y_te
