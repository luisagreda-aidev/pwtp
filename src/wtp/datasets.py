"""Cargadores de datasets REALES estándar (MNIST 60k/10k, Split-MNIST, WikiText-2, Deep-16 Ill-Conditioned).

Sin dependencias de `torchvision`: descarga y verifica los archivos IDX oficiales de MNIST
(o mirror estándar de Google/PyTorch) y WikiText-2 en `data/` local.
"""

from __future__ import annotations

import gzip
import math
import pickle
import struct
import tarfile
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


def load_wikitext2_sequences(
    seq_len: int = 32,
    max_train_seqs: int = 16_000,
    max_val_seqs: int = 2_000,
    stride: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Carga secuencias reales de WikiText-2 `(N, seq_len)` -> `(N, seq_len)` desplazado 1 token para Transformer Causal."""
    wt_dir = DATA_DIR / "wikitext2"
    base = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/"
    p_tr = _download_with_mirrors([base + "train.txt"], wt_dir / "train.txt")
    p_va = _download_with_mirrors([base + "valid.txt"], wt_dir / "valid.txt")

    txt_tr = p_tr.read_text(encoding="utf-8", errors="ignore")[: max_train_seqs * stride + seq_len + 100]
    txt_va = p_va.read_text(encoding="utf-8", errors="ignore")[: max_val_seqs * stride + seq_len + 100]

    from collections import Counter
    cnt = Counter(txt_tr)
    vocab = [ch for ch, _ in cnt.most_common(64)]
    ch2i = {ch: i for i, ch in enumerate(vocab)}
    unk_id = len(vocab)
    V = len(vocab) + 1

    def build(txt: str, max_n: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = np.array([ch2i.get(c, unk_id) for c in txt], dtype=np.int64)
        starts = np.arange(0, len(ids) - seq_len - 1, stride)[:max_n]
        X = np.stack([ids[s : s + seq_len] for s in starts], axis=0)
        Y = np.stack([ids[s + 1 : s + seq_len + 1] for s in starts], axis=0)
        return torch.from_numpy(X), torch.from_numpy(Y)

    X_tr, Y_tr = build(txt_tr, max_train_seqs)
    X_va, Y_va = build(txt_va, max_val_seqs)
    return X_tr, Y_tr, X_va, Y_va, V


def load_continual_lm_domains(
    seq_len: int = 32,
    max_train_seqs: int = 6_000,
    max_val_seqs: int = 1_200,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    """Dos dominios textuales REALES con vocabulario ASCII compartido (`V = 97`) para Transformer Continual LM (0 replay):
      - Dominio A: prosa inglesa enciclopédica real de WikiText-2.
      - Dominio B: código fuente Python real (biblioteca estándar local de Python).
    """
    import inspect
    wt_dir = DATA_DIR / "wikitext2"
    base = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/"
    p_tr = _download_with_mirrors([base + "train.txt"], wt_dir / "train.txt")
    p_va = _download_with_mirrors([base + "valid.txt"], wt_dir / "valid.txt")

    prose_tr = p_tr.read_text(encoding="utf-8", errors="ignore")[:180_000]
    prose_va = p_va.read_text(encoding="utf-8", errors="ignore")[:45_000]

    # Dominio B: archivos fuente reales de la librería estándar de Python (puros, reproducibles, sin tocar repos ajenos!)
    stdlib_dir = Path(inspect.getfile(urllib)).parent.parent
    py_files = sorted(p for p in stdlib_dir.glob("*.py") if p.is_file() and 4_000 <= p.stat().st_size <= 80_000)
    code_chunks_tr: list[str] = []
    code_chunks_va: list[str] = []
    for idx_f, pf in enumerate(py_files):
        txt = pf.read_text(encoding="utf-8", errors="ignore")
        if idx_f % 5 == 0:
            code_chunks_va.append(txt)
        else:
            code_chunks_tr.append(txt)
        if sum(len(c) for c in code_chunks_tr) >= 200_000 and sum(len(c) for c in code_chunks_va) >= 50_000:
            break
    code_tr = "\n".join(code_chunks_tr)[:180_000]
    code_va = "\n".join(code_chunks_va)[:45_000]

    # Vocabulario ASCII imprimible compartido (32..126 + '\n' + UNK = 97 tokens)
    chars = ["\n"] + [chr(c) for c in range(32, 127)]
    ch2i = {ch: i for i, ch in enumerate(chars)}
    unk_id = len(chars)
    V = len(chars) + 1

    def build(txt: str, max_n: int, stride: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
        ids = np.array([ch2i.get(c, unk_id) for c in txt], dtype=np.int64)
        starts = np.arange(0, max(1, len(ids) - seq_len - 1), stride)[:max_n]
        X = np.stack([ids[s : s + seq_len] for s in starts], axis=0)
        Y = np.stack([ids[s + 1 : s + seq_len + 1] for s in starts], axis=0)
        return torch.from_numpy(X), torch.from_numpy(Y)

    XA_tr, YA_tr = build(prose_tr, max_train_seqs)
    XA_va, YA_va = build(prose_va, max_val_seqs)
    XB_tr, YB_tr = build(code_tr, max_train_seqs)
    XB_va, YB_va = build(code_va, max_val_seqs)
    return (
        {"X_tr": XA_tr, "Y_tr": YA_tr, "X_va": XA_va, "Y_va": YA_va},
        {"X_tr": XB_tr, "Y_tr": YB_tr, "X_va": XB_va, "Y_va": YB_va},
        V,
    )


def load_cifar10() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Carga CIFAR-10 REAL (50.000 entrenamiento / 10.000 test, RGB 3x32x32, 10 clases de objetos)."""
    cdir = DATA_DIR / "cifar10"
    cache_pt = cdir / "cifar10_cached.pt"
    if cache_pt.exists():
        d = torch.load(cache_pt, weights_only=True)
        return d["X_tr"], d["Y_tr"], d["X_te"], d["Y_te"]

    mirrors = [
        "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
        "https://ossci-datasets.s3.amazonaws.com/cifar-10-python.tar.gz",
    ]
    tar_path = _download_with_mirrors(mirrors, cdir / "cifar-10-python.tar.gz")

    xs_tr, ys_tr = [], []
    x_te = None
    y_te = None
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            name = Path(member.name).name
            if name.startswith("data_batch_"):
                f = tf.extractfile(member)
                assert f is not None
                batch = pickle.load(f, encoding="bytes")
                xs_tr.append(batch[b"data"])
                ys_tr.extend(batch[b"labels"])
            elif name == "test_batch":
                f = tf.extractfile(member)
                assert f is not None
                batch = pickle.load(f, encoding="bytes")
                x_te = batch[b"data"]
                y_te = batch[b"labels"]

    assert len(xs_tr) == 5 and x_te is not None and y_te is not None
    arr_tr = np.concatenate(xs_tr, axis=0).reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    arr_te = x_te.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32).reshape(1, 3, 1, 1)
    arr_tr = (arr_tr - mean) / std
    arr_te = (arr_te - mean) / std

    X_tr = torch.from_numpy(arr_tr)
    Y_tr = torch.tensor(ys_tr, dtype=torch.long)
    X_te = torch.from_numpy(arr_te)
    Y_te = torch.tensor(y_te, dtype=torch.long)
    torch.save({"X_tr": X_tr, "Y_tr": Y_tr, "X_te": X_te, "Y_te": Y_te}, cache_pt)
    return X_tr, Y_tr, X_te, Y_te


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
