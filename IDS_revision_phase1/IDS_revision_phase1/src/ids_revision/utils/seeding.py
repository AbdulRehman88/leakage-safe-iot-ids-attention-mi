from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class SeedBundle:
    split_seed: int
    model_seed: int
    loader_seed: int
    mi_seed: int
    tree_seed: int


def derive_seed(base_seed: int, *parts: object) -> int:
    payload = "|".join(
        [str(int(base_seed)), *map(str, parts)]
    ).encode("utf-8")

    digest = hashlib.sha256(payload).digest()
    value = int.from_bytes(digest[:8], "big")

    return int(value % (2**31 - 1))


def make_seed_bundle(
    base_seed: int,
    dataset_name: str,
    task_mode: str,
    split_policy: str,
) -> SeedBundle:
    namespace = (
        dataset_name,
        task_mode,
        split_policy,
    )

    return SeedBundle(
        split_seed=int(base_seed),
        model_seed=derive_seed(
            base_seed, *namespace, "model"
        ),
        loader_seed=derive_seed(
            base_seed, *namespace, "loader"
        ),
        mi_seed=derive_seed(
            base_seed, *namespace, "mi"
        ),
        tree_seed=derive_seed(
            base_seed, *namespace, "tree"
        ),
    )


def seed_everything(
    seed: int,
    deterministic: bool = True,
) -> None:
    seed = int(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault(
        "CUBLAS_WORKSPACE_CONFIG",
        ":4096:8",
    )

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = False

        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
    else:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def make_torch_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def seed_dataloader_worker(worker_id: int) -> None:
    del worker_id

    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)