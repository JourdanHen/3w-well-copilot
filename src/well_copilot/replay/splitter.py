"""Camada 1B — Particionador Anti-Leakage Agrupado por Poço e Estratégia Sim-to-Real.

Regras inegociáveis:
1. Nenhum arquivo (`instance_id`) se repete entre `train`, `val` e `test`.
2. Nenhum par `(well_id, event_class)` se repete entre `train`, `val` e `test` (evita vazamento
   temporal intra-poço entre episódios do mesmo poço na mesma condição operacional).
3. Instâncias `drawn` são excluídas por padrão (e, se habilitadas, entram apenas em `train`).
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from well_copilot.replay.loader import InstanceMetadata


@dataclass(frozen=True)
class DatasetSplit:
    train: list[InstanceMetadata]
    val: list[InstanceMetadata]
    test: list[InstanceMetadata]

    @property
    def train_real_only(self) -> list[InstanceMetadata]:
        return [m for m in self.train if m.source == "real"]

    @property
    def val_real_only(self) -> list[InstanceMetadata]:
        return [m for m in self.val if m.source == "real"]

    @property
    def test_real_only(self) -> list[InstanceMetadata]:
        return [m for m in self.test if m.source == "real"]

    @property
    def test_simulated_only(self) -> list[InstanceMetadata]:
        return [m for m in self.test if m.source == "simulated"]

    def summary(self) -> dict[str, Any]:
        def _stats(items: Sequence[InstanceMetadata]) -> dict[str, Any]:
            by_cls: dict[int, dict[str, int]] = defaultdict(lambda: {"real": 0, "simulated": 0, "drawn": 0, "total": 0})
            for m in items:
                by_cls[m.event_class][m.source] += 1
                by_cls[m.event_class]["total"] += 1
            return {
                "total_instances": len(items),
                "real_instances": sum(1 for m in items if m.source == "real"),
                "simulated_instances": sum(1 for m in items if m.source == "simulated"),
                "by_class": dict(sorted(by_cls.items())),
            }

        return {
            "train": _stats(self.train),
            "val": _stats(self.val),
            "test": _stats(self.test),
        }


def validate_no_leakage(split: DatasetSplit) -> None:
    """Auditoria executável: falha imediatamente se houver qualquer interseção de instância ou poço-evento."""
    buckets = {"train": split.train, "val": split.val, "test": split.test}
    names = list(buckets.keys())

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ids_a = {m.instance_id for m in buckets[a]}
            ids_b = {m.instance_id for m in buckets[b]}
            overlap_ids = ids_a & ids_b
            if overlap_ids:
                raise AssertionError(f"Vazamento de instance_id entre {a} e {b}: {sorted(overlap_ids)[:5]}")

            wells_a = {(m.well_id, m.event_class) for m in buckets[a]}
            wells_b = {(m.well_id, m.event_class) for m in buckets[b]}
            overlap_wells = wells_a & wells_b
            if overlap_wells:
                raise AssertionError(f"Vazamento de (well_id, event_class) entre {a} e {b}: {sorted(overlap_wells)[:5]}")


def _split_real_well_groups(
    real_items: list[InstanceMetadata],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    rng: random.Random,
) -> tuple[list[InstanceMetadata], list[InstanceMetadata], list[InstanceMetadata]]:
    if not real_items:
        return [], [], []

    by_well: dict[str, list[InstanceMetadata]] = defaultdict(list)
    for item in real_items:
        by_well[item.well_id].append(item)

    well_ids = sorted(by_well.keys())
    rng.shuffle(well_ids)
    # Ordena do maior grupo para o menor, usando o shuffle acima como desempate determinístico
    groups = sorted((by_well[w] for w in well_ids), key=len, reverse=True)

    n_groups = len(groups)
    if n_groups == 1:
        return list(groups[0]), [], []
    if n_groups == 2:
        # Mantém o poço majoritário no treino e garante 1 poço real inédito no teste final
        return list(groups[0]), [], list(groups[1])

    total_files = len(real_items)
    targets = {
        "train": total_files * train_ratio,
        "val": total_files * val_ratio,
        "test": total_files * test_ratio,
    }
    assigned: dict[str, list[InstanceMetadata]] = {"train": [], "val": [], "test": []}

    for idx, grp in enumerate(groups):
        remaining_after = n_groups - idx - 1
        empty_holdouts = [b for b in ("test", "val") if len(assigned[b]) == 0]
        if idx == 0:
            chosen = "train"
        elif empty_holdouts and remaining_after < len(empty_holdouts):
            # Garante que test e val recebam ao menos 1 poço real distinto quando n_groups >= 3
            chosen = empty_holdouts[0]
        else:
            chosen = max(
                ("train", "test", "val"),
                key=lambda b: (targets[b] - len(assigned[b]), 1 if len(assigned[b]) == 0 else 0),
            )
        assigned[chosen].extend(grp)

    return assigned["train"], assigned["val"], assigned["test"]


def _split_independent_simulated(
    sim_items: list[InstanceMetadata],
    val_ratio: float,
    test_ratio: float,
    rng: random.Random,
) -> tuple[list[InstanceMetadata], list[InstanceMetadata], list[InstanceMetadata]]:
    if not sim_items:
        return [], [], []

    shuffled = sorted(sim_items, key=lambda m: m.instance_id)
    rng.shuffle(shuffled)
    n = len(shuffled)
    if n == 1:
        return shuffled, [], []
    if n == 2:
        return [shuffled[0]], [], [shuffled[1]]

    n_test = max(1, round(n * test_ratio))
    n_val = max(1, round(n * val_ratio))
    if n_test + n_val >= n:
        n_test = 1
        n_val = 1

    test_part = shuffled[:n_test]
    val_part = shuffled[n_test : n_test + n_val]
    train_part = shuffled[n_test + n_val :]
    return train_part, val_part, test_part


def split_instances(
    instances: Sequence[InstanceMetadata],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    include_drawn: bool = False,
    seed: int = 42,
) -> DatasetSplit:
    """Gera split estratificado por classe e estritamente disjunto por `(well_id, event_class)`."""
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError("As proporções train_ratio + val_ratio + test_ratio devem somar 1.0.")

    by_class: dict[int, list[InstanceMetadata]] = defaultdict(list)
    for meta in instances:
        if meta.source == "drawn" and not include_drawn:
            continue
        by_class[meta.event_class].append(meta)

    train_all: list[InstanceMetadata] = []
    val_all: list[InstanceMetadata] = []
    test_all: list[InstanceMetadata] = []

    for cls_code in sorted(by_class.keys()):
        cls_items = by_class[cls_code]
        rng = random.Random(seed + cls_code * 1009)

        real_items = [m for m in cls_items if m.source == "real"]
        sim_items = [m for m in cls_items if m.source == "simulated"]
        drawn_items = [m for m in cls_items if m.source == "drawn"]

        tr_r, va_r, te_r = _split_real_well_groups(real_items, train_ratio, val_ratio, test_ratio, rng)
        tr_s, va_s, te_s = _split_independent_simulated(sim_items, val_ratio, test_ratio, rng)

        # Drawn, quando habilitado explicitamente, entra apenas no treino
        train_all.extend(tr_r + tr_s + drawn_items)
        val_all.extend(va_r + va_s)
        test_all.extend(te_r + te_s)

    split = DatasetSplit(
        train=sorted(train_all, key=lambda m: m.instance_id),
        val=sorted(val_all, key=lambda m: m.instance_id),
        test=sorted(test_all, key=lambda m: m.instance_id),
    )
    validate_no_leakage(split)
    return split
