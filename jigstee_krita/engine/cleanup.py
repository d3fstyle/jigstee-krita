"""Uncertain-pixel majority cleanup and label→mask conversion."""

from __future__ import annotations

import numpy as np


def majority_clean_uncertain(
    labels: np.ndarray,
    uncertain: np.ndarray,
    width: int,
    height: int,
) -> None:
    next_labels = labels.copy()
    for y in range(height):
        for x in range(width):
            p = y * width + x
            if uncertain[p] == 0:
                continue

            counts: dict[int, int] = {}
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx, ny = x + dx, y + dy
                    if nx < 0 or ny < 0 or nx >= width or ny >= height:
                        continue
                    lab = int(labels[ny * width + nx])
                    if lab < 0:
                        continue
                    counts[lab] = counts.get(lab, 0) + 1

            if not counts:
                continue

            best_lab = int(labels[p])
            best_count = -1
            for lab, count in counts.items():
                if count > best_count or (count == best_count and lab < best_lab):
                    best_count = count
                    best_lab = lab
            next_labels[p] = best_lab

    labels[:] = next_labels


def labels_to_ink_masks(labels: np.ndarray, ink_count: int, pixel_count: int) -> list[np.ndarray]:
    labels_flat = np.asarray(labels).reshape(-1)
    masks = [np.zeros(pixel_count, dtype=np.uint8) for _ in range(ink_count)]
    for ink in range(ink_count):
        masks[ink][labels_flat == ink] = 255
    return masks
