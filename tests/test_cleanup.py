import numpy as np

from jigstee_krita.engine.cleanup import labels_to_ink_masks


def test_labels_to_ink_masks_vectorized():
    labels = np.array([-1, 0, 1, 0, 1, -1], dtype=np.int16)
    masks = labels_to_ink_masks(labels, ink_count=2, pixel_count=6)
    assert list(masks[0]) == [0, 255, 0, 255, 0, 0]
    assert list(masks[1]) == [0, 0, 255, 0, 255, 0]
