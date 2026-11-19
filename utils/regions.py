"""
Connected-object analysis of 2D label masks.
"""
from typing import Dict, List, Tuple

import numpy as np
from skimage.measure import label, regionprops


def regions_from_mask(mask: np.ndarray, categories: Dict[int, List],
                      unknown_color: Tuple[int, int, int] = (128, 128, 128)):
    """Connected objects of a 2D label mask, including unknown categories (drawn grey).

    Returns (labels, regions, names_colors, category_ids); `labels` is the
    connected-component image the regions came from.
    """
    mask = mask.astype(int)
    labels = label(mask)
    regions = regionprops(labels)
    label_to_cat = np.zeros(len(regions) + 1, dtype=np.int64)
    label_to_cat[labels.ravel()] = mask.ravel()  # all pixels of a component share one value
    names_colors, cats = [], []
    for region in regions:
        cat_id = int(label_to_cat[region.label])
        cats.append(cat_id)
        if cat_id in categories:
            names_colors.append(tuple(categories[cat_id]))
        else:
            names_colors.append((f"Unknown_{cat_id}", unknown_color))
    return labels, regions, names_colors, cats
