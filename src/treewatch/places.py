"""Places: groups of neighbouring trees, held out together in the main practice score.

Trees of one genus often stand together, were photographed on the same day and share a
background, so a tree next to a training tree is easier than a tree in a new place. Holding
out whole places measures what the demo has to do: recognise a tree somewhere else.
"""

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

from treewatch.baselines import evaluation_images
from treewatch.geo import distance_metres

# Trees linked by steps of at most this length share a place. Photo GPS in parks is off by
# up to about 60 m, so a smaller radius would split one group of trees at random.
PLACE_RADIUS_METRES = 100


def tree_positions(samples: pd.DataFrame, media: pd.DataFrame) -> pd.DataFrame:
    """Median GPS position of each tree's photos (video only for a tree without a photo)."""
    images = evaluation_images(samples).drop_duplicates(["tree_id", "media_id"])
    unknown = sorted(set(images["media_id"]) - set(media["media_id"]))
    if unknown:
        raise ValueError(f"media missing from the inventory: {unknown}")
    located = images[["tree_id", "media_id"]].merge(
        media[["media_id", "latitude", "longitude"]], on="media_id", validate="many_to_one"
    )
    return located.groupby("tree_id")[["latitude", "longitude"]].median()


def assign_places(positions: pd.DataFrame, radius_metres: float = PLACE_RADIUS_METRES) -> pd.Series:
    """Place number per tree; a tree without a position is a place of its own."""
    latitude = positions["latitude"].to_numpy(dtype=float)
    longitude = positions["longitude"].to_numpy(dtype=float)
    distances = distance_metres(
        latitude[:, None], longitude[:, None], latitude[None, :], longitude[None, :]
    )
    # NaN distances compare as False, which leaves a tree without GPS unlinked.
    with np.errstate(invalid="ignore"):
        _, numbers = connected_components(distances <= radius_metres, directed=False)
    return pd.Series(numbers, index=positions.index, name="place")
