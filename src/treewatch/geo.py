"""Distances and bounds for positions inside Vienna."""

import numpy as np

# A flat-Earth approximation is accurate to well under a metre over the
# few hundred metres that matter here, and it vectorises trivially.
METRES_PER_DEGREE_LATITUDE = 110_540
METRES_PER_DEGREE_LONGITUDE_AT_EQUATOR = 111_320
VIENNA_REFERENCE_LATITUDE = 48.2

# Rough bounding box of Vienna, used to reject register points outside the city.
VIENNA_LATITUDE_RANGE = (48.10, 48.33)
VIENNA_LONGITUDE_RANGE = (16.18, 16.58)


def distance_metres(latitude_a, longitude_a, latitude_b, longitude_b):
    """Approximate distance in metres between two positions (scalars or arrays) in Vienna."""
    north_metres = (np.asarray(latitude_b) - np.asarray(latitude_a)) * METRES_PER_DEGREE_LATITUDE
    east_metres = (
        (np.asarray(longitude_b) - np.asarray(longitude_a))
        * METRES_PER_DEGREE_LONGITUDE_AT_EQUATOR
        * np.cos(np.radians(VIENNA_REFERENCE_LATITUDE))
    )
    return np.sqrt(north_metres**2 + east_metres**2)


def is_inside_vienna(latitude, longitude):
    """True where a position lies inside the rough Vienna bounding box."""
    latitude = np.asarray(latitude)
    longitude = np.asarray(longitude)
    return (
        (latitude >= VIENNA_LATITUDE_RANGE[0])
        & (latitude <= VIENNA_LATITUDE_RANGE[1])
        & (longitude >= VIENNA_LONGITUDE_RANGE[0])
        & (longitude <= VIENNA_LONGITUDE_RANGE[1])
    )
