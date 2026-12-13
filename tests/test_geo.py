import numpy as np
import pytest

from treewatch.geo import METRES_PER_DEGREE_LATITUDE, distance_metres, is_inside_vienna


def test_distance_along_a_meridian_uses_the_latitude_factor():
    assert distance_metres(48.2, 16.37, 48.201, 16.37) == pytest.approx(
        METRES_PER_DEGREE_LATITUDE / 1000
    )


def test_distance_is_symmetric_and_vectorised():
    latitudes = np.array([48.2, 48.21])
    forward = distance_metres(latitudes, 16.37, 48.205, 16.38)
    backward = distance_metres(48.205, 16.38, latitudes, 16.37)
    np.testing.assert_allclose(forward, backward)


def test_one_thousandth_degree_of_longitude_is_about_74_metres_in_vienna():
    assert distance_metres(48.2, 16.37, 48.2, 16.371) == pytest.approx(74.2, abs=0.1)


def test_bounding_box():
    assert is_inside_vienna(48.2, 16.37)
    assert not is_inside_vienna(47.0, 16.37)
    assert not is_inside_vienna(48.2, 15.0)
