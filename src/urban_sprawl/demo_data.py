import numpy as np


CITY_GROWTH_PROFILES = {
    "Delhi NCR": {"seed": 13, "growth": 5.8, "offset": (-4, 2)},
    "Mumbai": {"seed": 31, "growth": 4.7, "offset": (-5, -3)},
    "Kolkata": {"seed": 37, "growth": 4.4, "offset": (3, -4)},
    "Bengaluru": {"seed": 11, "growth": 6.8, "offset": (0, 4)},
    "Chennai": {"seed": 29, "growth": 4.6, "offset": (5, 0)},
    "Hyderabad": {"seed": 17, "growth": 6.3, "offset": (4, -3)},
    "Pune": {"seed": 19, "growth": 5.4, "offset": (2, 5)},
    "Ahmedabad": {"seed": 23, "growth": 4.9, "offset": (-2, -5)},
    "Surat": {"seed": 41, "growth": 5.1, "offset": (1, -6)},
    "Jaipur": {"seed": 43, "growth": 4.8, "offset": (-3, 4)},
    "Lucknow": {"seed": 47, "growth": 4.5, "offset": (4, 3)},
    "Kochi": {"seed": 53, "growth": 3.9, "offset": (-2, -2)},
}


def create_mock_temporal_stack(
    time_steps: int = 5,
    size: int = 128,
    seed: int = 7,
    city_name: str = "Bengaluru",
) -> np.ndarray:
    """Create satellite-like RGB-NIR image stack with gradual built-up expansion."""
    profile = CITY_GROWTH_PROFILES.get(city_name, {"seed": seed, "growth": 5.5, "offset": (0, 0)})
    rng = np.random.default_rng(profile["seed"])
    stack = []
    offset_y, offset_x = profile["offset"]
    center = np.array([size // 2 + offset_y, size // 2 + offset_x])

    yy, xx = np.mgrid[0:size, 0:size]
    distance = np.sqrt((yy - center[0]) ** 2 + (xx - center[1]) ** 2)

    for step in range(time_steps):
        image = rng.normal(0.2, 0.04, size=(size, size, 4)).clip(0, 1)

        vegetation = distance > (23 + step * 3.5)
        water = (xx - size * 0.25) ** 2 / 90 + (yy - size * 0.72) ** 2 / 450 < 1
        radial_urban = distance < (18 + step * profile["growth"])
        corridor = np.abs((yy - center[0]) - 0.45 * (xx - center[1])) < (3 + step * 0.9)
        corridor &= distance < (28 + step * profile["growth"] * 1.3)
        urban = np.logical_or(radial_urban, corridor)
        barren = ~(vegetation | water | urban)

        image[vegetation] = np.array([0.12, 0.45, 0.16, 0.72]) + rng.normal(0, 0.03, (vegetation.sum(), 4))
        image[water] = np.array([0.04, 0.12, 0.52, 0.08]) + rng.normal(0, 0.02, (water.sum(), 4))
        image[urban] = np.array([0.62, 0.60, 0.58, 0.28]) + rng.normal(0, 0.04, (urban.sum(), 4))
        image[barren] = np.array([0.50, 0.42, 0.30, 0.24]) + rng.normal(0, 0.03, (barren.sum(), 4))
        stack.append(image.clip(0, 1))

    return np.stack(stack)
