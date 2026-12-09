"""Every method under test, by name."""
from .baselines import bilinear, merge4_up, pixel, pixel_local

METHODS = {
    "merge4_up": merge4_up,
    "pixel": pixel,
    "pixel_local": pixel_local,
    "bilinear": bilinear,
}
