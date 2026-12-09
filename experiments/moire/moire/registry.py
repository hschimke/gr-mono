"""Every method under test, by name."""
from .baselines import bilinear, merge4_up, pixel, pixel_local
from .carrier import carrier_method, ratio_carrier_method
from .dehum import dehum_method

METHODS = {
    "merge4_up": merge4_up,
    "pixel": pixel,
    "pixel_local": pixel_local,
    "bilinear": bilinear,
    "A_carrier": carrier_method,
    "A_ratio": ratio_carrier_method,
    "D_dehum": dehum_method,
}
