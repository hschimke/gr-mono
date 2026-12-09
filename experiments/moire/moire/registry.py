"""Every method under test, by name."""
from .baselines import bilinear, merge4_up, pixel, pixel_local
from .carrier import carrier_method, ratio_carrier_method
from .dehum import dehum_method
from .diffusion import diffusion_method
from .variational import variational_method
from .hybrid import edge_only_method, hybrid_method
from .selfburst.method import selfburst_method

METHODS = {
    "merge4_up": merge4_up,
    "pixel": pixel,
    "pixel_local": pixel_local,
    "bilinear": bilinear,
    "A_carrier": carrier_method,
    "A_ratio": ratio_carrier_method,
    "D_dehum": dehum_method,
    "B_diffusion": diffusion_method,
    "B_diffusion_D": lambda cfa: diffusion_method(cfa, seed="D"),
    "C_variational": variational_method,
    "H_hybrid": hybrid_method,
    # The hue-edge switch alone, untouched by the disagreement trigger.
    "H_edge_only": edge_only_method,
    "S_selfburst": selfburst_method,
}
