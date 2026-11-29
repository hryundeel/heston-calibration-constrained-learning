"""The fixed grid read by the MLP and the CNN.

The grid has N_MONEYNESS log-moneyness values by N_MATURITY maturities and four channels.
Turning quotes into a grid (interpolation and missing-value flags) belongs to the data
pipeline; this module only fixes the layout every architecture relies on.
"""

N_MONEYNESS = 11
N_MATURITY = 8

# Channel order of a grid tensor of shape (B, 4, N_MONEYNESS, N_MATURITY).
GRID_CHANNELS = ("iv", "missing", "k", "T")
