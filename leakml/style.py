"""One colour palette for every figure and the dashboard (no blue, green, yellow or brown)."""
from matplotlib.colors import LinearSegmentedColormap

PLUM, PURPLE, BERRY, CORAL, PINK, GREY = "#2D1B36", "#6A1B9A", "#C2185B", "#E8505B", "#F06292", "#8E8793"
COLOURS = [BERRY, PURPLE, CORAL, PINK, "#AB47BC", "#B71C1C", PLUM, GREY]
CMAP = LinearSegmentedColormap.from_list("berry", ["#FFF5F8", "#F48FB1", "#C2185B", "#4A148C"])
