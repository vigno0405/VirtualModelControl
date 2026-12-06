"""Figures and animations: the lab style, drawing robots and virtual elements, saving."""

from .animation import animate
from .draw import (
    draw_damper,
    draw_force,
    draw_frame,
    draw_goal,
    draw_point,
    draw_robot,
    draw_spring,
    label_axes,
    project,
    skeleton,
)
from .grasp import draw_taxonomy, grasp_scene, taxonomy_layout
from .style import PALETTE, rc, save, style, use_style

__all__ = [
    "PALETTE",
    "animate",
    "draw_damper",
    "draw_force",
    "draw_frame",
    "draw_goal",
    "draw_point",
    "draw_robot",
    "draw_spring",
    "draw_taxonomy",
    "grasp_scene",
    "label_axes",
    "project",
    "rc",
    "save",
    "skeleton",
    "style",
    "taxonomy_layout",
    "use_style",
]
