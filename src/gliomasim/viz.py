"""Animations and 3-D style renderings of tumour density fields."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


def animate_heatmap(frames, times, grid, path, fps=12, cmap="magma",
                    threshold=0.5):
    """Flat top-down animation of the density field, saved as a GIF."""
    w, h = grid.extent_mm
    extent = [0, w, 0, h]

    fig, ax = plt.subplots(figsize=(5.4, 5))
    im = ax.imshow(frames[0], origin="lower", extent=extent,
                   vmin=0, vmax=1, cmap=cmap, interpolation="bilinear")
    ax.set_xlabel("mm")
    ax.set_ylabel("mm")
    fig.colorbar(im, ax=ax, label="cell density", fraction=0.046)
    title = ax.set_title("")
    contour = {"artist": None}

    def update(i):
        im.set_data(frames[i])
        if contour["artist"] is not None:
            contour["artist"].remove()
        contour["artist"] = ax.contour(
            frames[i], levels=[threshold], colors="cyan",
            linewidths=1.2, origin="lower", extent=extent,
        )
        title.set_text(f"day {times[i]:.0f}")
        return [im]

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path


def animate_surface(frames, times, grid, path, fps=12, cmap="magma",
                    downsample=4, spin=True, figsize=(5.2, 4.4), dpi=80):
    """3-D surface animation: height and colour both show cell density."""
    X, Y = grid.coords_mm()
    s = downsample
    X, Y = X[::s, ::s], Y[::s, ::s]

    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def update(i):
        ax.clear()
        Z = frames[i][::s, ::s]
        ax.plot_surface(
            X, Y, Z, cmap=cmap, vmin=0, vmax=1,
            linewidth=0, antialiased=True, rstride=1, cstride=1,
        )
        ax.contourf(
            X, Y, Z, levels=[0.5, 1.01], zdir="z", offset=0,
            colors=["cyan"], alpha=0.25,
        )
        ax.set_zlim(0, 1.05)
        ax.set_xlabel("mm")
        ax.set_ylabel("mm")
        ax.set_zlabel("density")
        ax.set_title(f"day {times[i]:.0f}")
        if spin:
            ax.view_init(elev=38, azim=-60 + 0.6 * i)
        else:
            ax.view_init(elev=38, azim=-60)

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path
