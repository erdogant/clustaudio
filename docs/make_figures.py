"""Create the schematic overview of the documentation.

Run this script when the steps of clustaudio have changed, and build the documentation afterwards:

    python docs/make_figures.py

The figure is written to docs/figs, and is used by the README and the .rst files.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs')
LINE = '#444444'
ARROW = {'arrowstyle': '-|>', 'color': LINE, 'lw': 1.5, 'shrinkA': 0, 'shrinkB': 2}


def schematic_overview():
    """Draw the steps of clustaudio."""
    steps = [('Audio files', 'wav, mp3, flac, ogg\nor arrays'),
             ('Pre-processing', 'resample, mono,\nnormalize, trim'),
             ('Features', 'mfcc, spectral,\nchroma, metadata'),
             ('Clusters', 'optimal number\nof clusters'),
             ('Unique', 'most typical audio\nfile per cluster')]
    results = [('Explore', 'scatter, waveforms,\nspectrograms'),
               ('Find', 'similar audio files'),
               ('Organize', 'one playlist\nper cluster')]

    fig, ax = plt.subplots(figsize=(13, 6.6))
    # Steps of fit_transform()
    for i, (title, text) in enumerate(steps):
        _draw_box(ax, i * 2.6, 2.2, title, text, '#DCE9F7')
        if i > 0: ax.annotate('', xy=(i * 2.6, 2.8), xytext=(i * 2.6 - 0.6, 2.8), arrowprops=ARROW)

    # Side steps above the main line: from the step at the left, to the step at the right
    _draw_box(ax, 1.3, 4.2, 'Clean up', 'optional: denoise,\nseparate, voice', '#FDF1D8', linestyle='--')
    _draw_side_arrows(ax, 1, 1.3, 3.6, linestyle='--')
    _draw_box(ax, 7.8, 4.2, 'Embedding', 't-SNE or PCA,\ncoordinates for plots', '#DCE9F7')
    _draw_side_arrows(ax, 6.2, 7.8, 11.4)

    # One line from the last step to all results
    ax.plot([11.4, 11.4, 3.6], [2.2, 1.75, 1.75], color=LINE, lw=1.5)
    for i, (title, text) in enumerate(results):
        x = 2.6 + i * 2.6
        _draw_box(ax, x, 0, title, text, '#E4F2E1')
        ax.annotate('', xy=(x + 1, 1.2), xytext=(x + 1, 1.75), arrowprops=ARROW)

    ax.set_xlim(-0.1, 12.5)
    ax.set_ylim(-0.1, 5.5)
    ax.axis('off')
    fig.savefig(os.path.join(FIGS, 'schematic_overview.png'), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def _draw_box(ax, x, y, title, text, color, linestyle='-'):
    ax.add_patch(FancyBboxPatch((x, y), 2, 1.2, boxstyle='round,pad=0,rounding_size=0.1', facecolor=color, edgecolor=LINE, linestyle=linestyle))
    ax.text(x + 1, y + 0.92, title, ha='center', va='center', fontsize=13, weight='bold')
    ax.text(x + 1, y + 0.42, text, ha='center', va='center', fontsize=11)


def _draw_side_arrows(ax, x_from, x_box, x_to, linestyle='-'):
    """Connect a box above the main line with the step before (x_from) and the step after (x_to)."""
    arrow = {**ARROW, 'linestyle': linestyle}
    ax.plot([x_from, x_from], [3.4, 4.8], color=LINE, lw=1.5, linestyle=linestyle)
    ax.annotate('', xy=(x_box, 4.8), xytext=(x_from, 4.8), arrowprops=arrow)
    ax.plot([x_box + 2, x_to], [4.8, 4.8], color=LINE, lw=1.5, linestyle=linestyle)
    ax.annotate('', xy=(x_to, 3.4), xytext=(x_to, 4.8), arrowprops=arrow)


if __name__ == '__main__':
    # The same font as in the figures of clusttext, if it is installed
    plt.rcParams['font.family'] = ['Inter', 'DejaVu Sans']
    schematic_overview()
