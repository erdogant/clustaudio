"""Create the figures of the documentation.

Run this script when the steps or the plots of clustaudio have changed, and build the documentation afterwards:

    python docs/make_figures.py

The figures are written to docs/figs, and are used by the README and the .rst files.
Except for the schematic overview, the figures are plots of clustaudio itself, on the audio files in clustaudio/tests/audio.
"""
import os
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib.patches import FancyBboxPatch

DOCS = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(DOCS, 'figs')
AUDIO = os.path.join(os.path.dirname(DOCS), 'clustaudio', 'tests', 'audio')
sys.path.insert(0, os.path.dirname(DOCS))
from clustaudio import Clustaudio, listdir, visualization  # noqa: E402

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


def cluster_evaluation(pathnames):
    """Plot the cluster evaluations of Cluster_Evaluation.rst, and the clusters of core_functions.rst."""
    np.random.seed(42)
    cl = Clustaudio(method='mfcc', sr=22050)
    cl.fit_transform(pathnames, evaluate='silhouette', cluster='agglomerative')
    _plot_evaluation(cl, 'audio_clusters.png', 'silhouette_tsne_audio.png')
    _plot_silhouette(cl, 'audio_silhouette_detail.png')
    # The plots of clusteval change the default font size
    plt.rcdefaults()
    plt.rcParams['font.size'] = 8
    cl.plot(max_per_cluster=4, figsize=(18, 10))
    _save('cluster_waveforms.png')
    cl.clusteval.dendrogram(figsize=(15, 7), dpi=100)
    _save('dendrogram_audio.png')

    cl.cluster(evaluate='dbindex', cluster='agglomerative')
    _plot_evaluation(cl, 'dbindex_audio.png', 'dbindex_tsne_audio.png')

    cl.cluster(evaluate='silhouette', cluster='dbscan', cluster_space='low')
    _plot_evaluation(cl, 'dbscan_audio.png', 'tsne_dbscan_audio.png')
    _plot_silhouette(cl, 'silhouette_dbscan_audio.png')


def audio_features():
    """Plot the audio representations that the features are derived from."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    for row, name in zip(axes, ['siren_1', 'dog_barking_1']):
        pathname = os.path.join(AUDIO, 'various', name + '.wav')
        visualization.plot_waveform(pathname, title=name + ': waveform', ax=row[0])
        visualization.plot_spectrogram(pathname, title=name + ': mel-spectrogram', ax=row[1])
        visualization.plot_chromagram(pathname, title=name + ': chromagram', ax=row[2])
    fig.tight_layout()
    _save('audio_features.png')


def noisy_speech():
    """Plot the voice segments, separation, and denoising of a radio recording."""
    pathname = os.path.join(AUDIO, 'atc', 'ACCU-0agmXf.wav')
    cl = Clustaudio(method='mfcc', sr=16000)
    with tempfile.TemporaryDirectory() as tempdir:
        segments = cl.extract_voice_segments(pathname, output_dir=tempdir, method='energy')
        visualization.plot_vad_segments(pathname, segments['timestamps'][0], sr=16000)
        _save('voice_segments.png')
        cl.separate_foreground_background(pathname, output_dir=tempdir)
        cl.plot_separation(index=0)
        _save('separation.png')
        cl.denoise(pathname, method='spectral', output_dir=tempdir)
        cl.plot_denoise(index=0)
        _save('denoise.png')


def make_clips(savedir, seconds=0.5, max_clips=10, sr=22050):
    """Cut every example recording in short clips, because the recordings are too few to evaluate clusters."""
    cl = Clustaudio(sr=sr)
    n = int(seconds * sr)
    pathnames = []
    for pathname in sorted(listdir(AUDIO)):
        audio = cl.audioread(pathname)
        clips = [audio[i:i + n] for i in range(0, len(audio) - n + 1, n)]
        # Leave out the silent clips
        clips = [clip for clip in clips if np.sqrt(np.mean(clip**2)) > 0.01][:max_clips]
        name = os.path.splitext(os.path.basename(pathname))[0]
        for i, clip in enumerate(clips):
            pathnames.append(os.path.join(savedir, f'{name}_{i:02d}.wav'))
            sf.write(pathnames[-1], clip, sr)
    return pathnames


def _plot_evaluation(cl, fname_score, fname_scatter):
    cl.clusteval.plot(figsize=(12, 8))
    _save(fname_score)
    cl.clusteval.scatter(cl.results['xycoord'], s=150, figsize=(12, 8), fontsize=20)
    _save(fname_scatter)


def _plot_silhouette(cl, fname):
    cl.clusteval.plot_silhouette(cl.results['xycoord'], dot_size=100)
    _save(fname)


def _save(fname):
    """Save the last figure, and close all figures."""
    plt.savefig(os.path.join(FIGS, fname), dpi=100, bbox_inches='tight', facecolor='white')
    plt.close('all')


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
    plt.rcParams['font.family'] = ['DejaVu Sans']
    audio_features()
    noisy_speech()
    with tempfile.TemporaryDirectory() as clipsdir:
        cluster_evaluation(make_clips(clipsdir))
