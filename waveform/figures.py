import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .data import load_waveform, split_indices


COLORS = ('#20649c', '#a44822', '#2c785f')
STYLES = ('-', '--', '-.')


def _panel(figsize=(4.15, 2.22)):
    fig, ax = plt.subplots(figsize=figsize, layout='constrained')
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#9da6ae')
    ax.grid(axis='y', color='#e1e6ea', linewidth=0.7)
    ax.set_axisbelow(True)
    return fig, ax


def profile_figure(results):
    fig, ax = _panel()
    means = results['data']['train_class_means']
    indices = np.arange(1, len(means[0]) + 1)
    for i, (mean, color, style) in enumerate(zip(means, COLORS, STYLES)):
        ax.plot(indices, mean, label=f'Class {i}', color=color, linestyle=style, lw=2)
    ax.set(xlabel='Waveform measurement', ylabel='Mean value', xlim=(1, len(indices)),
           xticks=[1, 5, 9, 13, 17, 21])
    ax.legend(frameon=False, loc='upper left', fontsize=8)
    return fig


def feature_box_figure(features, *, compact=False):
    fig, ax = _panel((4.15, 2.22) if compact else (9, 3.2))
    ax.boxplot(features, manage_ticks=False, patch_artist=True,
               boxprops={'facecolor': '#dce9f2', 'edgecolor': COLORS[0]},
               medianprops={'color': COLORS[1]},
               flierprops={'markersize': 2, 'markeredgecolor': COLORS[0], 'alpha': 0.35})
    n = features.shape[1]
    ax.set(xlabel='Waveform measurement', ylabel='Value', xlim=(0.5, n + 0.5),
           xticks=np.arange(1, n + 1, 4 if compact else 1))
    return fig


def _cv_figure(results, names, metric, summary, ylabel):
    fig, ax = _panel()
    k_values = results['k_values']
    for name, color, style in zip(names, COLORS, STYLES):
        curve = results['curves'][name][metric]
        k = results[summary][name]['k']
        ax.plot(k_values, curve, color=color, linestyle=style, label=name, lw=1.8)
        ax.scatter(k, curve[k_values.index(k)], color=color, s=22, zorder=3)
    ax.set(xlabel='Number of neighbors, k', ylabel=ylabel, xlim=(1, max(k_values)))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc='lower right', frameon=False, fontsize=8)
    return fig


def tuning_figure(results):
    return _cv_figure(results, ['Raw', 'Standardized'], 'accuracy', 'tuning', 'Mean CV accuracy')


def imbalance_figure(results):
    names = ['Standardized', 'Imbalanced', 'Imbalanced + SMOTE']
    fig = _cv_figure(results, names, 'macro_f1', 'imbalance', 'Mean CV macro-F1')
    floor = min(min(results['curves'][name]['macro_f1']) for name in names)
    fig.axes[0].set_ylim(bottom=floor - 0.04)
    return fig


def save_figures(results, output):
    def save(name, figure):
        figure.savefig(output / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
        plt.close(figure)

    for name, draw in [('wave_profiles', profile_figure), ('tuning', tuning_figure),
                       ('imbalance', imbalance_figure)]:
        save(name, draw(results))
    x, y = load_waveform()
    train, _ = split_indices(y, results['seed'])
    save('feature_boxplot', feature_box_figure(x[train], compact=True))
