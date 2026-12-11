"""Plots and paired summaries for the Waveform extension notebook."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from waveform.data import load_waveform, split_indices

from .study import QUERY_LEVELS, template_geometry


INK = '#181818'
MID = '#555555'
RULE = '#b9b9b9'
BAR = '#626262'
STYLE = {
    'font.family': ['Liberation Sans', 'DejaVu Sans'],
    'font.size': 6.7,
    'text.color': INK,
    'axes.labelcolor': INK,
    'xtick.color': INK,
    'ytick.color': INK,
    'axes.linewidth': .48,
    'axes.labelpad': 3,
    'pdf.fonttype': 42,
}


def _panel(ax, label, title):
    ax.text(-.015, 1.075, label, transform=ax.transAxes,
            fontsize=7.8, fontweight='bold', ha='left', va='baseline')
    ax.text(.068, 1.075, title, transform=ax.transAxes, ha='left', va='baseline')
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set(color=INK, linewidth=.48)
    ax.tick_params(direction='out', length=2.5, width=.48, color=INK, pad=2.3)


def waveform_example(split_seed):
    """Return the lower-median training wave by squared residual energy."""
    x, y = load_waveform()
    train, _ = split_indices(y, split_seed)
    templates, basis = template_geometry()
    signal = basis[:, :2]
    observed = x[train]
    fitted = templates[0] + ((observed - templates[0]) @ signal) @ signal.T
    residual = observed - fitted
    energy = np.einsum('ij,ij->i', residual, residual)
    i = np.argsort(energy, kind='stable')[(len(train) - 1) // 2]
    return int(train[i]) + 1, int(y[train[i]]), observed[i], fitted[i], residual[i]


@plt.rc_context(STYLE)
def waveform_figure(metrics):
    """Decompose one archived waveform in its original measurement coordinates."""
    _, _, observed, signal, residual = waveform_example(metrics['split_seed'])
    index = np.arange(1, len(observed) + 1)
    lower = min(a.min() for a in (observed, signal, residual))
    upper = max(a.max() for a in (observed, signal, residual))
    margin = .08 * (upper - lower)
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.74), sharex=True, sharey=True)
    fig.subplots_adjust(left=.068, right=.987, top=.845, bottom=.265, wspace=.37)
    titles = ('Observed wave', 'Template-plane component', 'Orthogonal residual')
    for ax, letter, title, wave in zip(axes, 'abc', titles, (observed, signal, residual)):
        _panel(ax, letter, title)
        ax.set(xlim=(.5, 21.5), ylim=(lower - margin, upper + margin),
               xticks=[1, 5, 9, 13, 17, 21])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.axhline(0, color=RULE, lw=.46, zorder=1)
        ax.plot(index, wave, color=INK, lw=.86, marker='o', ms=1.75,
                markeredgewidth=0, zorder=3)
    axes[0].set_ylabel('Amplitude')
    for ax in axes[1:]:
        ax.tick_params(axis='y', left=False)
        ax.spines['left'].set_visible(False)
    fig.supxlabel('Waveform measurement', fontsize=6.7, y=.064)
    for left, right, symbol in zip(axes[:-1], axes[1:], ('=', '+')):
        left_box, right_box = left.get_position(), right.get_position()
        fig.text((left_box.x1 + right_box.x0) / 2, (left_box.y0 + left_box.y1) / 2,
                 symbol, color=MID, fontsize=6.9, ha='center', va='center')
    return fig


def query_deltas(details, level):
    """Return the path-by-query differences in full distance evaluations."""
    search = details['search'][str(level)]
    return np.asarray(search['rotated'], dtype=int) - np.asarray(search['aligned'], dtype=int)


def query_shares(details, level):
    deltas = query_deltas(details, level)
    totals = deltas.sum(axis=0)
    change = 100 * totals / (len(deltas) * details['train'])
    counts = [int(np.count_nonzero(mask)) for mask in (totals < 0, totals == 0, totals > 0)]
    return change, counts


@plt.rc_context(STYLE)
def search_figure(details):
    """Plot paired work differences after averaging the paths for each query."""
    observations = [query_shares(details, level) for level in QUERY_LEVELS]
    bound = max(40, 20 * np.ceil(max(np.abs(change).max() for change, _ in observations) / 20))
    edges = np.arange(-bound, bound + 5, 5)
    distributions = [np.histogram(change[change != 0], edges)[0] for change, _ in observations]
    ymax = max(counts.max() for counts in distributions)
    fig = plt.figure(figsize=(6.75, 2.89))
    grid = fig.add_gridspec(2, 2, left=.092, right=.981, bottom=.178, top=.88,
                           width_ratios=(4.4, 1), hspace=.65, wspace=.18)
    first = None
    for i, (level, (change, counts), frequencies) in enumerate(
        zip(QUERY_LEVELS, observations, distributions)
    ):
        ax = fig.add_subplot(grid[i, 0], sharex=first, sharey=first)
        if first is None:
            first = ax
        note = fig.add_subplot(grid[i, 1])
        note.axis('off')
        _panel(ax, 'ab'[i], f'{level} residual coordinates')
        ax.set(xlim=(-bound, bound), ylim=(0, ymax * 1.10),
               xticks=np.arange(-bound, bound + 1, 20))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        ax.tick_params(labelbottom=i == len(QUERY_LEVELS) - 1)
        ax.bar(edges[:-1], frequencies, width=np.diff(edges), align='edge',
               color=BAR, edgecolor='white', linewidth=.40, zorder=2)
        ax.axvline(0, color=INK, lw=.58, zorder=3)
        for j, (name, count) in enumerate(zip(('Fewer', 'Same', 'More'), counts)):
            y = .83 - .20 * j
            note.text(.04, y, name, va='center', transform=note.transAxes)
            note.text(.98, y, f'{count:,}', ha='right', va='center', transform=note.transAxes)
        note.plot([.04, .98], [.29, .29], color=RULE, lw=.48, transform=note.transAxes)
        note.text(.04, .13, 'Mean', va='center', transform=note.transAxes)
        note.text(.98, .13, f'{change.mean():+.1f} pp', ha='right', va='center',
                  transform=note.transAxes)
    ax.set_xlabel('Change in training distances evaluated (percentage points)')
    fig.supylabel('Held-out queries', x=.027, fontsize=6.7)
    return fig


def classification_outcomes(details):
    truth = np.asarray(details['truth'])
    plane, full = (np.asarray(details['endpoints'][k]) for k in ('0', '19'))
    initial, final = plane == truth, full == truth
    transitions = np.array([[np.count_nonzero(rows & cols) for cols in (final, ~final)]
                            for rows in (initial, ~initial)])
    return truth, plane, full, transitions


@plt.rc_context(STYLE)
def classification_figure(details):
    """Plot paired correctness transitions and endpoint recall for each class."""
    truth, plane, full, transitions = classification_outcomes(details)
    labels = np.unique(truth)
    recall = np.array([[100 * np.mean(pred[truth == c] == c) for c in labels]
                       for pred in (plane, full)])
    fig, (counts, per_class) = plt.subplots(1, 2, figsize=(6.75, 2.12),
                                           gridspec_kw={'width_ratios': (1.11, 1)})
    fig.subplots_adjust(left=.028, right=.984, top=.84, bottom=.23, wspace=.31)
    _panel(counts, 'a', 'Paired prediction outcomes')
    counts.set(xlim=(-1.15, 2.06), ylim=(2.08, -.89))
    counts.axis('off')
    counts.text(1, -.65, 'All 19 residual coordinates', ha='center', va='center')
    counts.text(-.06, -.25, 'Template plane', ha='right', va='center')
    for j, label in enumerate(('Correct', 'Wrong')):
        counts.text(j + .5, -.25, label, ha='center', va='center')
        counts.text(-.09, j + .5, label, ha='right', va='center')
    counts.hlines([0, 1], 0, 2, color=[INK, RULE], lw=[.50, .40])
    for (i, j), n in np.ndenumerate(transitions):
        counts.text(j + .5, i + .5, f'{n:,}', ha='center', va='center')

    _panel(per_class, 'b', 'Recall by class')
    rows = np.arange(len(labels))
    per_class.set(yticks=rows, yticklabels=[f'Class {c}' for c in labels],
                  ylim=(len(rows) - .55, -1.05), xlabel='Held-out recall (%)')
    per_class.set_xlim(max(0, recall.min() - 3.9), min(100, recall.max() + 4.0))
    per_class.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    per_class.hlines(rows, *recall, color=MID, lw=.63, zorder=2)
    per_class.scatter(recall[0], rows, color=INK, s=12, lw=.55, label='Template plane', zorder=3)
    per_class.scatter(recall[1], rows, facecolor='white', edgecolor=INK, lw=.66,
                      marker='D', s=15, label='All residuals', zorder=3)
    per_class.legend(loc='upper right', frameon=False, ncols=2, fontsize=6.5,
                     handletextpad=.2, borderaxespad=.0, columnspacing=.58)
    return fig
