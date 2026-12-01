"""Shared validation and metrics for the CEM and MPPI comparisons."""

import numpy as np


def validate_result(data, pairs, n_eval):
    """Check that outcomes and timings match the ordered evaluation tasks."""
    if len(data['episodes']) != n_eval or len(data['successes']) != n_eval:
        raise ValueError('Incomplete evaluation.')
    for r, ok, row, ep, step in zip(data['episodes'], data['successes'],
                                    pairs.selected_rows, pairs.episodes, pairs.start_steps):
        if (r['selected_row'], r['episode'], r['start_step']) != (int(row), int(ep), int(step)):
            raise ValueError('Evaluation tasks or ordering differ.')
        if bool(r['success']) != bool(ok) or 'mppi_ess' in r:
            raise ValueError('Invalid outcome or timing diagnostics enabled.')
        if not np.isfinite(r['time_seconds']) or r['time_seconds'] < 0:
            raise ValueError('Invalid episode runtime.')


def summary_row(name, data, n_eval):
    """Compute one planner's success and episode timing summary."""
    times = np.asarray([r['time_seconds'] for r in data['episodes']])
    successes = int(sum(data['successes']))
    return {'planner': name, 'n_eval': n_eval, 'successes': successes,
            'success_rate': 100 * successes / n_eval,
            'mean_seconds': float(times.mean()), 'std_seconds': float(times.std(ddof=1)),
            'total_seconds': data['time_seconds']}


def paired_outcomes(cem_ok, mppi_ok):
    """Count outcomes from aligned arrays of per-planner successes."""
    return {'both_success': int(sum(cem_ok & mppi_ok)),
            'cem_only': int(sum(cem_ok & ~mppi_ok)),
            'mppi_only': int(sum(~cem_ok & mppi_ok)),
            'both_fail': int(sum(~cem_ok & ~mppi_ok))}
