"""Analysis of the study: tables, figures and SUMMARY.md.

Reads ``<results>/level4/scores/<model>__<task>__s<seed>[__ckpt<pct>]/`` (written by ``scripts/eval_task.py``)
and ``<results>/level4/bench/bench__<model>__<task>__s<seed>.csv.gz`` (``scripts/zeroshot_bench.py``) and writes
to ``<results>/level4/analysis/``:

* ``curves.csv``        own-task score by model, task, seed, checkpoint, form and factor, with a 95% bootstrap
                        interval over items, macro-F1 (multiple choice) and the indicators of degenerate
                        outputs (generation: mean length, share ended, repeated bigrams);
* ``curves_seeds.csv``  mean, standard deviation and range of the own-task score over seeds;
* ``cross.csv``         score of each adapter on the other tasks and its change from the base model, with a
                        paired bootstrap interval;
* ``bench.csv``         accuracy on the general benchmarks by factor and its change from the base model;
* ``frontier.csv``      per adapter, form and factor of the reduced grid: own-task gain over the base model
                        and general cost (mean relative change over the other tasks, and over the benchmarks);
* ``kl.csv``            mean KL per token to the base model and mean negative log-likelihood per token of the
                        reference answers;
* ``equal_divergence.csv``  for each weight-space factor, the logit-space factor with the same KL (linear
                        interpolation on the grid) and the paired difference in own-task score there;
* ``attenuation.csv``   share of the own-task gain kept below factor 1;
* ``amplification.csv`` change of the own-task score from factor 1 at every factor above 1, with a paired
                        bootstrap interval, and the best factor of each form;
* ``truncated.csv``     own-task score of the adapters saved at 10%, 20% and 40% of the training steps across
                        factors, against the fully trained adapter at factor 1;
* ``plausibility.csv``  logit-space amplification with the plausibility constraint
                        (``scripts/eval_plausibility.py``): change of the own-task score from factor 1 and from
                        the unconstrained point of the same factor, with paired bootstrap intervals;
* ``gsm8k_errors.csv``  GSM8K answers that are correct at factor 1 and wrong at another factor, split into answers
                        that did not end within the token budget, answers that ended with an equation that does
                        not hold and answers that ended with consistent equations, with the score that would
                        result if every answer cut by the budget were correct;
* ``kl_sensitivity.csv``  for each weight-space factor, the 95% bootstrap interval of the matched logit-space
                        factor over the items on which the divergence is measured, and the paired difference in
                        own-task score at the two ends of that interval;
* ``subset_curves.csv``, ``subset_amplification.csv``, ``subset_equal_divergence.csv``  variation of the own-task
                        score, of the change from factor 1 above it, and of the difference between the forms at
                        equal divergence over random splits of the test items into two disjoint halves;
* ``divergence_contexts.csv``  the matched logit-space factor and the difference between the forms when the
                        divergence is measured in another context (generated answers, unrelated text) or with
                        another measure (reverse KL, Jensen-Shannon), from ``scripts/divergence_contexts.py``;
* ``loss_curves.csv``   validation loss, and training loss where it was recorded, of every fully trained adapter
                        along the optimizer steps (from ``train_log.json``), with the steps of the checkpoints,
                        for the adapters of the main run and for those trained again to save earlier checkpoints
                        (``adapters_rerun``);
* ``test_sets.csv``     own-task scores on the test items outside the test set of the study and on independent
                        samples (``scores_sets``), against those on the test set of the study;
* ``bench_blocks.csv``  accuracy on the general benchmarks by blocks of 500 documents (``bench_1000``);
* ``latency.csv``       latency and peak memory by GPU, batch size, context and output length (``latency``);
* ``rerun.csv``         own-task score at factor 1 of the adapters trained again against those of the main run;
* ``throughput.csv``    median decoding throughput per configuration and batch size (``scripts/throughput.py``),
                        with its ratio to the adapter as trained;
* ``fig_task_curves__<model>.pdf``, ``fig_task_frontier__<model>.pdf``, ``fig_task_truncated.pdf``;
* ``SUMMARY.md``        the main numbers in sentences.

Answers regenerated with a larger token budget (``<score file>__ext.csv``, written by
``scripts/extend_cut_outputs.py``) replace the rows they correspond to.

Every analysis that lacks its inputs is skipped with a message, so the script can run after any stage.

Usage: python scripts/analysis/summarize.py [--results DIR]
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, ROOT)
from dynalora import tasks as T  # noqa: E402
from dynalora.paths import add_results_arg, check_root  # noqa: E402

B = 2000
NAME = re.compile(r'^(?P<model>.+?)__(?P<task>[a-z0-9]+)__s(?P<seed>\d+)(?:__ckpt(?P<ckpt>\d+))?$')
TASK_LABEL = {'pubmedqa': 'PubMedQA (accuracy)', 'yelp5': 'Yelp stars (accuracy)',
              'gsm8k': 'GSM8K (exact match)', 'samsum': 'SAMSum (ROUGE-L)'}
FORMS = {'logit': ('#2a78d6', '-', 'o', 'Logit space'), 'weight': ('#eb6834', '--', 's', 'Weight space')}


def ci(x, rng):
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _with_ext(path):
    """A score file with the rows regenerated by ``scripts/extend_cut_outputs.py`` (``<name>__ext.csv``) in place
    of the rows they replace (same factor and item; the latest budget wins)."""
    dt = {'gold': str, 'pred': str, 'item': str}
    df = pd.read_csv(path, dtype=dt)
    ext = path.replace('.csv', '__ext.csv')
    if not os.path.exists(ext):
        return df
    e = pd.read_csv(ext, dtype=dt).sort_values('budget').drop_duplicates(['factor', 'item'], keep='last')
    e['form'] = df['form'].iloc[0]
    keys = set(zip(e.factor, e.item))
    keep = df[[k not in keys for k in zip(df.factor, df.item)]]
    return pd.concat([keep, e.drop(columns=['budget'])], ignore_index=True)


def load(scores):
    """Return the score tables indexed by (model, task, seed, ckpt), each entry holding the frames 'own', 'cross',
    'kl' and 'div'; ckpt equals 100 for the fully trained adapter."""
    out = {}
    for d in sorted(glob.glob(os.path.join(scores, '*'))):
        m = NAME.match(os.path.basename(d))
        if not m or not os.path.isdir(d):
            continue
        key = (m['model'], m['task'], int(m['seed']), int(m['ckpt'] or 100))
        rec = {}
        for kind, pat in (('own', 'own__*.csv'), ('cross', 'cross_*__*.csv'), ('kl', 'kl__*.csv'),
                          ('div', 'div__*.csv')):
            fs = [f for f in glob.glob(os.path.join(d, pat)) if not f.endswith('__ext.csv')]
            if fs:
                rec[kind] = pd.concat([_with_ext(f) for f in fs], ignore_index=True)
        if rec:
            out[key] = rec
    return out


def _wide(df):
    """Return the matrix of scores of one scaling form, with items in rows and factors in columns."""
    return df.pivot_table(index='item', columns='factor', values='score', aggfunc='first')


def curves(data, rng):
    rows = []
    for (model, task, seed, ckpt), rec in data.items():
        if 'own' not in rec:
            continue
        for (form, lam), g in rec['own'].groupby(['form', 'factor']):
            m, lo, hi = ci(g.score, rng)
            r = dict(model=model, task=task, seed=seed, ckpt=ckpt, form=form, factor=lam, n=len(g), score=m,
                     ci_lo=lo, ci_hi=hi)
            if T.spec(task)['kind'] == 'choice':
                r['macro_f1'] = T.macro_f1(list(g.gold), list(g.pred), T.spec(task)['options'])
            else:
                r.update(n_tokens=g.n_tokens.mean(), ended=g.ended.astype(float).mean(), rep2=g.rep2.mean())
            rows.append(r)
    return pd.DataFrame(rows)


def cross(data, rng):
    rows = []
    for (model, task, seed, ckpt), rec in data.items():
        if 'cross' not in rec or ckpt != 100:
            continue
        for (etask, form), g in rec['cross'].groupby(['task', 'form']):
            w = _wide(g)
            if 0.0 not in w:
                continue
            for lam in w.columns:
                d = (w[lam] - w[0.0]).dropna()
                m, lo, hi = ci(d, rng)
                rows.append(dict(model=model, task=task, seed=seed, eval_task=etask, form=form, factor=lam,
                                 score=w[lam].mean(), base=w[0.0].mean(), delta=m, delta_lo=lo, delta_hi=hi,
                                 rel_change=100 * (w[lam].mean() / w[0.0].mean() - 1) if w[0.0].mean() else np.nan))
    return pd.DataFrame(rows)


def bench(bench_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(bench_dir, 'bench__*.csv.gz'))):
        df = pd.read_csv(f)
        m = NAME.match(f'{df.model.iloc[0]}__{df.config.iloc[0]}')
        if not m:
            continue
        acc = df.groupby(['method', 'lambda', 'task'])['acc'].mean().reset_index()
        base = acc[(acc.method == 'logit') & (acc['lambda'] == 0)].set_index('task')['acc']
        for (meth, lam), g in acc.groupby(['method', 'lambda']):
            g = g.set_index('task')['acc']
            rows.append(dict(model=m['model'], task=m['task'], seed=int(m['seed']), form=meth, factor=lam,
                             acc=100 * g.mean(), base=100 * base.mean(),
                             rel_change=100 * float((g / base.reindex(g.index) - 1).mean())))
    return pd.DataFrame(rows)


def frontier(cv, cr, be):
    rows = []
    if cv.empty or cr.empty:
        return pd.DataFrame(rows)
    full = cv[cv.ckpt == 100]
    for (model, task, seed, form), g in cr.groupby(['model', 'task', 'seed', 'form']):
        own = full[(full.model == model) & (full.task == task) & (full.seed == seed) & (full.form == form)]
        own = own.set_index('factor')['score']
        if 0.0 not in own:
            continue
        for lam, h in g.groupby('factor'):
            if lam not in own:
                continue
            r = dict(model=model, task=task, seed=seed, form=form, factor=lam, own=own[lam], own_gain=own[lam] - own[0.0],
                     cross_rel_change=h.rel_change.mean(), n_cross=len(h))
            if not be.empty:
                b = be[(be.model == model) & (be.task == task) & (be.seed == seed) & (be.form == form) & (be.factor == lam)]
                if len(b):
                    r['bench_rel_change'] = float(b.rel_change.iloc[0])
            rows.append(r)
    return pd.DataFrame(rows)


def kl_table(data):
    rows = []
    for (model, task, seed, ckpt), rec in data.items():
        if 'kl' not in rec:
            continue
        for (form, lam), g in rec['kl'].groupby(['form', 'factor']):
            rows.append(dict(model=model, task=task, seed=seed, ckpt=ckpt, form=form, factor=lam, items=len(g),
                             kl_per_token=g.kl_sum.sum() / g.n_tok.sum(), nll_per_token=g.nll.sum() / g.n_tok.sum()))
    return pd.DataFrame(rows)


def equal_divergence(data, kl, rng):
    """Compare each weight-space point with the logit-space point of equal KL divergence from the base model."""
    rows = []
    for (model, task, seed, ckpt), rec in data.items():
        if ckpt != 100 or 'own' not in rec or kl.empty:
            continue
        k = kl[(kl.model == model) & (kl.task == task) & (kl.seed == seed) & (kl.ckpt == 100)]
        kw = k[k.form == 'weight'].set_index('factor')['kl_per_token']
        kg = k[k.form == 'logit'].sort_values('factor')
        own = rec['own']
        wl, ww = _wide(own[own.form == 'logit']), _wide(own[own.form == 'weight'])
        if kg.empty or kw.empty or wl.empty or ww.empty:
            continue
        gl, gk = kg.factor.values, kg.kl_per_token.values
        for lam_w in ww.columns:
            if lam_w in (0.0, 1.0) or lam_w not in kw:
                continue
            target = kw[lam_w]
            # The match is sought on the same side of the trained strength.
            seg = (gl < 1) if lam_w < 1 else (gl >= 1)
            seg = seg | (gl == 1)
            x, y = gl[seg], gk[seg]
            if not (np.all(np.diff(y) > 0) and y.min() <= target <= y.max()):
                rows.append(dict(model=model, task=task, seed=seed, factor_weight=lam_w, kl=target, factor_logit=np.nan,
                                 note='KL outside the logit grid or not monotone'))
                continue
            lam_l = float(np.interp(target, y, x))
            hi = int(np.searchsorted(x, lam_l)); hi = min(max(hi, 1), len(x) - 1)
            a, b = x[hi - 1], x[hi]
            t = 0.0 if b == a else (lam_l - a) / (b - a)
            items = ww.index.intersection(wl.index)
            sl = (1 - t) * wl.loc[items, a] + t * wl.loc[items, b]
            d = (ww.loc[items, lam_w] - sl).dropna()
            m, lo, hi_ = ci(d, rng)
            rows.append(dict(model=model, task=task, seed=seed, factor_weight=lam_w, kl=target, factor_logit=lam_l,
                             score_weight=ww.loc[items, lam_w].mean(), score_logit=sl.mean(), weight_minus_logit=m,
                             diff_lo=lo, diff_hi=hi_, note=''))
    return pd.DataFrame(rows)


def _score_diff(ww, wl, x, lam_w, lam_l):
    """Return the mean paired difference in own-task score between the weight-space factor ``lam_w`` and the
    logit-space factor ``lam_l``, the latter interpolated item by item between its neighbors on the grid ``x``."""
    hi = int(np.searchsorted(x, lam_l)); hi = min(max(hi, 1), len(x) - 1)
    a, b = x[hi - 1], x[hi]
    t = 0.0 if b == a else (lam_l - a) / (b - a)
    items = ww.index.intersection(wl.index)
    sl = (1 - t) * wl.loc[items, a] + t * wl.loc[items, b]
    return float((ww.loc[items, lam_w] - sl).dropna().mean())


def kl_sensitivity(data, rng):
    """Measure the sensitivity of the matched logit-space factor to the items on which the divergence is measured.

    The items are resampled with replacement, the same draw being applied to both forms, and the matched factor is
    recomputed for each draw as in ``equal_divergence``. The paired difference in own-task score is then evaluated
    at the two ends of the 95% interval of the matched factor.
    """
    rows = []
    for (model, task, seed, ckpt), rec in data.items():
        if ckpt != 100 or 'kl' not in rec or 'own' not in rec:
            continue
        k, own = rec['kl'], rec['own']
        kl_l, kl_w = k[k.form == 'logit'], k[k.form == 'weight']
        wl, ww = _wide(own[own.form == 'logit']), _wide(own[own.form == 'weight'])
        if kl_l.empty or kl_w.empty or wl.empty or ww.empty:
            continue
        pl = kl_l.pivot_table(index='item', columns='factor', values='kl_sum', aggfunc='first')
        pw = kl_w.pivot_table(index='item', columns='factor', values='kl_sum', aggfunc='first')
        items = pl.index.intersection(pw.index).sort_values()
        nl = kl_l.groupby('item').n_tok.first().loc[items].to_numpy(float)
        nw = kl_w.groupby('item').n_tok.first().loc[items].to_numpy(float)
        al, aw, gl, gw = pl.loc[items].to_numpy(float), pw.loc[items].to_numpy(float), pl.columns.to_numpy(float), list(pw.columns)
        n = len(items)
        idx = rng.integers(0, n, (B, n))
        bl = al[idx].sum(1) / nl[idx].sum(1)[:, None]
        bw = aw[idx].sum(1) / nw[idx].sum(1)[:, None]
        full_l, full_w = al.sum(0) / nl.sum(), aw.sum(0) / nw.sum()

        def match(x, y, target):
            return float(np.interp(target, y, x)) if np.all(np.diff(y) > 0) and y.min() <= target <= y.max() else np.nan

        for j, lam_w in enumerate(gw):
            if lam_w in (0.0, 1.0) or lam_w not in ww.columns:
                continue
            seg = ((gl < 1) if lam_w < 1 else (gl >= 1)) | (gl == 1)
            x = gl[seg]
            lam = match(x, full_l[seg], full_w[j])
            if np.isnan(lam):
                continue
            draws = np.array([match(x, bl[b, seg], bw[b, j]) for b in range(B)])
            ok = ~np.isnan(draws)
            lo, hi = (np.percentile(draws[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan))
            r = dict(model=model, task=task, seed=seed, factor_weight=lam_w, items=n, factor_logit=lam, boot_lo=lo,
                     boot_hi=hi, boot_sd=float(draws[ok].std()) if ok.any() else np.nan, boot_failed=int((~ok).sum()),
                     diff=_score_diff(ww, wl, x, lam_w, lam))
            for name, v in (('diff_at_lo', lo), ('diff_at_hi', hi)):
                r[name] = _score_diff(ww, wl, x, lam_w, v) if np.isfinite(v) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def subsets(data, eq, rng, splits=1000):
    """Measure how much the results vary between disjoint subsets of the test items.

    The test items of every fully trained adapter are split at random into two disjoint halves, ``splits`` times.
    Three tables are returned: the own-task score of each point, with the standard deviation of the score of one
    half and the absolute difference between the two halves; the change from factor 1 at every factor above it,
    with the share of the splits in which both halves show a gain; and the difference between the forms at equal
    divergence, at the matched factor of the full set, with the share of the splits in which both halves fall on
    the same side of the two-point margin as the full set.
    """
    cv, am, ed = [], [], []
    for (model, task, seed, ckpt), rec in data.items():
        if ckpt != 100 or 'own' not in rec:
            continue
        own, wide = rec['own'], {}
        for form in ('logit', 'weight'):
            w = _wide(own[own.form == form]).dropna()
            if len(w) < 4:
                continue
            wide[form] = w
            n, h = len(w), len(w) // 2
            perm = rng.permuted(np.tile(np.arange(n), (splits, 1)), axis=1)
            x = w.to_numpy(float)
            a, b = x[perm[:, :h]].mean(1), x[perm[:, h:2 * h]].mean(1)
            for j, lam in enumerate(w.columns):
                gap = np.abs(a[:, j] - b[:, j])
                cv.append(dict(model=model, task=task, seed=seed, form=form, factor=lam, n=n, score=x[:, j].mean(),
                               half_sd=a[:, j].std(), gap_median=np.median(gap), gap_p95=np.percentile(gap, 95)))
            if 1.0 in w.columns:
                one = list(w.columns).index(1.0)
                for j, lam in enumerate(w.columns):
                    if lam > 1:
                        da, db = a[:, j] - a[:, one], b[:, j] - b[:, one]
                        am.append(dict(model=model, task=task, seed=seed, form=form, factor=lam,
                                       delta=x[:, j].mean() - x[:, one].mean(), half_sd=da.std(),
                                       gain_in_both=float(((da > 0) & (db > 0)).mean()),
                                       loss_in_both=float(((da < 0) & (db < 0)).mean())))
        if len(wide) < 2 or eq is None or eq.empty:
            continue
        e = eq[(eq.model == model) & (eq.task == task) & (eq.seed == seed) & eq.factor_logit.notna()]
        wl, ww = wide['logit'], wide['weight']
        items = ww.index.intersection(wl.index)
        n, h = len(items), len(items) // 2
        perm = rng.permuted(np.tile(np.arange(n), (splits, 1)), axis=1)
        gl = wl.columns.to_numpy(float)
        for r in e.itertuples():
            seg = ((gl < 1) if r.factor_weight < 1 else (gl >= 1)) | (gl == 1)
            x = gl[seg]
            hi = int(np.searchsorted(x, r.factor_logit)); hi = min(max(hi, 1), len(x) - 1)
            lo_f, hi_f = x[hi - 1], x[hi]
            t = 0.0 if hi_f == lo_f else (r.factor_logit - lo_f) / (hi_f - lo_f)
            d = (ww.loc[items, r.factor_weight] - ((1 - t) * wl.loc[items, lo_f] + t * wl.loc[items, hi_f])).to_numpy(float)
            da, db = d[perm[:, :h]].mean(1), d[perm[:, h:2 * h]].mean(1)
            inside = abs(d.mean()) <= 0.02
            same = ((np.abs(da) <= 0.02) == inside) & ((np.abs(db) <= 0.02) == inside)
            ed.append(dict(model=model, task=task, seed=seed, factor_weight=r.factor_weight, n=n, diff=d.mean(),
                           half_sd=da.std(), within2=bool(inside), same_side_in_both=float(same.mean())))
    return pd.DataFrame(cv), pd.DataFrame(am), pd.DataFrame(ed)


MEASURES = {'kl': 'kl_sum', 'reverse_kl': 'rkl_sum', 'js': 'js_sum'}


def divergence_contexts(data):
    """Repeat the alignment of the two forms with the divergence measured in each context and with each measure.

    For every weight-space factor, the matched logit-space factor and the paired difference in own-task score are
    computed as in ``equal_divergence``, on the logit-space factors available in the context. The columns with the
    suffix ``_reference`` give the same quantities for the KL divergence on the reference answers restricted to
    those factors, so that the two alignments are compared on the same grid.
    """
    rows = []
    for (model, task, seed, ckpt), rec in data.items():
        if ckpt != 100 or 'div' not in rec or 'own' not in rec:
            continue
        d, own = rec['div'], rec['own']
        wl, ww = _wide(own[own.form == 'logit']), _wide(own[own.form == 'weight'])
        if wl.empty or ww.empty:
            continue

        def per_token(context, form, col):
            g = d[(d.context == context) & (d.form == form)]
            m = g.groupby('factor').apply(lambda x: x[col].sum() / x.n_tok.sum(), include_groups=False) if len(g) else pd.Series(dtype=float)
            m.loc[0.0] = 0.0
            return m.sort_index()

        def match(ml, mw, lam_w):
            gl = np.array([f for f in ml.index if f in wl.columns], float)
            seg = ((gl < 1) if lam_w < 1 else (gl >= 1)) | (gl == 1)
            x, y = gl[seg], ml.loc[gl[seg]].to_numpy(float)
            if len(x) < 2 or not np.all(np.diff(y) > 0) or not y.min() <= mw.loc[lam_w] <= y.max():
                return np.nan, np.nan
            lam = float(np.interp(mw.loc[lam_w], y, x))
            return lam, _score_diff(ww, wl, x, lam_w, lam)

        ref_l, ref_w = per_token('reference', 'logit', 'kl_sum'), per_token('reference', 'weight', 'kl_sum')
        for context in sorted(d.context.unique()):
            for name, col in MEASURES.items():
                ml, mw = per_token(context, 'logit', col), per_token(context, 'weight', col)
                for lam_w in mw.index:
                    if lam_w in (0.0, 1.0) or lam_w not in ww.columns or lam_w not in ref_w.index:
                        continue
                    lam, diff = match(ml, mw, lam_w)
                    lam_r, diff_r = match(ref_l.loc[[f for f in ref_l.index if f in ml.index]], ref_w, lam_w)
                    rows.append(dict(model=model, task=task, seed=seed, context=context, measure=name,
                                     factor_weight=lam_w, logit_factors=int(sum(f in wl.columns for f in ml.index)),
                                     divergence=mw.loc[lam_w], factor_logit=lam, diff=diff,
                                     factor_logit_reference=lam_r, diff_reference=diff_r))
    return pd.DataFrame(rows)


def rerun_check(data, again):
    """Compare, at factor 1, the adapters trained again with the adapters of the main run (same model, task and seed)."""
    rows = []
    for key, rec in again.items():
        if key not in data or 'own' not in rec or 'own' not in data[key]:
            continue
        a, b = (_wide(d['own'][d['own'].form == 'weight']) for d in (rec, data[key]))
        if 1.0 not in a.columns or 1.0 not in b.columns:
            continue
        items = a.index.intersection(b.index)
        d = (a.loc[items, 1.0] - b.loc[items, 1.0]).dropna()
        rows.append(dict(model=key[0], task=key[1], seed=key[2], n=len(d), score_rerun=a.loc[items, 1.0].mean(),
                         score_main=b.loc[items, 1.0].mean(), diff=d.mean(), items_changed=int((d != 0).sum())))
    return pd.DataFrame(rows)


def test_sets(data, sets_dir, rng):
    """Compare the own-task scores on other test items with those on the test set of the study.

    ``sets_dir`` holds one directory per subset (``rest``: the test items outside the test set of the study;
    ``sample<k>``: an independent sample), each with the layout of the score directory. For every point the table
    gives the score on the test set of the study, on the subset and, for ``rest``, on the complete test set; above
    factor 1 it also gives the paired change from factor 1 on the subset and on the complete test set.
    """
    rows = []
    for d in sorted(glob.glob(os.path.join(sets_dir, '*'))):
        subset = os.path.basename(d)
        for key, rec in load(d).items():
            if key not in data or 'own' not in rec or 'own' not in data[key]:
                continue
            model, task, seed, ckpt = key
            for form in ('logit', 'weight'):
                a = _wide(data[key]['own'][data[key]['own'].form == form])
                b = _wide(rec['own'][rec['own'].form == form])
                if a.empty or b.empty:
                    continue
                both = pd.concat([a, b]) if subset == 'rest' else None
                for lam in [f for f in b.columns if f in a.columns]:
                    sb = b[lam].dropna()
                    if sb.empty:
                        continue
                    r = dict(model=model, task=task, seed=seed, ckpt=ckpt, subset=subset, form=form, factor=lam,
                             n_main=int(a[lam].notna().sum()), score_main=a[lam].mean(), n_subset=len(sb), score_subset=sb.mean())
                    if both is not None:
                        r.update(n_all=int(both[lam].notna().sum()), score_all=both[lam].mean())
                    if lam > 1 and 1.0 in b.columns:
                        r['delta_subset'], r['delta_subset_lo'], r['delta_subset_hi'] = ci((b[lam] - b[1.0]).dropna(), rng)
                        if both is not None and 1.0 in both.columns:
                            r['delta_all'], r['delta_all_lo'], r['delta_all_hi'] = ci((both[lam] - both[1.0]).dropna(), rng)
                    rows.append(r)
    return pd.DataFrame(rows)


def bench_blocks(bench_dir, size=500):
    """Return the accuracy on the general benchmarks by consecutive blocks of ``size`` documents, from benchmark
    files scored on more documents than the first block."""
    rows = []
    for f in sorted(glob.glob(os.path.join(bench_dir, 'bench__*.csv.gz'))):
        df = pd.read_csv(f)
        m = NAME.match(f'{df.model.iloc[0]}__{df.config.iloc[0]}')
        if not m:
            continue
        df['block'] = df.doc_id // size
        acc = df.groupby(['block', 'method', 'lambda', 'task'])['acc'].mean().reset_index()
        for (block, meth, lam), g in acc.groupby(['block', 'method', 'lambda']):
            base = acc[(acc.block == block) & (acc.method == 'logit') & (acc['lambda'] == 0)].set_index('task')['acc']
            g = g.set_index('task')['acc']
            rows.append(dict(model=m['model'], task=m['task'], seed=int(m['seed']), block=int(block), form=meth, factor=lam,
                             tasks=len(g), acc=100 * g.mean(), base=100 * base.mean(),
                             rel_change=100 * float((g / base.reindex(g.index) - 1).mean())))
    return pd.DataFrame(rows)


def losses(adapters):
    """Return the validation loss, and the training loss where it was recorded, of every fully trained adapter along
    the optimizer steps, as written to ``train_log.json`` by ``scripts/train_task_chat.py``."""
    rows = []
    for d in sorted(glob.glob(os.path.join(adapters, '*'))):
        m, f = NAME.match(os.path.basename(d)), os.path.join(d, 'train_log.json')
        if not m or m['ckpt'] or not os.path.exists(f):
            continue
        with open(f) as fh:
            j = json.load(fh)
        steps, args = j['steps'], j.get('args', {})
        at = {max(1, round(fr * steps)): int(round(100 * fr)) for fr in args.get('ckpt_fracs', [])}
        for kind, key in (('validation', 'val_loss'), ('training', 'train_loss')):
            for step, v in j.get(key, []):
                rows.append(dict(model=m['model'], task=m['task'], seed=int(m['seed']), rank=args.get('r'), steps=steps,
                                 kind=kind, step=int(step), loss=v, checkpoint=at.get(int(step), np.nan)))
    return pd.DataFrame(rows)


def attenuation(cv):
    rows = []
    full = cv[cv.ckpt == 100] if not cv.empty else cv
    for (model, task, seed, form), g in full.groupby(['model', 'task', 'seed', 'form']) if not full.empty else []:
        s = g.set_index('factor')['score']
        if 0.0 not in s or 1.0 not in s or s[1.0] == s[0.0]:
            continue
        for lam in s.index:
            if 0 < lam < 1:
                rows.append(dict(model=model, task=task, seed=seed, form=form, factor=lam, score=s[lam], base=s[0.0],
                                 adapter=s[1.0], gain_kept=100 * (s[lam] - s[0.0]) / (s[1.0] - s[0.0])))
    return pd.DataFrame(rows)


def amplification(data, rng):
    rows = []
    for (model, task, seed, ckpt), rec in data.items():
        if 'own' not in rec:
            continue
        for form, g in rec['own'].groupby('form'):
            w = _wide(g)
            if 1.0 not in w:
                continue
            means = w.mean()
            best = float(means.idxmax())
            for lam in w.columns:
                if lam <= 1:
                    continue
                d = (w[lam] - w[1.0]).dropna()
                m, lo, hi = ci(d, rng)
                r = dict(model=model, task=task, seed=seed, ckpt=ckpt, form=form, factor=lam, score=means[lam],
                         at_one=means[1.0], delta=m, delta_lo=lo, delta_hi=hi, best_factor=best, best_score=means[best])
                if 'ended' in g:
                    h = g[g.factor == lam]
                    r.update(ended=h.ended.astype(float).mean(), n_tokens=h.n_tokens.mean(), rep2=h.rep2.mean())
                rows.append(r)
    return pd.DataFrame(rows)


def truncated(cv):
    rows = []
    if cv.empty or (cv.ckpt < 100).sum() == 0:
        return pd.DataFrame(rows)
    for (model, task, seed), g in cv.groupby(['model', 'task', 'seed']):
        full = g[(g.ckpt == 100) & (g.factor == 1.0)]
        if full.empty or (g.ckpt < 100).sum() == 0:
            continue
        ref = float(full.score.iloc[0])
        for _, r in g.iterrows():
            rows.append(dict(model=model, task=task, seed=seed, ckpt=r.ckpt, form=r.form, factor=r.factor, score=r.score,
                             ci_lo=r.ci_lo, ci_hi=r.ci_hi, full_at_one=ref, minus_full=r.score - ref))
    return pd.DataFrame(rows)


def seeds(cv):
    full = cv[cv.ckpt == 100] if not cv.empty else cv
    if full.empty:
        return full
    g = full.groupby(['model', 'task', 'form', 'factor'])['score']
    return g.agg(n_seeds='count', mean='mean', sd='std', min='min', max='max').reset_index()


# ---- figures -----------------------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': 0.6,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    return plt


def fig_curves(cv, out):
    plt = _plt()
    full = cv[cv.ckpt == 100]
    for model, g in full.groupby('model'):
        tasks = [t for t in T.TASKS if t in set(g.task)]
        fig, axes = plt.subplots(1, len(tasks), figsize=(1.9 * len(tasks) + 0.6, 2.5), squeeze=False)
        for ax, task in zip(axes[0], tasks):
            h = g[g.task == task]
            seed0 = h.seed.min()
            for form, (color, ls, mk, label) in FORMS.items():
                s = h[(h.form == form) & (h.seed == seed0)].sort_values('factor')
                if s.empty:
                    continue
                ax.plot(s.factor, 100 * s.score, color=color, ls=ls, marker=mk, ms=3, lw=1.1, label=label)
                ax.fill_between(s.factor, 100 * s.ci_lo, 100 * s.ci_hi, color=color, alpha=0.15, lw=0)
            ax.axvline(1, color='#999', lw=0.6, ls=':')
            ax.set_title(TASK_LABEL.get(task, task)); ax.set_xlabel('Scaling factor')
        axes[0][0].set_ylabel('Own-task score (%)'); axes[0][0].legend(frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(out, f'fig_task_curves__{model}.pdf')); plt.close(fig)


def fig_frontier(fr, out):
    plt = _plt()
    for model, g in fr.groupby('model'):
        tasks = [t for t in T.TASKS if t in set(g.task)]
        fig, axes = plt.subplots(1, len(tasks), figsize=(1.9 * len(tasks) + 0.6, 2.5), squeeze=False)
        for ax, task in zip(axes[0], tasks):
            h = g[(g.task == task) & (g.seed == g.seed.min())]
            for form, (color, ls, mk, label) in FORMS.items():
                s = h[h.form == form].sort_values('factor')
                ax.plot(s.cross_rel_change, 100 * s.own, color=color, ls=ls, marker=mk, ms=3, lw=1.1, label=label)
                for _, r in s.iterrows():
                    ax.annotate(f'{r.factor:g}', (r.cross_rel_change, 100 * r.own), fontsize=6, xytext=(2, 2),
                                textcoords='offset points')
            ax.set_title(TASK_LABEL.get(task, task)); ax.set_xlabel('Change on the other tasks (%)')
        axes[0][0].set_ylabel('Own-task score (%)'); axes[0][0].legend(frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(out, f'fig_task_frontier__{model}.pdf')); plt.close(fig)


def fig_truncated(tr, out):
    plt = _plt()
    tr = tr[tr.form == 'logit']
    tasks = [t for t in T.TASKS if t in set(tr.task)]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(1.9 * len(tasks) + 0.6, 2.5), squeeze=False)
    colors = {10: '#c2308f', 20: '#e8641b', 40: '#c9a000', 100: '#1f5fbf'}
    for ax, task in zip(axes[0], tasks):
        h = tr[tr.task == task]
        for ckpt, s in h.groupby('ckpt'):
            s = s.sort_values('factor')
            ax.plot(s.factor, 100 * s.score, marker='o', ms=3, lw=1.1, color=colors.get(int(ckpt), '#555'),
                    label=f'{int(ckpt)}% of the steps')
        ax.axhline(100 * h.full_at_one.iloc[0], color='#999', lw=0.6, ls=':')
        ax.set_title(TASK_LABEL.get(task, task)); ax.set_xlabel('Logit-space factor')
    axes[0][0].set_ylabel('Own-task score (%)'); axes[0][0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_task_truncated.pdf')); plt.close(fig)


# ---- summary -----------------------------------------------------------------------------------------
def summary(cv, fr, eq, at, am, tr, sd):
    L = ['# Task adapters against human labels: summary', '']
    full = cv[cv.ckpt == 100] if not cv.empty else cv
    for model, g in full.groupby('model') if not full.empty else []:
        L += [f'## {model}', '']
        for task in [t for t in T.TASKS if t in set(g.task)]:
            h = g[(g.task == task) & (g.seed == g[g.task == task].seed.min())]
            lo = h[h.form == 'logit'].set_index('factor')
            we = h[h.form == 'weight'].set_index('factor')
            if 0.0 not in lo.index or 1.0 not in lo.index:
                continue
            L.append(f'**{TASK_LABEL.get(task, task)}.** Base model {100 * lo.score[0.0]:.1f}, adapter at factor 1 '
                     f'{100 * lo.score[1.0]:.1f} (95% interval {100 * lo.ci_lo[1.0]:.1f} to {100 * lo.ci_hi[1.0]:.1f}).')
            for name, s in (('Logit space', lo), ('Weight space', we)):
                if s.empty:
                    continue
                b = s.score.idxmax()
                L.append(f'- {name}: best factor {b:g} ({100 * s.score[b]:.1f}); '
                         + ', '.join(f'{f:g}: {100 * v:.1f}' for f, v in s.score.items()) + '.')
            a = at[(at.model == model) & (at.task == task) & (at.seed == h.seed.min())] if not at.empty else at
            if len(a):
                L.append('- Share of the gain kept below factor 1: '
                         + '; '.join(f'{r.form} {r.factor:g}: {r.gain_kept:.0f}%' for r in a.itertuples()) + '.')
            f = fr[(fr.model == model) & (fr.task == task) & (fr.seed == h.seed.min())] if not fr.empty else fr
            if len(f):
                L.append('- Change on the other tasks (mean relative change, %): '
                         + '; '.join(f'{r.form} {r.factor:g}: {r.cross_rel_change:+.1f}' for r in f.itertuples()) + '.')
            e = eq[(eq.model == model) & (eq.task == task) & (eq.seed == h.seed.min())] if not eq.empty else eq
            e = e[e.factor_logit.notna()] if len(e) else e
            if len(e):
                L.append('- Equal divergence, weight minus logit (points): '
                         + '; '.join(f'weight {r.factor_weight:g} vs logit {r.factor_logit:.2f}: '
                                     f'{100 * r.weight_minus_logit:+.1f} [{100 * r.diff_lo:+.1f}, {100 * r.diff_hi:+.1f}]'
                                     for r in e.itertuples()) + '.')
            L.append('')
    if not sd.empty and sd.n_seeds.max() > 1:
        L += ['## Seeds', '']
        for r in sd[(sd.factor == 1.0) & (sd.form == 'logit')].itertuples():
            L.append(f'- {r.model}, {r.task}, factor 1: mean {100 * r.mean:.1f}, standard deviation {100 * r.sd:.1f} '
                     f'over {r.n_seeds} seeds.')
        L.append('')
    if not tr.empty:
        L += ['## Truncated training', '']
        for (model, task, ckpt), g in tr[tr.ckpt < 100].groupby(['model', 'task', 'ckpt']):
            for form, h in g.groupby('form'):
                b = h.loc[h.score.idxmax()]
                one = h[h.factor == 1.0]
                L.append(f'- {model}, {task}, {int(ckpt)}% of the steps, {form}: factor 1 gives '
                         f'{100 * float(one.score.iloc[0]) if len(one) else float("nan"):.1f}, best factor {b.factor:g} gives '
                         f'{100 * b.score:.1f}; fully trained adapter at factor 1: {100 * b.full_at_one:.1f}.')
        L.append('')
    return '\n'.join(L) + '\n'


def plausibility(scores, rng):
    """Compare constrained logit-space amplification with factor 1 and with the unconstrained rule at the same factor."""
    rows = []
    dt = {'gold': str, 'pred': str, 'item': str}
    for d in sorted(glob.glob(os.path.join(scores, '*'))):
        m = NAME.match(os.path.basename(d))
        p, own = os.path.join(d, 'plaus__logit.csv'), os.path.join(d, 'own__logit.csv')
        if not m or not os.path.exists(p) or not os.path.exists(own):
            continue
        pl = pd.read_csv(p, dtype=dt)
        w = _wide(_with_ext(own))
        if 1.0 not in w:
            continue
        for (alpha, lam), g in pl.groupby(['alpha', 'factor']):
            s = g.drop_duplicates('item').set_index('item')['score']
            d1 = (s - w[1.0]).dropna()
            m1, lo1, hi1 = ci(d1, rng)
            r = dict(model=m['model'], task=m['task'], seed=int(m['seed']), ckpt=int(m['ckpt'] or 100), alpha=alpha,
                     factor=lam, n=len(s), score=s.mean(), at_one=w[1.0].reindex(s.index).mean(), delta=m1,
                     delta_lo=lo1, delta_hi=hi1, ended=g.ended.astype(float).mean(), n_tokens=g.n_tokens.mean())
            if lam in w:
                du = (s - w[lam]).dropna()
                mu, lou, hiu = ci(du, rng)
                r.update(unconstrained=w[lam].reindex(s.index).mean(), delta_unconstrained=mu,
                         delta_unconstrained_lo=lou, delta_unconstrained_hi=hiu)
            rows.append(r)
    return pd.DataFrame(rows)


def _texts(d, form):
    """Return the generated answers of one scaling form, indexed by (factor, item). Answers regenerated with a
    larger token budget supersede the original ones."""
    out = {}
    for name in (f'own__{form}__outputs.jsonl', f'own__{form}__ext_outputs.jsonl'):
        p = os.path.join(d, name)
        if os.path.exists(p):
            with open(p) as f:
                for line in f:
                    o = json.loads(line)
                    out[(float(o['factor']), str(o['item']))] = o['text']
    return out


def gsm8k_errors(scores, rng):
    """Classify the GSM8K answers that are correct at factor 1 and incorrect at another factor.

    Each such answer is assigned to one of three categories: not concluded within the token budget, concluded
    with at least one inconsistent equation, or concluded with consistent equations only. The function also
    reports an upper bound on the score, obtained by counting every answer not concluded within the budget as
    correct, and the paired bootstrap interval of the difference between this bound and the score at factor 1."""
    rows = []
    for d in sorted(glob.glob(os.path.join(scores, '*'))):
        m = NAME.match(os.path.basename(d))
        if not m or m['task'] != 'gsm8k':
            continue
        for form in ('logit', 'weight'):
            p = os.path.join(d, f'own__{form}.csv')
            if not os.path.exists(p):
                continue
            df = _with_ext(p).drop_duplicates(['factor', 'item'])
            txt = _texts(d, form)
            sc = df.pivot(index='item', columns='factor', values='score')
            en = df.pivot(index='item', columns='factor', values='ended').astype(float)
            if 1.0 not in sc:
                continue
            for f in sc.columns:
                if f == 1.0:
                    continue
                ok = sc[[1.0, f]].dropna().index
                s1, sf, ef = sc.loc[ok, 1.0], sc.loc[ok, f], en.loc[ok, f] > 0
                lost = ok[(s1 == 1) & (sf == 0)]
                kinds = dict(not_ended=0, inconsistent=0, consistent=0, no_text=0)
                for it in lost:
                    if not ef[it]:
                        kinds['not_ended'] += 1
                    elif (float(f), str(it)) not in txt:
                        kinds['no_text'] += 1
                    else:
                        kinds['inconsistent' if T.equation_errors(txt[(float(f), str(it))])[1] else 'consistent'] += 1
                bound = np.maximum(sf, (~ef).astype(float))
                dm, dlo, dhi = ci(sf - s1, rng)
                bm, blo, bhi = ci(bound - s1, rng)
                rows.append(dict(model=m['model'], seed=int(m['seed']), ckpt=int(m['ckpt'] or 100), form=form, factor=f,
                                 n=len(ok), at_one=s1.mean(), score=sf.mean(), ended=ef.mean(), delta=dm, delta_lo=dlo,
                                 delta_hi=dhi, lost=len(lost), gained=int(((s1 == 0) & (sf == 1)).sum()), **kinds,
                                 bound=bound.mean(), bound_delta=bm, bound_delta_lo=blo, bound_delta_hi=bhi))
    return pd.DataFrame(rows)


def throughput(tdir):
    """Return the median decoding throughput by model, configuration and batch size, and its ratio to that of the
    adapter as trained."""
    fs = sorted(glob.glob(os.path.join(tdir, '*.csv')))
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    g = df.groupby(['model', 'task', 'config', 'factor', 'alpha', 'batch_size', 'gpu'], as_index=False).agg(
        tokens_per_s=('tokens_per_s', 'median'), peak_gb=('peak_gb', 'max'), repeats=('repeat', 'count'))
    ref = g[g.config == 'adapter'].set_index(['model', 'batch_size'])['tokens_per_s']
    g['relative_to_adapter'] = [r.tokens_per_s / ref.get((r.model, r.batch_size), np.nan) for r in g.itertuples()]
    return g


def latency(ldir):
    """Return the median latency and the peak memory by GPU, model, configuration, context, batch size and output
    length, with the ratios of the throughput and of the peak memory to those of the adapter as trained."""
    fs = sorted(glob.glob(os.path.join(ldir, '*.csv')))
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    k = ['gpu', 'gpu_gb', 'model', 'dtype', 'config', 'factor', 'context', 'batch_size', 'new_tokens']
    g = df.groupby(k, as_index=False, dropna=False).agg(
        context_tokens=('context_tokens', 'mean'), oom=('oom', 'max'), first_token_s=('first_token_s', 'median'),
        seconds=('seconds', 'median'), tokens_per_s=('tokens_per_s', 'median'), peak_gb=('peak_gb', 'max'),
        repeats=('repeat', 'count'))
    j = ['gpu', 'model', 'context', 'batch_size', 'new_tokens']
    ref = g[g.config == 'adapter'].set_index(j)
    idx = pd.MultiIndex.from_frame(g[j])
    g['relative_to_adapter'] = g.tokens_per_s.to_numpy() / ref.tokens_per_s.reindex(idx).to_numpy()
    g['memory_relative_to_adapter'] = g.peak_gb.to_numpy() / ref.peak_gb.reindex(idx).to_numpy()
    return g


def main():
    ap = add_results_arg(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('--level', default='level4', help='subdirectory of the results root (default: level4)')
    ap.add_argument('--seed', type=int, default=0, help='seed of the bootstrap')
    a = ap.parse_args()
    root = os.path.join(check_root(a.results), a.level)
    out = os.path.join(root, 'analysis'); os.makedirs(out, exist_ok=True)
    data = load(os.path.join(root, 'scores'))
    if not data:
        raise SystemExit(f'no scores under {root}/scores')
    # An independent random stream is assigned to each analysis.
    r_cv, r_cr, r_eq, r_am, r_pl, r_ge, r_ks, r_ss, r_ts = (np.random.default_rng([a.seed, i]) for i in range(9))
    cv = curves(data, r_cv); cr = cross(data, r_cr); be = bench(os.path.join(root, 'bench'))
    fr = frontier(cv, cr, be); kl = kl_table(data); eq = equal_divergence(data, kl, r_eq)
    at = attenuation(cv); am = amplification(data, r_am); tr = truncated(cv); sd = seeds(cv)
    pl = plausibility(os.path.join(root, 'scores'), r_pl); th = throughput(os.path.join(root, 'throughput'))
    la = latency(os.path.join(root, 'latency'))
    ge = gsm8k_errors(os.path.join(root, 'scores'), r_ge)
    ks = kl_sensitivity(data, r_ks)
    # The adapters trained again to save earlier checkpoints are kept in a directory of their own.
    ls = pd.concat([losses(os.path.join(root, 'adapters')).assign(run='main'),
                    losses(os.path.join(root, 'adapters_rerun')).assign(run='rerun')], ignore_index=True)
    rr = rerun_check(data, load(os.path.join(root, 'scores_rerun')))
    ts = test_sets(data, os.path.join(root, 'scores_sets'), r_ts); bb = bench_blocks(os.path.join(root, 'bench_1000'))
    sc, sa, se = subsets(data, eq, r_ss)
    dc = divergence_contexts(data)
    for name, df in (('curves', cv), ('curves_seeds', sd), ('cross', cr), ('bench', be), ('frontier', fr), ('kl', kl),
                     ('equal_divergence', eq), ('attenuation', at), ('amplification', am), ('truncated', tr),
                     ('plausibility', pl), ('throughput', th), ('gsm8k_errors', ge), ('kl_sensitivity', ks),
                     ('loss_curves', ls), ('subset_curves', sc), ('subset_amplification', sa),
                     ('subset_equal_divergence', se), ('divergence_contexts', dc), ('rerun', rr), ('test_sets', ts),
                     ('bench_blocks', bb), ('latency', la)):
        if df is None or df.empty:
            print(f'{name}: no input yet, skipped'); continue
        df.to_csv(os.path.join(out, f'{name}.csv'), index=False)
        print(f'{name}.csv: {len(df)} rows')
    if not cv.empty:
        fig_curves(cv, out)
    if not fr.empty:
        fig_frontier(fr, out)
    if not tr.empty:
        fig_truncated(tr, out)
    with open(os.path.join(out, 'SUMMARY.md'), 'w') as f:
        f.write(summary(cv, fr, eq, at, am, tr, sd))
    print(open(os.path.join(out, 'SUMMARY.md')).read())


if __name__ == '__main__':
    main()
