"""Tables (LaTeX) and figures of the manuscript from the level-4 analysis CSVs.
Usage: python make_assets.py <analysis_dir> <out_dir>"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

A, OUT = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(OUT, 'images'), exist_ok=True)
Q, P = 'Qwen2.5-7B-Instruct', 'Phi-4-mini-instruct'
MOD = {Q: 'Qwen2.5-7B-Instruct', P: 'Phi-4-mini-instruct'}
TASKS = ['pubmedqa', 'yelp5', 'gsm8k', 'samsum']
TL = {'pubmedqa': 'PubMedQA', 'yelp5': 'Yelp', 'gsm8k': 'GSM8K', 'samsum': 'SAMSum'}
TM = {'pubmedqa': 'accuracy', 'yelp5': 'accuracy', 'gsm8k': 'exact match', 'samsum': 'ROUGE-L'}
FORMS = {'logit': ('#2a78d6', '-', 'o', 'Logit space'), 'weight': ('#eb6834', '--', 's', 'Weight space')}
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': 0.6,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})



def _paper(df):
    """Keep the rows of the two models of the study; adapters trained for the sensitivity analyses carry another
    model tag and are reported separately."""
    return df[df.model.isin([Q, P])].reset_index(drop=True) if 'model' in df.columns else df


cv_all = pd.read_csv(f'{A}/curves.csv'); kl_all = pd.read_csv(f'{A}/kl.csv'); eq_all = pd.read_csv(f'{A}/equal_divergence.csv')
am_all = pd.read_csv(f'{A}/amplification.csv')
cv, kl, eq, am = _paper(cv_all), _paper(kl_all), _paper(eq_all), _paper(am_all)
sd = _paper(pd.read_csv(f'{A}/curves_seeds.csv')); fr = _paper(pd.read_csv(f'{A}/frontier.csv'))
cr = _paper(pd.read_csv(f'{A}/cross.csv')); be = _paper(pd.read_csv(f'{A}/bench.csv')); tr = _paper(pd.read_csv(f'{A}/truncated.csv'))
full = cv[cv.ckpt == 100]
# Quantities quoted in the text of the manuscript, written to numbers.txt.
N = {}


def f1(x):
    return '--' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.1f}'


def write(name, text):
    with open(os.path.join(OUT, name), 'w') as f:
        f.write(text)


# ---- Tables 2 and 3: own-task score along the factor --------------------------------------------------------
def response_table(form, factors, label, caption):
    rows = []
    for model in (Q, P):
        for i, t in enumerate(TASKS):
            s = sd[(sd.model == model) & (sd.task == t) & (sd.form == form)].set_index('factor')['mean']
            best = s[[f for f in factors if f in s.index]].max()
            cells = []
            for f in factors:
                v = 100 * s[f] if f in s.index else np.nan
                c = f1(v)
                if f in s.index and abs(s[f] - best) < 1e-9:
                    c = r'\textbf{' + c + '}'
                cells.append(c)
            first = (r'\multirow{4}{*}{\shortstack[l]{' + MOD[model].replace('-Instruct', r'\\-Instruct').replace('-instruct', r'\\-instruct') + '}}') if i == 0 else ''
            rows.append(f'{first} & {TL[t]} & ' + ' & '.join(cells) + r' \\')
        if model == Q:
            rows.append(r'\midrule')
    head = ' & '.join(f'{f:g}' for f in factors)
    return (r'''\begin{table}[htbp]
\centering
\caption{%s}
\label{%s}
\setlength{\tabcolsep}{2.9pt}
\fontsize{7.5}{9.2}\selectfont
\begin{tabular}{ll %s}
\toprule
Model & Task & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % (caption, label, 'c' * len(factors), head, '\n'.join(rows)))


LG = [0, 0.25, 0.5, 0.75, 1, 1.1, 1.25, 1.5, 2, 3]
WG = [0, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3]
write('tab_logit.tex', response_table('logit', LG, 'tab:logit', 'Own-task score (\\%) along the logit-space factor $\\lambda$.'))
write('tab_weight.tex', response_table('weight', WG, 'tab:weight', 'Own-task score (\\%) along the weight-space factor $\\lambda_w$.'))


# ---- Figure 1: response curves ------------------------------------------------------------------------------
def fig_curves():
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 4.1), sharex=True)
    for r, model in enumerate((Q, P)):
        for c, t in enumerate(TASKS):
            ax = axes[r][c]
            for form, (color, ls, mk, lab) in FORMS.items():
                s = sd[(sd.model == model) & (sd.task == t) & (sd.form == form)].sort_values('factor')
                ax.plot(s.factor, 100 * s['mean'], color=color, ls=ls, marker=mk, ms=2.6, lw=1.0, label=lab)
                if model == Q:
                    ax.fill_between(s.factor, 100 * s['min'], 100 * s['max'], color=color, alpha=0.18, lw=0)
                else:
                    g = full[(full.model == model) & (full.task == t) & (full.form == form)].sort_values('factor')
                    ax.fill_between(g.factor, 100 * g.ci_lo, 100 * g.ci_hi, color=color, alpha=0.18, lw=0)
            ax.axvline(1, color='#999', lw=0.6, ls=':')
            if r == 0:
                ax.set_title(f'{TL[t]} ({TM[t]})')
            if r == 1:
                ax.set_xlabel('Scaling factor')
            if c == 0:
                ax.set_ylabel(('Qwen2.5-7B' if model == Q else 'Phi-4-mini') + '\nown-task score (%)')
            ax.set_ylim(bottom=0)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc='upper center', ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(OUT, 'images', 'fig_response.pdf')); plt.close(fig)


fig_curves()


# ---- Table: truncated training ------------------------------------------------------------------------------
def trunc_table():
    cols = [('logit', 1.0), ('logit', 1.25), ('logit', 1.5), ('weight', 1.25), ('weight', 1.5), ('weight', 2.0), ('weight', 3.0)]
    rows = []
    for t in TASKS:
        steps = [k for k in (2, 5, 10, 20, 40, 100) if len(tr[(tr.model == Q) & (tr.task == t) & (tr.ckpt == k)])] or [10, 20, 40, 100]
        for i, k in enumerate(steps):
            cells = []
            for form, f in cols:
                g = tr[(tr.model == Q) & (tr.task == t) & (tr.ckpt == k) & (tr.form == form) & (tr.factor == f)]
                cells.append(f1(100 * g.score.iloc[0]) if len(g) else '--')
            first = r'\multirow{%d}{*}{' % len(steps) + TL[t] + '}' if i == 0 else ''
            rows.append(f'{first} & {k}\\% & ' + ' & '.join(cells) + r' \\')
        if t != TASKS[-1]:
            rows.append(r'\midrule')
    return (r'''\begin{table}[htbp]
\centering
\caption{Own-task score (\%%) of adapters saved during training (Qwen2.5-7B-Instruct, seed 42).}
\label{tab:trunc}
\setlength{\tabcolsep}{5pt}
\fontsize{8}{9.8}\selectfont
\begin{tabular}{ll c cc cccc}
\toprule
& & \textbf{Adapter} & \multicolumn{2}{c}{\textbf{Logit space}} & \multicolumn{4}{c}{\textbf{Weight space}} \\
\cmidrule(lr){3-3}\cmidrule(lr){4-5}\cmidrule(lr){6-9}
Task & Steps & 1 & 1.25 & 1.5 & 1.25 & 1.5 & 2 & 3 \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % '\n'.join(rows))


write('tab_trunc.tex', trunc_table())


# ---- Table: divergence of the two forms and matched factors ----------------------------------------------------
def kl_table():
    wcols = [0.1, 0.25, 0.5, 0.75, 1.5, 2, 3]
    rows = []
    for model in (Q, P):
        for i, t in enumerate(TASKS):
            k = kl[(kl.model == model) & (kl.task == t) & (kl.ckpt == 100)]
            # Mean over the training seeds.
            k1 = float(k[(k.form == 'logit') & (k.factor == 1)].kl_per_token.mean())
            e = eq[(eq.model == model) & (eq.task == t)].groupby('factor_weight').factor_logit.mean()
            cells = [f'{e[w]:.2f}' if w in e.index and not np.isnan(e[w]) else '--' for w in wcols]
            first = (r'\multirow{4}{*}{\shortstack[l]{' + MOD[model].replace('-Instruct', r'\\-Instruct').replace('-instruct', r'\\-instruct') + '}}') if i == 0 else ''
            rows.append(f'{first} & {TL[t]} & {k1:.2f} & ' + ' & '.join(cells) + r' \\')
        if model == Q:
            rows.append(r'\midrule')
    return (r'''\begin{table}[htbp]
\centering
\caption{Logit-space factor with the divergence of each weight-space factor.}
\label{tab:matched}
\setlength{\tabcolsep}{5pt}
\fontsize{8}{9.8}\selectfont
\begin{tabular}{ll c ccccccc}
\toprule
& & \textbf{KL at 1} & \multicolumn{7}{c}{\textbf{Weight-space factor $\lambda_w$}} \\
\cmidrule(lr){3-3}\cmidrule(lr){4-10}
Model & Task & (nats) & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % (' & '.join(f'{w:g}' for w in wcols), '\n'.join(rows)))


write('tab_matched.tex', kl_table())


# ---- Figure 2: score against divergence ---------------------------------------------------------------------
def fig_div():
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 4.1))
    for r, model in enumerate((Q, P)):
        for c, t in enumerate(TASKS):
            ax = axes[r][c]
            k = kl[(kl.model == model) & (kl.task == t) & (kl.seed == 42) & (kl.ckpt == 100)]
            g = full[(full.model == model) & (full.task == t) & (full.seed == 42)]
            k1 = float(k[(k.form == 'logit') & (k.factor == 1)].kl_per_token.iloc[0])
            for form, (color, ls, mk, lab) in FORMS.items():
                m = g[g.form == form].merge(k[k.form == form][['factor', 'kl_per_token']], on='factor').sort_values('kl_per_token')
                m = m[m.factor > 0]
                ax.plot(m.kl_per_token / k1, 100 * m.score, color=color, ls=ls, marker=mk, ms=2.6, lw=1.0, label=lab)
            ax.axvline(1, color='#999', lw=0.6, ls=':')
            ax.set_xscale('log'); ax.set_xlim(0.02, 12)
            if r == 0:
                ax.set_title(f'{TL[t]} ({TM[t]})')
            if r == 1:
                ax.set_xlabel('KL to the base model\n(relative to the adapter)')
            if c == 0:
                ax.set_ylabel(('Qwen2.5-7B' if model == Q else 'Phi-4-mini') + '\nown-task score (%)')
            ax.set_ylim(bottom=0)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc='upper center', ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(OUT, 'images', 'fig_divergence.pdf')); plt.close(fig)


fig_div()


# ---- Table: other tasks and general benchmarks ----------------------------------------------------------------
def cost_table():
    fac = [0.5, 1.0, 1.5, 2.0]
    rows = []
    for model in (Q, P):
        for i, t in enumerate(TASKS):
            cells = []
            for col in ('cross_rel_change', 'bench_rel_change'):
                for form in ('logit', 'weight'):
                    for f in fac:
                        g = fr[(fr.model == model) & (fr.task == t) & (fr.seed == 42) & (fr.form == form) & (fr.factor == f)]
                        cells.append(f'{g[col].iloc[0]:+.1f}' if len(g) and not np.isnan(g[col].iloc[0]) else '--')
            first = (r'\multirow{4}{*}{\shortstack[l]{' + ('Qwen\\\\2.5-7B' if model == Q else 'Phi-4\\\\-mini') + '}}') if i == 0 else ''
            rows.append(f'{first} & {TL[t]} & ' + ' & '.join(cells) + r' \\')
        if model == Q:
            rows.append(r'\midrule')
    h = ' & '.join(f'{f:g}' for f in fac)
    return (r'''\begin{table}[htbp]
\centering
\caption{Mean relative change (\%%) on the other tasks and on the general benchmarks.}
\label{tab:cost}
\setlength{\tabcolsep}{1.1pt}
\fontsize{6}{7.8}\selectfont
\begin{tabular}{ll cccc cccc cccc cccc}
\toprule
& & \multicolumn{8}{c}{\textbf{Other three tasks}} & \multicolumn{8}{c}{\textbf{General benchmarks}} \\
\cmidrule(lr){3-10}\cmidrule(lr){11-18}
& & \multicolumn{4}{c}{Logit space} & \multicolumn{4}{c}{Weight space} & \multicolumn{4}{c}{Logit space} & \multicolumn{4}{c}{Weight space} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}\cmidrule(lr){15-18}
Model & Adapter & %s & %s & %s & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % (h, h, h, h, '\n'.join(rows)))


write('tab_cost.tex', cost_table())


# ---- Appendix: per-seed spread, cross-task matrix, equal divergence -------------------------------------------
def seeds_table():
    rows = []
    for form, factors in (('logit', [0.25, 0.5, 0.75, 1, 1.1, 1.25, 1.5, 2, 3]), ('weight', [0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3])):
        for i, t in enumerate(TASKS):
            s = sd[(sd.model == Q) & (sd.task == t) & (sd.form == form)].set_index('factor')
            cells = [f'{100 * s["mean"][f]:.1f}\\,({100 * s["sd"][f]:.1f})' for f in factors]
            first = r'\multirow{4}{*}{' + ('Logit' if form == 'logit' else 'Weight') + '}' if i == 0 else ''
            rows.append(f'{first} & {TL[t]} & ' + ' & '.join(cells) + r' \\')
        if form == 'logit':
            rows.append(r'\midrule')
            rows.append(r'& & 0.1 & 0.25 & 0.5 & 0.75 & 1 & 1.25 & 1.5 & 2 & 3 \\')
            rows.append(r'\midrule')
    return (r'''\begin{table}[htbp]
\centering
\caption{Own-task score (\%%) of Qwen2.5-7B-Instruct: mean (standard deviation) over three training seeds.}
\label{tab:seeds}
\setlength{\tabcolsep}{1.0pt}
\fontsize{6.2}{8.2}\selectfont
\begin{tabular}{ll ccccccccc}
\toprule
Form & Task & 0.25 & 0.5 & 0.75 & 1 & 1.1 & 1.25 & 1.5 & 2 & 3 \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % '\n'.join(rows))


write('tab_seeds.tex', seeds_table())


def cross_table():
    fac = [0.0, 0.5, 1.0, 1.5, 2.0]
    out = []
    for model in (Q, P):
        rows = []
        for t in TASKS:
            others = [o for o in TASKS if o != t]
            for i, o in enumerate(others):
                cells = []
                for form in ('logit', 'weight'):
                    for f in fac:
                        if form == 'weight' and f == 0:
                            continue
                        g = cr[(cr.model == model) & (cr.task == t) & (cr.seed == 42) & (cr.eval_task == o) & (cr.form == form) & (cr.factor == f)]
                        cells.append(f1(100 * g.score.iloc[0]) if len(g) else '--')
                first = r'\multirow{3}{*}{' + TL[t] + '}' if i == 0 else ''
                rows.append(f'{first} & {TL[o]} & ' + ' & '.join(cells) + r' \\')
            if t != TASKS[-1]:
                rows.append(r'\midrule')
        lab = 'tab:crossq' if model == Q else 'tab:crossp'
        out.append(r'''\begin{table}[htbp]
\centering
\caption{Score (\%%) of each adapter of %s on the other tasks (seed 42).}
\label{%s}
\setlength{\tabcolsep}{4.5pt}
\fontsize{7.5}{9.2}\selectfont
\begin{tabular}{ll c cccc cccc}
\toprule
& & \textbf{Base} & \multicolumn{4}{c}{\textbf{Logit space}} & \multicolumn{4}{c}{\textbf{Weight space}} \\
\cmidrule(lr){3-3}\cmidrule(lr){4-7}\cmidrule(lr){8-11}
Adapter & Scored on & 0 & 0.5 & 1 & 1.5 & 2 & 0.5 & 1 & 1.5 & 2 \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % (MOD[model], lab, '\n'.join(rows)))
    return '\n'.join(out)


write('tab_cross.tex', cross_table())


def eq_table():
    wcols = [0.05, 0.1, 0.25, 0.5, 0.75, 1.25, 1.5, 2, 3]
    rows = []
    for model in (Q, P):
        for i, t in enumerate(TASKS):
            e = eq[(eq.model == model) & (eq.task == t)]
            cells = []
            for w in wcols:
                g = e[(e.factor_weight == w) & e.factor_logit.notna()]
                # Mean over the training seeds; a value is set in bold when the difference is significant in the
                # majority of the seeds.
                if len(g):
                    c = f'{100 * g.weight_minus_logit.mean():+.1f}'
                    sig = ((g.diff_lo > 0) | (g.diff_hi < 0)).sum()
                    cells.append(r'\textbf{' + c + '}' if 2 * sig > len(g) else c)
                else:
                    cells.append('--')
            first = (r'\multirow{4}{*}{\shortstack[l]{' + ('Qwen2.5\\\\-7B' if model == Q else 'Phi-4\\\\-mini') + '}}') if i == 0 else ''
            rows.append(f'{first} & {TL[t]} & ' + ' & '.join(cells) + r' \\')
        if model == Q:
            rows.append(r'\midrule')
    return (r'''\begin{table}[htbp]
\centering
\caption{Own-task score of weight space minus logit space at equal divergence (points).}
\label{tab:eqdiv}
\setlength{\tabcolsep}{5pt}
\fontsize{8}{9.8}\selectfont
\begin{tabular}{ll ccccccccc}
\toprule
& & \multicolumn{9}{c}{\textbf{Weight-space factor $\lambda_w$}} \\
\cmidrule(lr){3-11}
Model & Task & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % (' & '.join(f'{w:g}' for w in wcols), '\n'.join(rows)))


write('tab_eqdiv.tex', eq_table())


# ---- degenerate outputs (appendix) and numbers for the text ---------------------------------------------------
def gen_table():
    rows = []
    for model in (Q, P):
        for t in ('gsm8k', 'samsum'):
            for form, factors in (('logit', [0, 0.5, 1, 1.25, 1.5, 2, 3]), ('weight', [0, 0.5, 1, 1.25, 1.5, 2, 3])):
                g = full[(full.model == model) & (full.task == t) & (full.seed == 42) & (full.form == form)].set_index('factor')
                cells = [f'{g.n_tokens[f]:.0f}\\,/\\,{100 * g.ended[f]:.0f}' if f in g.index else '--' for f in factors]
                rows.append(f'{"Qwen2.5-7B" if model == Q else "Phi-4-mini"} & {TL[t]} & {form.capitalize()} & ' + ' & '.join(cells) + r' \\')
        if model == Q:
            rows.append(r'\midrule')
    return (r'''\begin{table}[htbp]
\centering
\caption{Mean length in tokens and share (\%%) of generated answers that end within the budget (seed 42).}
\label{tab:length}
\setlength{\tabcolsep}{3.2pt}
\fontsize{7.5}{9.2}\selectfont
\begin{tabular}{lll ccccccc}
\toprule
Model & Task & Form & 0 & 0.5 & 1 & 1.25 & 1.5 & 2 & 3 \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % '\n'.join(rows))


write('tab_length.tex', gen_table())

a = am
N['amp_comparisons'] = len(a); N['amp_gains'] = int((a.delta_lo > 0).sum()); N['amp_losses'] = int((a.delta_hi < 0).sum())
af = a[a.ckpt == 100]; at = a[a.ckpt < 100]
N['amp_full'] = (len(af), int((af.delta_lo > 0).sum()), int((af.delta_hi < 0).sum()))
N['amp_trunc'] = (len(at), int((at.delta_lo > 0).sum()), int((at.delta_hi < 0).sum()))
N['amp_trunc_by_ckpt'] = {int(k): (len(g), int((g.delta_lo > 0).sum()), int((g.delta_hi < 0).sum()), round(100 * float(g.delta.max()), 1))
                           for k, g in at.groupby('ckpt')}
N['trunc_gap_at_one'] = {int(k): {t: round(100 * float(g[g.task == t].minus_full.iloc[0]), 1) for t in TASKS if len(g[g.task == t])}
                         for k, g in tr[(tr.model == Q) & (tr.ckpt < 100) & (tr.form == 'weight') & (tr.factor == 1.0)].groupby('ckpt')}
for model in (Q, P):
    e = eq[(eq.model == model) & eq.factor_logit.notna()]
    N[f'eq_{model}'] = dict(n=len(e), weight_better=int((e.diff_lo > 0).sum()), logit_better=int((e.diff_hi < 0).sum()),
                            within2=int((e.weight_minus_logit.abs() <= 0.02).sum()),
                            below=dict(n=int((e.factor_weight < 1).sum()), wb=int(((e.diff_lo > 0) & (e.factor_weight < 1)).sum()),
                                       lb=int(((e.diff_hi < 0) & (e.factor_weight < 1)).sum())),
                            above=dict(n=int((e.factor_weight > 1).sum()), wb=int(((e.diff_lo > 0) & (e.factor_weight > 1)).sum()),
                                       lb=int(((e.diff_hi < 0) & (e.factor_weight > 1)).sum())))
att_all = pd.read_csv(f'{A}/attenuation.csv'); att = _paper(att_all)
for model in (Q, P):
    g = att[att.model == model].groupby(['task', 'form', 'factor']).gain_kept.mean().unstack().round(0)
    N[f'gain_kept_{model}'] = g.to_dict('index')
    b = be[(be.model == model)]
    N[f'bench_range_{model}'] = {f: (round(b[b.factor == f].rel_change.min(), 1), round(b[b.factor == f].rel_change.max(), 1)) for f in (0.5, 1.0, 1.5, 2.0)}
    N[f'bench_base_{model}'] = round(float(b.base.iloc[0]), 1)
g = full[(full.task == 'gsm8k') & (full.seed == 42) & (full.factor == 0) & (full.form == 'logit')]
N['gsm8k_base_ended'] = {m: round(100 * float(x), 1) for m, x in zip(g.model, g.ended)}


# ---- Classification of the GSM8K answers lost under amplification (when the analysis table exists) -------------
def gsm8k_errors_table(ge):
    rows = []
    for model in (Q, P):
        for form in ('logit', 'weight'):
            g = ge[(ge.model == model) & (ge.seed == 42) & (ge.ckpt == 100) & (ge.form == form)].set_index('factor')
            for f in (1.5, 2.0, 3.0):
                if f not in g.index:
                    continue
                r = g.loc[f]
                rows.append(f'{"Qwen2.5-7B" if model == Q else "Phi-4-mini"} & {form.capitalize()} & {f:g} & {100 * r.at_one:.1f} & '
                            f'{100 * r.score:.1f} & {100 * r.ended:.0f} & {int(r.lost)} & {int(r.not_ended)} & '
                            f'{int(r.inconsistent)} & {int(r.consistent)} & {100 * r.bound:.1f} \\\\')
        if model == Q:
            rows.append(r'\midrule')
    return (r"""\begin{table*}[!t]
\centering
\caption{GSM8K answers correct at factor 1 and wrong under amplification, by kind of failure (seed 42).}
\label{tab:gsm8k-errors}
\setlength{\tabcolsep}{5.0pt}
\fontsize{7.5}{9.2}\selectfont
\begin{tabular}{llc ccc c ccc c}
\toprule
& & & \multicolumn{3}{c}{\textbf{Score and ending (\%%)}} & & \multicolumn{3}{c}{\textbf{Lost answers by kind}} & \\
\cmidrule(lr){4-6}\cmidrule(lr){8-10}
Model & Form & Factor & At 1 & Score & Ended & Lost & Cut & Wrong equation & Consistent & Bound (\%%) \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % '\n'.join(rows))


if os.path.exists(f'{A}/gsm8k_errors.csv'):
    ge = _paper(pd.read_csv(f'{A}/gsm8k_errors.csv'))
    write('tab_gsm8k_errors.tex', gsm8k_errors_table(ge))
    g = ge[(ge.ckpt == 100) & (ge.factor > 1)]
    N['gsm8k_errors'] = {f'{m}|s{s}|{fo}|{f:g}': dict(at_one=round(100 * a1, 1), score=round(100 * sc, 1), ended=round(100 * e, 1),
                                                       lost=int(lo), gained=int(ga), cut=int(ne), wrong_equation=int(inc),
                                                       consistent=int(co), bound=round(100 * b, 1),
                                                       bound_delta=(round(100 * bd, 1), round(100 * bl, 1), round(100 * bh, 1)))
                         for m, s, fo, f, a1, sc, e, lo, ga, ne, inc, co, b, bd, bl, bh in zip(
                             g.model, g.seed, g.form, g.factor, g.at_one, g.score, g.ended, g.lost, g.gained, g.not_ended,
                             g.inconsistent, g.consistent, g.bound, g.bound_delta, g.bound_delta_lo, g.bound_delta_hi)}


# ---- plausibility constraint and throughput (when their analysis tables exist) --------------------------------
def _opt(name):
    f = f'{A}/{name}.csv'
    return _paper(pd.read_csv(f)) if os.path.exists(f) else None


pl, th = _opt('plausibility'), _opt('throughput')
if pl is not None:
    # The table and the counts quoted in the text refer to the threshold of the main experiment; the other
    # thresholds are summarized separately.
    pl_all = pl
    pl = pl[(pl.alpha - 0.1).abs() < 1e-9]
    N['plaus_by_alpha'] = {f'{al:g}': dict(n=len(g), better_than_one=int((g.delta_lo > 0).sum()), worse_than_one=int((g.delta_hi < 0).sum()),
                                           best_delta=round(100 * float(g.delta.max()), 1), ended_min=round(100 * float(g.ended.min()), 1),
                                           scores={f'{t}|{f:g}': round(100 * float(v), 1) for (t, f), v in g[g.model == Q].groupby(['task', 'factor']).score.mean().items()})
                           for al, g in pl_all.groupby('alpha')}
    fac = sorted(pl.factor.unique())
    rows = []
    for model in (Q, P):
        for t in ('gsm8k', 'samsum'):
            g = pl[(pl.model == model) & (pl.task == t) & (pl.seed == 42)].set_index('factor')
            if g.empty:
                continue
            mname = 'Qwen2.5-7B' if model == Q else 'Phi-4-mini'
            rows.append(f'{mname} & {TL[t]} & Unconstrained & {100 * g.at_one.iloc[0]:.1f} & '
                        + ' & '.join(f1(100 * g.unconstrained[f]) if f in g.index else '--' for f in fac) + r' \\')
            rows.append(f' & & Constrained & {100 * g.at_one.iloc[0]:.1f} & '
                        + ' & '.join(f1(100 * g.score[f]) if f in g.index else '--' for f in fac) + r' \\')
        if model == Q:
            rows.append(r'\midrule')
    write('tab_plaus.tex', r"""\begin{table}[!t]
\centering
\caption{Own-task score (\%%) under logit-space amplification with and without the plausibility constraint (seed 42).}
\label{tab:plaus}
\setlength{\tabcolsep}{3.4pt}
\fontsize{7.5}{9.2}\selectfont
\begin{tabular}{lll c %s}
\toprule
Model & Task & Rule & 1 & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % ('c' * len(fac), ' & '.join(f'{f:g}' for f in fac), '\n'.join(rows)))
    N['plaus'] = dict(n=len(pl), better_than_one=int((pl.delta_lo > 0).sum()), worse_than_one=int((pl.delta_hi < 0).sum()),
                      best_delta=round(100 * float(pl.delta.max()), 1), best_delta_hi=round(100 * float(pl.delta_hi.max()), 1),
                      better_than_unconstrained=int((pl.delta_unconstrained_lo > 0).sum()),
                      worse_than_unconstrained=int((pl.delta_unconstrained_hi < 0).sum()),
                      identical_to_unconstrained=int((pl.delta_unconstrained.abs() < 1e-12).sum()),
                      ended_min=round(100 * float(pl.ended.min()), 1))
if th is not None:
    order = ['base', 'adapter', 'weight', 'weight_merged', 'logit', 'logit_plaus']
    lab = {'base': r'\shortstack[l]{Base model (LoRA\\attached, disabled)}', 'adapter': 'Adapter (factor 1)', 'weight': 'Weight space, active',
           'weight_merged': 'Weight space, merged', 'logit': 'Logit space', 'logit_plaus': 'Logit space, constrained'}
    bss = sorted(th.batch_size.unique())
    rows = []
    for c in order:
        cells = []
        for model in (Q, P):
            for b in bss:
                g = th[(th.model == model) & (th.config == c) & (th.batch_size == b)]
                cells.append(f'{g.tokens_per_s.iloc[0]:.1f} ({g.relative_to_adapter.iloc[0]:.2f})' if len(g) else '--')
        rows.append(f'{lab[c]} & ' + ' & '.join(cells) + r' \\')
    write('tab_throughput.tex', r"""\begin{table}[!t]
\centering
\caption{Decoding throughput in tokens per second (ratio to the adapter).}
\label{tab:throughput}
\setlength{\tabcolsep}{3pt}
\fontsize{7.5}{9.2}\selectfont
\begin{tabular}{l %s}
\toprule
 & %s \\
Configuration & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % ('c' * (2 * len(bss)),
       ' & '.join(r'\multicolumn{%d}{c}{%s}' % (len(bss), m) for m in ('Qwen2.5-7B', 'Phi-4-mini')),
       ' & '.join(f'Batch {b}' for _ in (Q, P) for b in bss),
       '\n'.join(rows)))
    N['throughput'] = {f'{m.split("-")[0]}_{c}_b{b}': (float(g.tokens_per_s.iloc[0]), round(float(g.relative_to_adapter.iloc[0]), 2),
                                                        float(g.peak_gb.iloc[0]))
                       for (m, c, b), g in th.groupby(['model', 'config', 'batch_size'])}

# ---- equal divergence: the numbers quoted in the text ---------------------------------------------------------
e = eq[eq.factor_logit.notna()].copy()
e['d'] = 100 * e.weight_minus_logit; e['lo'] = 100 * e.diff_lo; e['hi'] = 100 * e.diff_hi
e['sig'] = (e.lo > 0) | (e.hi < 0)


def _eqstats(x):
    return dict(n=len(x), within2=int((x.d.abs() <= 2).sum()), median_abs=round(float(x.d.abs().median()), 2),
                max_abs=round(float(x.d.abs().max()), 1), significant=int(x.sig.sum()),
                weight_ahead=int((x.lo > 0).sum()), logit_ahead=int((x.hi < 0).sum()),
                ci_within2=int(((x.lo >= -2) & (x.hi <= 2)).sum()), ci_within3=int(((x.lo >= -3) & (x.hi <= 3)).sum()),
                ci_within5=int(((x.lo >= -5) & (x.hi <= 5)).sum()))


N['eqdiv_all'] = _eqstats(e)
N['eqdiv_Qwen'] = _eqstats(e[e.model == Q]); N['eqdiv_Phi'] = _eqstats(e[e.model == P])
N['eqdiv_upto_1.25'] = _eqstats(e[e.factor_weight <= 1.25])
N['eqdiv_matched_0.9_1.1'] = _eqstats(e[e.factor_logit.between(0.9, 1.1)])
N['eqdiv_matched_elsewhere'] = _eqstats(e[~e.factor_logit.between(0.9, 1.1)])
N['eqdiv_above_10'] = [(r.model, r.task, int(r.seed), r.factor_weight, round(r.d, 1)) for r in e[e.d.abs() > 10].itertuples()]
ms = e[e.model == Q].groupby(['task', 'factor_weight']).d.mean()
N['eqdiv_Qwen_seed_means'] = dict(n=len(ms), within2=int((ms.abs() <= 2).sum()), outside=[(k, round(v, 1)) for k, v in ms[ms.abs() > 2].items()])
N['eqdiv_sig_Qwen_max_weight_ahead'] = round(float(e[(e.model == Q) & (e.lo > 0)].d.max()), 1) if ((e.model == Q) & (e.lo > 0)).any() else None
ps = e[(e.model == P) & e.sig]
N['eqdiv_sig_Phi_above1'] = dict(logit_ahead=int(((ps.hi < 0) & (ps.factor_weight > 1)).sum()),
                                 on_gsm8k_samsum_from_1_5=int(((ps.hi < 0) & (ps.factor_weight >= 1.5) & ps.task.isin(['gsm8k', 'samsum'])).sum()))
for model in (Q, P):
    x = e[e.model == model]
    N[f'matched_range_{model}'] = {w: (round(float(x[x.factor_weight == w].factor_logit.min()), 2), round(float(x[x.factor_weight == w].factor_logit.max()), 2))
                                   for w in sorted(x.factor_weight.unique())}
# Width of the logit-space grid interval that contains each matched factor.
widths = []
for r in e.itertuples():
    g = np.sort(kl[(kl.model == r.model) & (kl.task == r.task) & (kl.seed == r.seed) & (kl.ckpt == 100) & (kl.form == 'logit')].factor.unique())
    i = min(max(int(np.searchsorted(g, r.factor_logit)), 1), len(g) - 1)
    widths.append(g[i] - g[i - 1])
e['width'] = widths
N['eqdiv_interval_width'] = {f'{w:g}': int(c) for w, c in e.width.round(3).value_counts().sort_index().items()}
N['eqdiv_logit_grid'] = sorted(float(x) for x in kl[(kl.model == Q) & (kl.form == 'logit') & (kl.seed == 42) & (kl.task == 'samsum')].factor.unique())


# ---- Agreement at equal divergence by range of the weight-space factor and by width of the grid interval -----------
def eq_summary_table(e):
    """Return the summary of the comparisons at equal divergence.

    The rows of the first block partition the comparisons by the weight-space factor, and those of the second block
    by the width of the logit-space grid interval in which the matched factor is interpolated.
    """
    def row(label, x):
        s = _eqstats(x)
        return (f'{label} & {s["n"]} & {s["within2"]} & {s["median_abs"]:.2f} & {s["max_abs"]:.1f} & '
                f'{s["ci_within2"]} & {s["significant"]} \\\\')

    w = e.factor_weight
    rows = [row('$\\lambda_w$ 0.05 to 0.25', e[w <= 0.25]),
            row('$\\lambda_w$ 0.5 to 1.25', e[(w > 0.25) & (w <= 1.25)]),
            row('$\\lambda_w$ 1.5 and 2', e[(w > 1.25) & (w <= 2)]),
            row('$\\lambda_w$ 3', e[w > 2]),
            r'\midrule',
            row('Grid interval 0.05', e[e.width.round(3) == 0.05]),
            row('Grid interval 0.1', e[e.width.round(3) == 0.1]),
            row('Grid interval $\\geq$ 0.25', e[e.width.round(3) >= 0.25]),
            r'\midrule',
            row('All comparisons', e)]
    return (r"""\begin{table}[!t]
\centering
\caption{Agreement of the two forms at equal divergence, by weight-space factor and by grid interval.}
\label{tab:eqdiv-summary}
\setlength{\tabcolsep}{3.2pt}
\fontsize{7.5}{9.2}\selectfont
\begin{tabular}{l cc cc cc}
\toprule
& & \textbf{Within} & \multicolumn{2}{c}{\textbf{Difference}} & \textbf{Interval} & \\
\cmidrule(lr){4-5}
Comparisons & $n$ & \textbf{2} & Median & Largest & \textbf{within 2} & Signif. \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % '\n'.join(rows))


write('tab_eqdiv_summary.tex', eq_summary_table(e))
N['eqdiv_by_factor'] = {k: _eqstats(x) for k, x in (('0.05-0.25', e[e.factor_weight <= 0.25]),
                                                    ('0.5-1.25', e[(e.factor_weight > 0.25) & (e.factor_weight <= 1.25)]),
                                                    ('1.5-2', e[(e.factor_weight > 1.25) & (e.factor_weight <= 2)]),
                                                    ('3', e[e.factor_weight > 2]))}
N['eqdiv_by_width'] = {k: _eqstats(x) for k, x in (('0.05', e[e.width.round(3) == 0.05]), ('0.1', e[e.width.round(3) == 0.1]),
                                                   ('0.25+', e[e.width.round(3) >= 0.25]))}
out2 = e[e.d.abs() > 2]
N['eqdiv_outside2'] = dict(n=len(out2), above_one=int((out2.factor_weight > 1).sum()), by_task=out2.task.value_counts().to_dict())

# ---- Sensitivity of the matched factor to the items on which the divergence is measured -------------------------
ks = _opt('kl_sensitivity')
if ks is not None:
    w = ks.boot_hi - ks.boot_lo
    d_lo, d_hi, d = 100 * ks.diff_at_lo, 100 * ks.diff_at_hi, 100 * ks['diff']
    shift = pd.concat([(d_lo - d).abs(), (d_hi - d).abs()], axis=1).max(axis=1)
    N['kl_sensitivity'] = dict(n=len(ks), items=sorted(int(x) for x in ks['items'].unique()),
                               width_median=round(float(w.median()), 3), width_p90=round(float(w.quantile(0.9)), 3),
                               width_max=round(float(w.max()), 3), failed_draws=int(ks.boot_failed.sum()),
                               score_shift_median=round(float(shift.median()), 2), score_shift_max=round(float(shift.max()), 1),
                               within2=int((d.abs() <= 2).sum()),
                               within2_at_both_ends=int(((d_lo.abs() <= 2) & (d_hi.abs() <= 2)).sum()),
                               outside2_at_both_ends=int(((d_lo.abs() > 2) & (d_hi.abs() > 2)).sum()),
                               width_by_factor={f'{k:g}': round(float(v), 3) for k, v in w.groupby(ks.factor_weight).median().items()},
                               widest=[(r.model, r.task, int(r.seed), r.factor_weight, round(r.factor_logit, 2), round(r.boot_lo, 2),
                                        round(r.boot_hi, 2)) for r in ks.assign(w=w).sort_values('w').tail(3).itertuples()])


# ---- Alignment with the divergence measured in other contexts and with other measures -----------------------------
dc = _opt('divergence_contexts')
if dc is not None and len(dc):
    info = {}
    for (context, measure), g in dc.groupby(['context', 'measure']):
        m = g.dropna(subset=['factor_logit', 'factor_logit_reference'])
        shift = (m.factor_logit - m.factor_logit_reference).abs()
        d, dr = 100 * m['diff'], 100 * m.diff_reference
        info[f'{context}|{measure}'] = dict(comparisons=len(g), matched=int(g.factor_logit.notna().sum()), compared=len(m),
                                            adapters=int(g.groupby(['model', 'task', 'seed']).ngroups),
                                            shift_median=round(float(shift.median()), 3) if len(m) else None,
                                            shift_p90=round(float(shift.quantile(0.9)), 3) if len(m) else None,
                                            shift_max=round(float(shift.max()), 3) if len(m) else None,
                                            within2=int((d.abs() <= 2).sum()), within2_reference=int((dr.abs() <= 2).sum()),
                                            same_side=int(((d.abs() <= 2) == (dr.abs() <= 2)).sum()),
                                            diff_change_median=round(float((d - dr).abs().median()), 2) if len(m) else None,
                                            diff_change_max=round(float((d - dr).abs().max()), 1) if len(m) else None)
    N['divergence_contexts'] = info


# ---- Latency and memory across batch sizes, contexts, output lengths and GPUs ---------------------------------------
la = _opt('latency')
if la is not None and len(la):
    info = {}
    for (gpu, model), g in la.groupby(['gpu', 'model']):
        ok = g[~g.oom.astype(bool)]
        w = ok.pivot_table(index=['context', 'batch_size', 'new_tokens'], columns='config',
                           values=['tokens_per_s', 'peak_gb', 'first_token_s'])
        r = dict(conditions=int(g.groupby(['context', 'batch_size', 'new_tokens']).ngroups), gpu_gb=float(g.gpu_gb.iloc[0]),
                 dtype=str(g.dtype.iloc[0]), context_tokens={c: round(float(v), 0) for c, v in g.groupby('context').context_tokens.mean().items()},
                 oom=sorted(f'{c}|{x}|b{b}|n{n}' for c, x, b, n in g[g.oom.astype(bool)][['config', 'context', 'batch_size', 'new_tokens']].itertuples(index=False)))
        for name, num, den, col in (('weight_over_logit_speed', 'weight', 'logit', 'tokens_per_s'), ('logit_over_weight_memory', 'logit', 'weight', 'peak_gb'),
                                    ('logit_over_weight_first_token', 'logit', 'weight', 'first_token_s'),
                                    ('plain_over_disabled_speed', 'base_plain', 'base', 'tokens_per_s'),
                                    ('merged_over_plain_speed', 'weight_merged', 'base_plain', 'tokens_per_s')):
            if col in w and num in w[col] and den in w[col]:
                q = (w[col][num] / w[col][den]).dropna()
                if len(q):
                    r[name] = dict(n=len(q), min=round(float(q.min()), 2), median=round(float(q.median()), 2), max=round(float(q.max()), 2))
        if 'peak_gb' in w:
            r['peak_gb_max'] = {c: round(float(w['peak_gb'][c].max()), 1) for c in w['peak_gb']}
        info[f'{model}|{gpu}'] = r
    N['latency'] = info


# ---- Other test items: the rest of the test sets and independent samples -------------------------------------------
ts = _opt('test_sets')
if ts is not None and len(ts):
    info = {}
    for (subset, task), g in ts[ts.ckpt == 100].groupby(['subset', 'task']):
        ref = g.score_all if subset == 'rest' else g.score_subset
        gap = 100 * (ref - g.score_main).abs()
        r = dict(points=len(g), adapters=int(g.groupby(['model', 'seed']).ngroups), items=sorted(int(x) for x in g.n_subset.unique()),
                 gap_median=round(float(gap.median()), 2), gap_max=round(float(gap.max()), 1))
        up = g[g.factor > 1]
        col = 'delta_all' if subset == 'rest' else 'delta_subset'
        if len(up) and col in up:
            r.update(amp_n=len(up), amp_gains=int((up[col + '_lo'] > 0).sum()), amp_losses=int((up[col + '_hi'] < 0).sum()),
                     amp_best=round(100 * float(up[col].max()), 1))
        info[f'{subset}|{task}'] = r
    N['test_sets'] = info
    samples = ts[ts.subset.str.startswith('sample') & (ts.ckpt == 100)]
    if len(samples):
        k = ['model', 'task', 'seed', 'form', 'factor']
        allv = pd.concat([samples[k + ['score_subset']].rename(columns={'score_subset': 'score'}),
                          samples.drop_duplicates(k)[k + ['score_main']].rename(columns={'score_main': 'score'})])
        sdv = 100 * allv.groupby(k).score.std()
        N['test_samples_sd'] = dict(points=len(sdv), samples=int(samples.subset.nunique()) + 1, sd_median=round(float(sdv.median()), 2),
                                    sd_max=round(float(sdv.max()), 2))
bb = _opt('bench_blocks')
if bb is not None and len(bb):
    w = bb.pivot_table(index=['model', 'task', 'seed', 'form', 'factor'], columns='block', values='rel_change')
    if 0 in w and 1 in w:
        N['bench_blocks'] = dict(points=len(w), base={int(b): round(float(v), 1) for b, v in bb.groupby('block').base.mean().items()},
                                 rel_change_gap_median=round(float((w[1] - w[0]).abs().median()), 2),
                                 rel_change_gap_max=round(float((w[1] - w[0]).abs().max()), 1))


# ---- Variation between disjoint halves of the test items ----------------------------------------------------------
sc, sa, se = _opt('subset_curves'), _opt('subset_amplification'), _opt('subset_equal_divergence')
if sc is not None:
    N['subsets_curves'] = dict(points=len(sc), items=sorted(int(x) for x in sc.n.unique()),
                               half_sd_median=round(100 * float(sc.half_sd.median()), 2), half_sd_max=round(100 * float(sc.half_sd.max()), 2),
                               gap_median=round(100 * float(sc.gap_median.median()), 2), gap_p95_max=round(100 * float(sc.gap_p95.max()), 1),
                               half_sd_by_task={t: round(100 * float(v), 2) for t, v in sc.groupby('task').half_sd.median().items()})
if sa is not None:
    N['subsets_amplification'] = dict(comparisons=len(sa), gain_in_both_max=round(float(sa.gain_in_both.max()), 3),
                                      gain_in_both_above_half=int((sa.gain_in_both > 0.5).sum()),
                                      loss_in_both_above_half=int((sa.loss_in_both > 0.5).sum()),
                                      top=[(r.model, r.task, int(r.seed), r.form, r.factor, round(100 * r.delta, 1), round(r.gain_in_both, 3))
                                           for r in sa.sort_values('gain_in_both').tail(3).itertuples()])
if se is not None:
    N['subsets_equal_divergence'] = dict(comparisons=len(se), within2=int(se.within2.sum()),
                                         same_side_median=round(float(se.same_side_in_both.median()), 3),
                                         same_side_above_half=int((se.same_side_in_both > 0.5).sum()),
                                         same_side_within2_median=round(float(se[se.within2].same_side_in_both.median()), 3),
                                         half_sd_median=round(100 * float(se.half_sd.median()), 2))


# ---- Sensitivity to the rank of the adapter ------------------------------------------------------------------------
ranks = {}
for tag_ in sorted(set(cv_all.model) - {Q, P}):
    if tag_.startswith(Q + '-r') and tag_[len(Q) + 2:].isdigit():
        ranks[int(tag_[len(Q) + 2:])] = tag_
if ranks:
    ranks[8] = Q
    info = {}
    for rank, tag_ in sorted(ranks.items()):
        c = cv_all[(cv_all.model == tag_) & (cv_all.seed == 42) & (cv_all.ckpt == 100)]
        e = eq_all[(eq_all.model == tag_) & (eq_all.seed == 42) & eq_all.factor_logit.notna()]
        a_ = am_all[(am_all.model == tag_) & (am_all.seed == 42) & (am_all.ckpt == 100)]
        g_ = att_all[(att_all.model == tag_) & (att_all.seed == 42)]
        per = {}
        for t in TASKS:
            ct = c[c.task == t]
            if ct.empty:
                continue
            one = ct[(ct.factor == 1.0) & (ct.form == 'weight')].score
            et, at_, gt = e[e.task == t], a_[a_.task == t], g_[(g_.task == t) & (g_.factor == 0.5)]
            per[t] = dict(at_one=round(100 * float(one.iloc[0]), 1) if len(one) else None,
                          gain_kept_half={f: round(float(v), 0) for f, v in gt.groupby('form').gain_kept.mean().items()},
                          matched={f'{w:g}': round(float(v), 2) for w, v in et.set_index('factor_weight').factor_logit.items()
                                   if w in (0.25, 0.5, 2.0)},
                          eq_n=len(et), eq_within2=int((et.weight_minus_logit.abs() <= 0.02).sum()),
                          eq_largest=round(100 * float(et.weight_minus_logit.abs().max()), 1) if len(et) else None,
                          amp_n=len(at_), amp_gains=int((at_.delta_lo > 0).sum()), amp_losses=int((at_.delta_hi < 0).sum()),
                          amp_best=round(100 * float(at_.delta.max()), 1) if len(at_) else None)
        info[rank] = per
    N['rank'] = info


# ---- Validation loss along training (appendix) --------------------------------------------------------------------
def fig_loss(lc):
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9))
    main = lc[lc.run == 'main']
    for c, t in enumerate(TASKS):
        ax = axes[c]
        # The run that saved the earlier checkpoints: its training loss and its validation loss at those checkpoints.
        again = lc[(lc.run == 'rerun') & (lc.model == Q) & (lc.task == t) & (lc.step > 0)].sort_values('step')
        h = again[again.kind == 'training']
        if len(h):
            ax.plot(h.step, h.loss, color='#555555', ls=':', lw=0.8, label='Training loss' if c == 0 else None)
        ck = again[(again.kind == 'validation') & again.checkpoint.notna()]
        ax.plot(ck.step, ck.loss, ls='', marker='o', ms=2.6, mfc='white', color='#2a78d6')
        for model, color, style, lab in ((Q, '#2a78d6', '-', 'Qwen2.5-7B'), (P, '#eb6834', '--', 'Phi-4-mini')):
            g = main[(main.model == model) & (main.task == t) & (main.step > 0)]
            for i, (_, h) in enumerate(g[g.kind == 'validation'].groupby('seed')):
                h = h.sort_values('step')
                ax.plot(h.step, h.loss, color=color, ls=style, lw=1.0, label=lab if i == 0 else None)
                ck = h[h.checkpoint.notna()]
                ax.plot(ck.step, ck.loss, ls='', marker='o', ms=2.6, color=color)
            for _, h in g[g.kind == 'training'].groupby('seed'):
                h = h.sort_values('step')
                ax.plot(h.step, h.loss, color=color, ls=':', lw=0.7, alpha=0.7)
        ax.set_title(TL[t]); ax.set_xlabel('Optimizer step')
        if c == 0:
            ax.set_ylabel('Validation loss')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc='upper center', ncol=len(l))
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(os.path.join(OUT, 'images', 'fig_loss.pdf')); plt.close(fig)


lc = _opt('loss_curves')
if lc is not None:
    if 'run' not in lc.columns:
        lc['run'] = 'main'
    fig_loss(lc)
    v = lc[(lc.kind == 'validation') & (lc.run == 'main')]
    info = {}
    for (model, task, seed), h in v.groupby(['model', 'task', 'seed']):
        h = h.sort_values('step'); first, last = h.loss.iloc[0], h.loss.iloc[-1]
        r = dict(start=round(float(first), 3), final=round(float(last), 3), last_change=round(float(last - h.loss.iloc[-2]), 4),
                 last_interval=int(h.step.iloc[-1] - h.step.iloc[-2]))
        for x in h[h.checkpoint.notna()].itertuples():
            r[f'share_at_{int(x.checkpoint)}'] = round(float(100 * (first - x.loss) / (first - last)), 1)
        info[f'{model}|{task}|s{seed}'] = r
    N['loss'] = info
    N['loss_last_change_max'] = round(max(abs(r['last_change']) for r in info.values()), 4)
    N['loss_training_recorded'] = sorted(f'{m}|{t}|s{s}' for (m, t, s), _ in lc[lc.kind == 'training'].groupby(['model', 'task', 'seed']))
    again = {}
    for (model, task, seed), h in lc[(lc.kind == 'validation') & (lc.run == 'rerun')].groupby(['model', 'task', 'seed']):
        h = h.sort_values('step'); first, last = h.loss.iloc[0], h.loss.iloc[-1]
        again[f'{model}|{task}|s{seed}'] = dict(start=round(float(first), 3), final=round(float(last), 3),
                                                **{f'share_at_{int(x.checkpoint)}': round(float(100 * (first - x.loss) / (first - last)), 1)
                                                   for x in h[h.checkpoint.notna()].itertuples()})
    N['loss_rerun'] = again
rr = _opt('rerun')
if rr is not None and len(rr):
    N['rerun'] = {f'{r.task}': dict(rerun=round(100 * r.score_rerun, 1), main=round(100 * r.score_main, 1), items_changed=int(r.items_changed), n=int(r.n))
                  for r in rr.itertuples()}

# ---- share of each answer among the gold labels and the predictions of the base model (multiple choice) ---------
for model in (Q, P):
    for t in ('pubmedqa', 'yelp5'):
        f = os.path.join(A, '..', 'scores', f'{model}__{t}__s42', 'own__logit.csv')
        if os.path.exists(f):
            d = pd.read_csv(f, dtype={'gold': str, 'pred': str})
            d = d[d.factor == 0]
            N[f'labels_{model}_{t}'] = dict(gold={k: round(100 * v, 1) for k, v in d.gold.value_counts(normalize=True).items()},
                                            base_pred={k: round(100 * v, 1) for k, v in d.pred.value_counts(normalize=True).items()},
                                            base_macro_f1=None)
mf = full[(full.seed == 42) & full.task.isin(['pubmedqa', 'yelp5']) & full.factor.isin([0, 1]) & (full.form == 'logit')]
N['macro_f1'] = {f'{r.model}_{r.task}_{r.factor:g}': round(100 * float(r.macro_f1), 1) for r in mf.itertuples()} if 'macro_f1' in mf else {}

with open(os.path.join(OUT, 'numbers.txt'), 'w') as f:
    for k, v in N.items():
        f.write(f'{k}: {v}\n')
print(open(os.path.join(OUT, 'numbers.txt')).read())
