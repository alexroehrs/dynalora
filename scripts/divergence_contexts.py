"""Divergence of a scaled adapter from its base model in three contexts and with three measures.

``scripts/eval_task.py`` measures the divergence used to align the two forms of scaling as the Kullback-Leibler
divergence KL(p_scaled || p_base), under teacher forcing on the reference answers of the task. This script measures
it again, for the same adapter and the same factors, in the contexts below and with three measures, so that the
dependence of the alignment on both choices can be examined:

* ``reference``  the reference answers of the first ``--items`` test items (the context of ``scripts/eval_task.py``);
* ``generated``  the answer that each point generated itself, read from ``own__<form>__outputs.jsonl`` (and from the
                 file of regenerated answers, when present) and tokenized again; generation tasks only, since on a
                 multiple-choice task the divergence is measured at the answer positions of the same prompt;
* ``unrelated``  passages of running text unrelated to the task (the LAMBADA test passages), without the chat
                 template: the first ``--unrelated_context`` tokens are the context and the next
                 ``--unrelated_tokens`` tokens the continuation.

The measures are KL(p_scaled || p_base), the reverse divergence KL(p_base || p_scaled) and the Jensen-Shannon
divergence, each summed over the positions of the continuation.

Output, in ``--out_dir`` (the score directory of the adapter): ``div__<form>.csv`` with one row per context, item
and factor: ``n_tok``, ``kl_sum``, ``rkl_sum`` and ``js_sum``. The factors are those of ``kl__<form>.csv``; in the
``generated`` context they are restricted to the factors at which answers were generated. Resumable: a context and
factor whose rows are all present is skipped.

Example (Colab, A100):
    python scripts/divergence_contexts.py --model Qwen/Qwen2.5-7B-Instruct --task samsum \
        --adapter_dir $A/Qwen2.5-7B-Instruct__samsum__s42 --out_dir $S/Qwen2.5-7B-Instruct__samsum__s42
"""
import argparse
import json
import os
import random
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dynalora import tasks as T  # noqa: E402
from dynalora.taskeval import TaskModel  # noqa: E402

CONTEXTS = ['reference', 'generated', 'unrelated']


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


def unrelated_passages(n, smoke=False):
    """Return ``n`` passages of running text unrelated to the tasks."""
    if smoke:
        words = ['river', 'stone', 'winter', 'garden', 'letter', 'window', 'road', 'evening', 'bread', 'silence']
        rng = random.Random(7)
        return [' '.join(rng.choice(words) for _ in range(60)) for _ in range(n)]
    from datasets import load_dataset
    ds = load_dataset('EleutherAI/lambada_openai', 'default', split='test')
    return [ds[i]['text'] for i in range(min(n, len(ds)))]


def generated_texts(out_dir, form):
    """Return the answers generated in one form as ``{(factor, item): text}``; a regenerated answer replaces the
    answer it continues."""
    texts = {}
    for name in (f'own__{form}__outputs.jsonl', f'own__{form}__ext_outputs.jsonl'):
        path = os.path.join(out_dir, name)
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    o = json.loads(line)
                    texts[(float(o['factor']), str(o['item']))] = o['text']
    return texts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--adapter_dir', required=True)
    ap.add_argument('--task', required=True, choices=sorted(T.TASKS))
    ap.add_argument('--out_dir', required=True, help='score directory of the adapter')
    ap.add_argument('--contexts', nargs='+', default=CONTEXTS, choices=CONTEXTS)
    ap.add_argument('--forms', nargs='+', default=['logit', 'weight'], choices=['logit', 'weight'])
    ap.add_argument('--items', type=int, default=200)
    ap.add_argument('--n_test', type=int, default=500)
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--max_input_tokens', type=int, default=900)
    ap.add_argument('--unrelated_context', type=int, default=32)
    ap.add_argument('--unrelated_tokens', type=int, default=96)
    ap.add_argument('--lambdas', nargs='+', type=float, default=None, help='logit-space factors (default: those of kl__logit.csv)')
    ap.add_argument('--lambdas_weight', nargs='+', type=float, default=None,
                    help='weight-space factors (default: those of kl__weight.csv)')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()

    if a.smoke:
        from dynalora.smoke import smoke_chat_setup
        a.model = smoke_chat_setup(os.path.join(a.out_dir, '_smoke_model'))
        a.n_test, a.items, a.batch_size, a.max_input_tokens = 12, 6, 4, 64
        a.unrelated_context, a.unrelated_tokens = 8, 12
        T.TASKS['gsm8k']['max_new_tokens'] = T.TASKS['samsum']['max_new_tokens'] = 8
    spec = T.spec(a.task)
    given = {'logit': a.lambdas, 'weight': a.lambdas_weight}
    grids = {}
    for form in a.forms:
        if given[form] is not None:
            grids[form] = sorted(float(x) for x in given[form])
            continue
        path = os.path.join(a.out_dir, f'kl__{form}.csv')
        if not os.path.exists(path):
            raise SystemExit(f'{path} not found (run scripts/eval_task.py with --kl_items first, or give the factors)')
        grids[form] = sorted(float(x) for x in pd.read_csv(path).factor.unique())

    examples = T.load_examples(a.task, 'test', n=a.n_test, smoke=a.smoke)[:a.items]
    ids = [str(e['id']) for e in examples]
    out = {form: os.path.join(a.out_dir, f'div__{form}.csv') for form in a.forms}
    done = {}
    for form, path in out.items():
        done[form] = set()
        if os.path.exists(path):
            c = pd.read_csv(path).groupby(['context', 'factor']).size()
            done[form] = {(ctx, float(f)) for (ctx, f), k in c.items() if k >= len(ids)}

    tm = TaskModel(a.model, a.adapter_dir)
    tok = tm.tok
    contexts = [T.context_ids(tok, a.task, e['input'], a.max_input_tokens)[0] for e in examples]
    limit = spec.get('max_new_tokens', 8)

    def append(form, context, lam, names, conts, res):
        rows = [{'task': a.task, 'form': form, 'context': context, 'item': name, 'factor': lam, 'n_tok': len(c),
                 'kl_sum': r[0], 'rkl_sum': r[1], 'js_sum': r[2]} for name, c, r in zip(names, conts, res)]
        pd.DataFrame(rows).to_csv(out[form], mode='a', header=not os.path.exists(out[form]), index=False)

    def measure(form, context, lams, names, ctxs, conts):
        """Measure the three divergences of one set of continuations at the factors still to be done."""
        lams = [lam for lam in lams if (context, lam) not in done[form]]
        if not lams:
            return
        if form == 'logit':
            res = tm.divergences(ctxs, conts, 'logit', lams, a.batch_size)
            for lam in lams:
                append(form, context, lam, names, conts, [r[lam] for r in res])
        else:
            for lam in lams:
                tm.set_weight_scale(lam)
                try:
                    res = tm.divergences(ctxs, conts, 'weight', None, a.batch_size)
                finally:
                    tm.reset_weight_scale()
                append(form, context, lam, names, conts, [r[None] for r in res])
        log(f'{form} {context}: {len(lams)} factors, {len(names)} items')

    if 'reference' in a.contexts:
        conts = [T.answer_ids(tok, e['answer'], eot=True)[:limit] for e in examples]
        for form in a.forms:
            measure(form, 'reference', grids[form], ids, contexts, conts)

    if 'generated' in a.contexts and spec['kind'] != 'choice':
        eot = T.end_of_turn_id(tok)
        for form in a.forms:
            texts = generated_texts(a.out_dir, form)
            # The answers of the base model are not stored with the adapter, and the divergence at factor 0 is zero.
            for lam in [x for x in grids[form] if x != 0.0]:
                if not all((lam, i) in texts for i in ids):
                    continue
                conts = [(tok(texts[(lam, i)], add_special_tokens=False)['input_ids'] + [eot])[:limit] for i in ids]
                measure(form, 'generated', [lam], ids, contexts, conts)

    if 'unrelated' in a.contexts:
        ctxs, conts, names = [], [], []
        for k, text in enumerate(unrelated_passages(a.items, a.smoke)):
            t = tok(text, add_special_tokens=False)['input_ids']
            if len(t) > a.unrelated_context:
                ctxs.append(t[:a.unrelated_context])
                conts.append(t[a.unrelated_context:a.unrelated_context + a.unrelated_tokens])
                names.append(f'passage{k}')
        for form in a.forms:
            # A context and factor is complete when it holds one row per passage.
            c = pd.read_csv(out[form]) if os.path.exists(out[form]) else None
            if c is not None:
                k = c[c.context == 'unrelated'].groupby('factor').size()
                done[form] |= {('unrelated', float(f)) for f, m in k.items() if m >= len(names)}
            measure(form, 'unrelated', grids[form], names, ctxs, conts)
    log(f'{a.out_dir}: done')


if __name__ == '__main__':
    main()
