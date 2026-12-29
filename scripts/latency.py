"""Latency and memory of the two forms of scaling across batch sizes, context lengths and output lengths.

``scripts/throughput.py`` measures the decoding throughput at one context length and one output length. This
script extends the measurement to the conditions that determine the cost of a deployment: the batch size, the
length of the context, the number of generated tokens, and the GPU. One batch is decoded greedily per
measurement (stop tokens ignored, so that every configuration decodes the same number of tokens) for

* ``base_plain``     the base model loaded without LoRA modules;
* ``base``           the base model with the LoRA modules attached and disabled (factor 0);
* ``adapter``        the adapter as trained (factor 1), LoRA modules active and not merged;
* ``weight``         weight-space scaling at ``--factor`` (LoRA modules active and not merged);
* ``logit``          logit-space scaling at ``--factor`` (two passes, one key-value cache per pass);
* ``weight_merged``  weight-space scaling at ``--factor`` with the scaled update merged into the weights.

Contexts: ``task`` uses the inputs of ``--task`` as they are; ``long`` concatenates inputs until the context
holds ``--long_tokens`` tokens. For every configuration, context, batch size and output length, ``--out`` receives
one row per repetition: ``first_token_s`` (time to the first generated token, which includes the processing of
the context), ``seconds`` (end-to-end latency of the batch), ``tokens_per_s``, ``peak_gb`` (peak GPU memory
allocated) and ``oom`` (the measurement exceeded the memory of the GPU, in which case the other columns are
empty). The file is written incrementally and measurements already present are skipped.

Example (Colab):
    python scripts/latency.py --model Qwen/Qwen2.5-7B-Instruct --task samsum \
        --adapter_dir $ADAPTERS/Qwen2.5-7B-Instruct__samsum__s42 --out $RESULTS/level4/latency/Qwen2.5-7B-Instruct__A100.csv
"""
import argparse
import gc
import os
import sys
import time

import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dynalora import tasks as T  # noqa: E402
from dynalora.taskeval import TaskModel  # noqa: E402
from eval_task import _append, log  # noqa: E402

CONFIGS = ['base_plain', 'base', 'adapter', 'weight', 'logit', 'weight_merged']
KEY = ['config', 'context', 'batch_size', 'new_tokens']


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timed(tm, ctx, form, lam, bs, new_tokens):
    _sync(); t0 = time.perf_counter()
    tm.greedy(ctx, form, lam, new_tokens, bs, stop=False)
    _sync()
    return time.perf_counter() - t0


def measure(tm, ctx, form, lam, new_tokens):
    """Return the time to the first token, the end-to-end latency and the peak GPU memory in GB of the greedy
    decoding of one batch, or ``None`` if the batch does not fit in the memory of the GPU."""
    cuda = torch.cuda.is_available()
    try:
        first = _timed(tm, ctx, form, lam, len(ctx), 1)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        total = _timed(tm, ctx, form, lam, len(ctx), new_tokens)
        return first, total, torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else float('nan')
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()


def contexts(tok, task, examples, kind, n, long_tokens, max_input_tokens):
    """Return ``n`` contexts of the task (``kind='task'``) or ``n`` contexts of ``long_tokens`` tokens built by
    concatenating the inputs of the task (``kind='long'``)."""
    if kind == 'task':
        return [T.context_ids(tok, task, e['input'], max_input_tokens)[0] for e in examples[:n]]
    out, k = [], 0
    for _ in range(n):
        text, size = '', 0
        while size < long_tokens:
            text += examples[k % len(examples)]['input'] + '\n\n'; k += 1
            size = len(tok(text, add_special_tokens=False)['input_ids'])
        out.append(T.context_ids(tok, task, text, long_tokens)[0])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--adapter_dir', required=True)
    ap.add_argument('--task', default='samsum', choices=sorted(T.TASKS))
    ap.add_argument('--out', required=True, help='CSV file')
    ap.add_argument('--factor', type=float, default=0.5)
    ap.add_argument('--configs', nargs='+', default=CONFIGS, choices=CONFIGS)
    ap.add_argument('--batch_sizes', nargs='+', type=int, default=[1, 4, 16, 32])
    ap.add_argument('--new_tokens', nargs='+', type=int, default=[64, 256, 512])
    ap.add_argument('--contexts', nargs='+', default=['task', 'long'], choices=['task', 'long'])
    ap.add_argument('--long_tokens', type=int, default=2048)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--max_input_tokens', type=int, default=900)
    ap.add_argument('--dtype', choices=['float16', 'bfloat16', 'float32'], default=None,
                    help='model dtype (default bfloat16 on GPU, float32 on CPU)')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        from dynalora.smoke import smoke_chat_setup
        a.model = smoke_chat_setup(os.path.join(os.path.dirname(os.path.abspath(a.out)), '_smoke_model'))
        a.batch_sizes, a.new_tokens, a.long_tokens, a.repeats, a.max_input_tokens = [1, 2], [2, 4], 48, 1, 32
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        d = pd.read_csv(a.out)
        done = {k for k, g in d.groupby(KEY) if len(g) >= a.repeats or g.oom.any()}
    grid = [(c, b, n) for c in a.contexts for b in a.batch_sizes for n in a.new_tokens]
    todo = {cfg: [g for g in grid if (cfg, *g) not in done] for cfg in a.configs}
    if not any(todo.values()):
        log(f'{a.out}: finished, skipped'); return

    cuda = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0) if cuda else 'cpu'
    gpu_gb = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1) if cuda else float('nan')
    dtype = getattr(torch, a.dtype) if a.dtype else None
    mtag = os.path.basename(a.model.rstrip('/'))
    examples = T.load_examples(a.task, 'test', n=max(4 * max(a.batch_sizes), 64), smoke=a.smoke)

    def run(tm, cfg, form, lam):
        ctx = {k: contexts(tm.tok, a.task, examples, k, max(a.batch_sizes), a.long_tokens, a.max_input_tokens) for k in a.contexts}
        # Warm-up pass, excluded from the measurement.
        measure(tm, ctx[a.contexts[0]][:1], form, lam, 2)
        for kind, bs, new in todo[cfg]:
            c = ctx[kind][:bs]
            common = dict(model=mtag, task=a.task, config=cfg, factor=lam, context=kind, batch_size=bs, new_tokens=new,
                          context_tokens=round(sum(len(x) for x in c) / len(c), 1), gpu=gpu, gpu_gb=gpu_gb,
                          dtype=str(tm.dtype).replace('torch.', ''))
            rows = []
            for rep in range(a.repeats):
                m = measure(tm, c, form, lam, new)
                if m is None:
                    rows.append(dict(common, repeat=rep, oom=True)); break
                first, total, peak = m
                rows.append(dict(common, repeat=rep, oom=False, first_token_s=round(first, 4), seconds=round(total, 4),
                                 tokens_per_s=round(bs * new / total, 2), peak_gb=round(peak, 2)))
            _append(a.out, rows)
            if rows[-1]['oom']:
                log(f'{cfg} {kind} batch {bs}, {new} tokens: out of memory')
            else:
                s = sorted(r['seconds'] for r in rows)
                log(f'{cfg} {kind} batch {bs}, {new} tokens: {s[len(s) // 2]:.2f} s, peak {max(r["peak_gb"] for r in rows):.1f} GB')

    if todo.get('base_plain'):
        tm = TaskModel(a.model, dtype=dtype)
        run(tm, 'base_plain', 'logit', 0.0)
        del tm; gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    rest = [c for c in a.configs if c != 'base_plain' and todo[c]]
    if rest:
        tm = TaskModel(a.model, a.adapter_dir, dtype=dtype)
        for cfg, form, lam in (('base', 'logit', 0.0), ('adapter', 'logit', 1.0), ('weight', 'weight', a.factor),
                               ('logit', 'logit', a.factor)):
            if cfg in rest:
                run(tm, cfg, form, lam)
        if 'weight_merged' in rest:
            # This configuration is measured last because merging replaces the adapted model.
            tm.set_weight_scale(a.factor)
            tm.model = tm.model.merge_and_unload()
            tm.has_adapter, tm._lora_layers, tm._base_scaling = False, [], []
            run(tm, 'weight_merged', 'logit', 0.0)


if __name__ == '__main__':
    main()
