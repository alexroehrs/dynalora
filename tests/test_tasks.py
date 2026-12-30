"""Task-adapter study: task metrics, chat format, scoring and greedy decoding under both forms of
scaling, and the training and evaluation scripts end to end on a random tiny chat model."""
import json
import os
import subprocess
import sys

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from dynalora import tasks as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope='module')
def tm(tmp_path_factory):
    from transformers import AutoTokenizer, GPT2LMHeadModel
    from dynalora.smoke import smoke_chat_setup
    from conftest import _adapter
    from dynalora.taskeval import TaskModel
    tmp = str(tmp_path_factory.mktemp('tasks'))
    mdir = smoke_chat_setup(tmp)
    adir = os.path.join(tmp, 'adapters', 'a')
    torch.manual_seed(0)
    _adapter(GPT2LMHeadModel.from_pretrained(mdir), ['c_attn', 'c_proj'], adir)
    AutoTokenizer.from_pretrained(mdir).save_pretrained(adir)
    m = TaskModel(mdir, adir, device='cpu', dtype=torch.float32)
    m.stop_ids = T.stop_ids(m.tok)
    return m


def _contexts(tm, task='gsm8k', n=5):
    ex = T.load_examples(task, 'test', n=n, smoke=True)
    return ex, [T.context_ids(tm.tok, task, e['input'], 64)[0] for e in ex]


# ---- metrics and format ------------------------------------------------------------------------------
def test_numbers_and_gsm8k():
    assert T.normalize_number('1,234.50') == '1234.5'
    assert T.normalize_number('$72') == '72' and T.normalize_number('18.0') == '18'
    assert T.gsm8k_prediction('3 + 4 = 7\n#### 7') == '7'
    assert T.gsm8k_prediction('so the answer is 12 apples') == '12'
    assert T.gsm8k_prediction('no number') is None
    assert T.gsm8k_gold('x <<1+1=2>> y\n#### 2') == '2'
    assert T.clean_gsm8k_answer('a <<48/2=24>>24 b') == 'a 24 b'
    assert T.score_output('gsm8k', 'work\n#### 5', 'w\n#### 5')['em'] == 1.0
    assert T.score_output('gsm8k', 'work\n#### 6', 'w\n#### 5')['em'] == 0.0


def test_equation_errors():
    assert T.equation_errors('3000-1000=$2000 so 2000*.1=$200') == (2, 0)
    # The conventional operator precedence gives 1490.
    assert T.equation_errors('The total is 50+120*12 = 1440') == (1, 1)
    assert T.equation_errors('52/12=4.33, 10 x $6.50 = $65 and 1,200/3=400') == (3, 0)
    assert T.equation_errors('4+3=8 feet and 2*3=6') == (2, 1)
    assert T.equation_errors('no equation here, 5/0=1') == (0, 0)


def test_rouge_f1_and_repetition():
    r = T.score_output('samsum', 'the cat sat', 'the cat sat')
    assert r['rougeL'] == pytest.approx(1.0) and r['rouge2'] == pytest.approx(1.0)
    assert T.score_output('samsum', 'dogs run', 'the cat sat')['rouge1'] == 0.0
    assert T.macro_f1(['a', 'b', 'a'], ['a', 'b', 'b'], ['a', 'b']) == pytest.approx((2 / 3 + 2 / 3) / 2)
    assert T.repeated_bigram_share([1, 2, 1, 2, 1, 2]) == pytest.approx(1 - 2 / 5)
    assert T.repeated_bigram_share([1]) == 0.0


def test_smoke_examples_and_chat_format(tm):
    for task in T.TASKS:
        tr, te = T.load_examples(task, 'train', smoke=True), T.load_examples(task, 'test', smoke=True)
        assert len(tr) == 48 and len(te) == 12 and {'id', 'input', 'answer'} <= set(tr[0])
        if T.spec(task)['kind'] == 'choice':
            assert all(e['answer'] in T.spec(task)['options'] for e in tr + te)
    tok = tm.tok
    assert T.end_of_turn_id(tok) == tok.convert_tokens_to_ids('<|im_end|>')
    ids, tr = T.context_ids(tok, 'yelp5', 'Review: ' + 'good ' * 200, max_input_tokens=20)
    assert tr and T.spec('yelp5')['instruction'] in tok.decode(ids)
    ids2, tr2 = T.context_ids(tok, 'yelp5', 'Review: good', max_input_tokens=20)
    assert not tr2 and len(ids2) < len(ids)
    assert T.answer_ids(tok, 'yes')[-1] == T.end_of_turn_id(tok)
    assert T.lora_targets_for(tm.model, 'gpt2') == ['c_attn', 'c_proj']


# ---- scoring -----------------------------------------------------------------------------------------
def test_answer_logliks_match_manual_and_batching(tm):
    ex, ctx = _contexts(tm)
    ans = [T.answer_ids(tm.tok, e['answer']) for e in ex]
    lams = [0.0, 0.5, 1.0, 2.0]
    one = tm.answer_logliks(ctx, ans, 'logit', lams, batch_size=1)
    many = tm.answer_logliks(ctx, ans, 'logit', lams, batch_size=4)
    for a, b in zip(one, many):
        for lam in lams:
            assert a[lam][0] == pytest.approx(b[lam][0], abs=2e-3)
            assert a[lam][1] == pytest.approx(b[lam][1], abs=2e-3)
    # Manual computation for the first item.
    ids = torch.tensor([ctx[0] + ans[0]])
    with torch.no_grad():
        with tm.model.disable_adapter():
            yb = tm.model(input_ids=ids).logits[0].float()
        ya = tm.model(input_ids=ids).logits[0].float()
    n = len(ans[0]); sl = slice(len(ctx[0]) - 1, len(ctx[0]) - 1 + n); tgt = torch.tensor(ans[0])
    for lam in lams:
        lp = F.log_softmax(yb[sl] + lam * (ya[sl] - yb[sl]), -1)
        assert one[0][lam][0] == pytest.approx(float(lp.gather(-1, tgt[:, None]).sum()), abs=2e-3)
        kl = (lp.exp() * (lp - F.log_softmax(yb[sl], -1))).sum()
        assert one[0][lam][1] == pytest.approx(float(kl), abs=2e-3)
    # The KL divergence of the base model from itself is zero.
    assert one[0][0.0][1] == pytest.approx(0.0, abs=1e-5)


def test_forms_agree_at_zero_and_one(tm):
    ex, ctx = _contexts(tm)
    ans = [T.answer_ids(tm.tok, e['answer']) for e in ex]
    logit = tm.answer_logliks(ctx, ans, 'logit', [0.0, 1.0, 2.0], batch_size=4)
    for lam in (0.0, 1.0, 2.0):
        tm.set_weight_scale(lam)
        w = tm.answer_logliks(ctx, ans, 'weight', None, batch_size=4)
        tm.reset_weight_scale()
        for a, b in zip(logit, w):
            if lam in (0.0, 1.0):
                assert a[lam][0] == pytest.approx(b[None][0], abs=2e-3)
    # At factor 2 the two forms differ, since the adapter of the fixture is not small.
    tm.set_weight_scale(2.0)
    w2 = tm.answer_logliks(ctx, ans, 'weight', None, batch_size=4)
    tm.reset_weight_scale()
    assert any(abs(a[2.0][0] - b[None][0]) > 1e-3 for a, b in zip(logit, w2))
    assert all(m.scaling[k] == b[k] for m, b in zip(tm._lora_layers, tm._base_scaling) for k in m.scaling)


def test_choice_scores(tm):
    ex, ctx = _contexts(tm, 'pubmedqa')
    opts = [T.answer_ids(tm.tok, o, eot=False) for o in T.spec('pubmedqa')['options']]
    res = tm.choice_scores(ctx, opts, 'logit', [0.0, 1.0], batch_size=3)
    assert len(res) == len(ctx) and len(res[0][1.0]) == 3
    direct = tm.answer_logliks([ctx[0]] * 3, opts, 'logit', [1.0], batch_size=1)
    assert res[0][1.0] == pytest.approx([d[1.0][0] for d in direct], abs=2e-3)


# ---- greedy decoding ---------------------------------------------------------------------------------
def _naive_greedy(tm, ctx, form, lam, n):
    ids = list(ctx); out = []
    if form == 'weight':
        tm.set_weight_scale(lam)
    for _ in range(n):
        x = torch.tensor([ids])
        with torch.no_grad():
            if form == 'logit':
                with tm.model.disable_adapter():
                    yb = tm.model(input_ids=x).logits[0, -1].float()
                ya = tm.model(input_ids=x).logits[0, -1].float()
                y = yb + lam * (ya - yb)
            else:
                y = tm.model(input_ids=x).logits[0, -1].float()
        t = int(y.argmax())
        if t in tm.stop_ids:
            break
        out.append(t); ids.append(t)
    tm.reset_weight_scale()
    return out


@pytest.mark.parametrize('form,lam', [('logit', 0.0), ('logit', 0.5), ('logit', 1.0), ('logit', 2.0),
                                      ('weight', 0.0), ('weight', 0.5), ('weight', 2.0)])
def test_greedy_matches_naive_decoding(tm, form, lam):
    ex, ctx = _contexts(tm, 'samsum', n=4)
    got = tm.greedy(ctx, form, lam, max_new_tokens=6, batch_size=3)
    for c, (ids, ended) in zip(ctx, got):
        ref = _naive_greedy(tm, c, form, lam, 6)
        assert ids == ref
        assert ended == (len(ref) < 6)
    assert all(m.scaling[k] == b[k] for m, b in zip(tm._lora_layers, tm._base_scaling) for k in m.scaling)


def test_greedy_forms_agree_at_one(tm):
    ex, ctx = _contexts(tm, 'gsm8k', n=4)
    assert tm.greedy(ctx, 'logit', 1.0, 6, batch_size=2) == tm.greedy(ctx, 'weight', 1.0, 6, batch_size=4)


# ---- scripts end to end ------------------------------------------------------------------------------
def _run(*args):
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout + r.stderr


def test_train_and_eval_scripts(tmp_path):
    ad, sc = str(tmp_path / 'adapters'), str(tmp_path / 'scores')
    for task in ('pubmedqa', 'gsm8k'):
        _run('scripts/train_task_chat.py', '--model', 'x', '--task', task, '--adapters_dir', ad, '--smoke',
             '--ckpt_fracs', '0.4')
        name = f'tiny-chat-gpt2__{task}__s42'
        log = json.load(open(os.path.join(ad, name, 'train_log.json')))
        assert log['steps'] == 10 and log['saved_at_step'] == 10 and log['val_loss'][0][0] == 0
        assert [x[0] for x in log['train_loss']] == [x[0] for x in log['val_loss'][1:]]
        assert all(x[1] > 0 for x in log['train_loss'])
        ck = json.load(open(os.path.join(ad, name + '__ckpt40', 'train_log.json')))
        assert ck['saved_at_step'] == 4
        assert 'skipped' in _run('scripts/train_task_chat.py', '--model', 'x', '--task', task, '--adapters_dir', ad,
                                 '--smoke')
        out = os.path.join(sc, name)
        args = ['scripts/eval_task.py', '--model', 'x', '--task', task, '--adapter_dir', os.path.join(ad, name),
                '--out_dir', out, '--base_cache', os.path.join(sc, '_base'), '--kl_items', '6', '--smoke']
        _run(*args)
        for form in ('logit', 'weight'):
            df = pd.read_csv(os.path.join(out, f'own__{form}.csv'))
            assert sorted(df.factor.unique()) == [0, 0.5, 1, 2] and len(df) == 4 * 12
            assert df.score.between(0, 1).all()
            kl = pd.read_csv(os.path.join(out, f'kl__{form}.csv'))
            assert len(kl) == 4 * 6 and (kl[kl.factor == 0].kl_sum.abs() < 1e-4).all()
            assert (kl[kl.factor == 2].kl_sum > 0).all()
        # The divergence in the three contexts: the KL on the reference answers reproduces that of the evaluation.
        _run('scripts/divergence_contexts.py', '--model', 'x', '--task', task, '--adapter_dir', os.path.join(ad, name),
             '--out_dir', out, '--smoke')
        for form in ('logit', 'weight'):
            dv = pd.read_csv(os.path.join(out, f'div__{form}.csv'), dtype={'item': str})
            kl = pd.read_csv(os.path.join(out, f'kl__{form}.csv'), dtype={'item': str})
            ref = dv[dv.context == 'reference'].merge(kl, on=['item', 'factor'], suffixes=('', '_eval'))
            assert len(ref) == 4 * 6 and ref.kl_sum.to_numpy() == pytest.approx(ref.kl_sum_eval.to_numpy(), abs=1e-4)
            assert (dv[['kl_sum', 'rkl_sum', 'js_sum']] >= 0).all().all() and (dv.js_sum <= dv.n_tok * 0.6932).all()
            assert (dv[dv.factor == 0][['kl_sum', 'rkl_sum', 'js_sum']].abs() < 1e-4).all().all()
            generated = T.spec(task)['kind'] != 'choice'
            assert set(dv.context) == ({'reference', 'generated', 'unrelated'} if generated else {'reference', 'unrelated'})
            assert len(dv[dv.context == 'unrelated']) == 4 * 6
            if generated:
                assert sorted(dv[dv.context == 'generated'].factor.unique()) == [0.5, 1, 2]
        size = os.path.getsize(os.path.join(out, 'div__logit.csv'))
        _run('scripts/divergence_contexts.py', '--model', 'x', '--task', task, '--adapter_dir', os.path.join(ad, name),
             '--out_dir', out, '--smoke')
        assert os.path.getsize(os.path.join(out, 'div__logit.csv')) == size
        if task == 'gsm8k':
            # The test items outside the test set of the study are scored in a directory of their own.
            rest = os.path.join(sc, 'sets', 'rest', name)
            _run('scripts/eval_task.py', '--model', 'x', '--task', task, '--adapter_dir', os.path.join(ad, name), '--out_dir', rest,
                 '--base_cache', os.path.join(sc, 'sets', 'rest', '_base'), '--subset', 'rest', '--smoke')
            r = pd.read_csv(os.path.join(rest, 'own__weight.csv'), dtype={'item': str})
            assert r.item.str.startswith('rest_').all() and r.item.nunique() == 6 and sorted(r.factor.unique()) == [0, 0.5, 1, 2]
            # The cut answers of that subset are decoded again: the base model first, then the adapter.
            bc = os.path.join(sc, 'sets', 'rest', '_base')
            _run('scripts/extend_cut_outputs.py', '--model', 'x', '--task', task, '--base_cache', bc, '--subset', 'rest', '--smoke')
            log = _run('scripts/extend_cut_outputs.py', '--model', 'x', '--task', task, '--base_cache', bc, '--subset', 'rest',
                       '--adapter_dir', os.path.join(ad, name), '--out_dir', rest, '--max_factor', '3', '--smoke')
            assert 'own: done' in log
            e = pd.read_csv(os.path.join(rest, 'own__weight__ext.csv'), dtype={'item': str})
            assert e.item.str.startswith('rest_').all()
        lo, we = (pd.read_csv(os.path.join(out, f'own__{f}.csv')) for f in ('logit', 'weight'))
        # The base model and the adapter as trained coincide in both forms.
        for lam in (0, 1):
            a, b = lo[lo.factor == lam].reset_index(drop=True), we[we.factor == lam].reset_index(drop=True)
            assert (a.score == b.score).all() and (a.item == b.item).all()
        assert os.path.exists(os.path.join(sc, '_base', f'tiny-chat-gpt2__{task}__n12.csv'))
        assert 'skipped' in _run(*args)
    # An adapter is scored on another task, reusing the shared scores of the base model.
    out = os.path.join(sc, 'tiny-chat-gpt2__gsm8k__s42')
    _run('scripts/eval_task.py', '--model', 'x', '--task', 'pubmedqa', '--adapter_task', 'gsm8k', '--adapter_dir',
         os.path.join(ad, 'tiny-chat-gpt2__gsm8k__s42'), '--out_dir', out, '--base_cache', os.path.join(sc, '_base'),
         '--smoke', '--forms', 'logit')
    cross = pd.read_csv(os.path.join(out, 'cross_pubmedqa__logit.csv'))
    own = pd.read_csv(os.path.join(sc, 'tiny-chat-gpt2__pubmedqa__s42', 'own__logit.csv'))
    assert (cross[cross.factor == 0].score.values == own[own.factor == 0].score.values).all()
    assert os.path.exists(os.path.join(out, 'own__logit__outputs.jsonl'))


# ---- other architectures (rotary positions, fused attention projection) -------------------------------
def _tiny_arch(tmp, arch):
    from transformers import AutoTokenizer
    from dynalora.smoke import smoke_chat_setup
    from conftest import _adapter
    from dynalora.taskeval import TaskModel
    tok = AutoTokenizer.from_pretrained(smoke_chat_setup(tmp))
    mdir, adir = os.path.join(tmp, arch), os.path.join(tmp, arch + '_adapter')
    torch.manual_seed(0)
    if arch == 'qwen2':
        from transformers import Qwen2Config, Qwen2ForCausalLM
        cls = Qwen2ForCausalLM
        m = cls(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                            bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id, tie_word_embeddings=False))
    else:
        from transformers import Phi3Config, Phi3ForCausalLM
        cls = Phi3ForCausalLM
        m = cls(Phi3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                           original_max_position_embeddings=512, bos_token_id=tok.eos_token_id,
                           eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id))
    m.save_pretrained(mdir); tok.save_pretrained(mdir)
    targets = T.lora_targets_for(m, arch)
    _adapter(cls.from_pretrained(mdir), targets, adir)
    tm = TaskModel(mdir, adir, device='cpu', dtype=torch.float32)
    tm.stop_ids = T.stop_ids(tm.tok)
    return tm, targets


@pytest.mark.parametrize('arch', ['qwen2', 'phi3'])
def test_other_architectures(tmp_path, arch):
    tm, targets = _tiny_arch(str(tmp_path), arch)
    assert targets == (['qkv_proj', 'o_proj'] if arch == 'phi3' else ['q_proj', 'k_proj', 'v_proj', 'o_proj'])
    assert len(tm._lora_layers) > 0
    ex, ctx = _contexts(tm, 'samsum', n=4)
    ans = [T.answer_ids(tm.tok, e['answer']) for e in ex]
    one = tm.answer_logliks(ctx, ans, 'logit', [0.5, 2.0], batch_size=1)
    many = tm.answer_logliks(ctx, ans, 'logit', [0.5, 2.0], batch_size=4)
    for a, b in zip(one, many):
        assert a[2.0][0] == pytest.approx(b[2.0][0], abs=5e-3) and a[0.5][1] == pytest.approx(b[0.5][1], abs=5e-3)
    for form, lam in (('logit', 0.5), ('logit', 2.0), ('weight', 2.0)):
        got = tm.greedy(ctx, form, lam, max_new_tokens=6, batch_size=3)
        for c, (ids, ended) in zip(ctx, got):
            assert ids == _naive_greedy(tm, c, form, lam, 6)


def test_choice_scores_one_token_path(tm):
    """One-token options share one pass; the result equals scoring each option as an answer."""
    ex, ctx = _contexts(tm, 'yelp5')
    opts = [[tm.tok(o, add_special_tokens=False)['input_ids'][0]] for o in ('good', 'bad', 'the')]
    fast = tm.choice_scores(ctx, opts, 'logit', [0.0, 0.5, 2.0], batch_size=2)
    for i in range(len(ctx)):
        slow = tm.answer_logliks([ctx[i]] * 3, opts, 'logit', [0.0, 0.5, 2.0], batch_size=1)
        for lam in (0.0, 0.5, 2.0):
            assert fast[i][lam] == pytest.approx([r[lam][0] for r in slow], abs=2e-3)
    tm.set_weight_scale(2.0)
    w = tm.choice_scores(ctx, opts, 'weight', None, batch_size=2)
    slow = tm.answer_logliks([ctx[0]] * 3, opts, 'weight', None, batch_size=1)
    tm.reset_weight_scale()
    assert w[0][None] == pytest.approx([r[None][0] for r in slow], abs=2e-3)


# ---- analysis ----------------------------------------------------------------------------------------
def test_analysis_on_synthetic_scores(tmp_path):
    import numpy as np
    rng = np.random.default_rng(0)
    root = tmp_path / 'level4' / 'scores'
    items = [f'i{k}' for k in range(40)]
    p_own = {0: .4, .5: .6, 1: .7, 2: .5}

    def frame(task, form, probs, gen=False):
        rows = []
        for lam, p in probs.items():
            for it in items:
                r = dict(task=task, form=form, factor=float(lam), item=it, gold='yes', pred='yes',
                         score=float(rng.random() < p))
                if gen:
                    r.update(n_tokens=20, ended=True, rep2=0.1, gold='', pred='')
                rows.append(r)
        return pd.DataFrame(rows)

    for name, fac in (('m__pubmedqa__s42', 1.0), ('m__pubmedqa__s43', 1.0), ('m__pubmedqa__s42__ckpt20', 0.6)):
        d = root / name; d.mkdir(parents=True)
        for form in ('logit', 'weight'):
            frame('pubmedqa', form, {k: v * fac for k, v in p_own.items()}).to_csv(d / f'own__{form}.csv', index=False)
            if 'ckpt' not in name:
                frame('gsm8k', form, {0: .5, .5: .45, 1: .4, 2: .2}, gen=True).to_csv(d / f'cross_gsm8k__{form}.csv', index=False)
                kl = pd.DataFrame([dict(task='pubmedqa', form=form, item=it, factor=float(lam), nll=1.0, n_tok=2,
                                        kl_sum=2 * lam ** 2 * (1.0 if form == 'weight' else 1.5))
                                   for lam in p_own for it in items[:10]])
                kl.to_csv(d / f'kl__{form}.csv', index=False)
                # The same divergence stored as measured in the reference context, with the Jensen-Shannon divergence
                # as a fixed fraction of it, which leaves the matched factor unchanged.
                kl.assign(context='reference', rkl_sum=kl.kl_sum, js_sum=kl.kl_sum / 4).to_csv(d / f'div__{form}.csv', index=False)
    d = root / 'm__gsm8k__s42'; d.mkdir()
    # Items 0 to 9 are correct at every factor. At factor 2, items 10 to 12 exceed the token budget, items 13 to 16
    # contain an inconsistent equation and items 17 to 19 contain consistent equations only.
    g = []
    for lam in (0.0, 1.0, 2.0):
        for k, it in enumerate(items[:20]):
            wrong = lam == 2.0 and k >= 10
            g.append(dict(task='gsm8k', form='weight', factor=lam, item=it, pred='1', gold='1', em=float(not wrong),
                          score=float(not wrong), n_tokens=320 if wrong and k < 13 else 20, ended=not (wrong and k < 13),
                          rep2=0.1, text='2+2=5 #### 5' if wrong and 13 <= k < 17 else '2+2=4 #### 4'))
    g = pd.DataFrame(g)
    g.drop(columns='text').to_csv(d / 'own__weight.csv', index=False)
    with open(d / 'own__weight__outputs.jsonl', 'w') as f:
        for r_ in g.itertuples():
            f.write(json.dumps({'factor': r_.factor, 'item': r_.item, 'text': r_.text}) + '\n')
    # Scores of the same adapter on other test items, in the layout of the score directory.
    d = tmp_path / 'level4' / 'scores_sets' / 'rest' / 'm__pubmedqa__s42'; d.mkdir(parents=True)
    for form in ('logit', 'weight'):
        f = frame('pubmedqa', form, p_own); f['item'] = 'r' + f['item']
        f.to_csv(d / f'own__{form}.csv', index=False)
    # A training log with the validation loss, the training loss and one checkpoint at 20% of the steps.
    ad = tmp_path / 'level4' / 'adapters' / 'm__pubmedqa__s42'; ad.mkdir(parents=True)
    with open(ad / 'train_log.json', 'w') as f:
        json.dump({'args': {'r': 8, 'ckpt_fracs': [0.2]}, 'steps': 10, 'saved_at_step': 10,
                   'val_loss': [[0, 2.0], [2, 1.2], [10, 1.0]], 'train_loss': [[2, 1.5], [10, 1.1]]}, f)
    r = subprocess.run([sys.executable, 'scripts/analysis/summarize.py', '--results', str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    out = tmp_path / 'level4' / 'analysis'
    lc = pd.read_csv(out / 'loss_curves.csv')
    assert len(lc) == 5 and set(lc.kind) == {'validation', 'training'}
    assert lc[(lc.kind == 'validation') & (lc.step == 2)].checkpoint.iloc[0] == 20
    # Every item carries the same divergence, so that resampling the items leaves the matched factor unchanged.
    ks = pd.read_csv(out / 'kl_sensitivity.csv')
    row = ks[(ks.factor_weight == 2) & (ks.seed == 42)].iloc[0]
    assert row.factor_logit == pytest.approx(1 + 2.5 / 4.5, abs=1e-6) and row['items'] == 10 and row.boot_failed == 0
    assert row.boot_lo == pytest.approx(row.factor_logit) and row.boot_hi == pytest.approx(row.factor_logit)
    assert row.diff_at_lo == pytest.approx(row['diff']) and row.diff_at_hi == pytest.approx(row['diff'])
    # Disjoint halves of the test items: the score of one half varies around the score of the full set.
    sc = pd.read_csv(out / 'subset_curves.csv')
    assert (sc.half_sd >= 0).all() and (sc.gap_median <= sc.gap_p95 + 1e-12).all() and set(sc.form) == {'logit', 'weight'}
    sa = pd.read_csv(out / 'subset_amplification.csv')
    assert sa.factor.min() > 1 and ((sa.gain_in_both + sa.loss_in_both) <= 1 + 1e-12).all()
    se = pd.read_csv(out / 'subset_equal_divergence.csv')
    matched = pd.read_csv(out / 'equal_divergence.csv').dropna(subset=['factor_logit'])
    ts = pd.read_csv(out / 'test_sets.csv')
    assert set(ts.subset) == {'rest'} and (ts.n_main == 40).all() and (ts.n_subset == 40).all() and (ts.n_all == 80).all()
    assert ts.score_all.to_numpy() == pytest.approx(((ts.score_main + ts.score_subset) / 2).to_numpy())
    assert ts[ts.factor > 1].delta_all.notna().all() and ts[ts.factor <= 1].delta_all.isna().all()
    dc = pd.read_csv(out / 'divergence_contexts.csv')
    assert set(dc.context) == {'reference'} and set(dc.measure) == {'kl', 'reverse_kl', 'js'}
    for measure in ('kl', 'js'):
        g = dc[dc.measure == measure].merge(matched, on=['model', 'task', 'seed', 'factor_weight'], suffixes=('', '_eq'))
        assert len(g) == len(matched) and g.factor_logit.to_numpy() == pytest.approx(g.factor_logit_eq.to_numpy(), abs=1e-9)
        assert g['diff'].to_numpy() == pytest.approx(g.weight_minus_logit.to_numpy(), abs=1e-9)
        assert g.factor_logit_reference.to_numpy() == pytest.approx(g.factor_logit.to_numpy(), abs=1e-9)
    assert se.same_side_in_both.between(0, 1).all() and len(se) == len(matched)
    assert se['diff'].to_numpy() == pytest.approx(matched.weight_minus_logit.to_numpy(), abs=1e-9)
    ge = pd.read_csv(out / 'gsm8k_errors.csv').set_index('factor')
    assert (ge.loc[2.0, ['lost', 'not_ended', 'inconsistent', 'consistent', 'gained']] == [10, 3, 4, 3, 0]).all()
    assert ge.loc[2.0, 'score'] == pytest.approx(0.5) and ge.loc[2.0, 'bound'] == pytest.approx(0.65)
    assert ge.loc[0.0, 'lost'] == 0
    cv = pd.read_csv(out / 'curves.csv')
    cv = cv[cv.task == 'pubmedqa']
    assert len(cv) == 3 * 2 * 4 and cv.ci_lo.le(cv.score).all() and cv.score.le(cv.ci_hi).all()
    assert pd.read_csv(out / 'curves_seeds.csv').n_seeds.max() == 2
    fr = pd.read_csv(out / 'frontier.csv')
    assert (fr[fr.factor == 0].cross_rel_change.abs() < 1e-9).all() and (fr[fr.factor == 2].cross_rel_change < 0).all()
    eq = pd.read_csv(out / 'equal_divergence.csv')
    # With KL_weight(2) = 4 and KL_logit(lam) = 1.5 lam^2 on the grid {1, 2}, linear interpolation gives lam = 1 +
    # 2.5/4.5.
    row = eq[(eq.factor_weight == 2) & (eq.seed == 42)].iloc[0]
    assert row.factor_logit == pytest.approx(1 + 2.5 / 4.5, abs=1e-6)
    assert set(pd.read_csv(out / 'truncated.csv').ckpt) == {20, 100}
    assert pd.read_csv(out / 'amplification.csv').factor.min() > 1
    for f in ('fig_task_curves__m.pdf', 'fig_task_frontier__m.pdf', 'fig_task_truncated.pdf', 'SUMMARY.md'):
        assert (out / f).exists()


def test_number_beyond_float_range():
    """A digit sequence too long for a float is kept as written and scored as a wrong answer."""
    big = '9' * 400
    assert T.normalize_number(big) == big and T.normalize_number('1,250.50') == '1250.5'
    assert T.score_output('gsm8k', f'The answer is #### {big}', '#### 12')['em'] == 0


def test_other_test_subsets_are_checked():
    """A subset other than the test set of the study is defined for the tasks that have such items."""
    for task, subset in (('pubmedqa', 'rest'), ('yelp5', 'rest'), ('gsm8k', 'sample1'), ('gsm8k', 'other')):
        with pytest.raises(ValueError):
            T.load_examples(task, 'test', smoke=True, subset=subset)
    with pytest.raises(ValueError):
        T.load_examples('gsm8k', 'train', smoke=True, subset='rest')
    assert all(e['id'].startswith('sample2_') for e in T.load_examples('yelp5', 'test', smoke=True, subset='sample2'))


# ---- answers cut by the token budget -------------------------------------------------------------------
def test_extend_cut_outputs(tmp_path):
    """Cut answers are regenerated with a larger budget, continue the old answer, and replace it in the analysis."""
    ad, sc = str(tmp_path / 'adapters'), str(tmp_path / 'scores')
    _run('scripts/train_task_chat.py', '--model', 'x', '--task', 'gsm8k', '--adapters_dir', ad, '--smoke')
    name = 'tiny-chat-gpt2__gsm8k__s42'
    out, base = os.path.join(sc, name), os.path.join(sc, '_base')
    _run('scripts/eval_task.py', '--model', 'x', '--task', 'gsm8k', '--adapter_dir', os.path.join(ad, name), '--out_dir', out,
         '--base_cache', base, '--smoke')
    lo = pd.read_csv(os.path.join(out, 'own__logit.csv'), dtype={'item': str})
    n_cut = {f: int((~g.ended).sum()) for f, g in lo.groupby('factor')}
    # The random model rarely concludes an answer within 8 tokens.
    assert n_cut[0.0] > 0 and n_cut[1.0] > 0
    args = ['scripts/extend_cut_outputs.py', '--model', 'x', '--task', 'gsm8k', '--base_cache', base, '--smoke']
    # The base model is processed first.
    _run(*args)
    adapter = args + ['--adapter_dir', os.path.join(ad, name), '--out_dir', out]
    _run(*adapter)
    for form in ('logit', 'weight'):
        ext = pd.read_csv(os.path.join(out, f'own__{form}__ext.csv'), dtype={'item': str})
        # No factor above --max_factor is processed.
        assert set(ext.factor) == {0.0, 0.5, 1.0} and (ext.budget == 16).all()
        assert len(ext[ext.factor == 0]) == n_cut[0.0] and (ext.n_tokens > 8).all() | ext.ended.all()
    # Decoding is deterministic, so the regenerated answer begins with the original one.
    old = {(o['factor'], o['item']): o['text'] for o in map(json.loads, open(os.path.join(out, 'own__logit__outputs.jsonl')))}
    new = [json.loads(l) for l in open(os.path.join(out, 'own__logit__ext_outputs.jsonl'))]
    ascii_old = [(o, old[(o['factor'], o['item'])]) for o in new if old[(o['factor'], o['item'])].isascii()]
    assert new and all(o['text'].startswith(t.rstrip()) for o, t in ascii_old)
    # Factor 1 is shared by the two forms, and a second run performs no further work.
    e_l, e_w = (pd.read_csv(os.path.join(out, f'own__{f}__ext.csv'), dtype={'item': str}) for f in ('logit', 'weight'))
    a, b = e_l[e_l.factor == 1].set_index('item'), e_w[e_w.factor == 1].set_index('item')
    assert (a.n_tokens == b.n_tokens.reindex(a.index)).all()
    before = os.path.getsize(os.path.join(out, 'own__logit__ext.csv'))
    _run(*adapter)
    assert os.path.getsize(os.path.join(out, 'own__logit__ext.csv')) == before
    # The analysis uses the regenerated rows.
    sys.path.insert(0, os.path.join(ROOT, 'scripts', 'analysis'))
    import summarize
    merged = summarize._with_ext(os.path.join(out, 'own__logit.csv'))
    assert len(merged) == len(lo)
    m0 = merged[merged.factor == 0].set_index('item')
    assert (m0.n_tokens.reindex(e_l[e_l.factor == 0].item).values == e_l[e_l.factor == 0].n_tokens.values).all()


# ---- plausibility constraint and throughput ------------------------------------------------------------
def test_greedy_plausibility_constraint(tm):
    """With the constraint every chosen token is plausible under the adapted model; a threshold of 1 gives the
    adapter's own greedy answer; a tiny threshold gives the unconstrained answer."""
    ex, ctx = _contexts(tm, 'samsum', n=4)
    lam, alpha, n = 5.0, 0.9, 6
    got = tm.greedy(ctx, 'logit', lam, n, batch_size=3, plausibility=alpha)
    changed = False
    for c, (ids, ended) in zip(ctx, got):
        seq = list(c); ref = []
        for _ in range(n):
            x = torch.tensor([seq])
            with torch.no_grad():
                with tm.model.disable_adapter():
                    yb = tm.model(input_ids=x).logits[0, -1].float()
                ya = tm.model(input_ids=x).logits[0, -1].float()
            y = yb + lam * (ya - yb)
            pa = F.softmax(ya, -1)
            changed = changed or bool(pa[y.argmax()] < alpha * pa.max())
            y[pa < alpha * pa.max()] = float('-inf')
            tkn = int(y.argmax())
            assert pa[tkn] >= alpha * pa.max()
            if tkn in tm.stop_ids:
                break
            ref.append(tkn); seq.append(tkn)
        assert ids == ref
    # The constraint excluded at least one token chosen by the unconstrained rule.
    assert changed
    assert tm.greedy(ctx, 'logit', lam, n, plausibility=1.0) == tm.greedy(ctx, 'logit', 1.0, n)
    assert tm.greedy(ctx, 'logit', lam, n, plausibility=1e-30) == tm.greedy(ctx, 'logit', lam, n)
    with pytest.raises(ValueError):
        tm.greedy(ctx, 'weight', 2.0, n, plausibility=0.1)


def test_greedy_without_stop_counts_tokens(tm):
    ex, ctx = _contexts(tm, 'samsum', n=5)
    stats = {}
    out = tm.greedy(ctx, 'logit', 0.5, 7, batch_size=2, stop=False, stats=stats)
    assert stats == {'tokens': 5 * 7, 'steps': 3 * 7} and len(out) == 5


def test_plausibility_and_throughput_scripts(tmp_path):
    ad, sc = str(tmp_path / 'adapters'), str(tmp_path / 'level4' / 'scores')
    _run('scripts/train_task_chat.py', '--model', 'x', '--task', 'samsum', '--adapters_dir', ad, '--smoke')
    name = 'tiny-chat-gpt2__samsum__s42'
    adir, out = os.path.join(ad, name), os.path.join(sc, name)
    _run('scripts/eval_task.py', '--model', 'x', '--task', 'samsum', '--adapter_dir', adir, '--out_dir', out,
         '--base_cache', os.path.join(sc, '_base'), '--smoke')
    args = ['scripts/eval_plausibility.py', '--model', 'x', '--task', 'samsum', '--adapter_dir', adir, '--out_dir', out,
            '--smoke']
    _run(*args)
    pl = pd.read_csv(os.path.join(out, 'plaus__logit.csv'))
    assert set(pl.factor) == {1.5, 2.0} and (pl.alpha == 0.1).all() and len(pl) == 24
    assert 'finished, skipped' in _run(*args)
    th = str(tmp_path / 'level4' / 'throughput' / 'tiny.csv')
    _run('scripts/throughput.py', '--model', 'x', '--adapter_dir', adir, '--out', th, '--smoke')
    t = pd.read_csv(th)
    assert set(t.config) == {'base', 'adapter', 'weight', 'logit', 'logit_plaus', 'weight_merged'}
    assert (t.tokens == t.batch_size * 2 * 4).all() and (t.tokens_per_s > 0).all()
    # A second threshold is appended to the same file and analyzed separately.
    _run(*args, '--alpha', '0.5')
    assert sorted(pd.read_csv(os.path.join(out, 'plaus__logit.csv')).alpha.unique()) == [0.1, 0.5]
    la = str(tmp_path / 'level4' / 'latency' / 'tiny__cpu.csv')
    largs = ('scripts/latency.py', '--model', 'x', '--adapter_dir', adir, '--out', la, '--smoke')
    _run(*largs)
    t = pd.read_csv(la)
    assert set(t.config) == {'base_plain', 'base', 'adapter', 'weight', 'logit', 'weight_merged'} and len(t) == 6 * 2 * 2 * 2
    assert not t.oom.any() and (t.first_token_s > 0).all() and (t.seconds > 0).all()
    assert (t[t.context == 'long'].context_tokens > t[t.context == 'task'].context_tokens.max()).all()
    assert 'finished, skipped' in _run(*largs)
    _run('scripts/analysis/summarize.py', '--results', str(tmp_path))
    an = tmp_path / 'level4' / 'analysis'
    p = pd.read_csv(an / 'plausibility.csv')
    assert sorted(p.alpha.unique()) == [0.1, 0.5]
    p = p[p.alpha == 0.1]
    g = pd.read_csv(an / 'latency.csv')
    assert len(g) == 6 * 2 * 2 * 2 and g[g.config == 'adapter'].relative_to_adapter.eq(1).all()
    assert len(p) == 2 and p.delta_lo.le(p.delta).all() and 'delta_unconstrained' in p
    g = pd.read_csv(an / 'throughput.csv')
    assert g[g.config == 'adapter'].relative_to_adapter.eq(1).all()
