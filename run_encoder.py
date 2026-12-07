"""Reference contextual encoder (Section 3.5): Chinese RoBERTa-wwm, text only, three tiers.

Single untuned configuration: first 256 subword units, AdamW, lr 2e-5, linear schedule with
10% warmup, batch size 16, three epochs, gradient clipping 1.0, class-weighted cross-entropy.
Uses the fold assignments saved by run_primary.py so that the evaluation partitions match.

Usage:  python run_encoder.py            (needs torch and transformers; a GPU is recommended)
"""
import os
import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
import common as c

MODEL = 'hfl/chinese-roberta-wwm-ext'
MAX_LEN, LR, EPOCHS, BATCH = 256, 2e-5, 3, 16


def encode(tok, texts):
    return tok(list(texts), truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt')


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    r = c.load_records(verbose=False)
    a = r[r.analytic].reset_index(drop=True)
    saved = pd.read_csv(os.path.join(c.OUT_DIR, 'records_primary_folds_predictions.csv'))
    a = a.merge(saved[['record_id', 'fold']], on='record_id', validate='one_to_one')
    text, y, fold = a['desc'].values, c.make_tiers(a['rating'].values), a['fold'].values
    tok = AutoTokenizer.from_pretrained(MODEL)
    lengths = [len(tok(t, add_special_tokens=True)['input_ids']) for t in text]
    print(f'descriptions truncated at {MAX_LEN} subword units: {np.mean(np.array(lengths) > MAX_LEN)*100:.1f}%')
    pred = np.empty(len(y), int)
    for f in range(5):
        torch.manual_seed(c.SEED); np.random.seed(c.SEED)
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3).to(dev)
        w = torch.tensor(compute_class_weight('balanced', classes=np.arange(3), y=y[tr]), dtype=torch.float, device=dev)
        loss_fn = torch.nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        steps = EPOCHS * int(np.ceil(len(tr) / BATCH))
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        rng = np.random.default_rng(c.SEED + f)
        model.train()
        for _ in range(EPOCHS):
            order = rng.permutation(tr)
            for i in range(0, len(order), BATCH):
                b = order[i:i + BATCH]
                enc = {k: v.to(dev) for k, v in encode(tok, text[b]).items()}
                loss = loss_fn(model(**enc).logits, torch.tensor(y[b], device=dev))
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        model.eval()
        with torch.no_grad():
            for i in range(0, len(te), 64):
                b = te[i:i + 64]
                enc = {k: v.to(dev) for k, v in encode(tok, text[b]).items()}
                pred[b] = model(**enc).logits.argmax(1).cpu().numpy()
        print(f'fold {f}: macro-F1 {c.macro_f1(y[te], pred[te])*100:.1f}')
        del model; torch.cuda.empty_cache()
    print('RoBERTa-wwm (text only):', c.fold_table(y, pred, fold)[0])
    c.save(pd.DataFrame({'record_id': a['record_id'], 'tier': y, 'fold': fold, 'pred_roberta': pred}),
           'records_encoder_predictions.csv')


if __name__ == '__main__':
    main()
