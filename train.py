"""Train candidate models and fit the second stage on out-of-fold predictions."""
import json

import numpy as np
from catboost import CatBoostClassifier
from safetensors.torch import save_file
from threadpoolctl import threadpool_limits

import boost
import model
import ranking
import refine
import rubert as rb
from common import ROOT, get_data, items
from context import prepare

WEIGHTS = ROOT / "weights"


def encode(rows):
    path = ROOT / "pretrained"
    tokenizer = rb.AutoTokenizer.from_pretrained(path, local_files_only=True)
    encoder = rb.BertModel.from_pretrained(
        path, local_files_only=True, add_pooling_layer=False, attn_implementation="eager"
    ).eval()
    block = encoder.encoder.layer.pop(-1)
    encoder.config.num_hidden_layers = 2
    # The first two blocks are frozen and can be shared across folds.
    vectors = rb.cache(rows, tokenizer, encoder)
    parts = {}
    start = 0
    for uid, _, _, _, candidates in rows:
        stop = start + len(candidates)
        parts[uid] = vectors[start:stop]
        start = stop
    assert start == len(vectors)

    def select(subset):
        return [x for row in subset for x in parts[row[0]]]

    return block, select


def first_stage(rows, folds):
    block, select = encode(rows)
    probs = {}
    for k in range(3):
        train = [row for row, f in zip(rows, folds) if f != k]
        held = [row for row, f in zip(rows, folds) if f == k]
        print("Fold", k + 1, flush=True)
        columns = []
        with threadpool_limits(limits=1):
            for module in (model, boost):
                module.score(module.fit(train), held)
                columns.append([sample[-2].score for sample in items(held)])
        head = rb.train(block, select(train))
        columns.append(list(rb.infer(head, select(held))))
        scores = np.column_stack(columns)
        start = 0
        for uid, _, _, _, candidates in held:
            stop = start + len(candidates)
            probs[uid] = scores[start:stop]
            start = stop
        assert start == len(scores)
    assert len(probs) == len(rows)

    head = rb.train(block, select(rows))
    save_file(head.state_dict(), WEIGHTS / "rubert.safetensors")
    clf, vec = boost.fit(rows)
    clf.save_model(str(WEIGHTS / "catboost.cbm"))
    (WEIGHTS / "columns.json").write_text(
        json.dumps(vec.feature_names_, ensure_ascii=False), encoding="utf-8"
    )
    return probs


def second_stage(rows, probs):
    info = prepare(rows)
    for k, name in enumerate(refine.STAGES):
        clf = refine.train(rows, probs, info, k)
        clf.save_model(str(WEIGHTS / f"{name}.cbm"))
    x, y = ranking.matrix(rows, probs, ranking.static(rows, info))
    ranker = CatBoostClassifier(
        iterations=350, depth=5, learning_rate=.055, l2_leaf_reg=6, random_seed=42,
        thread_count=4, allow_writing_files=False, verbose=False
    )
    ranker.fit(x, y)
    ranker.save_model(str(WEIGHTS / "rank.cbm"))


if __name__ == "__main__":
    WEIGHTS.mkdir(exist_ok=True)
    rows, _, folds = get_data()
    second_stage(rows, first_stage(rows, folds))
