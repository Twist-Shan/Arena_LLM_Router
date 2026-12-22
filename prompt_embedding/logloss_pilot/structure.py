"""Fixed first-request features. Run locally with numpy, pyarrow and regex."""
from math import log1p
from pathlib import Path
import sys
import time
import unicodedata

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.json as paj
import pyarrow.parquet as pq
import regex

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from prepare import DEFAULT, REVISION, prompt_id, split

LOCAL = HERE / "local"
TARGET = LOCAL / "logloss_pilot" / "structure.npz"
NAMES = (
    "log1p_chars", "log1p_lexical_tokens", "log1p_newlines", "code_fence",
    "programming_keyword", "punct_symbol_fraction", "math_marker", "digit_fraction",
    "question_mark", "han_fraction", "other_script_letter_fraction", "markdown_layout",
)

# Use a cheap multilingual approximation, independent of the embedding tokenizer.
TOKENS = regex.compile(r"(?V1)\p{Han}|[\p{L}--\p{Han}]+|\p{Nd}+|\S")
CODE = regex.compile(
    r"(?i)\b(?:def|class|import|return|function|const|async|await|printf|print|"
    r"python|javascript|typescript|java|rust|sql|html|css|json|code|programming|"
    r"algorithm|debug|compiler|traceback|api)\b|代码|编程|函数|算法|程序|调试|报错"
)
SYMBOL = regex.compile(r"[\p{P}\p{S}]")
MATH = regex.compile(
    r"[\p{Sm}∂∇∞√π∑∫]|\\(?:frac|sqrt|sum|int|begin|left|right)\b|"
    r"\$\$|(?i:\b(?:prove|equation|integral|derivative|calculate|math)\b)|数学|方程|求解|证明|积分"
)
DIGIT = regex.compile(r"\p{Nd}")
HAN = regex.compile(r"\p{Han}")
OTHER = regex.compile(r"(?V1)[\p{L}--[\p{Latin}\p{Han}]]")
LAYOUT = regex.compile(r"(?m)^[ \t]*(?:#{1,6}|[-*+>]|\d+[.)]|\|)[ \t]+")


def extract(text):
    """All fractions divide by the number of Unicode code points, including whitespace."""
    n = len(text)
    if not n:
        raise ValueError("Empty normalized request")
    return (
        log1p(n), log1p(len(TOKENS.findall(text))), log1p(text.count("\n")),
        "```" in text or "~~~" in text, bool(CODE.search(text)),
        len(SYMBOL.findall(text)) / n, bool(MATH.search(text)), len(DIGIT.findall(text)) / n,
        "?" in text or "？" in text, len(HAN.findall(text)) / n,
        len(OTHER.findall(text)) / n, bool(LAYOUT.search(text)),
    )


def select_battles(index):
    # Project only the join columns. Ignore outcomes and model identities in the JSONL.
    schema = pa.schema([(name, pa.string()) for name in ("id", "battle", "split")])
    data = paj.read_json(
        str(LOCAL / "private/votes.jsonl"),
        parse_options=paj.ParseOptions(explicit_schema=schema, unexpected_field_behavior="ignore"),
    )
    selected = {}
    allowed = pc.is_in(data["split"], value_set=pa.array(["train", "dev"]))
    for row in data.filter(allowed).to_pylist():
        pid, battle = row["id"], row["battle"]
        if pid not in index or split(pid) != row["split"] or battle in selected:
            raise ValueError("Inconsistent train/dev join")
        selected[battle] = pid
    if len(selected) != 35264 or set(selected.values()) != index.keys():
        raise ValueError("Unexpected train/dev coverage")
    return selected


def build(keys):
    index = {k.decode("ascii"): i for i, k in enumerate(keys)}
    selected = select_battles(index)
    features = np.full((len(keys), len(NAMES)), np.nan, dtype=np.float32)
    files = sorted((DEFAULT / "data").glob("train-*.parquet"))
    if len(files) != 7:
        raise ValueError("Expected seven parquet files")
    user = "full_conversation.list.element.user"
    columns = ["id", user + ".role", user + ".content.list.element.text"]
    for path in files:
        meta = DEFAULT / ".cache/huggingface/download/data" / (path.name + ".metadata")
        if meta.exists() and meta.read_text().splitlines()[0] != REVISION:
            raise ValueError("Unexpected dataset revision")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=columns):
            for j, battle in enumerate(batch.column(0).to_pylist()):
                pid = selected.pop(battle, None)
                if pid is None:
                    continue
                turns = batch.column(1)[j].as_py()
                if len(turns) != 1 or turns[0]["user"]["role"] != "user":
                    raise ValueError("Unexpected request shape")
                text = "\n".join(x["text"] for x in turns[0]["user"]["content"])
                if prompt_id(text) != pid:
                    raise ValueError("Request hash mismatch")
                i = index[pid]
                if np.isnan(features[i, 0]):
                    features[i] = extract(unicodedata.normalize("NFC", text.replace("\r\n", "\n")).strip())
    if selected or not np.isfinite(features).all():
        raise ValueError("Incomplete or nonfinite matrix")
    return features


def main():
    start = time.perf_counter()
    with np.load(LOCAL / "embedding_pilot/first_prompt.npz", allow_pickle=False) as source:
        keys = source["keys"]
    if keys.dtype != np.dtype("S64") or keys.shape != (33561,) or not (keys[1:] > keys[:-1]).all():
        raise ValueError("Unexpected embedding keys")
    features = build(keys)
    TARGET.parent.mkdir(exist_ok=True, parents=True)
    np.savez(TARGET, keys=keys, features=features, names=np.asarray(NAMES))
    with np.load(TARGET, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["keys"], keys)
        np.testing.assert_array_equal(saved["features"], features)
        np.testing.assert_array_equal(saved["names"], NAMES)
    print(f"Verified {features.shape} {features.dtype} in {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
