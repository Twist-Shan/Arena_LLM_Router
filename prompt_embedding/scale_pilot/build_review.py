"""Create an offline calibration review with no model labels, votes or answers."""
import hashlib
import json

from prepare_pilot import ROOT, DEST, materials


def batch():
    items = [{"id": key, "prompt": text} for key, text in materials().items() if key.startswith("q")]
    dims = []
    for line in (ROOT / "guide.txt").read_text(encoding="utf-8").splitlines()[2:6]:
        key, label_hint = line.split(" ", 1)
        label, hint = label_hint.split("：", 1)
        dims.append(dict(key=key, label=label, hint=hint))
    assert len(items) == 20 and [d["key"] for d in dims] == list("FEIC")
    digest = hashlib.sha256(json.dumps([items, dims], sort_keys=True).encode()).hexdigest()[:12]
    return dict(version="scale-0to4-v1-" + digest, batch_id="calibration_4axes_" + digest,
                items=items, dims=dims)


def build():
    page = (ROOT.parent / "review_template.html").read_text(encoding="utf-8")
    swaps = {
        "Prompt 需求盲标": "Prompt 需求校准 · 0–4 分",
        "0 不需要　·　1 有帮助　·　2 完成任务必需":
            "0 无要求　·　1 略有帮助　·　2 明显影响质量<br>3 核心要求之一，缺少仍能部分完成　·　4 缺少就整体不合格",
        "各维度独立评分，可同时为 2。信息不足时请选“无法判断”。":
            "各项独立，可同时得高分。仅当上下文不足以判断时选“无法判断”。",
        "[0,1,2].includes(v)": "[0,1,2,3,4].includes(v)",
        "[0,1,2,null]": "[0,1,2,3,4,null]",
        ".choices{display:flex;gap:5px;flex:none}": ".choices{display:flex;gap:5px;flex:none;flex-wrap:wrap}",
        "@media(max-width:550px)": "@media(max-width:1250px)",
    }
    for old, new in swaps.items():
        if old not in page:
            raise ValueError("Review template changed. Check " + old)
        page = page.replace(old, new)
    payload = json.dumps(batch(), ensure_ascii=True).replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    assert page.count("__REVIEW_DATA__") == 1
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "review.html").write_text(page.replace("__REVIEW_DATA__", payload), encoding="utf-8")


if __name__ == "__main__":
    build()
