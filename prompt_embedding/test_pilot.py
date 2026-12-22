"""Run after prepare.py. No network calls, writes or paid services."""
from pathlib import Path
import json
import unittest

from prepare import HERE, prompt_id, split
from scores import RUBRIC, KEYS, read, aggregate, agreement


class Checks(unittest.TestCase):
    def test_separation(self):
        root = HERE / "local"
        votes = read(root / "private/votes.jsonl")
        self.assertEqual(len(votes),39095)
        valid = {x["id"] for x in votes if x["split"]=="train"}
        self.assertEqual(len(valid),29951)
        self.assertTrue(all(split(x["id"]) == x["split"] and x["a"]!=x["b"] and x["y"] in (0,1)
                            for x in votes))
        seen = set()
        for name,n in [("calibration",20),("audit",100)]:
            items = read(root / f"{name}.jsonl")
            self.assertEqual(len(items),n)
            html = (root / f"{name}.html").read_text(encoding="utf8")
            prefix = (HERE/"review_template.html").read_text(encoding="utf8").split("__REVIEW_DATA__")[0]
            obj,_ = json.JSONDecoder().raw_decode(html[len(prefix):])
            self.assertEqual(obj["items"],items)
            self.assertEqual(obj["dims"],RUBRIC["dims"])
            self.assertEqual(html.count("</script>"),1)
            for row in items:
                self.assertEqual(set(row),{"prompt","id"})
                key = prompt_id(row["prompt"])
                self.assertEqual(key,row["id"])
                self.assertIn(key,valid)
                self.assertNotIn(key,seen)
                seen.add(key)

    def test_aggregation(self):
        def record(src,r,n,val):
            return dict(id="sample",version=RUBRIC["version"],source=src,rater=r,repeat=n,
                        scores=dict.fromkeys(KEYS,val))
        llm = [record("llm",r,i+1,s) for r,vals in [("a",[0,2,1]),("b",[2,2,2])]
               for i,s in enumerate(vals)]
        human = [record("human","h1",1,1),record("human","h2",1,2)]
        out = aggregate(["sample"],llm + human,["a","b"])
        entry = out[0]["dimensions"][KEYS[0]]
        self.assertEqual(entry["mean"],1.5)
        self.assertIn("within_judge_0_vs_2",entry["review"])
        self.assertIn("between_judges_gap",entry["review"])
        self.assertEqual(agreement(out)[KEYS[0]]["llm_human_mae"],0.5)
        self.assertEqual(agreement(out)[KEYS[0]]["human_human_mae"],1)
        self.assertIsNone(aggregate(["sample"],llm[:-1],["a","b"])[0]["dimensions"][KEYS[0]]["mean"])
        with self.assertRaises(ValueError):
            aggregate(["sample"],llm+llm,["a","b"])
        with self.assertRaises(ValueError):
            aggregate(["sample"],[record("llm","a",1,4)],["a"])
        llm[0]["scores"][KEYS[0]]=None
        out = aggregate(["sample"],llm,["a","b"])
        self.assertIsNone(out[0]["dimensions"][KEYS[0]]["mean"])
        self.assertEqual(out[0]["dimensions"][KEYS[1]]["mean"],1.5)


if __name__ == "__main__":
    unittest.main()
