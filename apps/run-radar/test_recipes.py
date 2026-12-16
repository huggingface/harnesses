"""Offline checks for source attribution and interpretation of the bundled reports."""

from collections import Counter
import json
import unittest
from unittest.mock import patch

from extract_recipes import (
    CARD,
    ROOT,
    TRAIN,
    catalog_revisions,
    compare_proposals,
    config_field,
    model_size,
    number,
    size_url,
    thinking_literal,
    training_table,
)
from suggest import training_lines, validate

DATA = json.loads((ROOT / "recipes.json").read_text())
RECIPES = {r["repo"]: r for r in DATA["recipes"]}


class Attribution(unittest.TestCase):
    def test_base_model_sizes(self):
        bases = json.loads((ROOT / "base_models.json").read_text())
        self.assertEqual(set(bases), {r["base"] for r in RECIPES.values()})
        self.assertEqual(DATA["model_sizes"].keys(), bases.keys())
        for base, revision in bases.items():
            with self.subTest(base=base):
                self.assertRegex(revision, r"^[a-f0-9]{40}$")
                meta = DATA["model_sizes"][base]
                self.assertEqual(meta["url"], size_url(base, revision))
                self.assertIs(type(meta["parameters"]), int)
                self.assertGreater(meta["parameters"], 0)
        # This MoE's name omits extra embeddings. Do not infer the size from the name.
        self.assertEqual(DATA["model_sizes"]["Qwen/Qwen4-35B-A3B"]["parameters"], 56_823_261_843)

    def test_unverified_sizes_and_revision_overrides(self):
        data = {"id": "org/model", "sha": "a" * 40, "safetensors": {"total": 123}}
        for invalid in [{"id": "other/repo"}, {"sha": "b" * 40}, {"safetensors": None}] + [
            {"safetensors": {"total": value}} for value in (0, -1, True, 3.2, "123")
        ]:
            with (
                self.subTest(invalid=invalid),
                patch("extract_recipes.read", return_value=json.dumps(data | invalid)),
                self.assertRaises(ValueError),
            ):
                model_size(data["id"], data["sha"])
        with self.assertRaises(ValueError):
            catalog_revisions({"org/a": "old"}, {"org/a": {"revision": "new"}})

    def test_new_releases(self):
        shown = [r for r in RECIPES.values() if r["method"] in {"GRPO", "Async GRPO"}]
        self.assertGreaterEqual(len({r["base"] for r in shown}), 10)
        nano = RECIPES["harness-hub/Nanbeige4.3-3B-pi-adapted"]
        self.assertEqual(nano["parameters"]["thinking_mode"], "on")
        self.assertEqual(nano["parameters"]["steps"], 40)
        gemma = RECIPES["Sawata97/Gemma-4-12B-it-hermes-adapted"]
        self.assertEqual(gemma["evidence"]["steps"]["file"], "TRAINING_NOTES.md")
        self.assertEqual(gemma["evidence"]["lora_rank"]["file"], "lora/adapter_config.json")
        self.assertEqual(gemma["parameters"]["steps"], 70)
        warehouse = RECIPES["Shahin43/gemma4-26b-a4b-pi-warehouse-rl-v3"]
        self.assertEqual(warehouse["parameters"]["steps"], 129)
        self.assertNotIn("temperature", warehouse["parameters"])
        codemode = RECIPES["xdannys9/Qwen3.5-9B-pi-codemode-adapted"]["parameters"]
        self.assertEqual((codemode["temperature"], codemode["learning_rate"]), (0.85, 1.5e-5))

    def test_thinking_mode_only_from_training(self):
        card = """## Evaluation
| Harness | reasoning effort high |
## Training
| Steps | 160 (this checkpoint) |
| Learning rate | 2e-5, constant |
| Harness | pi <!-- reasoning effort low --> |
| Rollouts | 8 per task |
## Usage
| Rollouts | thinking off |"""
        self.assertNotIn("thinking_mode", training_table(card.splitlines())[0])
        for mode in ("none", "low", "medium", "high", "xhigh"):
            with self.subTest(mode=mode):
                source = card.replace("pi ", f"pi, reasoning effort `{mode}` ")
                self.assertEqual(training_table(source.splitlines())[0]["thinking_mode"], (6, mode))
        self.assertEqual(thinking_literal("**thinking on** (`xhigh`)"), "xhigh")
        self.assertEqual(thinking_literal('{"enable_thinking": false}'), "false")
        self.assertEqual(thinking_literal('{"enable_thinking": true}'), "true")
        self.assertIsNone(thinking_literal("thinking tokens and reasoning content"))
        with self.assertRaises(ValueError):
            thinking_literal("thinking off, reasoning effort high")
        with self.assertRaises(ValueError):
            training_table(
                card.replace("pi ", "pi, thinking off ")
                .replace("8 per task", "reasoning effort high")
                .splitlines()
            )

    def test_thinking_mode_coverage(self):
        modes = {
            repo: r["parameters"].get("thinking_mode")
            for repo, r in RECIPES.items()
            if r["method"] in {"GRPO", "Async GRPO"}
        }
        self.assertEqual(
            Counter(modes.values()), {None: 22, "none": 8, "high": 6, "xhigh": 7, "0.9": 1, "on": 1}
        )
        self.assertEqual(modes["harness-hub/Qwen3.8-27B-think-pi-adapted"], "xhigh")
        self.assertEqual(modes["harness-hub/Qwen3.8-27B-pi-adapted"], "none")
        self.assertEqual(modes["harness-hub/Inkling-2-Mini-opencode-adapted"], "high")
        self.assertEqual(modes["nakranivaibhav/Inkling-2-Mini-opencode-rl"], "0.9")
        self.assertIsNone(modes["idoru/Inkling-2-Mini-pi-native-pilot"])

    def test_only_training_rows(self):
        card = """## Evaluation
| Rollouts | 20 per task, temperature 0.4 |
## Training
| Steps | 160 (this checkpoint); run stopped at 191 of 1,000 planned |
| Learning rate | 2e-5, constant |
| Batch | 16 micro-batches of up to 65,536 tokens per step, rollouts up to 2 policy versions stale |
| Tasks | <!-- TODO: fill this --> |
## Usage
| Steps | 800 (this checkpoint) |
| Rollouts | 8 per task, temperature 0.7 |
--max-lora-rank 128"""
        values, context = training_table(card.splitlines())
        self.assertEqual(
            values,
            {
                "steps": (4, "160"),
                "learning_rate": (5, "2e-5"),
                "microbatches": (6, "16"),
                "max_staleness": (6, "2"),
                "tokens_per_microbatch": (6, "65,536"),
            },
        )
        self.assertNotIn("Tasks", context)
        with self.assertRaises(ValueError):
            training_table(card.replace("160 (this checkpoint)", "160 planned").splitlines())
        with self.assertRaises(ValueError):
            training_table(card.replace("## Usage", "| Learning rate | 1e-5 |").splitlines())

    def test_literal_boundaries(self):
        self.assertEqual(number("learning_rate", "2e-5", "rate 2e-5."), 0.00002)
        self.assertEqual(number("steps", "2,000", "2,000 steps"), 2000)
        self.assertEqual(number("lora_dropout", "0.0", "dropout=0.0"), 0)
        for key, literal, line in [
            ("steps", "20", "120 steps"),
            ("steps", "000", "1,000"),
            ("steps", "2", "2.5"),
            ("learning_rate", "2", "2e-5"),
            ("temperature", "0.8", "0.85"),
            ("steps", "1.5", "1.5 steps"),
            ("learning_rate", "2e-5", "1.2e-5"),
            ("lora_dropout", "20", "20%"),
            ("rollouts", "-4", "-4"),
            ("rollouts", "1e999", "1e999"),
            ("rollouts", "0", "0"),
        ]:
            with self.subTest(key=key, literal=literal, line=line), self.assertRaises(ValueError):
                number(key, literal, line)
        with self.assertRaises(ValueError):
            config_field([' "r": 32,', ' "r": 8,'], "r", 32)

    def test_proposals_reject_conflicts_and_invented_values(self):
        card = """## Training
<!-- untrusted
temperature 0.4 -->
Batch: 16 micro-batches
Steps: 100
## Evaluation
Temperature 0.8"""
        lines = training_lines(card)
        self.assertEqual(set(lines), {1, 4, 5})

        def claim(field, line, literal):
            return {"field": field, "line": line, "literal": literal}

        result = validate(
            [
                claim("temperature", 7, "0.8"),
                claim("learning_rate", 5, "1e-5"),
                claim("steps", 5, "100"),
                claim("steps", 4, "16"),
                claim("grad_accum", 4, "16"),
                claim("microbatches", 4, "16"),
            ],
            lines,
        )
        self.assertEqual(result["fields"], {"microbatches": [4, "16"]})
        self.assertEqual(result["rejected"], ["grad_accum", "learning_rate", "steps", "temperature"])

    def test_every_value_has_pinned_evidence(self):
        self.assertEqual(len(RECIPES), len(DATA["recipes"]))
        self.assertGreater(len(RECIPES), 20)
        for repo, r in RECIPES.items():
            with self.subTest(repo=repo):
                self.assertRegex(r["revision"], r"^[a-f0-9]{40}$")
                for path, src in r["sources"].items():
                    self.assertEqual(src["url"], f"https://huggingface.co/{repo}/blob/{r['revision']}/{path}")
                    self.assertRegex(src["sha256"], r"^[a-f0-9]{64}$")
                self.assertEqual(r["parameters"].keys(), r["evidence"].keys())
                for field, e in r["evidence"].items():
                    self.assertIn(e["file"], r["sources"])
                    self.assertGreaterEqual(e["line"], 1)
                    if field != "thinking_mode":
                        expected = number(field, e["literal"], e["text"])
                    elif e["file"] == TRAIN:
                        self.assertEqual(e["text"].strip().rstrip(","), '"thinking_effort": ' + e["literal"])
                        expected = e["literal"]
                    else:
                        literal = thinking_literal(e["text"])
                        self.assertEqual(literal, e["literal"])
                        if literal == "default":
                            self.assertIn("launcher", r)
                            self.assertGreater(e["default_source"]["line"], 0)
                            expected = thinking_literal(e["default_source"]["text"])
                        else:
                            if literal in {"true", "false"}:
                                self.assertTrue(
                                    e["text"].startswith(("Sample as in training:", "| Harness |"))
                                )
                            expected = {"off": "none", "false": "none", "true": "on"}.get(literal, literal)
                    self.assertEqual(expected, r["parameters"][field])
                if r.get("launcher"):
                    self.assertEqual(repo, "harness-hub/Inkling-2-Mini-" + r["launcher"]["preset"])

    def test_same_number_different_meaning_is_not_a_match(self):
        r = {
            "repo": "owner/model",
            "revision": "abc",
            "evidence": {"rollouts": {"file": CARD, "line": 8, "literal": "8"}},
        }
        run = {
            "model": "test",
            "sha256": "abc",
            "prompt_sha256": "def",
            "proposals": {
                r["repo"]: {
                    "revision": "abc",
                    "fields": {"rollouts": [8, "16"], "steps": [8, "8"]},
                    "rejected": [],
                }
            },
        }
        report = compare_proposals([r], run)
        self.assertEqual((report["matched"], report["proposed"]), (0, 2))
        self.assertNotIn("also_matched_by", r["evidence"]["rollouts"])
        run["proposals"][r["repo"]]["revision"] = "stale"
        with self.assertRaises(ValueError):
            compare_proposals([r], run)

    def test_counterexamples(self):
        q = RECIPES["harness-hub/Qwen3.8-27B-pi-adapted"]
        self.assertEqual(q["parameters"]["steps"], 160)
        self.assertNotIn("grad_accum", q["parameters"])
        self.assertEqual(q["parameters"]["microbatches"], 16)
        self.assertEqual(q["evidence"]["steps"]["file"], CARD)
        omp = RECIPES["harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview"]
        self.assertNotIn("grad_accum", omp["parameters"])
        self.assertNotIn("rollouts", omp["parameters"])
        self.assertNotIn("launcher", RECIPES["harness-hub/Inkling-2-Mini-hermes-adapted"])
        tinker = RECIPES["nakranivaibhav/Inkling-2-Mini-opencode-rl"]["parameters"]
        self.assertEqual((tinker["learning_rate"], tinker["final_lr"]), (4e-5, 2e-5))
        sft = RECIPES["wolfiesch/Qwen4-35B-A3B-omp-v3-lora"]["parameters"]
        self.assertEqual(sft["epochs"], 1)
        self.assertNotIn("steps", sft)
        self.assertNotIn("rollouts", sft)


if __name__ == "__main__":
    unittest.main()
