"""Rebuild the curated training snapshot from public Hub files. No tokens or inference."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
RADAR = "datasets/harness-hub/harness-adapters-radar"
RADAR_SHA = "694ce78b39eb8d50773afaf4231e26a89a12b6df"
TRL = "spaces/trl-lib/trl-recipes"
TRL_SHA = "af7333ac4b92f017d38fcac8636ea8db974864b3"
LAUNCHER = "recipes/harness-adapters/Inkling-2-Mini/train_hf_jobs.sh"
CARD = "README.md"
CONFIG = "adapter_config.json"
TRAIN = "training_config.json"
BASE = "https://huggingface.co/"
FLOATS = {
    "learning_rate",
    "final_lr",
    "temperature",
    "lora_dropout",
    "top_p",
    "weight_decay",
    "kl_coefficient",
    "retry_probability",
    "tool_bonus",
    "length_penalty",
}
COUNTS = {
    "steps",
    "iterations",
    "epochs",
    "rollouts",
    "grad_accum",
    "microbatches",
    "warmup_steps",
    "max_staleness",
    "tokens_per_row",
    "tokens_per_microbatch",
    "max_tokens_per_call",
    "max_turns",
    "max_calls",
    "max_agent_steps",
    "batch_size",
    "context_length",
    "groups_per_step",
    "tasks_per_step",
    "rows_per_step",
    "attempts_per_step",
    "timeout_s",
    "lora_rank",
    "lora_alpha",
    "tool_budget",
    "length_budget",
}


def size_url(repo, revision):
    return f"{BASE}api/models/{repo}/revision/{revision}?expand=sha&expand=safetensors"


def read(repo, revision, path, offline=False):
    if not re.fullmatch(r"[a-f0-9]{40}", revision) or not re.fullmatch(
        r"(?:(?:datasets|spaces)/)?[\w-]+/[\w][\w.-]*", repo
    ):
        raise ValueError(f"Unpinned or invalid Hub reference {repo}@{revision}")
    if path is None:
        dest = CACHE / "base-sizes" / repo / revision
        url = size_url(repo, revision)
    else:
        if not re.fullmatch(r"[\w-]+(?:/[\w-]+)*\.[\w]+", path):
            raise ValueError(f"Invalid source path {path}")
        dest = CACHE / repo / revision / path
        url = f"{BASE}{repo}/resolve/{revision}/{path}"
    if not dest.exists() and not offline:
        for attempt in range(3):
            try:
                with urlopen(url, timeout=25) as res:
                    if res.headers.get("X-Repo-Commit", revision) != revision:
                        raise ValueError(f"Revision mismatch for {repo}")
                    raw = res.read(1_000_001)
                if len(raw) > 1_000_000:
                    raise ValueError(f"Oversize source {path}")
                raw.decode()
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    return dest.read_bytes().decode()


def source(repo, revision, path, raw):
    return {"url": f"{BASE}{repo}/blob/{revision}/{path}", "sha256": sha256(raw.encode()).hexdigest()}


def inventory(offline=False):
    data = read(RADAR, RADAR_SHA, "data/adapters.jsonl", offline)
    rows = [json.loads(line) for line in data.splitlines()]
    return {row["repo_id"]: row["revision"] for row in rows}


def catalog_revisions(repos, manifest):
    """Keep the original Radar inventory separate from additional pinned Hub runs."""
    extra = {repo: spec["revision"] for repo, spec in manifest.items() if "revision" in spec}
    if extra.keys() & repos.keys():
        raise ValueError("A supplemental revision would override a Radar revision")
    return repos | extra


def model_size(repo, revision, offline=False):
    """Use one pinned base-model total, including embeddings and inactive experts."""
    info = json.loads(read(repo, revision, None, offline))
    if info.get("id") != repo or info.get("sha") != revision:
        raise ValueError(f"Incorrect base model or revision for {repo}")
    total = (info.get("safetensors") or {}).get("total")
    if type(total) is not int or total <= 0:
        raise ValueError(f"Missing base-model parameter count for {repo}")
    return {"parameters": total, "url": size_url(repo, revision)}


def number(field, literal, line):
    """Match the entire printed number before normalizing notation."""
    if (
        field not in FLOATS | COUNTS
        or not literal
        or not re.search(r"(?<![\w.+−-])(?<!\d,)" + re.escape(literal) + r"(?![\w%]|[.,]\d)", line)
    ):
        raise ValueError(f"Unsubstantiated {field}={literal!r}")
    if field == "length_penalty":
        literal = literal.removeprefix("−")
    if literal == "eight":
        literal = "8"
    sci = re.fullmatch(r"(\d+) \\times 10\^\{([+-]?\d+)\}", literal)
    if sci:
        literal = f"{sci[1]}e{sci[2]}"
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?(?:[eE][+-]?\d+)?", literal):
        raise ValueError(f"Invalid literal {literal!r}")
    value = float(literal.replace(",", ""))
    if not math.isfinite(value) or value < 0:
        raise ValueError(field)
    if field in COUNTS:
        if not value.is_integer() or (value == 0 and field not in {"max_staleness", "warmup_steps"}):
            raise ValueError(field)
        return int(value)
    if field in {"lora_dropout", "top_p", "retry_probability"} and value > 1:
        raise ValueError(field)
    if field in {"learning_rate", "final_lr"} and value == 0:
        raise ValueError(field)
    return value


# Only read labeled rows of the Training table. A serving flag, planned step
# count or temperature from evaluation must never fill a missing cell.
PATTERNS = {
    "Steps": {"steps": r"^(\d+) \(this checkpoint"},
    "Learning rate": {"learning_rate": r"^([\d.]+e-\d+)"},
    "Harness": {"temperature": r"temperature ([\d.]+)"},
    "Rollouts": {
        "rollouts": r"^(\d+) per task",
        "temperature": r"temperature ([\d.]+)",
        "max_calls": r"(\d+) model calls",
        "max_agent_steps": r"(\d+) agent steps",
        "timeout_s": r"([\d,]+) s per rollout",
        "max_tokens_per_call": r"([\d,]+) (?:output )?tokens per model call",
    },
    "Batch": {
        "grad_accum": r"gradient accumulation (\d+)",
        "microbatches": r"^(\d+) (?:token-budgeted )?micro-batches",
        "max_staleness": r"(\d+) policy versions stale",
        "tokens_per_microbatch": r"micro-batches of up to ([\d,]+) tokens",
        "tokens_per_row": r"tree-packed rows of up to ([\d,]+) tokens",
    },
    "Reward": {
        "tool_bonus": r"tool-efficiency bonus(?: of weight|,) ([\d.]*\d)",
        "tool_budget": r"tool calls / (\d+)",
        "length_penalty": r"length penalty, (−?[\d.]+) × min",
        "length_budget": r"(?:generated|output) tokens / ([\d,]+)\)",
    },
}


def thinking_literal(text):
    """Read an effort level or switch in a verified training context."""
    text = re.sub(r"<!--.*?-->", "", text).replace("`", "").replace("**", "")
    pattern = (
        r"\breasoning effort\s+(none|low|medium|high|xhigh)\b"
        r"|\b(default) reasoning effort\b"
        r"|\bthinking on\s*\((low|medium|high|xhigh)\)"
        r"|\bthinking (off|on)\b"
        r'|\b(?:enable_thinking=|enable_thinking"\s*:\s*)(false|true)\b'
    )
    values = {match[match.lastindex].lower() for match in re.finditer(pattern, text, re.I)}
    if len(values) > 1:
        raise ValueError("Conflicting thinking modes")
    return next(iter(values), None)


def training_table(lines):
    start = lines.index("## Training")
    fields, context = {}, {}
    for i, line in enumerate(lines[start + 1 :], start + 2):
        if line.startswith("## "):
            break
        row = re.fullmatch(r"\| ([^|]+?) \| (.+) \|", line)
        if not row:
            continue
        key = row[1].split(" trained on,")[0]
        text = re.sub(r"<!--.*?-->", "", row[2]).strip()
        if not text:
            continue
        if key in {
            "Harness",
            "Method",
            "Environment",
            "Tasks",
            "Reward",
            "Hardware",
            "Agent limits",
            "LoRA",
        }:
            context[key] = i
        if key in {"Harness", "Rollouts"} and (mode := thinking_literal(text)):
            if "thinking_mode" in fields and fields["thinking_mode"][1] != mode:
                raise ValueError("Conflicting thinking modes")
            fields["thinking_mode"] = (i, mode)
        for field, regex in PATTERNS.get(key, {}).items():
            match = re.search(regex, text)
            if match:
                if field in fields and fields[field][1] != match[1]:
                    raise ValueError(f"Conflicting values for {field}")
                fields[field] = (i, match[1])
    if not {"steps", "learning_rate"} <= fields.keys():
        raise ValueError("Expected a single released checkpoint and learning rate")
    return fields, context


def config_field(lines, key, value):
    [(i, text)] = [(i, line) for i, line in enumerate(lines, 1) if line.strip().startswith(f'"{key}":')]
    literal = text.split(":", 1)[1].strip().rstrip(",")
    if json.loads(literal) != value:
        raise ValueError(key)
    return i, literal


def extract(repo, revision, spec, files, script):
    lines = {k: v.splitlines() for k, v in files.items()}
    config_path = spec.get("config", CONFIG)
    training_file = spec.get("training_file", CARD)
    config = json.loads(files[config_path])
    if config["peft_type"] != "LORA" or config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError(f"Expected uniform LoRA parameters in {repo}")
    base = spec.get("base", config["base_model_name_or_path"])
    if "/" not in base or base not in files[CARD]:
        raise ValueError(f"Check declared base model of {repo}")
    params, evidence, context = {}, {}, {}
    result = {
        "repo": repo,
        "revision": revision,
        "base": base,
        "config": config_path,
        **{k: spec[k] for k in ("method", "library", "harness", "note") if k in spec},
        "parameters": params,
        "target_modules": config["target_modules"],
        "evidence": evidence,
        "context": context,
        "sources": {k: source(repo, revision, k, v) for k, v in files.items()},
    }

    def add(field, n, literal, file=training_file):
        if not 1 <= n <= len(lines[file]) or field in params:
            raise ValueError(f"Invalid {field} reference for {repo}")
        line = lines[file][n - 1]
        if field == "thinking_mode":
            if file == TRAIN:
                # The sampler's numeric scale is distinct from named model efforts.
                value = json.loads(literal)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid sampling effort")
                params[field] = literal
            else:
                if thinking_literal(line) != literal:
                    raise ValueError(f"Unsubstantiated thinking mode in {repo}")
                if literal in {"true", "false"} and not line.startswith("| Harness |"):
                    if n < 2 or not lines[file][n - 2].startswith("Sample as in training:"):
                        raise ValueError("Missing training context for thinking switch")
                    line = lines[file][n - 2] + "\n" + line
                    n -= 1
                params[field] = {"off": "none", "false": "none", "true": "on"}.get(literal, literal)
        else:
            params[field] = number(field, literal, line)
        evidence[field] = {"file": file, "line": n, "literal": literal, "text": line}

    if spec.get("table"):
        fields, refs = training_table(lines[training_file])
    else:
        fields, refs = spec["fields"], spec["context"]
    for field, pair in fields.items():
        add(field, *pair)
    for name, pos in refs.items():
        start, end = [pos, pos] if isinstance(pos, int) else pos
        if not 1 <= start <= end <= len(lines[training_file]):
            raise ValueError(f"Invalid context source in {repo}")
        context[name] = {
            "file": training_file,
            "line": start,
            "text": "\n".join(lines[training_file][start - 1 : end]),
        }

    # Name only datasets explicitly linked from the training context. A link
    # to the dataset's main page does not pin the data used in the run.
    result["dataset_links"] = sorted(
        {
            url
            for ref in context.values()
            for url in re.findall(r"https://huggingface\.co/datasets/[\w-]+/[\w.-]+(?=\))", ref["text"])
        }
    )

    for field, key in [("lora_rank", "r"), ("lora_alpha", "lora_alpha"), ("lora_dropout", "lora_dropout")]:
        add(field, *config_field(lines[config_path], key, config[key]), config_path)

    if TRAIN in files:
        training = json.loads(files[TRAIN])
        if "thinking_effort" in training["sampling"]:
            effort = training["sampling"]["thinking_effort"]
            add("thinking_mode", *config_field(lines[TRAIN], "thinking_effort", effort), TRAIN)
        for group, key, field in [
            ("grpo", "group_size", "rollouts"),
            ("grpo", "max_staleness", "max_staleness"),
            ("sampling", "temperature", "temperature"),
            ("sampling", "context_limit", "context_length"),
            ("sampling", "per_turn_max_tokens", "max_tokens_per_call"),
            ("opencode", "max_turns", "max_turns"),
            ("opencode", "rollout_timeout_s", "timeout_s"),
            ("reward", "tool_efficiency_weight", "tool_bonus"),
            ("reward", "tool_budget", "tool_budget"),
            ("reward", "length_penalty_weight", "length_penalty"),
            ("reward", "length_budget", "length_budget"),
        ]:
            add(field, *config_field(lines[TRAIN], key, training[group][key]), TRAIN)

    if preset := spec.get("preset"):
        if repo != f"harness-hub/Inkling-2-Mini-{preset}" or not re.fullmatch(r"[a-z]+-adapted", preset):
            raise ValueError("Unexpected preset")
        [line] = [
            i
            for i, s in enumerate(script.splitlines(), 1)
            if s.strip().startswith(preset + ")") and "MAX_STEPS:=" + str(params["steps"]) + "}" in s
        ]
        result["launcher"] = dict(
            preset=preset, revision=TRL_SHA, line=line, **source(TRL, TRL_SHA, LAUNCHER, script)
        )
        if params.get("thinking_mode") == "default":
            # Only resolve a template default when the pinned release specifies it.
            [reference] = [
                (i, text)
                for i, text in enumerate(script.splitlines(), 1)
                if text.startswith(
                    "# The released adapters' settings: reasoning effort high (the chat template's default)"
                )
            ]
            params["thinking_mode"] = "high"
            evidence["thinking_mode"]["default_source"] = {"line": reference[0], "text": reference[1]}
    return result


def compare_proposals(recipes, run):
    """Match only the same field AND exact line/literal at the reviewed revision."""
    matched = proposed = rejected = 0
    if set(run["proposals"]) != {r["repo"] for r in recipes}:
        raise ValueError("Proposal and recipe inventories differ")
    for recipe in recipes:
        result = run["proposals"][recipe["repo"]]
        if result["revision"] != recipe["revision"]:
            raise ValueError(f"Stale model proposals for {recipe['repo']}")
        proposed += len(result["fields"])
        rejected += len(result["rejected"])
        for field, pair in result["fields"].items():
            ref = recipe["evidence"].get(field)
            if ref and ref["file"] == CARD and pair == [ref["line"], ref["literal"]]:
                ref["also_matched_by"] = run["model"]
                matched += 1
    return {
        "model": run["model"],
        "sha256": run["sha256"],
        "prompt_sha256": run["prompt_sha256"],
        "matched": matched,
        "proposed": proposed,
        "rejected_before_review": rejected,
    }


def build(offline=False):
    repos = inventory(offline)
    manifest = json.loads((ROOT / "catalog.json").read_text())
    revisions = catalog_revisions(repos, manifest)
    bases = json.loads((ROOT / "base_models.json").read_text())
    script = read(TRL, TRL_SHA, LAUNCHER, offline)
    date = json.loads(read(RADAR, RADAR_SHA, "runs/latest-refresh.json", offline))["completed_at"]

    def collect(repo):
        spec = manifest[repo]
        files = [CARD, spec.get("config", CONFIG)]
        if spec.get("training_config"):
            files.append(TRAIN)
        if "training_file" in spec:
            files.append(spec["training_file"])
        raw = {name: read(repo, revisions[repo], name, offline) for name in files}
        return extract(repo, revisions[repo], spec, raw, script)

    with ThreadPoolExecutor(5) as pool:
        recipes = list(pool.map(collect, manifest))
        if {r["base"] for r in recipes} != bases.keys():
            raise ValueError("Check pinned revisions in base_models.json against the catalog")
        sizes = dict(zip(bases, pool.map(lambda repo: model_size(repo, bases[repo], offline), bases)))
    review = compare_proposals(recipes, json.loads((ROOT / "proposals.json").read_text()))
    return {
        "catalog_extraction": review,
        "inventory": f"{BASE}{RADAR}/blob/{RADAR_SHA}/data/adapters.jsonl",
        "inventory_date": date,
        "inventory_size": len(repos),
        "model_sizes": sizes,
        "recipes": recipes,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--offline", action="store_true", help="Only use the pinned local cache")
    cli.add_argument(
        "--check", action="store_true", help="Verify the checked-in snapshot without changing it"
    )
    args = cli.parse_args()
    snapshot = build(args.offline)
    target = ROOT / "recipes.json"
    if args.check:
        if json.loads(target.read_text()) != snapshot:
            raise SystemExit("Snapshot differs from the pinned sources")
    else:
        target.write_text(json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    print(
        f"{len(snapshot['recipes'])} adapters, {sum(len(x['parameters']) for x in snapshot['recipes'])} settings"
    )
