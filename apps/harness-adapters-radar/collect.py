# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface-hub>=2.1,<3", "pyyaml>=6,<7", "jsonschema>=4,<5"]
# ///
"""Collect publisher claims, never execute repository code or download weights."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
import re
import sys
import os
from types import SimpleNamespace

from huggingface_hub import HfApi, hf_hub_download
from discovery import discover, annotate_families, parents, is_harness_repo
from metrics import enrich_claim

ROOT = Path(__file__).resolve().parent
BENCH = re.compile(r"terminal[- ]bench[^|]*|swe[- ]bench[^|]*|humaneval[^|]*|mbpp[^|]*|ultraterminal[^|]*|aider[^|]*|livecodebench[^|]*|bfcl[^|]*|tau[- ]bench[^|]*", re.I)
TPS = re.compile(r"(?:tokens?|toks?)\s*/\s*s(?:ec(?:ond)?s?)?\b|\btps\b|tokens? per second", re.I)
OUTPUT = re.compile(r"(?:output|generated|generation) tokens?", re.I)
TOOL = re.compile(r"tool[ -]?calls?", re.I)
NUMBER = r"[-+−]?\d[\d,]*(?:\.\d+)?"


def clean(text):
    return html.unescape(re.sub(r"[*`_]", "", re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text))).strip()


def numeric(cell, kind):
    """Only a single scalar, percentage, or count fraction; reject compound metrics."""
    cell = clean(cell)
    if "→" in cell:
        cell = cell.split("→")[-1].strip()
    if kind == "tps":
        match = re.search(r"(" + NUMBER + r")\s*(?:tokens?|toks?)\s*/\s*s\b", cell, re.I)
        if match:
            return float(match[1].replace(",", "").replace("−", "-")), "tok/s"
    match = re.fullmatch(r"(" + NUMBER + r")\s*/\s*(\d[\d,]*)(?:\s*\([\d.]+%\))?", cell)
    if match:
        denominator = float(match[2].replace(",", ""))
        if denominator and kind == "benchmark":
            return 100 * float(match[1].replace(",", "")) / denominator, "%"
        return None
    match = re.fullmatch(r"(" + NUMBER + r")\s*(%|k|tok/s|tokens/s)?(?:\s*\([^)]*\))?", cell, re.I)
    if not match:
        return None
    value = float(match[1].replace(",", "").replace("−", "-"))
    suffix = (match[2] or "").lower()
    if suffix == "k":
        value *= 1000
    return value, "%" if suffix == "%" else ("tok/s" if kind == "tps" else "calls" if kind == "tool_calls" else "tokens" if kind == "output_tokens" else "score")


def kind_for(label):
    if TPS.search(label):
        return "tps"
    if OUTPUT.search(label) and not re.search(r"visible|reasoning|content", label, re.I):
        return "output_tokens"
    if TOOL.search(label):
        return "tool_calls"
    if re.search(r"(?:pass|avg)\s*[@^]\s*\d|accuracy|resolved|success|score", label, re.I):
        return "benchmark"
    return None


def extract(card, metadata, repo, revision):
    claims, mentions = [], []
    source = f"https://huggingface.co/{repo}/blob/{revision}/README.md"

    def add(kind, benchmark, metric, context, value, unit, evidence, line, method, base_value=None, statistic="unspecified", comparator=""):
        if not math.isfinite(value):
            return
        claims.append(dict(kind=kind, benchmark=clean(benchmark), metric=clean(metric), context=clean(context),
                           value=value, unit=unit, evidence=evidence, source=source + (f"#L{line}" if line else ""),
                           method=method, base_value=base_value, statistic=statistic, comparator=comparator,
                           direction="lower" if kind in {"tool_calls", "output_tokens"} and not re.search(r"reduction|fewer|saved", metric, re.I) else "higher"))

    # Standard Hub model-index metadata: preserve task/dataset configuration.
    for model in metadata.get("model-index", []) or []:
        for result in model.get("results", []) or []:
            dataset = result.get("dataset", {})
            benchmark = dataset.get("name") or dataset.get("type", "Unspecified benchmark")
            context = json.dumps({k: v for k, v in result.items() if k != "metrics"}, sort_keys=True)
            for metric in result.get("metrics", []):
                value = metric.get("value")
                if isinstance(value, (float, int)) and not isinstance(value, bool):
                    label = metric.get("name") or metric.get("type", "score")
                    kind = kind_for(label) or "benchmark"
                    add(kind, benchmark, label, context, value, metric.get("unit", "score"),
                        json.dumps(result, ensure_ascii=False), 0, "model-index")

    lines = card.splitlines()
    heading, fenced = "", False
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        if fenced:
            i += 1
            continue
        if line.startswith("#"):
            heading = clean(line.lstrip("# "))
        if BENCH.search(line) or TOOL.search(line) or OUTPUT.search(line) or TPS.search(line):
            if not line.startswith("|") and len(line.strip()) > 10:
                mentions.append(dict(text=line.strip(), source=f"{source}#L{i+1}"))
        if line.strip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:|\-]+\|\s*$", lines[i + 1]):
            headers = [clean(c) for c in line.strip().strip("|").split("|")]
            preamble = clean(" ".join(lines[max(0, i-10):i]))
            statistic = "median" if re.search(r"medians? per task|median", preamble, re.I) else "mean" if re.search(r"means? per task|average|mean", preamble, re.I) else "unspecified"
            section = ""
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                cells = [clean(c) for c in lines[j].strip().strip("|").split("|")]
                if len(cells) == len(headers):
                    if any(BENCH.search(c) or TOOL.search(c) or OUTPUT.search(c) or TPS.search(c) for c in headers + cells):
                        mentions.append(dict(text=lines[i] + "\n" + lines[j], source=f"{source}#L{j+1}"))
                    if cells[0].lower().startswith("vs the base"):
                        section = cells[0]
                    # Explicit adapter/LoRA columns; unnamed checkpoint columns are left for curation.
                    adapter_cols = [n for n, h in enumerate(headers) if re.search(r"adapted|adapter|\blora\b", h, re.I) and not re.search(r"base\s*→", h, re.I)]
                    row_bench = next((c for c in cells if BENCH.search(c)), None)
                    header_bench = next((h for h in headers if BENCH.search(h)), None)
                    benchmark = row_bench or header_bench or (heading if BENCH.search(heading) else None)
                    context = " · ".join(f"{h}: {c}" for h, c in zip(headers, cells)
                                         if re.search(r"budget|effort|seed|hardware|tasks|context|precision", h, re.I))
                    base_ids = metadata.get('base_model', [])
                    if isinstance(base_ids, str):
                        base_ids = [base_ids]
                    leaves = [re.sub(r'[^a-z0-9]', '', b.split('/')[-1].lower()) for b in base_ids if isinstance(b, str)]
                    base_cols = [n for n, h in enumerate(headers) if n not in adapter_cols and '→' not in h and (
                        re.search(r'\bbase(?:line)?\b', h, re.I) or any(re.sub(r'[^a-z0-9]', '', h.lower()).startswith(b) for b in leaves if b))]
                    for n, (h, cell) in enumerate(zip(headers, cells)):
                        label = cells[0] if n in adapter_cols else h
                        kind = kind_for(label)
                        if not kind and n in adapter_cols and row_bench and ("%" in cell or re.fullmatch(r"[\d,]+\s*/\s*[\d,]+", cell)):
                            kind = "benchmark"
                        # Adapter column or an explicitly paired base → adapter metric column only.
                        paired = bool("→" in h and re.search(r"adapter|lora", h, re.I))
                        efficiency_pair = kind in {"tool_calls", "output_tokens"} and bool(benchmark) and "→" in cell
                        reverse_pair = kind in {"tool_calls", "output_tokens"} and bool(benchmark) and bool(re.search(r"this adapter / the base model", preamble, re.I)) and "/" in cell
                        if not kind or not (n in adapter_cols or paired or efficiency_pair or reverse_pair):
                            continue
                        if paired and "→" not in cell:
                            continue
                        if kind == "benchmark" and not benchmark:
                            continue
                        base_value, comparator = None, ""
                        if paired or efficiency_pair:
                            base_parsed = numeric(cell.split("→")[0].strip(), kind)
                            base_value = base_parsed[0] if base_parsed else None
                            comparator = "base → adapter"
                        elif reverse_pair:
                            parts = cell.split("/")
                            base_parsed = numeric(parts[-1].strip(), kind)
                            base_value = base_parsed[0] if base_parsed else None
                            cell = parts[0].strip()
                            comparator = section or "adapter / base"
                        elif n in adapter_cols and base_cols:
                            # Match effort suffixes, e.g. the base and adapter xhigh columns.
                            def affinity(col):
                                words = set(re.findall(r'xhigh|high|low|none|thinking', headers[col].lower()))
                                target = set(re.findall(r'xhigh|high|low|none|thinking', h.lower()))
                                return (len(words & target) - len(words ^ target), -col)
                            base_col = max(base_cols, key=affinity)
                            base_parsed = numeric(cells[base_col], kind)
                            base_value = base_parsed[0] if base_parsed else None
                            comparator = headers[base_col]
                        parsed = numeric(cell, kind)
                        if parsed:
                            metric = re.sub(r":?\s*base\s*→.*", "", label, flags=re.I).strip()
                            if kind == "benchmark" and not kind_for(metric):
                                metric = "reported score"
                            add(kind, benchmark or heading or "Unspecified benchmark", metric,
                                " · ".join(x for x in [context or heading, section, ("Adapter: " + h if len(adapter_cols) > 1 else "")] if x),
                                *parsed, "\n".join([lines[i], lines[i+1], lines[j]]), j+1, "table", base_value,
                                "median" if re.search(r"median", label, re.I) else statistic, comparator)
                j += 1
            i = j
        else:
            i += 1
    return [enrich_claim(c) for c in claims], mentions


def collect_one(api, repo, info=None, extractor=None):
    info = info or api.model_info(repo)
    revision = info.sha
    path = hf_hub_download(repo, "README.md", revision=revision)
    card = Path(path).read_text()
    metadata = info.card_data.to_dict() if info.card_data else {}
    if extractor is None:
        claims, mentions = extract(card, metadata, repo, revision)
        extraction = {'engine':'regex'}
    else:
        claims, extraction = extractor.extract(card,metadata,repo,revision)
        mentions = []
    tags = info.tags or []
    harnesses = [t for t in tags if t in {"pi", "codex", "opencode", "hermes", "hermes-agent", "omp", "claude-code", "openhands", "openclaw"}]
    return dict(id=repo, url=f"https://huggingface.co/{repo}", revision=revision,
                base_model=parents(info), harnesses=harnesses, tags=tags,
                downloads=info.downloads or 0, likes=info.likes or 0,
                updated_at=info.last_modified.isoformat() if info.last_modified else None,
                claims=claims, mentions=mentions, extraction=extraction, readme_url=f"https://huggingface.co/{repo}/blob/{revision}/README.md", status="partial" if extraction.get("rejected_claims") or extraction.get("chunk_errors") else "ok")


def apply_curated(adapter, entries):
    for entry in entries:
        required = {"kind", "benchmark", "metric", "context", "value", "unit", "source", "evidence", "direction"}
        if required - entry.keys():
            raise ValueError(f"{adapter['id']}: curated claim missing {sorted(required - entry.keys())}")
        if entry["kind"] not in {"benchmark", "tps", "tool_calls", "output_tokens"} or entry["direction"] not in {"higher", "lower"}:
            raise ValueError("Invalid curated kind or direction")
        if isinstance(entry["value"], bool) or not isinstance(entry["value"], (int, float)) or not math.isfinite(entry["value"]):
            raise ValueError("Curated values must be finite numbers")
        if not str(entry["source"]).startswith("https://huggingface.co/"):
            raise ValueError("Curated claims need an HTTPS Hugging Face source")
        adapter["claims"].append(enrich_claim({**entry, "method": "curated"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "adapters.json")
    parser.add_argument("--repo", action="append", default=[], help="Additional model ID; repeatable")
    parser.add_argument("--tag", action="append", help="Discovery tag; repeatable (overrides config)")
    parser.add_argument("--only-specified", action="store_true", help="Skip tag and lineage discovery")
    parser.add_argument("--output", type=Path, default=ROOT / "data/radar.json")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--lineage-depth", type=int, default=None, help="Lineage expansion rounds; default 1, use 0 for tags only")
    parser.add_argument("--extractor", choices=["llm","regex"], default="llm", help="README extraction engine (default: llm)")
    parser.add_argument("--model", default=os.getenv("HF_INFERENCE_MODEL", "Qwen/Qwen3-235B-A22B-Instruct-2507"))
    parser.add_argument("--provider", default=os.getenv("HF_INFERENCE_PROVIDER", "deepinfra"))
    parser.add_argument("--llm-workers", type=int, default=3)
    parser.add_argument("--chunk-chars", type=int, default=16000)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/extraction")
    parser.add_argument("--snapshot", type=Path, help="Reuse a snapshot's inventory and pinned README revisions; --repo selects entries to re-extract")
    parser.add_argument("--harness-only", action="store_true", help="Extract only tagged or explicitly harness-linked model repos")
    parser.add_argument("--refresh-metadata", action="store_true", help="Fetch current tagged repos and latest README revisions when using --snapshot")
    parser.add_argument("--progress", type=Path, help="Write collection progress as JSON for long runs")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    config = json.loads(args.config.read_text()) if args.config.exists() else {}
    extractor = None
    if args.extractor == "llm":
        from llm_extraction import ReadmeExtractor
        try:
            extractor = ReadmeExtractor(model=args.model,provider=args.provider,cache_dir=args.cache_dir,
                                       chunk_chars=args.chunk_chars,max_tokens=args.max_tokens,concurrency=args.llm_workers)
        except ValueError as exc:
            parser.error(str(exc))
    api = HfApi()  # Honors HF_TOKEN and locally saved Hub credentials.
    specified = set(config.get("repos", []) + args.repo)
    tags = args.tag if args.tag is not None else config.get("tags", ["harness-adapter"])
    depth = args.lineage_depth if args.lineage_depth is not None else config.get("lineage_depth", 1)
    if depth < 0:
        parser.error("--lineage-depth must be nonnegative")
    previous = None
    if args.snapshot:
        previous = json.loads(args.snapshot.read_text())
        existing = {a['id']:a for a in previous['adapters']}
        fresh_infos = {}
        if args.refresh_metadata:
            for tag in tags:
                for info in api.list_models(filter=tag,full=True,cardData=True):
                    fresh_infos[info.id] = info
                    if info.id not in existing:
                        metadata=info.card_data.to_dict() if info.card_data else {}
                        existing[info.id] = dict(id=info.id,url=f"https://huggingface.co/{info.id}",revision=info.sha,
                            base_model=parents(info),base_model_relation=metadata.get('base_model_relation','unspecified'),
                            tags=info.tags or [],harnesses=[],claims=[],mentions=[],downloads=info.downloads or 0,
                            likes=info.likes or 0,status='pending',discovered_by=[f'tag:{tag}'])
                    else:
                        existing[info.id]['tags']=info.tags or []
            previous['adapters']=list(existing.values())
        missing = set(args.repo) - existing.keys()
        if missing:
            parser.error(f"Repositories not in snapshot: {sorted(missing)}")
        repos = set(args.repo) if args.repo else set(existing)
        if args.harness_only:
            repos={repo for repo in repos if is_harness_repo(existing[repo])}
        infos, reasons = {}, {}
        for repo, adapter in existing.items():
            metadata = {'base_model':adapter.get('base_model',[]), 'base_model_relation':adapter.get('base_model_relation')}
            infos[repo] = SimpleNamespace(id=repo,sha=adapter.get('revision'),tags=adapter.get('tags',[]),
                card_data=SimpleNamespace(to_dict=lambda m=metadata:m),downloads=adapter.get('downloads',0),
                likes=adapter.get('likes',0),last_modified=datetime.fromisoformat(adapter['updated_at']) if adapter.get('updated_at') else None)
            reasons[repo] = adapter.get('discovered_by',[])
        errors = [e for e in previous.get('errors',[]) if e.get('repo') not in repos]
        if args.refresh_metadata:
            infos.update(fresh_infos)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                jobs={pool.submit(api.model_info,repo):repo for repo in repos if repo not in fresh_infos}
                for future in as_completed(jobs):
                    repo=jobs[future]
                    try:
                        infos[repo]=future.result()
                    except Exception as exc:
                        errors.append({'repo':repo,'stage':'metadata','error':type(exc).__name__})
        depth = previous.get('lineage_depth',0)
    else:
        infos, reasons, errors = discover(api, [] if args.only_specified else tags, sorted(specified),
                                          0 if args.only_specified else depth, args.workers)
        repos = set(reasons)
        if args.harness_only:
            repos={repo for repo in repos if repo in infos and is_harness_repo({
                'tags':infos[repo].tags or [],'base_model_relation':getattr(infos[repo].card_data,'base_model_relation',None),
                'harnesses':set(infos[repo].tags or []) & {'pi','codex','opencode','hermes','hermes-agent','omp','claude-code','openhands','openclaw'}})}
    if not repos:
        parser.error("No repositories found or specified")
    print(f"Discovery: {len(repos)} repositories ({sum(any(r.startswith('lineage:') for r in rs) and not any(r.startswith('tag:') for r in rs) and 'specified' not in rs for repo,rs in reasons.items() if repo in repos)} additional lineage candidates)", file=sys.stderr)
    adapters = [a for a in previous["adapters"] if a["id"] not in repos] if previous else []
    progress={'total':len(repos),'completed':0,'ok':0,'partial':0,'failed':0,'cache_hits':0,'started_at':datetime.now(timezone.utc).isoformat(),'results':[]}
    def save_progress():
        if args.progress:
            args.progress.parent.mkdir(parents=True,exist_ok=True)
            temp=args.progress.with_suffix('.tmp')
            temp.write_text(json.dumps(progress))
            temp.replace(args.progress)
    save_progress()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(collect_one, api, repo, infos.get(repo), extractor): repo for repo in sorted(repos)}
        for future in as_completed(futures):
            repo = futures[future]
            try:
                adapter = future.result()
            except Exception as exc:
                # Avoid leaking tokens or request headers in public data.
                errors.append({"repo": repo, "stage":"extraction", "error": type(exc).__name__, "detail":str(exc) if type(exc).__name__=="ExtractionError" else "README collection failed"})
                adapter = dict(id=repo, url=f"https://huggingface.co/{repo}", claims=[], mentions=[],
                               harnesses=[], base_model=parents(infos[repo]) if repo in infos else [], downloads=0, status="error")
                if previous:
                    adapter = {**existing[repo], 'status':'stale', 'extraction_attempt':{
                        'engine':args.extractor,'model':args.model if extractor else None,
                        'provider':args.provider if extractor else None,'status':'failed'}}
                print(f"{repo}: {errors[-1]['detail']}",file=sys.stderr)
            if adapter.get('extraction',{}).get('rejected_claims'):
                errors.append({'repo':repo,'stage':'validation','error':'RejectedClaims','count':len(adapter['extraction']['rejected_claims'])})
            if adapter.get('extraction',{}).get('chunk_errors'):
                errors.append({'repo':repo,'stage':'extraction','error':'IncompleteChunks','count':len(adapter['extraction']['chunk_errors'])})
            adapter["discovered_by"] = sorted(reasons.get(repo, []))
            apply_curated(adapter, config.get("claims", {}).get(repo, []))
            adapters.append(adapter)
            progress['completed']+=1
            progress['partial' if adapter['status']=='partial' else 'failed' if adapter['status'] in {'error','stale'} else 'ok']+=1
            progress['cache_hits']+=int(adapter.get('extraction',{}).get('cache_hit',False))
            progress['results'].append({'repo':repo,'status':adapter['status'],'claims':len(adapter['claims'])})
            save_progress()
            print(f"{repo}: {len(adapter['claims'])} claims ({adapter['status']})", file=sys.stderr)
    annotate_families(adapters, infos)
    result = dict(schema_version=3, lineage_depth=depth, generated_at=datetime.now(timezone.utc).isoformat(), tags=previous.get("tags",[]) if previous else ([] if args.only_specified else tags),
                  extraction_run={"engine":args.extractor,"model":args.model if extractor else None,"provider":args.provider if extractor else None,"repos":len(repos),"scope":"harness" if args.harness_only else "all","progress":{k:v for k,v in progress.items() if k!="results"}},
                  adapters=sorted(adapters, key=lambda a: a["id"].lower()), errors=errors,
                  methodology="Publisher claims only. Tag seeds plus declared model lineage (candidates may not be harness-specific). Canonical benchmark names preserve versions and variants. Summary metrics use equal-weight means of distinct reports, not pooled task scores. Efficiency percentages are paired adapter/base ratios; medians are excluded from average efficiency. LLM-extracted claims are checked against verbatim README excerpts and literal numeric values. No independent verification.")
    from baselines import build as build_baselines
    build_baselines(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(args.output)
    print(f"Wrote {len(adapters)} model repos, {sum(len(a['claims']) for a in adapters)} claims, {len(errors)} errors to {args.output}")
    if errors:
        print("Partial collection: see errors in output; retry to refresh failed repositories.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
