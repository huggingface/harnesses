"""Find model repos through tag seeds and declared Hub model lineage."""
from concurrent.futures import ThreadPoolExecutor, as_completed


def parents(info):
    metadata = info.card_data.to_dict() if getattr(info, 'card_data', None) else {}
    value = metadata.get('base_model') or getattr(info, 'base_models', None) or []
    result = [value] if isinstance(value, str) else value
    return sorted({x for x in result if isinstance(x, str) and '/' in x})


def relation(info):
    metadata = info.card_data.to_dict() if getattr(info, 'card_data', None) else {}
    if metadata.get('base_model_relation'):
        return metadata['base_model_relation']
    for tag in getattr(info, 'tags', None) or []:
        parts = tag.split(':', 2)
        if len(parts) == 3 and parts[0] == 'base_model' and parts[1] in {'adapter', 'finetune', 'quantized', 'merge'}:
            return parts[1]
    return 'unspecified'


def discover(api, tags, specified, lineage_depth=1, workers=4):
    """One round: children of seeds + adapter/finetune siblings from declared parents.

    Subsequent rounds follow children only, avoiding an unbounded walk across the Hub.
    Every query exhausts pagination. Parent metadata is followed upward with cycle guards.
    """
    infos, reasons, errors = {}, {}, []

    def remember(info, reason):
        infos[info.id] = info
        reasons.setdefault(info.id, set()).add(reason)

    for tag in tags:
        for info in api.list_models(filter=tag, full=True, cardData=True):
            remember(info, f'tag:{tag}')
    for repo in specified:
        reasons.setdefault(repo, set()).add('specified')
        if repo not in infos:
            try:
                remember(api.model_info(repo), 'specified')
            except Exception as exc:
                errors.append(dict(repo=repo, stage='metadata', error=type(exc).__name__))
    if not lineage_depth:
        return infos, reasons, errors

    seeds = set(infos)
    # Fetch ancestors for family grouping. They are inventory entries as well.
    attempted = set(infos)
    while True:
        missing = {p for info in infos.values() for p in parents(info)} - attempted
        if not missing:
            break
        attempted.update(missing)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(api.model_info, repo): repo for repo in sorted(missing)}
            for future in as_completed(jobs):
                repo = jobs[future]
                try:
                    remember(future.result(), 'lineage-parent')
                except Exception as exc:
                    errors.append(dict(repo=repo, stage='ancestor', error=type(exc).__name__))
    declared_parents = {p for repo in seeds for p in parents(infos[repo])}
    frontier, queried = seeds, set()
    for depth in range(lineage_depth):
        queries = {f'base_model:{repo}' for repo in frontier}
        if depth == 0:
            queries.update(f'base_model:{kind}:{parent}' for parent in declared_parents for kind in ('adapter', 'finetune'))
        queries -= queried
        queried.update(queries)
        found = set()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(lambda q=q: list(api.list_models(filter=q, full=True, cardData=True))): q for q in sorted(queries)}
            for future in as_completed(jobs):
                query = jobs[future]
                try:
                    for info in future.result():
                        found.add(info.id)
                        remember(info, f'lineage:{query}')
                except Exception as exc:
                    errors.append(dict(repo=query, stage='lineage-query', error=type(exc).__name__))
        frontier = found - seeds
        seeds.update(found)
    return infos, reasons, errors


def annotate_families(adapters, infos):
    graph = {repo: parents(info) for repo, info in infos.items()}

    def roots(repo, path):
        if repo in path:
            return set(), True
        if not graph.get(repo):
            return {repo}, repo not in graph
        result, incomplete = set(), False
        for parent in graph[repo]:
            branch, partial = roots(parent, path | {repo})
            result.update(branch)
            incomplete |= partial
        return result, incomplete

    for adapter in adapters:
        repo = adapter['id']
        family, incomplete = roots(repo, set())
        adapter['base_models'] = sorted(family) if graph.get(repo) else ([repo] if 'lineage-parent' in adapter.get('discovered_by', []) else [])
        adapter['lineage_incomplete'] = incomplete
        adapter['base_model_relation'] = relation(infos[repo]) if repo in infos else 'unspecified'


def is_harness_repo(adapter):
    """Tagged adapters, or a declared adapter/fine-tune with a known harness tag."""
    return bool('readme:harness-adapter' in adapter.get('discovered_by', []) or 'specified' in adapter.get('discovered_by', []) or set(adapter.get('tags', [])) & {'harness-adapter','harness-adapters'} or (
        adapter.get('base_model_relation') in {'adapter','finetune'} and adapter.get('harnesses')))
