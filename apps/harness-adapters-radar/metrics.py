"""Canonical labels and paired efficiency normalization; raw labels remain intact."""
import re


def benchmark_name(label):
    label = re.sub(r'[*`_]', '', str(label))
    for pattern, name in [
        (r'terminal[\s_-]*bench(?:[\s_-]*v?(\d+(?:\.\d+)*))?', 'Terminal-Bench'),
        (r'swe[\s_-]*bench[\s_-]*(verified|pro|lite)?', 'SWE-bench'),
        (r'ultra[\s_-]*terminal', 'UltraTerminal'),
        (r'live[\s_-]*code[\s_-]*bench', 'LiveCodeBench'),
        (r'human[\s_-]*eval', 'HumanEval'),
        (r'\bmbpp\b', 'MBPP'),
        (r'\bbfcl\b', 'BFCL'),
        (r'tau[\s_-]*bench', 'Tau-bench'),
        (r'aider', 'Aider'),
    ]:
        match = re.search(pattern, label, re.I)
        if match:
            suffix = match[1] if match.lastindex else None
            return name + (' ' + (suffix.title() if name == 'SWE-bench' else suffix) if suffix else '')
    return re.sub(r'\s+', ' ', label).strip() or 'Unspecified benchmark'


def metric_name(label, kind):
    if kind == 'tool_calls':
        return 'Tool calls'
    if kind == 'output_tokens':
        return 'Output tokens'
    if kind == 'tps':
        return 'Prefill tokens/s' if re.search(r'prefill|prompt processing',label,re.I) else 'Decode tokens/s' if re.search(r'decod',label,re.I) else 'Tokens/s'
    match = re.search(r'\b(avg|pass)\s*([@^])\s*(\d+)\b', label, re.I)
    if match:
        return f'{match[1].lower()}{match[2]}{match[3]}'
    if re.search(r'\bresolved\b|\btasks solved\b|\bsolve rate\b',label,re.I):
        return 'resolved'
    if re.fullmatch(r'accuracy(?:\s*\(%\))?',label.strip(),re.I):
        return 'accuracy'
    return label.strip()


def enrich_claim(claim):
    if claim['kind']=='tps':
        claim['speed_phase']='prefill' if re.search(r'prefill|prompt processing',claim['metric'],re.I) else 'decode' if re.search(r'decod',claim['metric'],re.I) else 'unspecified'
    claim['benchmark_group'] = benchmark_name(claim['benchmark'])
    claim['metric_group'] = metric_name(claim['metric'], claim['kind'])
    # Only paired, like-for-like counts become a percentage of base.
    if claim['kind'] in {'tool_calls', 'output_tokens'}:
        base = claim.get('base_value')
        if base is not None and base > 0 and claim['unit'] in {'calls', 'tokens'}:
            claim['relative_value'] = 100 * claim['value'] / base
            claim['relative_method'] = 'paired counts: adapter / base × 100'
        elif claim['unit'] == 'ratio':
            claim['relative_value'] = 100 * claim['value']
            claim['relative_method'] = 'explicit reported model/base ratio × 100'
        elif claim['unit'] == '%' and re.search(r'change|increase|decrease',claim['metric'],re.I):
            claim['relative_value'] = 100 + claim['value']
            claim['relative_method'] = '100 + reported signed percentage change'
        elif claim['unit'] == '%' and re.search(r'reduction|fewer|saved', claim['metric'], re.I):
            claim['relative_value'] = 100 - claim['value']
            claim['relative_method'] = '100 − reported percentage reduction'
    return claim
