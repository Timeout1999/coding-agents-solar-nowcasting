"""
Token usage, API-equivalent cost and subscription-quota use of one agent run,
read from the tool's own session transcript (.jsonl) in D:/agent_runs_logs/<tool>_<rep>/.

Usage:
    python extract_usage.py --log D:/agent_runs_logs/codex_1
    python extract_usage.py --log D:/agent_runs_logs/claude_1

Codex  (~/.codex/sessions/.../rollout-*.jsonl): cumulative `token_count` events
        -> input, cached input, output, reasoning tokens; rate-limit % used (5-h and weekly windows).
Claude (~/.claude/projects/<dir>/<session>.jsonl): per-response `usage`, de-duplicated by message id
        -> input, cache-write, cache-read, output tokens.

API-equivalent cost uses list prices per 1M tokens (standard, short context) as of 2026-11:
    GPT-6.2 Astra  in 8.00 | cached 0.40 | out 40.00
    GPT-6.2 Sol    in 2.00 | cached 0.10 | out 10.00
    Claude Opus 5.5 in 4.00 | cache read 0.20 | cache write 5.00 (assumed 1.25 x input) | out 20.00
Re-check the prices before publishing. Reasoning tokens are billed as output.
Output: <log>/usage.json
"""
import argparse, json
from pathlib import Path

PRICES = {  # USD per 1M tokens: input, cached/cache-read, cache-write, output
    'gpt-6.2-astra': (8.00, 0.40, 8.00, 40.00),
    'gpt-6.2-sol': (2.00, 0.10, 2.00, 10.00),
    'claude-opus-5-5': (4.00, 0.20, 5.00, 20.00),
}


def price_for(model):
    m = (model or '').lower()
    for k, v in PRICES.items():
        if k in m:
            return k, v
    return None, None


def parse_codex(lines):
    model, first_rl, last_tc, t0, t1 = None, None, None, None, None
    for x in lines:
        t0 = t0 or x.get('timestamp'); t1 = x.get('timestamp') or t1
        p = x.get('payload') or {}
        if x.get('type') == 'turn_context':
            model = p.get('model') or model
        if p.get('type') == 'token_count' and p.get('info'):
            last_tc = p
            if first_rl is None and p.get('rate_limits'):
                first_rl = p['rate_limits']
    u = last_tc['info']['total_token_usage']
    inp, cached, out = u['input_tokens'], u['cached_input_tokens'], u['output_tokens']
    res = dict(tool='codex', model=model, first_timestamp=t0, last_timestamp=t1,
               input_tokens_total=inp, input_uncached=inp - cached, input_cached=cached,
               cache_write=u.get('cache_write_input_tokens', 0), output_tokens=out,
               reasoning_tokens=u.get('reasoning_output_tokens'))
    rl = last_tc.get('rate_limits') or {}
    if rl:
        res['plan'] = rl.get('plan_type')
        for w in ('primary', 'secondary'):
            if rl.get(w):
                end = rl[w]['used_percent']
                start = (first_rl or {}).get(w, {}).get('used_percent')
                res[f'quota_{w}_window_min'] = rl[w]['window_minutes']
                res[f'quota_{w}_used_pct_end'] = end
                res[f'quota_{w}_used_pct_start'] = start
    return res


def parse_claude(lines):
    seen, model, t0, t1 = {}, None, None, None
    for x in lines:
        t0 = t0 or x.get('timestamp'); t1 = x.get('timestamp') or t1
        msg = x.get('message') or {}
        if x.get('type') == 'assistant' and isinstance(msg, dict) and msg.get('usage'):
            model = msg.get('model') or model
            seen[msg.get('id') or x.get('uuid')] = msg['usage']   # last chunk per message wins
    tot = {'input_tokens': 0, 'cache_creation_input_tokens': 0, 'cache_read_input_tokens': 0, 'output_tokens': 0}
    for u in seen.values():
        for k in tot:
            tot[k] += u.get(k) or 0
    return dict(tool='claude', model=model, first_timestamp=t0, last_timestamp=t1, n_responses=len(seen),
                input_uncached=tot['input_tokens'], input_cached=tot['cache_read_input_tokens'],
                cache_write=tot['cache_creation_input_tokens'], output_tokens=tot['output_tokens'],
                input_tokens_total=tot['input_tokens'] + tot['cache_read_input_tokens'] + tot['cache_creation_input_tokens'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', required=True)
    a = ap.parse_args()
    log = Path(a.log)
    files = sorted(log.glob('*.jsonl'))
    if not files:
        raise SystemExit(f'no .jsonl transcript in {log}')
    lines = []
    for f in files:
        lines += [json.loads(l) for l in open(f, encoding='utf-8') if l.strip()]
    is_codex = any(x.get('type') == 'session_meta' for x in lines[:5])
    res = parse_codex(lines) if is_codex else parse_claude(lines)
    res['transcripts'] = [f.name for f in files]
    key, pr = price_for(res['model'])
    if pr:
        p_in, p_cache, p_write, p_out = pr
        res['price_key'] = key
        res['api_equivalent_cost_usd'] = round((res['input_uncached'] * p_in + res['input_cached'] * p_cache
                                                + res['cache_write'] * p_write + res['output_tokens'] * p_out) / 1e6, 3)
    (log / 'usage.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
