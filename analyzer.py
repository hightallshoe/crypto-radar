"""AI analysis + Telegram delivery for crypto-radar.

Serialises all analysis through a global asyncio.Lock, queries the local
OpenAI-compatible endpoint directly (backend=direct, default in config.yaml)
or falls back to the local Hermes CLI (backend=hermes) for a strict-JSON
verdict, then optionally pushes chart + briefing with `hermes send` when
dry_run=False and confidence >= min_confidence and direction is not NEUTRAL.
"""
import asyncio
import base64
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
import weakref

import yaml

_locks = weakref.WeakKeyDictionary()


def _get_lock():
    """Return an asyncio.Lock bound to the currently running event loop."""
    loop = asyncio.get_running_loop()
    lock = _locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _locks[loop] = lock
    return lock

PROMPT_TEMPLATE = """You are a crypto futures market analyst. Analyze the anomaly signal and attached diagnostic chart.

## Anomaly features (JSON)
{features_json}

## Analyst memory (guidelines)
{memory}

## Chart reading protocol (mandatory, follow in order)
1. LAST-BARS CHECK: before judging, read the last 3 candles (rightmost bars): color (teal/green=up, red=down), body size, wicks, and whether the final volume bar is above or below the recent average. Judge the trend INCLUDING the last bars' pullback/continuation — do not describe price action as if the chart ended earlier.
2. NUMERIC GROUNDING: trigger_summary must cite at least 2 numbers you actually read from the chart (e.g. bid/ask cumulative depth values, final-bar volume vs average, price vs MA20/VWAP). Never claim volume expansion/contraction or candle color without reading the pixels.
3. RENDERING-ANOMALY CLAUSE: if the bid cumulative depth curve is NON-MONOTONIC or runs in the reversed direction (cumulative size decreasing as price moves away from best bid), that is a CHART RENDERING BUG: do NOT interpret it as a market phenomenon, set trap_risk to "high: depth chart rendering anomaly" and confidence <= 4. NOTE: a single vertical STEP in an otherwise monotonic curve is a REAL large order — interpret it normally (possible spoofing wall / 假墙, factor into trap_risk).
4. CALIBRATION RULE: if your own trigger_summary or trap_risk contains negating evidence (volume not expanding, thin book / 深度极薄, OBI-vs-funding divergence, 背离, 矛盾), confidence MUST be <= 5. Assign >= 7 only when K-line and order-book evidence point in the SAME direction AND funding rate does not contradict them; funding rate ≈ 0 (absent confirmation) does NOT block >= 7, but funding pointing the OPPOSITE way is divergence (-> <= 5, prefer NEUTRAL). When other features contradict each other, prefer NEUTRAL.
5. LANGUAGE: write trigger_summary and trap_risk reason in 中文.

Respond ONLY with strict JSON (no markdown, no code fences, no extra text) with exactly these keys:
{{"direction": "LONG"|"SHORT"|"NEUTRAL", "confidence": <integer 1-10>, "trigger_summary": "<one sentence>", "entry_zone": "<price zone string>", "invalidation_stop": "<price level string>", "trap_risk": "low"|"medium"|"high: <short reason>"}}
"""


def _deep_merge(base, override):
    """Recursively merge override dict into a copy of base dict."""
    merged = dict(base or {})
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def load_config(path="config.yaml", include_local=True):
    """Load YAML config, optionally merging sibling config.local.yaml and env overrides."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if include_local and os.path.basename(path) == "config.yaml":
        local_path = os.path.join(os.path.dirname(os.path.abspath(path)), "config.local.yaml")
        if os.path.exists(local_path):
            with open(local_path, "r", encoding="utf-8") as f:
                local_cfg = yaml.safe_load(f) or {}
            cfg = _deep_merge(cfg, local_cfg)
    env_target = os.environ.get("RADAR_TELEGRAM_TARGET", "").strip()
    if env_target:
        cfg.setdefault("telegram", {})["target"] = env_target
    return cfg


def extract_json(text):
    """Pull the first JSON object out of an LLM response (tolerates fences/prefix)."""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
    except (ValueError, TypeError):
        pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(t):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(t, i)
                if isinstance(obj, dict):
                    return obj
            except (ValueError, TypeError):
                continue
    return None


def _parse_confidence(raw):
    """Parse integer confidence from int/float/string; reject bools."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return int(round(raw))
    if isinstance(raw, str):
        m = re.search(r"-?\d+(?:\.\d+)?", raw.strip())
        if m:
            return int(round(float(m.group(0))))
    return None


def _run(cmd, timeout):
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


async def ask_direct(prompt, chart_path=None, model=None, run_budget=180,
                     reasoning_effort=None,
                     base_url="http://127.0.0.1:8000/v1", api_key="local"):
    """Call an OpenAI-compatible /chat/completions endpoint directly; returns (raw_text, error)."""
    if chart_path and os.path.exists(chart_path):
        ext = os.path.splitext(chart_path)[1].lower()
        if ext in (".jpg", ".jpeg"):
            mime = "image/jpeg"
        elif ext == ".webp":
            mime = "image/webp"
        else:
            mime = "image/png"
        with open(chart_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
    else:
        content = prompt

    payload = {
        "model": model or "local/qwen",
        "messages": [{"role": "user", "content": content}],
    }
    if reasoning_effort:
        payload["reasoning_effort"] = str(reasoning_effort)

    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    loop = asyncio.get_running_loop()

    def _call():
        with opener.open(req, timeout=float(run_budget)) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        data = await loop.run_in_executor(None, _call)
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            pass
        return None, f"direct api HTTP {e.code}: {body}"
    except Exception as e:
        return None, f"direct api error: {e}"

    try:
        raw_content = data["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError) as e:
        return None, f"direct api bad response: {e}"
    return raw_content.strip(), None


async def ask_hermes(prompt, chart_path=None, model=None, run_budget=180,
                     reasoning_effort=None):
    """Call local hermes chat; returns (raw_text, error)."""
    cmd = ["hermes", "chat", "-Q", "--source", "tool",
           "--run-budget", str(int(run_budget)),
           "--query-file", "-"]
    if model:
        cmd += ["-m", model]
    if reasoning_effort:
        cmd += ["--reasoning", str(reasoning_effort)]
    if chart_path and os.path.exists(chart_path):
        cmd += ["--image", chart_path]
    loop = asyncio.get_running_loop()

    def _call():
        proc = subprocess.run(cmd, input=prompt, capture_output=True,
                              text=True, timeout=run_budget + 60)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()

    try:
        rc, out, err = await loop.run_in_executor(None, _call)
    except subprocess.TimeoutExpired:
        return None, "hermes chat timeout"
    except FileNotFoundError:
        return None, "hermes CLI not found"
    if rc != 0:
        return None, f"hermes chat rc={rc}: {err[:300]}"
    return out, None


def format_briefing(symbol, features, verdict, chart_path=None):
    v = verdict or {}
    feats = features.get("features", features) if isinstance(features, dict) else {}
    lines = [
        f"[crypto-radar] {symbol} anomaly signal",
        f"time      : {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(features.get('ts', time.time())))}",
        f"triggers  : {', '.join(features.get('trigger_types', []))}",
        f"features  : mad_z={feats.get('mad_z', 'n/a')} obi={feats.get('obi', 'n/a')} "
        f"vol={feats.get('volume_1m', 'n/a')} funding={feats.get('funding_rate', 'n/a')}",
        f"direction : {v.get('direction', 'NEUTRAL')}  confidence: {v.get('confidence', '?')}/10",
        f"summary   : {v.get('trigger_summary', 'n/a')}",
        f"entry zone: {v.get('entry_zone', 'n/a')}",
        f"stop      : {v.get('invalidation_stop', 'n/a')}",
        f"trap risk : {v.get('trap_risk', 'n/a')}",
    ]
    if chart_path:
        lines.append(f"chart     : {chart_path}")
    return "\n".join(lines)


async def analyze_and_dispatch(feature, chart_path, cfg, db=None, signal_id=None,
                               raise_on_error=False):
    """Full pipeline: AI verdict -> optional Telegram push. Returns verdict dict or None."""
    acfg = cfg.get("analyzer", {})
    dry_run = bool(acfg.get("dry_run", True))
    backend = str(acfg.get("backend") or "hermes").strip().lower()
    base_url = acfg.get("base_url") or "http://127.0.0.1:8000/v1"
    api_key = acfg.get("api_key") or "local"
    model = acfg.get("model") or None
    reasoning_effort = acfg.get("reasoning_effort") or None
    budget = float(acfg.get("run_budget_seconds", 180))
    memory_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               acfg.get("memory_file", "MEMORY.md"))
    memory = ""
    if os.path.exists(memory_path):
        with open(memory_path, "r", encoding="utf-8") as f:
            memory = f.read().strip()

    prompt = PROMPT_TEMPLATE.format(
        features_json=json.dumps(feature, ensure_ascii=False, indent=2),
        memory=memory or "(none)")

    async with _get_lock():
        if backend == "direct":
            raw, err = await ask_direct(prompt, chart_path=chart_path,
                                        model=model, run_budget=budget,
                                        reasoning_effort=reasoning_effort,
                                        base_url=base_url, api_key=api_key)
        else:
            raw, err = await ask_hermes(prompt, chart_path=chart_path,
                                        model=model, run_budget=budget,
                                        reasoning_effort=reasoning_effort)

    if err and raise_on_error:
        raise RuntimeError(f"AI backend error: {err}")

    verdict = extract_json(raw) if raw else None
    if verdict is None:
        print(f"[analyzer] AI verdict parse failed (err={err}); raw={str(raw)[:200]}")
        verdict = {"direction": "NEUTRAL", "confidence": 0,
                   "trigger_summary": f"AI parse failed: {err}"}

    briefing = format_briefing(feature.get("symbol", "?"), feature, verdict, chart_path)
    ai_json = json.dumps(verdict, ensure_ascii=False)

    tcfg = cfg.get("telegram", {})
    min_conf = int(tcfg.get("min_confidence", 7))
    target = tcfg.get("target", "telegram")
    conf_val = _parse_confidence(verdict.get("confidence"))
    direction_raw = verdict.get("direction")
    direction_norm = str(direction_raw).strip().upper() if direction_raw is not None else "NEUTRAL"
    if direction_norm not in {"LONG", "SHORT", "NEUTRAL"}:
        direction_norm = "NEUTRAL"

    should_push = (not dry_run) and (conf_val is not None) \
        and conf_val >= min_conf and direction_norm != "NEUTRAL"

    notified = 0
    if should_push:
        loop = asyncio.get_running_loop()

        def _send(text):
            return subprocess.run(["hermes", "send", "-t", target, text],
                                  capture_output=True, text=True, timeout=60)

        try:
            if chart_path and os.path.exists(chart_path):
                img_res = await loop.run_in_executor(None, _send, f"MEDIA:{chart_path}")
                if img_res.returncode != 0:
                    print(f"[analyzer] chart push failed rc={img_res.returncode}: {img_res.stderr[:200]}")
            res = await loop.run_in_executor(None, _send, briefing)
            if res.returncode == 0:
                notified = 1
                print(f"[analyzer] pushed to {target} rc=0")
            else:
                print(f"[analyzer] push to {target} failed rc={res.returncode}: {res.stderr[:200]}")
        except Exception as e:
            print(f"[analyzer] push to {target} error: {e}")
    else:
        print("[analyzer] dry_run / below-threshold — briefing only:\n" + briefing)

    if db is not None and signal_id is not None:
        db.update_signal_ai(signal_id, ai_json, direction_norm,
                            conf_val, notified)
    return verdict
