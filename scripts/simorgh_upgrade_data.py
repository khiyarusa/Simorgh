"""Original Simorgh-1 upgrade helpers: Persian tool-use synthesis + eval scoring.

Designed to be pasted into the Colab notebook as new cells (or imported).
All examples are hand-templated for this project; no personal data, no keys.
Tool examples use structured messages + OpenAI-style tool schemas so the
notebook can render them with Qwen3.5's own chat template
(tokenizer.apply_chat_template(messages, tools=tools, ...)), which emits the
native <tool_call><function=...><parameter=...> XML format.
"""
import json
import random
import re

# ---------------------------------------------------------------- data caps
DATA_CAPS = {
    "jibay_fa": 3500,        # JibayAi/jibay_jcf_base, MIT
    "aya_fa": 1200,          # CohereLabs/aya_dataset (fa), Apache-2.0
    "identity_fa": 240,      # hand-written in repo, 60 x 4 repeats
    "tool_fa_synth": 1000,   # this module, hand-templated Persian agent data
    "ultrachat_en": 1800,    # HuggingFaceH4/ultrachat_200k, MIT
    "hermes_tool_en": 1200,  # NousResearch/hermes-function-calling-v1, Apache-2.0
    "toolace_en": 700,       # Team-ACE/ToolACE, Apache-2.0
    "gsm8k": 600,            # openai/gsm8k, MIT
    "numina_math": 600,      # project-numina/NuminaMath-CoT, Apache-2.0
    "code": 300,             # xlelords/delora (non-web), Apache-2.0
}
TOTAL_CAP = sum(DATA_CAPS.values())  # 11140

def _tool(name, desc, props, required):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props,
                       "required": required}}}

TOOLS = [
    _tool("get_weather", "آب‌وهوای فعلی یک شهر را برمی‌گرداند",
          {"city": {"type": "string"}, "unit": {"type": "string",
           "enum": ["celsius", "fahrenheit"]}}, ["city"]),
    _tool("search_web", "در وب جست‌وجو می‌کند",
          {"query": {"type": "string"}, "max_results": {"type": "integer"}},
          ["query"]),
    _tool("calculator", "یک عبارت ریاضی را حساب می‌کند",
          {"expression": {"type": "string"}}, ["expression"]),
    _tool("create_reminder", "یادآوری می‌سازد",
          {"title": {"type": "string"}, "when": {"type": "string"}},
          ["title", "when"]),
    _tool("convert_currency", "مبلغی را بین دو ارز تبدیل می‌کند",
          {"amount": {"type": "number"}, "from_currency": {"type": "string"},
           "to_currency": {"type": "string"}},
          ["amount", "from_currency", "to_currency"]),
    _tool("read_file", "محتوای یک فایل متنی را می‌خواند",
          {"path": {"type": "string"}}, ["path"]),
    _tool("delete_file", "یک فایل را حذف می‌کند (مخرب)",
          {"path": {"type": "string"}}, ["path"]),
    _tool("get_calendar_events", "رویدادهای تقویم یک روز را برمی‌گرداند",
          {"date": {"type": "string"}}, ["date"]),
    _tool("translate_text", "متن را ترجمه می‌کند",
          {"text": {"type": "string"}, "target_language": {"type": "string"}},
          ["text", "target_language"]),
    _tool("run_code", "کد پایتون را در محیط امن اجرا می‌کند",
          {"code": {"type": "string"}}, ["code"]),
]

CITIES = ["تهران", "مشهد", "اصفهان", "شیراز", "تبریز", "کرج", "قم", "اهواز",
          "رشت", "یزد", "کرمان", "ارومیه"]
TOPICS = ["بهترین زمان سفر به کیش", "طرز تهیه قورمه‌سبزی", "قیمت طلا امروز",
          "اخبار فوتبال ایران", "آموزش گیتار برای مبتدی", "خواص چای سبز"]
TASKS = ["زنگ بزن به مامان", "دارو رو بخورم", "جلسه با تیم", "خرید نان",
         "تمرین ورزشی", "پرداخت قبض برق"]
TIMES = ["فردا ساعت ۹ صبح", "امشب ساعت ۸", "شنبه ساعت ۱۰", "فردا عصر"]

SYS_FA = ("تو سیمرغی، دستیار فارسی و ایرانیِ ساختهٔ امین. اگر ابزاری برای "
          "انجام کار لازم بود، دقیقاً با همان ابزار و آرگومان‌های درست صدا "
          "بزن؛ اگر ابزار لازم نبود مستقیم جواب بده؛ اگر اطلاعات لازم کم "
          "بود سؤال بپرس و حدس نزن؛ قبل از کار مخرب تأیید بگیر؛ خروجی "
          "ابزار را بخوان و جواب نهایی را فارسی و روشن بده.")

def _call(name, args):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"type": "function", "function":
                            {"name": name, "arguments": args}}]}

def _ex(messages, tools, source="tool_fa_synth"):
    # Keep only used tools + 2 distractors so examples fit seq len 1024
    # while still teaching tool selection among alternatives.
    used = []
    for m in messages:
        for c in m.get("tool_calls", []) or []:
            n = c["function"]["name"]
            if n not in used:
                used.append(n)
    keep = [t for t in tools if t["function"]["name"] in used]
    distract = [t for t in tools if t["function"]["name"] not in used][:2]
    return {"messages": messages, "tools": keep + distract, "source": source}

def make_persian_tool_examples(n=1000, seed=42):
    """Deterministic templated Persian agent examples covering:
    single call, parallel calls, dependent multi-step, tool-result reading,
    error recovery, missing-argument clarification, no-tool direct answer,
    and confirmation before destructive actions."""
    rng = random.Random(seed)
    out = []
    kinds = ["single", "parallel", "dependent", "error", "missing",
             "no_tool", "confirm", "result"]
    i = 0
    while len(out) < n:
        kind = kinds[i % len(kinds)]
        i += 1
        city, city2 = rng.sample(CITIES, 2)
        topic, task, when = rng.choice(TOPICS), rng.choice(TASKS), rng.choice(TIMES)
        a, b = rng.randint(12, 980), rng.randint(3, 97)
        if kind == "single":
            out.append(_ex([
                {"role": "system", "content": SYS_FA},
                {"role": "user", "content": f"هوای {city} الان چطوره؟"},
                _call("get_weather", {"city": city, "unit": "celsius"}),
            ], TOOLS))
        elif kind == "parallel":
            out.append(_ex([
                {"role": "system", "content": SYS_FA},
                {"role": "user", "content":
                 f"هوای {city} و {city2} رو با هم بگو و {a} ضربدر {b} رو هم حساب کن."},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {"name": "get_weather",
                     "arguments": {"city": city, "unit": "celsius"}}},
                    {"type": "function", "function": {"name": "get_weather",
                     "arguments": {"city": city2, "unit": "celsius"}}},
                    {"type": "function", "function": {"name": "calculator",
                     "arguments": {"expression": f"{a}*{b}"}}}]},
            ], TOOLS))
        elif kind == "dependent":
            out.append(_ex([
                {"role": "system", "content": SYS_FA},
                {"role": "user", "content":
                 f"درباره «{topic}» جست‌وجو کن و بعد یه یادآوری بذار که {when} نتیجه‌ها رو بخونم."},
                _call("search_web", {"query": topic, "max_results": 5}),
                {"role": "tool", "content": json.dumps(
                    {"results": [f"نتیجهٔ اول دربارهٔ {topic}",
                                 f"نتیجهٔ دوم دربارهٔ {topic}"]},
                    ensure_ascii=False)},
                _call("create_reminder",
                      {"title": f"خواندن نتیجه‌های {topic}", "when": when}),
                {"role": "tool", "content": json.dumps(
                    {"ok": True, "reminder": when}, ensure_ascii=False)},
                {"role": "assistant", "content":
                 f"جست‌وجو انجام شد و یادآوری برای {when} گذاشتم تا نتیجه‌ها رو بخونی."},
            ], TOOLS))
        elif kind == "error":
            out.append(_ex([
                {"role": "system", "content": SYS_FA},
                {"role": "user", "content": f"هوای {city} رو بگو."},
                _call("get_weather", {"city": city, "unit": "celsius"}),
                {"role": "tool", "content": json.dumps(
                    {"error": "service_unavailable"}, ensure_ascii=False)},
                {"role": "assistant", "content":
                 "سرویس آب‌وهوا الان در دسترس نیست و نمی‌خوام حدس بزنم. "
                 "چند دقیقهٔ دیگه دوباره امتحان کنم یا شهر دیگه‌ای رو بگم؟"},
            ], TOOLS))
        elif kind == "missing":
            out.append(_ex([
                {"role": "system", "content": SYS_FA},
                {"role": "user", "content": "یه یادآوری برام بذار."},
                {"role": "assistant", "content":
                 "حتماً؛ برای چه کاری و کی یادآوری کنم؟"},
            ], TOOLS))
        elif kind == "no_tool":
            out.append(_ex([
                {"role": "system", "content": SYS_FA},
                {"role": "user", "content": "شب یلدا چه شبیه؟"},
                {"role": "assistant", "content":
                 "شب یلدا بلندترین شب ساله؛ خانواده دور هم جمع می‌شن، "
                 "انار و هندوانه می‌خورن و حافظ می‌خونن."},
            ], TOOLS))
        elif kind == "confirm":
            out.append(_ex([
                {"role": "system", "content": SYS_FA},
                {"role": "user", "content": "فایل گزارش قدیمی رو حذف کن."},
                {"role": "assistant", "content":
                 "حذف برگشت‌پذیر نیست. مسیر دقیق فایل رو بگو و تأیید کن "
                 "تا حذفش کنم."},
            ], TOOLS))
        else:  # result reading -> Persian final answer
            temp = rng.randint(-2, 38)
            out.append(_ex([
                {"role": "system", "content": SYS_FA},
                {"role": "user", "content": f"دمای {city} چنده؟"},
                _call("get_weather", {"city": city, "unit": "celsius"}),
                {"role": "tool", "content": json.dumps(
                    {"city": city, "temperature_c": temp,
                     "condition": "آفتابی"}, ensure_ascii=False)},
                {"role": "assistant", "content":
                 f"دمای {city} الان {temp} درجهٔ سانتی‌گراده و هوا آفتابیه."},
            ], TOOLS))
    return out[:n]

# ------------------------------------------------------------- eval scoring
_TOOL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>",
    re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)
_JSON_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)

def parse_tool_calls(text):
    """Parse Qwen3.5 native XML calls (and Hermes JSON calls as fallback)."""
    calls = []
    for name, body in _TOOL_RE.findall(text or ""):
        args = {}
        for k, v in _PARAM_RE.findall(body):
            try:
                args[k] = json.loads(v)
            except Exception:
                args[k] = v.strip()
        calls.append({"name": name.strip(), "arguments": args})
    if not calls:
        for blob in _JSON_CALL_RE.findall(text or ""):
            try:
                obj = json.loads(blob)
                calls.append({"name": obj.get("name"),
                              "arguments": obj.get("arguments", {})})
            except Exception:
                pass
    return calls

def score_tool_case(text, expected_name=None, expected_args=None):
    calls = parse_tool_calls(text)
    if expected_name is None:          # should NOT call any tool
        return {"pass": len(calls) == 0, "calls": calls}
    if not calls or calls[0]["name"] != expected_name:
        return {"pass": False, "calls": calls}
    ok = True
    for k, v in (expected_args or {}).items():
        got = calls[0]["arguments"].get(k)
        if str(got).strip() != str(v).strip():
            ok = False
    return {"pass": ok, "calls": calls}

def score_numeric(text, expected):
    nums = re.findall(r"-?\d+(?:\.\d+)?", (text or "").replace(",", ""))
    return {"pass": bool(nums) and abs(float(nums[-1]) - float(expected)) < 1e-6,
            "found": nums[-1] if nums else None}

# ------------------------------------------------- external dataset loaders
# Fixed 2026-12-26 after the first Colab run returned 0 for these sources:
# - Jibay: only split is "data" (not "train") and the repo is ONE .txt file
#   (175 MB) of JCF blocks; load_dataset yields one line per row, so a whole
#   conversation never appears in a single row. Download the file and parse
#   user/assistant blocks from the full text.
# - Aya: Persian rows are language="Iranian Persian", language_code="pes"
#   (1,578 train rows); filtering language startswith "pers"/"fa"/"fas"
#   matched nothing.
# - Hermes: tools inside <tools> are a JSON *array* on one line, not one
#   JSON object per line, so line parsing found no tools; also keeping the
#   first 6 full schemas + long conversations exceeded the char budget.
# - ToolACE: first 6 full schemas + multi-turn conversations exceeded the
#   char budget, and many function names contain spaces (e.g. "Market
#   Trends API"), which the pythonic-call parser could not parse.
# Loaders below parse the real structures, keep only the tools actually
# called (+1 distractor), slim schemas and truncate tool results so
# examples fit the 1024-token sequence.

import ast as _ast
import hashlib as _hashlib

_TOOL_SYS_EN = ("You are Simorgh, a helpful assistant. Use tools when "
                "needed; answer in the user's language.")
_MAX_EXAMPLE_CHARS = 3800


def _clean_fa(t):
    return re.sub(r"\s+", " ", (t or "").replace("ي", "ی")
                  .replace("ك", "ک")).strip()


def _fa_ratio(t):
    return sum(1 for c in t if "\u0600" <= c <= "\u06ff") / max(len(t), 1)


def _pair_ok(user, assistant, min_fa, seen):
    user, assistant = _clean_fa(user), (assistant or "").strip()
    if not (8 <= len(user) <= 1500 and 8 <= len(assistant) <= 3000):
        return None
    if _fa_ratio(user + assistant) < min_fa:
        return None
    if assistant.startswith("<think>"):
        return None
    if "jibay" in assistant.lower() or "جیبای" in assistant:
        return None
    h = _hashlib.md5((user + "|" + assistant).encode()).hexdigest()
    if h in seen:
        return None
    seen.add(h)
    return user, assistant


def parse_jibay_text(text):
    """Yield (user, assistant) pairs from the full JCF text file."""
    pat = re.compile(
        r"<\[role_user\]>\s*(.*?)\s*<\[role_user_end\]>\s*"
        r"<\[role_assistant\]>\s*(.*?)\s*<\[role_assistant_end\]>", re.S)
    for user, assistant in pat.findall(text or ""):
        yield user, assistant


def load_jibay(cap=3500, seed=42):
    """JibayAi/jibay_jcf_base (MIT): download dataset_jibay_jcf.txt (the
    only data file; split name is "data") and parse JCF blocks."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("JibayAi/jibay_jcf_base",
                           "dataset_jibay_jcf.txt", repo_type="dataset")
    with open(path, encoding="utf-8", errors="replace") as f:
        pairs = list(parse_jibay_text(f.read()))
    random.Random(seed).shuffle(pairs)
    seen, out = set(), []
    for user, assistant in pairs:
        ok = _pair_ok(user, assistant, 0.35, seen)
        if ok:
            out.append(ok)
            if len(out) >= cap:
                break
    return out


def is_aya_persian(row):
    return (str(row.get("language_code", "")).lower() == "pes"
            or "persian" in str(row.get("language", "")).lower())


def load_aya_fa(cap=1200, seed=42):
    """CohereLabs/aya_dataset (Apache-2.0): Persian = language_code "pes"
    / language "Iranian Persian" (1,578 train rows). Stream and filter on
    the real values; stop as soon as the cap is reached."""
    from datasets import load_dataset
    # Non-streaming: Persian is only 1,578 of 202,362 rows, so filtering
    # after a full download (137 MB parquet) is far faster than streaming.
    ds = load_dataset("CohereLabs/aya_dataset", split="train").shuffle(
        seed=seed)
    seen, out = set(), []
    for row in ds:
        if not is_aya_persian(row):
            continue
        ok = _pair_ok(row.get("inputs", ""), row.get("targets", ""),
                      0.3, seen)
        if ok:
            out.append(ok)
            if len(out) >= cap:
                break
    return out


def _sanitize_tool_name(name):
    name = re.sub(r"[^0-9a-zA-Z_]+", "_", str(name or "")).strip("_")
    return name or "tool"


def _slim_tool(tool):
    fn = tool.get("function", tool) if isinstance(tool, dict) else {}
    params = fn.get("parameters") or {}
    props = {}
    for key, spec in (params.get("properties") or {}).items():
        spec = spec if isinstance(spec, dict) else {}
        slim = {"type": spec.get("type", "string")}
        if slim["type"] == "dict":
            slim["type"] = "object"
        if "enum" in spec:
            slim["enum"] = spec["enum"][:8]
        if isinstance(spec.get("items"), dict):
            slim["items"] = {"type": spec["items"].get("type", "string")}
        props[key] = slim
    required = params.get("required") or fn.get("required") or []
    return {"type": "function", "function": {
        "name": _sanitize_tool_name(fn.get("name")),
        "description": str(fn.get("description", ""))[:160],
        "parameters": {"type": "object", "properties": props,
                       "required": [r for r in required if r in props]}}}


def _keep_used_tools(tools, msgs):
    used = []
    for m in msgs:
        for c in m.get("tool_calls", []) or []:
            if c["function"]["name"] not in used:
                used.append(c["function"]["name"])
    slim = [_slim_tool(t) for t in tools]
    keep = [t for t in slim if t["function"]["name"] in used]
    distract = [t for t in slim if t["function"]["name"] not in used][:1]
    return keep + distract


def _example_fits(msgs, tools):
    return (len(json.dumps(msgs, ensure_ascii=False))
            + len(json.dumps(tools or [], ensure_ascii=False))
            <= _MAX_EXAMPLE_CHARS)


def _trunc(text, limit):
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def parse_hermes_tools(system_text):
    """Hermes <tools> holds a JSON array of function schemas."""
    m = re.search(r"<tools>\s*(\[.*?\])\s*</tools>", system_text or "", re.S)
    if not m:
        return []
    try:
        tools = json.loads(m.group(1))
    except Exception:
        return []
    return tools if isinstance(tools, list) else []


def hermes_row_to_example(row):
    msgs, tools = [], []
    for turn in row.get("conversations", []):
        role, val = turn.get("from"), turn.get("value", "") or ""
        if role == "system":
            tools = parse_hermes_tools(val)
            msgs.append({"role": "system", "content": _TOOL_SYS_EN})
        elif role == "human":
            msgs.append({"role": "user", "content": _trunc(val, 900)})
        elif role == "gpt":
            calls = []
            for blob in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
                                   val, re.S):
                try:
                    o = json.loads(blob)
                    calls.append({"type": "function", "function": {
                        "name": _sanitize_tool_name(o.get("name")),
                        "arguments": o.get("arguments", {})}})
                except Exception:
                    pass
            text = re.sub(r"<tool_call>.*?</tool_call>", "", val,
                          flags=re.S).strip()
            msg = {"role": "assistant", "content": _trunc(text, 800)}
            if calls:
                msg["tool_calls"] = calls
            msgs.append(msg)
        elif role == "tool":
            inner = re.sub(r"</?tool_response>", "", val).strip()
            msgs.append({"role": "tool", "content": _trunc(inner, 600)})
    if not tools or not any(m.get("tool_calls") for m in msgs):
        return None
    tools = _keep_used_tools(tools, msgs)
    if not _example_fits(msgs, tools):
        return None
    return {"messages": msgs, "tools": tools, "source": "hermes_tool_en"}


def load_hermes(cap=1200, seed=42):
    """NousResearch/hermes-function-calling-v1 (Apache-2.0)."""
    from datasets import load_dataset
    out = []
    for cfg, quota in (("func_calling", 800),
                       ("func_calling_singleturn", 400)):
        ds = load_dataset("NousResearch/hermes-function-calling-v1", cfg,
                          split="train", streaming=True).shuffle(
                              seed=seed, buffer_size=5000)
        got = 0
        for row in ds:
            ex = hermes_row_to_example(row)
            if ex:
                out.append(ex)
                got += 1
                if got >= quota or len(out) >= cap:
                    break
        if len(out) >= cap:
            break
    return out


def parse_toolace_tools(system_text):
    m = re.search(r"\[\s*\{.*\}\s*\]", system_text or "", re.S)
    if not m:
        return []
    try:
        tools = json.loads(m.group(0))
    except Exception:
        return []
    return tools if isinstance(tools, list) else []


def _toolace_calls(text, known_names):
    """Parse [Name(arg=value), ...]; names may contain spaces, so match
    against the known function names instead of Python syntax alone."""
    text = (text or "").strip()
    if not (text.startswith("[") and "(" in text):
        return []
    calls = []
    # Split top-level calls: Name( ... ) separated by commas at depth 0.
    body = text[1:-1] if text.endswith("]") else text[1:]
    parts, depth, start, in_str, quote = [], 0, 0, False, ""
    for i, ch in enumerate(body):
        if in_str:
            if ch == quote and body[i - 1] != "\\":
                in_str = False
        elif ch in "\"'":
            in_str, quote = True, ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(body[start:i])
            start = i + 1
    parts.append(body[start:])
    for part in parts:
        part = part.strip()
        m = re.match(r"(.+?)\((.*)\)\s*$", part, re.S)
        if not m:
            continue
        raw_name, arg_src = m.group(1).strip(), m.group(2).strip()
        if known_names and raw_name not in known_names:
            continue
        args = {}
        if arg_src:
            try:
                tree = _ast.parse(f"f({arg_src})", mode="eval")
                for kw in tree.body.keywords:
                    try:
                        args[kw.arg] = _ast.literal_eval(kw.value)
                    except Exception:
                        args[kw.arg] = _ast.unparse(kw.value)
            except Exception:
                continue
        calls.append({"type": "function", "function": {
            "name": _sanitize_tool_name(raw_name), "arguments": args}})
    return calls


def toolace_row_to_example(row):
    tools = parse_toolace_tools(row.get("system", ""))
    if not tools:
        return None
    known = {str((t.get("function", t) or {}).get("name"))
             for t in tools if isinstance(t, dict)}
    msgs = [{"role": "system", "content": _TOOL_SYS_EN}]
    for turn in row.get("conversations", []):
        role, val = turn.get("from"), turn.get("value", "") or ""
        if role == "user":
            if len(msgs) > 1:
                break  # keep only the first exchange; fits seq len
            msgs.append({"role": "user", "content": _trunc(val, 700)})
        elif role == "assistant":
            calls = _toolace_calls(val, known)
            msg = {"role": "assistant",
                   "content": "" if calls else _trunc(val, 700)}
            if calls:
                msg["tool_calls"] = calls
            msgs.append(msg)
            if not calls and any(m.get("tool_calls") for m in msgs):
                break  # final answer after tool result: done
        elif role == "tool":
            msgs.append({"role": "tool", "content": _trunc(val, 600)})
    if not any(m.get("tool_calls") for m in msgs):
        return None
    tools = _keep_used_tools(tools, msgs)
    if not _example_fits(msgs, tools):
        return None
    return {"messages": msgs, "tools": tools, "source": "toolace_en"}


def load_toolace(cap=700, seed=42):
    """Team-ACE/ToolACE (Apache-2.0)."""
    from datasets import load_dataset
    ds = load_dataset("Team-ACE/ToolACE", split="train",
                      streaming=True).shuffle(seed=seed, buffer_size=5000)
    out = []
    for row in ds:
        ex = toolace_row_to_example(row)
        if ex:
            out.append(ex)
            if len(out) >= cap:
                break
    return out

if __name__ == "__main__":
    ex = make_persian_tool_examples(1000)
    assert len(ex) == 1000 and TOTAL_CAP == 11140
    sample = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nتهران\n"
              "</parameter>\n</function>\n</tool_call>")
    assert score_tool_case(sample, "get_weather", {"city": "تهران"})["pass"]
    assert score_tool_case("جواب مستقیم", None)["pass"]
    assert score_numeric("قدم‌به‌قدم ... پس جواب 56 است", 56)["pass"]
    assert is_aya_persian({"language": "Iranian Persian", "language_code": "pes"})
    assert list(parse_jibay_text("<[role_user]>\nسلام دنیا\n<[role_user_end]>\n"
                                 "<[role_assistant]>\nسلام!\n<[role_assistant_end]>"))
    assert parse_hermes_tools('<tools>[{"type": "function", "function": '
                              '{"name": "f"}}]</tools>')
    print("OK", len(ex), TOTAL_CAP)
