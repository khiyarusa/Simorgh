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

if __name__ == "__main__":
    ex = make_persian_tool_examples(1000)
    assert len(ex) == 1000 and TOTAL_CAP == 11140
    sample = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nتهران\n"
              "</parameter>\n</function>\n</tool_call>")
    assert score_tool_case(sample, "get_weather", {"city": "تهران"})["pass"]
    assert score_tool_case("جواب مستقیم", None)["pass"]
    assert score_numeric("قدم‌به‌قدم ... پس جواب 56 است", 56)["pass"]
    print("OK", len(ex), TOTAL_CAP)
