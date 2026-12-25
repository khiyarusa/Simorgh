#!/usr/bin/env python3
"""آماده‌سازی بخش گفت‌وگوی دادهٔ سیمرغ ۱ بیرون از کولب؛ خروجی: simorgh1_data.jsonl
ترکیب کامل ۱۱٬۱۴۰ نمونه‌ای (انگلیسی، ابزار/ایجنتیک و استدلال) در نوت‌بوک کولب ساخته می‌شود؛ منابع و لایسنس‌ها در docs/02-data.md و ATTRIBUTION.md آمده است."""
import re, hashlib, random, json
from datasets import load_dataset

CAPS = {"jibay": 3500, "aya": 1200, "gsm8k": 600, "delora": 300}
seen, examples = set(), []

def clean(t):
    return re.sub(r"\s+", " ", (t or "").replace("ي", "ی").replace("ك", "ک")).strip()

def fa_ratio(t):
    return sum(1 for c in t if "\u0600" <= c <= "\u06ff") / max(len(t), 1)

def add(user, assistant, source, min_fa=0.0):
    user, assistant = clean(user), (assistant or "").strip()
    if not (8 <= len(user) <= 1500 and 8 <= len(assistant) <= 3000):
        return False
    if min_fa and fa_ratio(user + assistant) < min_fa:
        return False
    if "jibay" in assistant.lower() or "جیبای" in assistant:
        return False
    h = hashlib.md5((user + "|" + assistant).encode()).hexdigest()
    if h in seen:
        return False
    seen.add(h)
    examples.append({"user": user, "assistant": assistant, "source": source})
    return True

def main():
    random.seed(42)
    pat = re.compile(r"<\[role_(system|user|assistant)\]>\s*(.*?)(?=<\[role_|$)", re.S)
    n0 = len(examples)
    for row in load_dataset("JibayAi/jibay_jcf_base", split="train", streaming=True).shuffle(seed=42, buffer_size=10000):
        if len(examples) - n0 >= CAPS["jibay"]:
            break
        turns = pat.findall(row.get("text", ""))
        u = [t for r, t in turns if r == "user"]
        a = [t for r, t in turns if r == "assistant"]
        if u and a:
            add(u[0], a[0], "jibay", min_fa=0.35)
    print("jibay", len(examples) - n0)
    n0 = len(examples)
    for row in load_dataset("CohereLabs/aya_dataset", split="train", streaming=True).shuffle(seed=42, buffer_size=10000):
        if len(examples) - n0 >= CAPS["aya"]:
            break
        lang = str(row.get("language", "")).lower()
        if lang.startswith("pers") or lang in ("fa", "fas"):
            add(row.get("inputs", ""), row.get("targets", ""), "aya", min_fa=0.3)
    print("aya", len(examples) - n0)
    n0 = len(examples)
    for row in load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=42):
        if len(examples) - n0 >= CAPS["gsm8k"]:
            break
        ans = re.sub(r"<<[^>]*>>", "", row["answer"]).replace("####", "پاسخ نهایی:")
        add(row["question"], ans, "gsm8k")
    print("gsm8k", len(examples) - n0)
    n0 = len(examples)
    for row in load_dataset("xlelords/delora", split="train").shuffle(seed=42):
        if len(examples) - n0 >= CAPS["delora"]:
            break
        if str(row.get("category", "")).lower() == "web_design":
            continue
        msgs = row.get("messages") or []
        u = next((m["content"] for m in msgs if m.get("role") == "user"), "")
        a = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
        if u and a:
            add(u, a, "delora")
    print("delora", len(examples) - n0)
    random.shuffle(examples)
    with open("simorgh1_data.jsonl", "w", encoding="utf-8") as f:
        for e in examples:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print("total", len(examples))

if __name__ == "__main__":
    main()
