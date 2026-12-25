#!/usr/bin/env bash
# اجرای آفلاین سیمرغ با Ollama روی سرور (دست‌کم ۸ گیگابایت RAM آزاد)
set -e
cd "$(dirname "$0")/.."
ollama create simorgh -f Modelfile
ollama run simorgh
