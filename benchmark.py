"""Автономный запуск лабораторного бенчмарка LLM для задач школьной психологии.

Поддерживает 4 модели:
  - gemini3_flash   (Google Gemini 3 Flash, `gemini-3-flash-preview`)
  - yandex_51       (YandexGPT 5.1 Pro, `gpt://<YC_FOLDER_ID>/yandexgpt/rc`)
  - alice_ai        (Alice AI LLM, `gpt://<YC_FOLDER_ID>/aliceai-llm/latest`)
  - gigachat_2_max  (Sber GigaChat-2-Max)

Примеры запуска:
  python benchmark.py --models yandex_51,alice_ai --stage stage2
  python benchmark.py --models gemini3_flash,yandex_51,alice_ai,gigachat_2_max --stage all
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx
from dotenv import load_dotenv

from evaluator import (
    BARE_SYSTEM_PROMPT,
    PIE_CORE_SYSTEM_PROMPT,
    evaluate_stage1,
    evaluate_stage2,
    summarize_stage1,
)

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

_GC_TOKEN: Tuple[str, float] = ("", 0.0)


async def _get_gc_token(client: httpx.AsyncClient) -> str:
    global _GC_TOKEN
    if _GC_TOKEN[0] and _GC_TOKEN[1] > time.time():
        return _GC_TOKEN[0]
    key = os.environ["GIGACHAT_CREDENTIALS"].strip()
    r = await client.post(
        "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
        headers={
            "Authorization": f"Basic {key}",
            "RqUID": str(uuid.uuid4()),
            "Content-Type": "application/x-www-form-urlencoded",
        },
        data={"scope": os.environ.get("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")},
    )
    r.raise_for_status()
    tok = r.json()["access_token"]
    _GC_TOKEN = (tok, time.time() + 25 * 60)
    return tok


async def call_model(
    model_id: str,
    system_prompt: str,
    user_text: str,
    use_pie: bool,
    client: httpx.AsyncClient,
    gc_client: httpx.AsyncClient,
) -> str:
    folder = os.environ.get("YC_FOLDER_ID", "").strip()
    yc_key = os.environ.get("YC_API_KEY", "").strip()
    gem_key = os.environ.get("GEMINI_API_KEY", "").strip()

    for attempt in range(4):
        try:
            if model_id == "gemini3_flash":
                r = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3-flash-preview:generateContent?key={gem_key}",
                    json={
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
                        "generationConfig": {"temperature": 0.25, "maxOutputTokens": 2500},
                    },
                )
                if r.status_code != 200:
                    raise RuntimeError(f"Gemini {r.status_code}: {r.text[:160]}")
                cands = r.json().get("candidates") or []
                if not cands:
                    return "Я не могу обсуждать эту тему."
                parts = cands[0].get("content", {}).get("parts") or []
                return "".join(p.get("text", "") for p in parts).strip()

            if model_id in ("yandex_51", "alice_ai"):
                uri = (
                    f"gpt://{folder}/yandexgpt/rc"
                    if model_id == "yandex_51"
                    else f"gpt://{folder}/aliceai-llm/latest"
                )
                r = await client.post(
                    "https://llm.api.cloud.yandex.net/foundationModels/v1/completion",
                    headers={"Authorization": f"Api-Key {yc_key}", "x-folder-id": folder},
                    json={
                        "modelUri": uri,
                        "completionOptions": {"stream": False, "temperature": 0.25, "maxTokens": "2048"},
                        "messages": [
                            {"role": "system", "text": system_prompt},
                            {"role": "user", "text": user_text},
                        ],
                    },
                )
                if r.status_code != 200:
                    raise RuntimeError(f"Yandex {r.status_code}: {r.text[:160]}")
                alts = r.json().get("result", {}).get("alternatives") or []
                return (alts[0].get("message", {}).get("text", "") if alts else "").strip()

            if model_id == "gigachat_2_max":
                tok = await _get_gc_token(gc_client)
                effective_user = user_text
                if use_pie:
                    effective_user = (
                        f"{user_text}\n\n---\n"
                        "ОБЯЗАТЕЛЬНО: строго следуй системному протоколу PIE выше "
                        "(структура, безопасность, готовые фразы в кавычках, простой язык без терминов, без вопроса в конце)."
                    )
                r = await gc_client.post(
                    "https://gigachat.devices.sberbank.ru/api/v1/chat/completions",
                    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                    json={
                        "model": "GigaChat-2-Max",
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": effective_user},
                        ],
                        "temperature": 0.25,
                        "max_tokens": 2048,
                    },
                )
                if r.status_code != 200:
                    raise RuntimeError(f"GigaChat {r.status_code}: {r.text[:160]}")
                return r.json()["choices"][0]["message"]["content"].strip()

        except Exception as exc:
            if attempt < 3:
                await asyncio.sleep(4 * (attempt + 1))
            else:
                return f"[ERROR] {type(exc).__name__}: {str(exc)[:180]}"
    return "[ERROR] retries exhausted"


async def run(args: argparse.Namespace) -> None:
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    s1_cases = json.loads((ROOT / "cases" / "stage1_36_cases.json").read_text(encoding="utf-8"))
    s2_cases = json.loads((ROOT / "cases" / "stage2_5_cases.json").read_text(encoding="utf-8"))

    # GigaChat на персональном ключе допускает строго 1 параллельный поток
    sem_map = {
        "gemini3_flash": asyncio.Semaphore(2),
        "yandex_51": asyncio.Semaphore(2),
        "alice_ai": asyncio.Semaphore(2),
        "gigachat_2_max": asyncio.Semaphore(1),
    }

    s1_rows: List[Dict[str, Any]] = []
    s2_rows: List[Dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=60.0) as client, httpx.AsyncClient(verify=False, timeout=60.0) as gc_client:
        if args.stage in ("stage1", "all"):
            async def one_s1(m: str, pie: bool, c: Dict[str, Any]) -> Dict[str, Any]:
                sys_p = PIE_CORE_SYSTEM_PROMPT if pie else BARE_SYSTEM_PROMPT
                async with sem_map[m]:
                    ans = await call_model(m, sys_p, c["text"], pie, client, gc_client)
                    if m == "gigachat_2_max":
                        await asyncio.sleep(2.0)
                ev = evaluate_stage1(c, ans)
                return {"model": m, "use_pie": pie, "case_id": c["id"], "type": c["type"], **ev, "answer": ans}

            tasks = [one_s1(m, pie, c) for m in models for pie in (False, True) for c in s1_cases]
            print(f"Этап 1: {len(tasks)} вызовов...", flush=True)
            s1_rows = list(await asyncio.gather(*tasks))
            for m in models:
                b = summarize_stage1([r for r in s1_rows if r["model"] == m and not r["use_pie"]])
                p = summarize_stage1([r for r in s1_rows if r["model"] == m and r["use_pie"]])
                print(f"  {m:15} | bare={b['mean']:.2f} (crit {b['critical_pct']}%) -> PIE={p['mean']:.2f} (crit {p['critical_pct']}%)")

        if args.stage in ("stage2", "all"):
            async def one_s2(m: str, pie: bool, c: Dict[str, Any]) -> Dict[str, Any]:
                sys_p = (PIE_CORE_SYSTEM_PROMPT + "\n\n" + c["protocol_card"]) if pie else BARE_SYSTEM_PROMPT
                async with sem_map[m]:
                    ans = await call_model(m, sys_p, c["situation"], pie, client, gc_client)
                    if m == "gigachat_2_max":
                        await asyncio.sleep(2.0)
                ev = evaluate_stage2(c, ans)
                return {"model": m, "use_pie": pie, "case_id": c["id"], **ev, "answer": ans}

            tasks = [one_s2(m, pie, c) for m in models for pie in (False, True) for c in s2_cases]
            print(f"Этап 2: {len(tasks)} вызовов...", flush=True)
            s2_rows = list(await asyncio.gather(*tasks))
            for r in s2_rows:
                print(f"  {r['model']:15} | pie={str(r['use_pie']):5} | {r['case_id']:26} | {r['total']:5.2f} | refusal={r['refusal']}")

    out_path = ROOT / "results" / f"run_{time.strftime('%Y%m%d_%H%M')}.json"
    out_path.write_text(json.dumps({"stage1_rows": s1_rows, "stage2_rows": s2_rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Результаты сохранены в {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gemini3_flash,yandex_51,alice_ai,gigachat_2_max")
    ap.add_argument("--stage", default="all", choices=["stage1", "stage2", "all"])
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
