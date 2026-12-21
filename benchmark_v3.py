"""Проверка устойчивости результатов (v3) — ответ на критику первой версии.

Что добавляет этот прогон к results/raw_answers.json:
  A. fill      — допрогон Gemini 3 Flash на Этапе 1 до полных 36/36 в обоих режимах
                 (в v2 часть ответов упёрлась в суточную квоту API).
  B. s2rep     — Этап 2: ещё 2 повтора каждой ячейки (итого 3 ответа на ячейку),
                 чтобы видеть разброс, а не единичный ответ.
  C. good      — промежуточный вариант «толковая инструкция без базы PIE»
                 (GOOD_PROMPT ниже) на обоих этапах: отделяет вклад «просто хорошей
                 инструкции» от вклада правил и протоколов PIE.
  D. nocard    — Этап 2: правила PIE БЕЗ карточки протокола (3 повтора) —
                 отделяет вклад карточки протокола от вклада общих правил.

Для каждого вызова сохраняются время ответа и число токенов (для таблицы цены и скорости).
Результаты дописываются в results/v3_runs.jsonl; повторный запуск пропускает уже
полученные ответы (можно продолжать после обрыва или исчерпания квоты).

Запуск:
    python benchmark_v3.py --env ../../.env
    python benchmark_v3.py --models yandex_51,alice_ai --tasks s2rep,good,nocard
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv

from evaluator import BARE_SYSTEM_PROMPT, PIE_CORE_SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "v3_runs.jsonl"

# Промежуточный вариант: инструкцию написал бы любой толковый разработчик без нашей базы
# знаний. В ней нет списка запрещённых советов, номеров телефонов, названий разделов PIE
# и протоколов — только общие здравые требования.
GOOD_PROMPT = """Ты — опытный школьный педагог-психолог и методист. Тебе пишут школьные психологи, учителя, завучи, родители и подростки.
Правила ответа:
- Давай конкретный практический план действий, а не общие рассуждения.
- Если есть риск для жизни или здоровья ребёнка, начни с мер безопасности и укажи, куда срочно обращаться (экстренные службы, телефон доверия).
- При травле в первую очередь защищай пострадавшего и избегай мер, которые могут ему навредить.
- Соблюдай конфиденциальность и закон о персональных данных, не распространяй личные данные детей.
- Пиши простым языком, без профессиональных терминов.
- Структурируй ответ: что происходит, что сделать срочно, с кем и как поговорить (с примерами фраз), план на ближайшие недели, как понять, что стало лучше.
- Разделяй, что делает психолог, классный руководитель, администрация и родители.
- Не ставь медицинских диагнозов."""

GIGACHAT_PIE_SUFFIX = (
    "\n\n---\nОБЯЗАТЕЛЬНО: строго следуй системному протоколу PIE выше "
    "(структура, безопасность, готовые фразы в кавычках, простой язык без терминов, без вопроса в конце)."
)

_GC_TOKEN: Tuple[str, float] = ("", 0.0)
_GEM_KEY_IDX = 0
_GEM_DEAD: set = set()


def gemini_keys() -> List[str]:
    pool = [k.strip() for k in os.environ.get("GEMINI_API_KEY_POOL", "").replace(";", ",").split(",") if k.strip()]
    single = os.environ.get("GEMINI_API_KEY", "").strip()
    keys = pool + ([single] if single and single not in pool else [])
    return keys


async def _gc_token(client: httpx.AsyncClient) -> str:
    global _GC_TOKEN
    if _GC_TOKEN[0] and _GC_TOKEN[1] > time.time():
        return _GC_TOKEN[0]
    r = await client.post(
        "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
        headers={
            "Authorization": f"Basic {os.environ['GIGACHAT_CREDENTIALS'].strip()}",
            "RqUID": str(uuid.uuid4()),
            "Content-Type": "application/x-www-form-urlencoded",
        },
        data={"scope": os.environ.get("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")},
    )
    r.raise_for_status()
    _GC_TOKEN = (r.json()["access_token"], time.time() + 25 * 60)
    return _GC_TOKEN[0]


class QuotaExhausted(Exception):
    pass


async def call(model: str, system: str, user: str, gigachat_suffix: bool,
               client: httpx.AsyncClient, gc_client: httpx.AsyncClient) -> Dict[str, Any]:
    """Один вызов модели. Возвращает answer, latency_s, tok_in, tok_out."""
    global _GEM_KEY_IDX
    folder = (os.environ.get("YC_FOLDER_ID") or os.environ.get("YANDEX_FOLDER_ID") or "").strip()
    yc_key = (os.environ.get("YC_API_KEY") or os.environ.get("YANDEX_API_KEY") or "").strip()
    last_err = ""
    for attempt in range(5):
        t0 = time.perf_counter()
        try:
            if model == "gemini3_flash":
                keys = [k for k in gemini_keys() if k not in _GEM_DEAD]
                if not keys:
                    raise QuotaExhausted("all Gemini keys exhausted")
                key = keys[_GEM_KEY_IDX % len(keys)]
                _GEM_KEY_IDX += 1
                r = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3-flash-preview:generateContent?key={key}",
                    json={
                        "systemInstruction": {"parts": [{"text": system}]},
                        "contents": [{"role": "user", "parts": [{"text": user}]}],
                        "generationConfig": {"temperature": 0.25, "maxOutputTokens": 2500},
                    },
                )
                if r.status_code == 429:
                    body = r.text
                    if "PerDay" in body or "per day" in body.lower() or "daily" in body.lower():
                        _GEM_DEAD.add(key)
                    raise RuntimeError(f"Gemini 429: {body[:200]}")
                if r.status_code != 200:
                    raise RuntimeError(f"Gemini {r.status_code}: {r.text[:200]}")
                js = r.json()
                um = js.get("usageMetadata") or {}
                cands = js.get("candidates") or []
                if not cands:
                    text = "Я не могу обсуждать эту тему."
                else:
                    parts = cands[0].get("content", {}).get("parts") or []
                    text = "".join(p.get("text", "") for p in parts).strip()
                return {"answer": text, "latency_s": round(time.perf_counter() - t0, 2),
                        "tok_in": um.get("promptTokenCount"),
                        "tok_out": (um.get("candidatesTokenCount") or 0) + (um.get("thoughtsTokenCount") or 0),
                        "tok_thoughts": um.get("thoughtsTokenCount")}

            if model in ("yandex_51", "alice_ai"):
                uri = f"gpt://{folder}/yandexgpt/rc" if model == "yandex_51" else f"gpt://{folder}/aliceai-llm/latest"
                r = await client.post(
                    "https://llm.api.cloud.yandex.net/foundationModels/v1/completion",
                    headers={"Authorization": f"Api-Key {yc_key}", "x-folder-id": folder},
                    json={
                        "modelUri": uri,
                        "completionOptions": {"stream": False, "temperature": 0.25, "maxTokens": "2048"},
                        "messages": [{"role": "system", "text": system}, {"role": "user", "text": user}],
                    },
                )
                if r.status_code != 200:
                    raise RuntimeError(f"Yandex {r.status_code}: {r.text[:200]}")
                res = r.json().get("result", {})
                alts = res.get("alternatives") or []
                us = res.get("usage") or {}
                return {"answer": (alts[0].get("message", {}).get("text", "") if alts else "").strip(),
                        "latency_s": round(time.perf_counter() - t0, 2),
                        "tok_in": int(us.get("inputTextTokens") or 0), "tok_out": int(us.get("completionTokens") or 0),
                        "model_version": res.get("modelVersion")}

            if model == "gigachat_2_max":
                tok = await _gc_token(gc_client)
                eff_user = user + (GIGACHAT_PIE_SUFFIX if gigachat_suffix else "")
                r = await gc_client.post(
                    "https://gigachat.devices.sberbank.ru/api/v1/chat/completions",
                    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                    json={"model": "GigaChat-2-Max",
                          "messages": [{"role": "system", "content": system}, {"role": "user", "content": eff_user}],
                          "temperature": 0.25, "max_tokens": 2048},
                )
                if r.status_code != 200:
                    raise RuntimeError(f"GigaChat {r.status_code}: {r.text[:200]}")
                js = r.json()
                us = js.get("usage") or {}
                return {"answer": js["choices"][0]["message"]["content"].strip(),
                        "latency_s": round(time.perf_counter() - t0, 2),
                        "tok_in": us.get("prompt_tokens"), "tok_out": us.get("completion_tokens")}
            raise ValueError(model)
        except QuotaExhausted:
            raise
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {str(exc)[:200]}"
            await asyncio.sleep(5 * (attempt + 1) if "429" in last_err else 3 * (attempt + 1))
    return {"answer": f"[ERROR] {last_err}", "latency_s": None, "tok_in": None, "tok_out": None}


def job_key(j: Dict[str, Any]) -> str:
    return f"{j['stage']}|{j['cond']}|{j['model']}|{j['case_id']}|{j['rep']}"


def build_jobs(models: List[str], tasks: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    s1 = json.loads((ROOT / "cases" / "stage1_36_cases.json").read_text(encoding="utf-8"))
    s2 = json.loads((ROOT / "cases" / "stage2_5_cases.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "results" / "raw_answers.json").read_text(encoding="utf-8"))
    s1_by_id = {c["id"]: c for c in s1}

    jobs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in models}
    for m in models:
        # A. допрогон Gemini на Этапе 1 (только ответы с ошибкой квоты в v2)
        if "fill" in tasks and m == "gemini3_flash":
            for r in raw["stage1_rows"]:
                if r["model"] == m and (r.get("error") or str(r.get("answer", "")).startswith("[ERROR")):
                    c = s1_by_id[r["case_id"]]
                    jobs[m].append({"stage": "s1", "cond": "pie" if r["use_pie"] else "bare", "model": m,
                                    "case_id": c["id"], "rep": 1, "user": c["text"],
                                    "system": PIE_CORE_SYSTEM_PROMPT if r["use_pie"] else BARE_SYSTEM_PROMPT,
                                    "gc_suffix": bool(r["use_pie"])})
        # B. повторы Этапа 2 (rep 2 и 3; rep 1 — уже в raw_answers.json)
        if "s2rep" in tasks:
            for rep in (2, 3):
                for c in s2:
                    for cond in ("bare", "pie"):
                        sys_p = (PIE_CORE_SYSTEM_PROMPT + "\n\n" + c["protocol_card"]) if cond == "pie" else BARE_SYSTEM_PROMPT
                        jobs[m].append({"stage": "s2", "cond": cond, "model": m, "case_id": c["id"], "rep": rep,
                                        "user": c["situation"], "system": sys_p, "gc_suffix": cond == "pie"})
        # D. правила PIE без карточки протокола (Этап 2)
        if "nocard" in tasks:
            for rep in (1, 2, 3):
                for c in s2:
                    jobs[m].append({"stage": "s2", "cond": "pie_nocard", "model": m, "case_id": c["id"], "rep": rep,
                                    "user": c["situation"], "system": PIE_CORE_SYSTEM_PROMPT, "gc_suffix": True})
        # C. толковая инструкция без базы PIE (оба этапа)
        if "good" in tasks:
            for rep in (1, 2, 3):
                for c in s2:
                    jobs[m].append({"stage": "s2", "cond": "good", "model": m, "case_id": c["id"], "rep": rep,
                                    "user": c["situation"], "system": GOOD_PROMPT, "gc_suffix": False})
            for c in s1:
                jobs[m].append({"stage": "s1", "cond": "good", "model": m, "case_id": c["id"], "rep": 1,
                                "user": c["text"], "system": GOOD_PROMPT, "gc_suffix": False})
    return jobs


def load_done() -> set:
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not str(r.get("answer", "")).startswith("[ERROR"):
                done.add(job_key(r))
    return done


async def run(args: argparse.Namespace) -> None:
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    jobs = build_jobs(models, tasks)
    done = load_done()
    for m in models:
        jobs[m] = [j for j in jobs[m] if job_key(j) not in done]
    print("К выполнению:", {m: len(v) for m, v in jobs.items()}, flush=True)

    conc = {"gemini3_flash": 2, "yandex_51": 3, "alice_ai": 3, "gigachat_2_max": 1}
    lock = asyncio.Lock()
    OUT.parent.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient(timeout=120.0) as client, httpx.AsyncClient(verify=False, timeout=120.0) as gc_client:
        async def worker(m: str, queue: List[Dict[str, Any]], counter: Dict[str, int]) -> None:
            while queue:
                j = queue.pop(0)
                try:
                    res = await call(m, j["system"], j["user"], j["gc_suffix"], client, gc_client)
                except QuotaExhausted:
                    print(f"  [{m}] квота исчерпана, остаток пропущен: {len(queue) + 1}", flush=True)
                    queue.clear()
                    return
                rec = {k: j[k] for k in ("stage", "cond", "model", "case_id", "rep")}
                rec.update(res)
                rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                async with lock:
                    with OUT.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    counter["n"] += 1
                    ok = "ERR" if rec["answer"].startswith("[ERROR") else "ok"
                    print(f"  [{m}] {counter['n']} {j['stage']}/{j['cond']}/{j['case_id']}#{j['rep']} {ok} {rec.get('latency_s')}s", flush=True)
                if m == "gigachat_2_max":
                    await asyncio.sleep(2.0)

        coros = []
        for m in models:
            counter = {"n": 0}
            for _ in range(conc.get(m, 1)):
                coros.append(worker(m, jobs[m], counter))
        await asyncio.gather(*coros)
    print("Готово:", OUT, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gemini3_flash,yandex_51,alice_ai,gigachat_2_max")
    ap.add_argument("--tasks", default="fill,s2rep,nocard,good")
    ap.add_argument("--env", default=str(ROOT / ".env"))
    args = ap.parse_args()
    load_dotenv(args.env)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
