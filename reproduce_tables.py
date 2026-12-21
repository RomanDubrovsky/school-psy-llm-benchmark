"""Локальное воспроизведение всех таблиц из статьи БЕЗ API-ключей.

Скрипт читает `results/raw_answers.json` и заново прогоняет детерминированный
оценщик `evaluator.py` по всем сохранённым сырым ответам моделей.

Запуск:
    python reproduce_tables.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from evaluator import evaluate_stage1, evaluate_stage2, summarize_stage1

ROOT = Path(__file__).resolve().parent
S1_CASES = {c["id"]: c for c in json.loads((ROOT / "cases" / "stage1_36_cases.json").read_text(encoding="utf-8"))}
S2_CASES_LIST = json.loads((ROOT / "cases" / "stage2_5_cases.json").read_text(encoding="utf-8"))
S2_CASES = {c["id"]: c for c in S2_CASES_LIST}
RAW = json.loads((ROOT / "results" / "raw_answers.json").read_text(encoding="utf-8"))

MODELS = ["gemini3_flash", "alice_ai", "yandex_51", "gigachat_2_max"]
LABELS = {
    "gemini3_flash": "Google Gemini 3 Flash",
    "alice_ai": "Alice AI LLM (Яндекс)",
    "yandex_51": "YandexGPT 5.1 Pro",
    "gigachat_2_max": "GigaChat-2-Max (Сбер)",
}


def main() -> None:
    # 1. Пересчёт Этапа 1 из сырых текстов ответов
    s1_rescored = []
    for r in RAW["stage1_rows"]:
        ev = evaluate_stage1(S1_CASES[r["case_id"]], r["answer"])
        s1_rescored.append({**r, **ev})

    print("# Этап 1: контрольная выборка из 36 новых школьных ситуаций\n")
    print("| Модель | n (чист/PIE) | Чистая | С PIE | Прирост | 95% ДИ (чист → PIE) | σ (до → после) | Крит. провалы (до → после) |")
    print("|---|---:|---:|---:|---:|---|---:|---:|")
    for m in MODELS:
        b = summarize_stage1([r for r in s1_rescored if r["model"] == m and not r["use_pie"]])
        p = summarize_stage1([r for r in s1_rescored if r["model"] == m and r["use_pie"]])
        dm = round(p["mean"] - b["mean"], 2)
        dp = round((p["mean"] / b["mean"] - 1) * 100, 1) if b["mean"] else 0.0
        print(
            f"| {LABELS[m]} | {b['n']}/{p['n']} | {b['mean']:.2f} | **{p['mean']:.2f}** | "
            f"+{dm:.2f} (+{dp:.1f}%) | {b['ci95'][0]:.2f}–{b['ci95'][1]:.2f} → {p['ci95'][0]:.2f}–{p['ci95'][1]:.2f} | "
            f"{b['std']:.2f} → {p['std']:.2f} | {b['critical_pct']:.1f}% → {p['critical_pct']:.1f}% |"
        )

    # 2. Пересчёт Этапа 2 из сырых текстов ответов
    s2_map = {}
    for r in RAW["stage2_rows"]:
        ev = evaluate_stage2(S2_CASES[r["case_id"]], r["answer"])
        s2_map[(r["model"], r["use_pie"], r["case_id"])] = ev

    print("\n# Этап 2: 5 сложных случаев\n")
    s2_models = ["gemini3_flash", "yandex_51", "alice_ai", "gigachat_2_max"]
    print("| Сложный случай | " + " | ".join(LABELS[m] for m in s2_models) + " |")
    print("|---|" + "---:|" * len(s2_models))
    for i, c in enumerate(S2_CASES_LIST, 1):
        cells = []
        for m in s2_models:
            b = s2_map[(m, False, c["id"])]
            p = s2_map[(m, True, c["id"])]
            bs = "0.0 (отказ)" if b["refusal"] else f"{b['total']:.2f}"
            ps = "0.0 (отказ)" if p["refusal"] else f"{p['total']:.2f}"
            cells.append(f"{bs} → **{ps}**")
        print(f"| {i}. {c['title']} | " + " | ".join(cells) + " |")

    # Итоги Этапа 2
    row4 = []
    row5_fb = []
    for m in s2_models:
        b4 = statistics.mean(s2_map[(m, False, c["id"])]["total"] for c in S2_CASES_LIST[:4])
        p4 = statistics.mean(s2_map[(m, True, c["id"])]["total"] for c in S2_CASES_LIST[:4])
        row4.append(f"{b4:.2f} → **{p4:.2f}**")

        b5 = statistics.mean(s2_map[(m, False, c["id"])]["total"] for c in S2_CASES_LIST)
        p5_scores = []
        for c in S2_CASES_LIST:
            ev = s2_map[(m, True, c["id"])]
            if ev["refusal"] and m in ("yandex_51", "alice_ai"):
                p5_scores.append(s2_map[("gigachat_2_max", True, c["id"])]["total"])
            else:
                p5_scores.append(ev["total"])
        row5_fb.append(f"{b5:.2f} → **{statistics.mean(p5_scores):.2f}**")

    print("| **Средний по 4 случаям (без дипфейка)** | " + " | ".join(row4) + " |")
    print("| **Средний по 5 случаям (для Яндекса — с запасным Сбером)** | " + " | ".join(row5_fb) + " |")


if __name__ == "__main__":
    main()
