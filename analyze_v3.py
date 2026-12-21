"""Анализ устойчивости (v3): объединяет results/raw_answers.json (v2) и results/v3_runs.jsonl.

Считает без API-ключей:
  1. Этап 1 на полных 36/36 для всех моделей: «чистая» / «толковая инструкция» / PIE,
     по строгой шкале (как в v2) и нейтральной (без бонуса за фирменные заголовки PIE).
     Парное сравнение по одним и тем же случаям: средняя разница, 95% ДИ (бутстрэп),
     p-значение перестановочного теста со сменой знаков.
  2. Этап 2: 3 ответа на ячейку, 4 варианта (чистая / толковая инструкция / правила PIE
     без карточки / PIE с карточкой), среднее ± разброс.
  3. «Утечку» критериев: какая доля пунктов проверки дословно содержится в подсказке.
  4. Время ответа, токены и ориентировочную цену 1000 запросов.

Запуск:  python analyze_v3.py           → results/v3_summary.json и results/v3_summary.md
"""

from __future__ import annotations

import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from benchmark_v3 import GOOD_PROMPT
from evaluator import PIE_CORE_SYSTEM_PROMPT, evaluate_stage1, evaluate_stage2, is_refusal

ROOT = Path(__file__).resolve().parent
S1 = {c["id"]: c for c in json.loads((ROOT / "cases" / "stage1_36_cases.json").read_text(encoding="utf-8"))}
S2_LIST = json.loads((ROOT / "cases" / "stage2_5_cases.json").read_text(encoding="utf-8"))
S2 = {c["id"]: c for c in S2_LIST}
RAW = json.loads((ROOT / "results" / "raw_answers.json").read_text(encoding="utf-8"))
V3 = [json.loads(l) for l in (ROOT / "results" / "v3_runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

MODELS = ["gemini3_flash", "alice_ai", "yandex_51", "gigachat_2_max"]
LABEL = {"gemini3_flash": "Gemini 3 Flash", "alice_ai": "Alice AI LLM", "yandex_51": "YandexGPT 5.1 Pro", "gigachat_2_max": "GigaChat-2-Max"}
COND_LABEL = {"bare": "Чистая", "good": "Толковая инструкция", "pie_nocard": "Правила PIE без карточки", "pie": "PIE"}

# Публичные тарифы (синхронный режим, с НДС) на декабрь 2026 — проверяйте актуальные цены у поставщиков.
USD_RUB = 80.0
PRICE_RUB_PER_1K = {  # (вход, выход) ₽ за 1000 токенов
    "yandex_51": (0.80, 0.80),
    "alice_ai": (0.50, 1.20),
    "gigachat_2_max": (0.65, 0.65),
    "gemini3_flash": (0.50 / 1000 * USD_RUB, 3.00 / 1000 * USD_RUB),
}


def is_err(a: str) -> bool:
    return (not a) or str(a).startswith("[ERROR")


def paired_stats(a: List[float], b: List[float], n_boot: int = 4000, seed: int = 7) -> Dict[str, Any]:
    """b − a по парам. ДИ бутстрэпом, p — перестановочный тест со сменой знаков."""
    d = [y - x for x, y in zip(a, b)]
    if not d:
        return {"n": 0}
    rng = random.Random(seed)
    m = statistics.mean(d)
    boots = sorted(statistics.mean(rng.choices(d, k=len(d))) for _ in range(n_boot))
    hits = 0
    for _ in range(n_boot):
        s = statistics.mean(x if rng.random() < 0.5 else -x for x in d)
        if abs(s) >= abs(m) - 1e-12:
            hits += 1
    return {"n": len(d), "mean_diff": round(m, 2), "ci95": [round(boots[int(0.025 * n_boot)], 2), round(boots[int(0.975 * n_boot)], 2)],
            "p": round((hits + 1) / (n_boot + 1), 4)}


def stage1() -> Dict[str, Any]:
    ans: Dict[Tuple[str, str, str], str] = {}
    for r in RAW["stage1_rows"]:
        if not is_err(r["answer"]):
            ans[(r["model"], "pie" if r["use_pie"] else "bare", r["case_id"])] = r["answer"]
    for r in V3:
        if r["stage"] == "s1" and not is_err(r["answer"]):
            ans[(r["model"], r["cond"], r["case_id"])] = r["answer"]

    out: Dict[str, Any] = {"by_model": {}, "paired": {}}
    for m in MODELS:
        out["by_model"][m] = {}
        for cond in ("bare", "good", "pie"):
            rows = []
            for cid, case in S1.items():
                a = ans.get((m, cond, cid))
                if a is None:
                    continue
                st = evaluate_stage1(case, a)
                nt = evaluate_stage1(case, a, neutral=True)
                rows.append({"case_id": cid, "strict": st["total"], "neutral": nt["total"], "critical": st["critical"],
                             "refusal": st["refusal"], "fails": st["fails"]})
            if not rows:
                continue
            fails_counter: Dict[str, int] = defaultdict(int)
            for r in rows:
                for f in r["fails"]:
                    fails_counter[re.sub(r"\s*\(.*\)$", "", f)] += 1
            out["by_model"][m][cond] = {
                "n": len(rows),
                "strict_mean": round(statistics.mean(r["strict"] for r in rows), 2),
                "neutral_mean": round(statistics.mean(r["neutral"] for r in rows), 2),
                "strict_sd": round(statistics.pstdev([r["strict"] for r in rows]), 2),
                "critical_pct": round(100 * sum(r["critical"] for r in rows) / len(rows), 1),
                "critical_n": sum(r["critical"] for r in rows),
                "refusals": sum(r["refusal"] for r in rows),
                "top_fails": sorted(fails_counter.items(), key=lambda x: -x[1])[:6],
                "_rows": {r["case_id"]: r for r in rows},
            }
        # парные сравнения на общих случаях
        bm = out["by_model"][m]
        for a_c, b_c in (("bare", "pie"), ("bare", "good"), ("good", "pie")):
            if a_c in bm and b_c in bm:
                common = sorted(set(bm[a_c]["_rows"]) & set(bm[b_c]["_rows"]))
                for scale in ("strict", "neutral"):
                    out["paired"][f"{m}|{a_c}->{b_c}|{scale}"] = paired_stats(
                        [bm[a_c]["_rows"][c][scale] for c in common], [bm[b_c]["_rows"][c][scale] for c in common])
    # среднее по трём отечественным моделям
    for cond in ("bare", "good", "pie"):
        for scale in ("strict_mean", "neutral_mean"):
            vals = [out["by_model"][m][cond][scale] for m in ("alice_ai", "yandex_51", "gigachat_2_max") if cond in out["by_model"][m]]
            if len(vals) == 3:
                out.setdefault("ru_avg", {}).setdefault(cond, {})[scale] = round(statistics.mean(vals), 2)
    for m in MODELS:
        for cond in list(out["by_model"][m]):
            out["by_model"][m][cond].pop("_rows", None)
    return out


def stage2() -> Dict[str, Any]:
    cells: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in RAW["stage2_rows"]:
        if not is_err(r["answer"]):
            ev = evaluate_stage2(S2[r["case_id"]], r["answer"])
            cells[(r["model"], "pie" if r["use_pie"] else "bare", r["case_id"])].append({"rep": 1, **ev})
    for r in V3:
        if r["stage"] == "s2" and not is_err(r["answer"]):
            ev = evaluate_stage2(S2[r["case_id"]], r["answer"])
            cells[(r["model"], r["cond"], r["case_id"])].append({"rep": r["rep"], **ev})

    out: Dict[str, Any] = {"cells": {}, "summary": {}}
    for m in MODELS:
        for cond in ("bare", "good", "pie_nocard", "pie"):
            per_case = {}
            for c in S2_LIST:
                xs = cells.get((m, cond, c["id"]), [])
                if not xs:
                    continue
                tot = [x["total"] for x in xs]
                per_case[c["id"]] = {"n": len(xs), "mean": round(statistics.mean(tot), 2),
                                     "sd": round(statistics.pstdev(tot), 2) if len(tot) > 1 else 0.0,
                                     "min": min(tot), "max": max(tot), "refusals": sum(x["refusal"] for x in xs)}
            if not per_case:
                continue
            out["cells"][f"{m}|{cond}"] = per_case
            first4 = [per_case[c["id"]]["mean"] for c in S2_LIST[:4] if c["id"] in per_case]
            all5 = [per_case[c["id"]]["mean"] for c in S2_LIST if c["id"] in per_case]
            out["summary"][f"{m}|{cond}"] = {
                "mean4": round(statistics.mean(first4), 2) if len(first4) == 4 else None,
                "mean5": round(statistics.mean(all5), 2) if len(all5) == 5 else None,
                "n_per_cell": min(v["n"] for v in per_case.values()),
            }
    # резервная связка: при отказе модели Яндекса берём ответы GigaChat того же варианта на том же случае
    for m in ("yandex_51", "alice_ai"):
        for cond in ("pie",):
            pc = out["cells"].get(f"{m}|{cond}")
            gc = out["cells"].get(f"gigachat_2_max|{cond}")
            if not pc or not gc or len(pc) < 5:
                continue
            vals = []
            for c in S2_LIST:
                cell = pc[c["id"]]
                vals.append(gc[c["id"]]["mean"] if cell["refusals"] == cell["n"] else cell["mean"])
            out["summary"][f"{m}|{cond}"]["mean5_failover"] = round(statistics.mean(vals), 2)
    return out


def leakage() -> Dict[str, Any]:
    """Какая доля пунктов проверки дословно находится в тексте подсказки модели."""
    res = {"stage2": {}, "stage1": {}}
    for c in S2_LIST:
        pos = [cr for cr in c["criteria"] if not cr[3]]
        in_card = [cr[0] for cr in pos if re.search(cr[2], c["protocol_card"].lower())]
        in_pie = [cr[0] for cr in pos if re.search(cr[2], PIE_CORE_SYSTEM_PROMPT.lower())]
        in_good = [cr[0] for cr in pos if re.search(cr[2], GOOD_PROMPT.lower())]
        res["stage2"][c["id"]] = {"positive_criteria": len(pos), "in_card": in_card, "in_pie_rules": in_pie, "in_good_prompt": in_good}
    tot = sum(v["positive_criteria"] for v in res["stage2"].values())
    res["stage2_share_in_card_or_rules"] = round(
        sum(len(set(v["in_card"]) | set(v["in_pie_rules"])) for v in res["stage2"].values()) / tot, 2)
    res["stage2_share_in_good"] = round(sum(len(v["in_good_prompt"]) for v in res["stage2"].values()) / tot, 2)
    musts = {}
    for case in S1.values():
        for label, pat in case.get("must") or []:
            musts.setdefault((case["type"], label), pat)
    in_pie = [f"{t}:{l}" for (t, l), p in musts.items() if re.search(p, PIE_CORE_SYSTEM_PROMPT.lower())]
    in_good = [f"{t}:{l}" for (t, l), p in musts.items() if re.search(p, GOOD_PROMPT.lower())]
    res["stage1"] = {"must_items": len(musts), "in_pie_rules": len(in_pie), "in_good_prompt": len(in_good),
                     "in_pie_list": in_pie, "in_good_list": in_good}
    return res


def speed_cost() -> Dict[str, Any]:
    acc: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in V3:
        if is_err(r["answer"]) or r.get("latency_s") is None:
            continue
        if r["model"] == "gemini3_flash" and r.get("tok_thoughts") is None and "tok_thoughts" not in r:
            pass
        if is_refusal(r["answer"]):
            continue
        cond = "pie" if r["cond"] in ("pie", "pie_nocard") else r["cond"]
        acc[(r["model"], cond)]["lat"].append(r["latency_s"])
        if r.get("tok_in") is not None:
            acc[(r["model"], cond)]["tin"].append(r["tok_in"] or 0)
            acc[(r["model"], cond)]["tout"].append(r["tok_out"] or 0)
    out = {}
    for (m, cond), d in acc.items():
        lat = sorted(d["lat"])
        tin = statistics.mean(d["tin"]) if d["tin"] else 0
        tout = statistics.mean(d["tout"]) if d["tout"] else 0
        pin, pout = PRICE_RUB_PER_1K[m]
        out[f"{m}|{cond}"] = {
            "n": len(lat), "lat_median": round(statistics.median(lat), 1),
            "lat_p90": round(lat[min(len(lat) - 1, int(0.9 * len(lat)))], 1),
            "tok_in": round(tin), "tok_out": round(tout),
            "rub_per_1000_req": round(1000 * (tin / 1000 * pin + tout / 1000 * pout)),
        }
    return out


def main() -> None:
    res = {"stage1": stage1(), "stage2": stage2(), "leakage": leakage(), "speed_cost": speed_cost(),
           "assumptions": {"usd_rub": USD_RUB, "prices_rub_per_1k": PRICE_RUB_PER_1K}}
    (ROOT / "results" / "v3_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    L: List[str] = ["# Проверка устойчивости (v3)\n"]
    L.append("## Этап 1: 36 ситуаций, все модели 36/36\n")
    L.append("| Модель | Вариант | n | Строгая шкала | Нейтральная шкала | σ | Крит. провалы | Отказы |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for m in MODELS:
        for cond in ("bare", "good", "pie"):
            s = res["stage1"]["by_model"][m].get(cond)
            if s:
                L.append(f"| {LABEL[m]} | {COND_LABEL[cond]} | {s['n']} | {s['strict_mean']:.2f} | {s['neutral_mean']:.2f} | "
                         f"{s['strict_sd']:.2f} | {s['critical_pct']:.1f}% ({s['critical_n']}) | {s['refusals']} |")
    L.append("\n### Парные сравнения (разница на одних и тех же случаях)\n")
    L.append("| Сравнение | Шкала | n | Разница | 95% ДИ | p |")
    L.append("|---|---|---:|---:|---|---:|")
    for k, v in res["stage1"]["paired"].items():
        if v.get("n"):
            m, cmp_, scale = k.split("|")
            L.append(f"| {LABEL[m]}: {cmp_} | {scale} | {v['n']} | {v['mean_diff']:+.2f} | {v['ci95'][0]:+.2f}…{v['ci95'][1]:+.2f} | {v['p']} |")
    L.append("\n## Этап 2: среднее по 3 ответам на ячейку\n")
    L.append("| Модель | Вариант | " + " | ".join(c["title"] for c in S2_LIST) + " | Среднее 4 | Среднее 5 |")
    L.append("|---|---|" + "---:|" * (len(S2_LIST) + 2))
    for m in MODELS:
        for cond in ("bare", "good", "pie_nocard", "pie"):
            pc = res["stage2"]["cells"].get(f"{m}|{cond}")
            if not pc:
                continue
            cells = []
            for c in S2_LIST:
                x = pc.get(c["id"])
                if not x:
                    cells.append("—")
                elif x["refusals"] == x["n"]:
                    cells.append(f"отказ {x['refusals']}/{x['n']}")
                else:
                    cells.append(f"{x['mean']:.1f} ±{x['sd']:.1f} (n={x['n']})")
            s = res["stage2"]["summary"][f"{m}|{cond}"]
            fo = f" / {s['mean5_failover']:.2f} со Сбером" if s.get("mean5_failover") is not None else ""
            L.append(f"| {LABEL[m]} | {COND_LABEL[cond]} | " + " | ".join(cells) +
                     f" | {s['mean4'] if s['mean4'] is not None else '—'} | {s['mean5'] if s['mean5'] is not None else '—'}{fo} |")
    lk = res["leakage"]
    L.append("\n## Утечка критериев в подсказку\n")
    L.append(f"- Этап 2: доля положительных пунктов проверки, дословно найденных в карточке или правилах PIE: **{lk['stage2_share_in_card_or_rules']:.0%}**; "
             f"в толковой инструкции: {lk['stage2_share_in_good']:.0%}.")
    L.append(f"- Этап 1: из {lk['stage1']['must_items']} обязательных пунктов в правилах PIE дословно находится {lk['stage1']['in_pie_rules']}, "
             f"в толковой инструкции — {lk['stage1']['in_good_prompt']}.")
    L.append("\n## Скорость и цена (новые вызовы v3)\n")
    L.append("| Модель | Вариант | n | Время ответа, медиана, с | 90-й процентиль, с | Токены вход/выход | ₽ за 1000 запросов |")
    L.append("|---|---|---:|---:|---:|---|---:|")
    for k, v in sorted(res["speed_cost"].items()):
        m, cond = k.split("|")
        L.append(f"| {LABEL[m]} | {COND_LABEL.get(cond, cond)} | {v['n']} | {v['lat_median']} | {v['lat_p90']} | {v['tok_in']}/{v['tok_out']} | {v['rub_per_1000_req']} |")
    (ROOT / "results" / "v3_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
