#!/usr/bin/env python3
"""aime_ext_prepare.py — AIME 2022·2023·2026 문항을 내려받아 확장 실험용 목록으로 고정한다 (CPU).

  2022·2023 : AI-MO/aimo-validation-aime (AoPS 주소에서 연도·시험·번호를 읽는다, 2024는 이미 있으므로 제외)
  2026      : math-ai/aime26 (30문항, 시험 I/II 구분은 원본에 확실치 않아 P01~P30 으로 번호만 붙인다)

검사
  - 연도별 30문항인지, ID 가 겹치지 않는지
  - 기존 2024·2025 60문항과 문제 본문이 겹치지 않는지 (NFKC + 공백 제거 후 완전 일치)
  - 정답이 0~999 정수인지

출력 JSON: {"items": [{id, year, exam, problem_number, problem, answer, source}], ...}

사용:
  python /home/yejin/reasoning-early-stop/src/aime/aime_ext_prepare.py --inspect      # 원본 열 이름만 확인
  python /home/yejin/reasoning-early-stop/src/aime/aime_ext_prepare.py \
      --out /home/yejin/project_gen_ai/manifests/aime/ext_2022_2023_2026.json
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

PROJECT = Path("/home/yejin/project_gen_ai")
AIMO = ("AI-MO/aimo-validation-aime", "train")
A26 = ("math-ai/aime26", "test")
A26_BACKUP = ("MathArena/aime_2026", "train")   # math-ai 쪽이 안 받아지면 이걸로 (같은 30문항, 첫 문항 답 277)
URL = re.compile(r"(\d{4})_AIME_(I{1,2})_Problems/Problem_(\d+)")


def norm(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s))


def answer_of(x):
    s = str(x).strip()
    if not re.fullmatch(r"[0-9]{1,3}", s):
        raise ValueError(f"정답이 0~999 정수가 아님: {x!r}")
    return str(int(s))


def pick(row, *names):
    for n in names:
        if n in row and row[n] is not None:
            return row[n]
    raise KeyError(f"열을 찾지 못함: {names} (있는 열: {list(row)})")


def parse_aimo(rows, years=(2022, 2023)):
    items = []
    for i, row in enumerate(rows):
        m = URL.search(str(pick(row, "url", "link", "source")))
        if not m:
            raise ValueError(f"{i}번째 행 주소에서 연도·번호를 못 읽음: {row.get('url')}")
        year, exam, num = int(m[1]), m[2], int(m[3])
        if year not in years:
            continue
        items.append({"id": f"aime_{year}_{exam}_{num:02d}", "year": year, "exam": exam,
                      "problem_number": num, "problem": pick(row, "problem", "question"),
                      "answer": answer_of(pick(row, "answer")),
                      "source": f"{AIMO[0]} row {i}"})
    return items


def parse_aime26(rows, src):
    def key(ir):
        i, r = ir
        v = r.get("id", r.get("problem_idx"))
        return int(v) if v is not None and str(v).strip().isdigit() else i
    ordered = [r for _, r in sorted(enumerate(rows), key=key)]
    return [{"id": f"aime_2026_P{k:02d}", "year": 2026, "exam": None, "problem_number": k,
             "problem": pick(r, "problem", "question"), "answer": answer_of(pick(r, "answer")),
             "source": f"{src} id {r.get('id', r.get('problem_idx'))}"} for k, r in enumerate(ordered, 1)]


def check(items, existing_texts):
    c = Counter(it["year"] for it in items)
    if c != Counter({2022: 30, 2023: 30, 2026: 30}):
        raise ValueError(f"연도별 문항 수가 30이 아님: {dict(c)}")
    if len({it["id"] for it in items}) != len(items):
        raise ValueError("ID 중복")
    seen = {}
    for it in items:
        k = norm(it["problem"])
        if k in existing_texts:
            raise ValueError(f"기존 2024·2025 문항과 본문이 같음: {it['id']} = {existing_texts[k]}")
        if k in seen:
            raise ValueError(f"확장 문항끼리 본문이 같음: {it['id']} = {seen[k]}")
        seen[k] = it["id"]


def existing():
    sys.path.insert(0, str(PROJECT))
    from inspect_aime import read_items
    return {norm(it["problem"]): it["id"] for it in read_items(PROJECT / "data/raw/aime")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJECT / "manifests/aime/ext_2022_2023_2026.json"))
    ap.add_argument("--inspect", action="store_true", help="원본 열 이름과 첫 행만 출력하고 끝")
    a = ap.parse_args()

    from datasets import load_dataset
    aimo = list(load_dataset(AIMO[0], split=AIMO[1]))
    try:
        a26, src26 = list(load_dataset(A26[0], split=A26[1])), A26[0]
    except Exception as e:  # noqa: BLE001
        print(f"[알림] {A26[0]} 받기 실패({type(e).__name__}) → {A26_BACKUP[0]} 사용")
        a26, src26 = list(load_dataset(A26_BACKUP[0], split=A26_BACKUP[1])), A26_BACKUP[0]
    if a.inspect:
        for name, rows in ((AIMO[0], aimo), (src26, a26)):
            print(f"[{name}] {len(rows)}행, 열 {list(rows[0])}")
            print({k: str(v)[:80] for k, v in rows[0].items()})
        return

    items = parse_aimo(aimo) + parse_aime26(a26, src26)
    old = existing()
    check(items, old)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"이미 있음(덮어쓰지 않음): {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": "aime_ext", "years": [2022, 2023, 2026],
                               "sources": [AIMO[0], src26], "n": len(items),
                               "note_2026": "시험 I/II 구분 미확인, 원본 순서로 P01~P30",
                               "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장 {out}  문항 {len(items)}개  연도별 {dict(Counter(i['year'] for i in items))}")
    print(f"기존 60문항과 본문 중복 없음 (비교 {len(old)}개)")


if __name__ == "__main__":
    main()