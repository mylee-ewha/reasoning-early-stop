#!/usr/bin/env python3
"""aime_a_post.py — A 문항에서 "정착한 뒤에 모델이 뭘 하는지" 보려고 정착 이후 풀이만 뽑는다 (CPU, 1분).

문항마다 다음을 한 파일(txt)에 모은다.
  - 머리말: 문항, 정답, 베이스 정답 여부, 정착 지점(토큰, 전체 대비 %), 생각 길이
  - 정착 직전 300토큰 (맥락)
  - ⟦정착⟧ 표시
  - 정착 뒤부터 </think> 까지의 풀이 (probe 지점마다 ⟦probe t=… 답=…⟧ 표시)
    6000토큰이 넘으면 앞 3000 + 뒤 1500 토큰만 남기고 가운데는 "(중략)"
  - </think> 뒤 최종 답 부분 (앞 300토큰)

문항 고르기(기본): 최종 정답인 A 를 정착이 빠른 순으로 세워 10·30·50·70·90%째 5개
                  + 최종 오답인 A 중 한가운데·90%째 2개 = 7개.  --ids 로 직접 고를 수도 있음.

사용 (transformers 가 있는 cot-quant 환경)
  python /home/yejin/reasoning-early-stop/src/aime/aime_a_post.py --out /home2/yejin/aime150/a_post.txt
전체 A (분석용 jsonl, 자르지 않음. 모든 probe 답 포함, 최종 오답 문항은 생각 전체도 포함)
  python /home/yejin/reasoning-early-stop/src/aime/aime_a_post.py --all --jsonl --out /home2/yejin/aime150/a_post_all.jsonl
"""
import argparse
import json
import re
from pathlib import Path

GREEDY_RESULTS = (Path("/home2/yejin/aime_l36_transfer32k_001/results"), Path("/home2/yejin/aime_ext32k_001/results"))
CASES = Path("/home2/yejin/aime150/cases150.json")
MODEL = "/home/yejin/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"


def parse_int(s):
    if s is None:
        return None
    m = re.fullmatch(r"\s*0*(\d{1,3})\s*", str(s))
    if m:
        return int(m.group(1))
    return 0 if re.fullmatch(r"\s*0+\s*", str(s)) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/home2/yejin/aime150/a_post.txt"))
    ap.add_argument("--ids", default="", help="쉼표로 문항 ID. 비우면 자동으로 7개")
    ap.add_argument("--max-post", type=int, default=6000)
    ap.add_argument("--all", action="store_true", help="A 문항 전부 (자동 7개 대신)")
    ap.add_argument("--jsonl", action="store_true", help="문항당 한 줄 jsonl 로 저장, 정착 뒤 풀이를 자르지 않음 (분석용)")
    a = ap.parse_args()

    cases = {c["item_id"]: c for c in json.loads(CASES.read_text())}
    A = {i: c for i, c in cases.items()
         if (c.get("pca_timing") or {}).get("status") == "commit_observed" and c["pca_timing"].get("commit_t") is not None}
    rel = {i: c["pca_timing"]["commit_t"] / c["baseline"]["reasoning_tokens"] for i, c in A.items()}
    if a.ids:
        ids = [x.strip() for x in a.ids.split(",") if x.strip()]
    elif a.all:
        ids = sorted(A, key=lambda i: rel[i])
    else:
        ok = sorted((i for i in A if A[i]["baseline"].get("gt_correct")), key=lambda i: rel[i])
        bad = sorted((i for i in A if not A[i]["baseline"].get("gt_correct")), key=lambda i: rel[i])
        pick = lambda xs, qs: [xs[min(int(q * len(xs)), len(xs) - 1)] for q in qs]
        ids = pick(ok, [0.1, 0.3, 0.5, 0.7, 0.9]) + pick(bad, [0.5, 0.9])
    print(f"[문항 수] {len(ids)}") if a.all else None
    if not a.all:
        print("[고른 문항] " + ", ".join(f"{i}({rel[i]:.0%}, {'정답' if A[i]['baseline'].get('gt_correct') else '오답'})" for i in ids))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    dec = lambda x: tok.decode(x, skip_special_tokens=False)
    files = {f.stem: f for d in GREEDY_RESULTS for f in d.glob("*.json")}

    out, rows = [], []
    for i in ids:
        r = json.loads(files[i].read_text())
        c = A[i]
        gen = r["generated_ids"]
        L = c["baseline"]["reasoning_tokens"]
        t_c = c["pca_timing"]["commit_t"]
        gold = parse_int(r["gold"])
        probes = sorted((p for p in r["probes"] if t_c < p["t"] <= L), key=lambda p: p["t"])
        ans = lambda p: parse_int(p.get("answer")) if p.get("termination") == "boxed_close" else None
        commit_ans = next((ans(p) for p in sorted(r["probes"], key=lambda p: p["t"]) if p["t"] >= t_c), None)
        if a.jsonl:
            rows.append(dict(item_id=i, gold=gold, correct=bool(c["baseline"].get("gt_correct")), think_len=L, commit_t=t_c,
                             commit_rel=t_c / L, commit_ans=commit_ans, pre=dec(gen[max(0, t_c - 300):t_c]),
                             post=dec(gen[t_c:L]), final=dec(gen[L:L + 300]),
                             probes_after=[dict(t=p["t"], ans=ans(p)) for p in probes],
                             probes_all=[dict(t=p["t"], ans=ans(p)) for p in sorted(r["probes"], key=lambda p: p["t"]) if p["t"] <= L],
                             full_think=None if c["baseline"].get("gt_correct") else dec(gen[:L])))
            continue

        head = [f"{'#' * 80}", f"# {i}", f"정답 {gold} / 베이스 {'정답' if c['baseline'].get('gt_correct') else '오답'} / "
                f"생각 길이 {L}토큰 / 정착 t={t_c} (전체의 {t_c / L:.0%}) / 정착 뒤 {L - t_c}토큰 ({1 - t_c / L:.0%})", "#" * 80, ""]
        body = ["[정착 직전 300토큰]", dec(gen[max(0, t_c - 300):t_c]),
                f"\n⟦정착 t={t_c} ({t_c / L:.0%}) 답={commit_ans}⟧\n", "[정착 뒤 풀이]"]
        # 정착 뒤 ~ </think>: probe 표시를 끼워 넣고, 길면 가운데 생략
        seg_lo, seg_hi = t_c, L
        keep = [(seg_lo, seg_hi)]
        if seg_hi - seg_lo > a.max_post:
            keep = [(seg_lo, seg_lo + 3000), (seg_hi - 1500, seg_hi)]
        for k, (lo, hi) in enumerate(keep):
            if k:
                body.append(f"\n…… (중략 {keep[1][0] - keep[0][1]}토큰) ……\n")
            prev = lo
            for p in probes:
                if lo < p["t"] <= hi:
                    body.append(dec(gen[prev:p["t"]]))
                    body.append(f"\n⟦probe t={p['t']} ({p['t'] / L:.0%}) 답={ans(p)}⟧\n")
                    prev = p["t"]
            body.append(dec(gen[prev:hi]))
        body += ["\n[</think> 뒤 최종 답 부분, 앞 300토큰]", dec(gen[L:L + 300]), "\n"]
        out.append("\n".join(head) + "".join(body))

    if a.jsonl:
        a.out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    else:
        a.out.write_text("\n".join(out), encoding="utf-8")
    print(f"[저장] {a.out}  ({a.out.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()