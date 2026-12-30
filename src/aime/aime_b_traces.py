#!/usr/bin/env python3
"""aime_b_traces.py — 잘린 체인(B) 풀이를 팀이 읽을 수 있는 텍스트로 뽑는다 (CPU, 1분 안쪽).

B trace 공유.
  - 문항마다 txt 하나: 머리말(문항, 정답, 길이, 정착 상태) + 풀이 원문.
    풀이 중간 probe 지점마다 ⟦probe t=토큰위치 (전체의 몇 %) 답=… ✓⟧ 표시를 끼워 넣어,
    언제 어떤 답을 내다가 어떻게 바뀌었는지 원문과 같이 읽을 수 있게 한다.
  - index.md: 문항별 한 줄 요약 (probe 수, 같은 답 최장 연속, 한 번이라도 정답을 냈는지, 마지막 probe 답)

기본 대상: 32k 에서 잘리고 정착이 없는 체인(팀 B). --ids 로 원하는 문항만 고를 수도 있다.
--b-forced 에 aime_b_forced.py 출력을 주면 잘린 지점 강제 답도 머리말과 index 에 같이 적는다.

사용 (transformers 가 있는 cot-quant 환경)
  python /home/yejin/reasoning-early-stop/src/aime/aime_b_traces.py --out /home2/yejin/aime150/b_traces \\
      --b-forced /home2/yejin/aime150/b_forced.jsonl
  공유할 때: 폴더째 압축  →  tar czf /home2/yejin/aime150/b_traces.tgz -C /home2/yejin/aime150 b_traces
"""
import argparse
import json
import re
from pathlib import Path

GREEDY_RESULTS = (Path("/home2/yejin/aime_l36_transfer32k_001/results"),
                  Path("/home2/yejin/aime_ext32k_001/results"))
MODEL = "/home/yejin/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
CAP = "32768"


def parse_int(s):
    if s is None:
        return None
    m = re.fullmatch(r"\s*0*(\d{1,3})\s*", str(s))
    if m:
        return int(m.group(1))
    return 0 if re.fullmatch(r"\s*0+\s*", str(s)) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/home2/yejin/aime150/b_traces"))
    ap.add_argument("--ids", default="", help="쉼표로 문항 ID. 비우면 팀 B 전부")
    ap.add_argument("--b-forced", type=Path, default=None, help="aime_b_forced.py 출력 jsonl (선택)")
    ap.add_argument("--run-min", type=int, default=5, help="'중간 수렴'으로 볼 연속 같은 답 probe 수")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    forced = {}
    if a.b_forced and a.b_forced.exists():
        forced = {r["item_id"]: r for r in map(json.loads, filter(str.strip, a.b_forced.open()))}

    want = {x.strip() for x in a.ids.split(",") if x.strip()}
    a.out.mkdir(parents=True, exist_ok=True)
    index = []
    for f in sorted(f for d in GREEDY_RESULTS for f in d.glob("*.json")):
        if want and f.stem not in want:
            continue
        r = json.loads(f.read_text())
        ev = r["evaluation"][CAP]
        status = (ev.get("commit_timing") or {}).get("status")
        truncated = ev["policies"]["baseline"]["termination"] == "max_new_tokens"
        if not want and not (truncated and status != "commit_observed"):
            continue
        uid, gold = r["item_id"], parse_int(r["gold"])
        gen = r["generated_ids"]
        L = len(gen)
        probes = sorted((p for p in r["probes"] if p["t"] <= L), key=lambda p: p["t"])
        answers = [parse_int(p.get("answer")) if p.get("termination") == "boxed_close" else None for p in probes]

        # 같은 답 최장 연속
        best = cur = (0, None, None)
        for p, x in zip(probes, answers):
            cur = (cur[0] + 1, x, cur[2]) if x is not None and x == cur[1] else ((1, x, p["t"]) if x is not None else (0, None, None))
            best = max(best, cur, key=lambda z: z[0])
        ever = [p["t"] for p, x in zip(probes, answers) if x is not None and x == gold]
        last = answers[-1] if answers else None
        fz = forced.get(uid)

        head = [f"# {uid}", f"정답: {gold}", f"풀이 길이: {L}토큰 ({'32k 에서 잘림' if truncated else '자연 종료'}), 정착 상태: {status}",
                f"probe {len(probes)}개, 같은 답 최장 연속 {best[0]}번 (답 {best[1]}, t={best[2]} 부터)",
                f"한 번이라도 정답: {'예 (처음 t=' + str(ever[0]) + ', ' + format(ever[0] / L, '.0%') + ')' if ever else '아니오'}",
                f"마지막 probe 답: {last}{' ✓' if last == gold and last is not None else ''}"]
        if fz:
            head.append(f"잘린 지점 강제 답: {fz['forced_raw']!r}{' ✓' if fz['forced_ok'] else ''}")
        head.append("\n표시: ⟦probe t=토큰 위치 (전체 대비) 답=… ✓⟧ 는 그 지점에서 '지금 답해'를 붙였을 때 나온 답 (✓ = 정답)\n")
        head.append("=" * 80 + "\n")

        parts, prev = [], 0
        for p, x in zip(probes, answers):
            parts.append(tok.decode(gen[prev:p["t"]], skip_special_tokens=False))
            raw = (p.get("answer") or "").strip()
            mark = f"{x}" if x is not None else (repr(raw[:30]) if raw else "없음")
            parts.append(f"\n⟦probe t={p['t']} ({p['t'] / L:.0%}) 답={mark}{' ✓' if x is not None and x == gold else ''}⟧\n")
            prev = p["t"]
        parts.append(tok.decode(gen[prev:], skip_special_tokens=False))
        if truncated:
            parts.append("\n⟦여기서 32k 한도로 잘림⟧\n")
        (a.out / f"{uid}.txt").write_text("\n".join(head) + "".join(parts), encoding="utf-8")

        kind = "중간 수렴" if best[0] >= a.run_min else "계속 흔들림"
        index.append(f"| {uid} | {gold} | {len(probes)} | {best[0]} (답 {best[1]}) | {kind} | "
                     f"{format(ever[0] / L, '.0%') if ever else '-'} | {last}{' ✓' if last == gold and last is not None else ''} | "
                     + (f"{fz['forced_raw']}{' ✓' if fz['forced_ok'] else ''}" if fz else "-") + " |")

    md = ["# AIME 잘린 체인(B) 풀이 모음", "",
          f"같은 답이 {a.run_min}번 이상 연속이면 '중간 수렴'. '첫 정답' = 처음 정답을 낸 위치(전체 길이 대비).", "",
          "| 문항 | 정답 | probe 수 | 최장 연속 | 유형 | 첫 정답 | 마지막 probe 답 | 잘린 지점 강제 답 |",
          "|---|---|---|---|---|---|---|---|"] + index
    (a.out / "index.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[저장] {a.out}  문항 {len(index)}개 (+ index.md)")


if __name__ == "__main__":
    main()