#!/usr/bin/env python3
"""aime_to_subdivide.py — AIME 결과를 팀 group_subdivide.py 가 읽는 jsonl 형식으로 바꾼다 (CPU, 1분 안쪽).

한 줄 = 한 문항: {ex_id, probes:[{t, ans}], think_len, fin, pred, gold, correct}
  - probe 답(ans): 강제 답이 \\boxed{...} 로 닫힌 경우의 내용, 못 닫았으면 None (팀 수집기와 같은 규칙)
  - think_len: reasoning 토큰 수 (32k 예산 기준), 그 이내의 probe 만
  - fin: 자연 종료 여부
  - pred: 팀 run_commit_math.final_answer 와 똑같이 뽑는다.
          생성 토큰을 디코드해서 </think> 뒤의 마지막 \\boxed{}, 없으면 마지막 줄.
          32k 에서 끊긴 체인은 </think> 가 없으므로 생성 텍스트 전체에서 뽑는다 (MATH 덤프와 같은 정의).
          → 끊긴 체인의 pred 는 대개 풀이 문장 한 줄이라 probe 답과 안 맞고, 그래서 B 로 분류된다.
채점은 하지 않는다. 채점은 group_subdivide.py 가 CAVES_GRADER(eq_math3)로 한다.

사용 (저장소 최상위, transformers 가 있는 환경에서)
  python /home/yejin/reasoning-early-stop/src/aime/aime_to_subdivide.py \\
      /home2/yejin/aime_l36_transfer32k_001/results,/home2/yejin/aime_ext32k_001/results \\
      /home2/yejin/aime150/aime_greedy.jsonl
"""
import glob
import json
import os
import re
import sys

CAP = "32768"
MODEL = "/home/yejin/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"


def last_boxed(s):
    """run_commit_math.last_boxed 그대로."""
    i = s.rfind("\\boxed")
    if i < 0:
        i = s.rfind("\\fbox")
        if i < 0:
            return None
    j = s.find("{", i)
    if j < 0:
        m = re.match(r"\\boxed\s*([^\s$,.]+)", s[i:])
        return m.group(1) if m else None
    d = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            d += 1
        elif s[k] == "}":
            d -= 1
            if d == 0:
                return s[j + 1:k]
    return s[j + 1:]


def final_answer(text):
    """run_commit_math.final_answer 그대로."""
    tail = text.rsplit("</think>", 1)[1] if "</think>" in text else text
    b = last_boxed(tail)
    if b is not None:
        return b
    lines = [l.strip() for l in tail.splitlines() if l.strip()]
    if not lines:
        return None
    s = lines[-1].replace("*", "").replace("#", "")
    s = re.sub(r"^\s*(final\s*answer|answer|the\s+answer\s+is)\s*[:\-–]?\s*", "", s, flags=re.I)
    return s.strip(" .") or None


def main():
    if len(sys.argv) != 3:
        sys.exit("사용: aime_to_subdivide.py <결과 폴더들(쉼표)> <출력 jsonl>")
    dirs, out = sys.argv[1], sys.argv[2]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows, changed = [], 0
    for d in dirs.split(","):
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(d.strip()), "*.json"))):
            r = json.load(open(f))
            base = r["evaluation"][CAP]["policies"]["baseline"]
            L = int(base["reasoning_tokens"])
            probes = [{"t": p["t"], "ans": (p.get("answer") or "").strip() if p.get("termination") == "boxed_close" else None}
                      for p in sorted(r["probes"], key=lambda p: p["t"]) if p["t"] <= L]
            text = tok.decode(r["generated_ids"], skip_special_tokens=True)
            pred = final_answer(text)
            old = (base.get("answer") or {}).get("raw")
            if base["termination"] == "eos" and (old or "").strip() != (pred or "").strip():
                changed += 1
            rows.append(dict(ex_id=r["item_id"], probes=probes, think_len=L,
                             fin=base["termination"] == "eos", pred=pred, gold=str(r["gold"]),
                             correct=bool(base.get("gt_correct"))))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fo:
        for x in rows:
            fo.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"[저장] {out}  문항 {len(rows)}개, 자연 종료 {sum(x['fin'] for x in rows)}개, "
          f"probe {sum(len(x['probes']) for x in rows)}개 (답 못 닫은 probe {sum(p['ans'] is None for x in rows for p in x['probes'])}개)")
    print(f"[참고] 자연 종료 문항 중 최종 답 문자열이 기존 AIME 파이프라인과 다른 것 {changed}개 "
          f"(0 이면 두 방식이 같은 답을 뽑은 것. 끊긴 체인은 정의가 달라 비교하지 않음)")


if __name__ == "__main__":
    main()