#!/usr/bin/env python3
"""aime_b_forced.py — 32k 에서 잘린 체인에 '지금 답해'를 붙여 강제 답을 받는다 (GPU 1장, 10~20분).

"B 는 max_new(32k) 지점에서 답을 강제로 받아 보면, 못 푸는 문제인지 알 수 있지 않나"
  - 지금 B 의 답은 '잘리기 직전 마지막 probe' 의 답이다. probe 는 문단 경계에만 있어서
    잘린 지점보다 최대 1200자 정도 앞이다. 이 스크립트는 정확히 잘린 지점(32,768토큰)에서 답을 받는다.
  - 강제 답은 본 실험 probe 와 똑같이 만든다: Arm A 문구(9토큰)를 붙이고 greedy 로 최대 40토큰,
    \\boxed{...} 가 닫히면 멈춤.
  - 체인은 저장된 generated_ids 를 그대로 다시 읽는다(새로 생성하지 않음). 1024토큰씩 나눠 넣는다(메모리 절약).

자체점검: 같은 방식으로 '마지막 저장 probe 위치' 에서도 답을 받아, 저장된 probe 답과 같은지 센다.
  한꺼번에 넣는 계산과 한 토큰씩 넣은 원래 계산의 아주 작은 수치 차이로 드물게 다를 수 있다.
  대부분 같으면 이 방식이 본 실험 probe 와 같은 답을 낸다는 뜻이다.

대상: 32k 에서 잘린 모든 체인 (정착 상태도 같이 적는다. 팀 B = 잘렸고 정착 없음)

출력: <out>.jsonl (한 줄 = 한 문항) + 화면 요약

사용 (cot-quant 환경, GPU 하나)
  CUDA_VISIBLE_DEVICES=5 nohup python -u /home/yejin/reasoning-early-stop/src/aime/aime_b_forced.py \\
      --out /home2/yejin/aime150/b_forced.jsonl > /home2/yejin/aime150/b_forced.log 2>&1 &
  시험: --limit 2
"""
import argparse
import json
import re
import sys
import time
from importlib import import_module
from pathlib import Path

SRC = Path("/home/yejin/reasoning-early-stop/src")
EVAL_ROOT = Path("/home/yejin/early_stopping")
GREEDY_RESULTS = (Path("/home2/yejin/aime_l36_transfer32k_001/results"),
                  Path("/home2/yejin/aime_ext32k_001/results"))
CAP = "32768"
CHUNK = 1024


def parse_int(s):
    if s is None:
        return None
    m = re.fullmatch(r"\s*0*(\d{1,3})\s*", str(s))
    if m:
        return int(m.group(1))
    return 0 if re.fullmatch(r"\s*0+\s*", str(s)) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/home2/yejin/aime150/b_forced.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="앞 n 문항만 (시험용)")
    a = ap.parse_args()

    sys.path.insert(0, str(EVAL_ROOT))
    sys.path.insert(0, str(SRC))
    legacy = import_module("diagnostics.aime_l36_eval")
    team = import_module("run_commit_math")
    require = legacy.require

    files = sorted(f for d in GREEDY_RESULTS for f in d.glob("*.json"))
    require(len(files) == 150, f"결과가 150문항이 아님: {len(files)}")
    todo = []
    for f in files:
        r = json.loads(f.read_text())
        ev = r["evaluation"][CAP]
        if ev["policies"]["baseline"]["termination"] == "max_new_tokens":
            todo.append(f)
        del r
    print(f"[대상] 32k 에서 잘린 체인 {len(todo)}개", flush=True)
    if a.limit:
        todo = todo[:a.limit]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "CUDA_VISIBLE_DEVICES 로 GPU 하나만 보이게 하세요")
    tok = AutoTokenizer.from_pretrained(legacy.MODEL, local_files_only=True)
    suffix = tok(team.PROBE_ARMS["A"], add_special_tokens=False).input_ids
    require(len(suffix) == 9, "Arm A 토큰 수가 기존(9)과 다름")
    end_id = tok.convert_tokens_to_ids("</think>")
    eos_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    model = AutoModelForCausalLM.from_pretrained(legacy.MODEL, local_files_only=True, dtype=torch.bfloat16,
                                                 device_map="cuda:0", attn_implementation="sdpa").eval()

    def run(cache, ids, keep_last=True):
        """ids 를 캐시 뒤에 이어 넣고 마지막 위치의 logits 를 돌려준다."""
        out = None
        for s in range(0, len(ids), CHUNK):
            piece = ids[s:s + CHUNK]
            pos = cache.get_seq_length()
            positions = torch.arange(pos, pos + len(piece), device="cuda")
            kw = dict(input_ids=torch.tensor([piece], device="cuda"), past_key_values=cache, use_cache=True,
                      position_ids=positions[None], cache_position=positions)
            try:
                out = model(**kw, logits_to_keep=1)
            except TypeError:
                out = model(**kw)
        return out.logits[0, -1]

    def forced(cache, logits):
        """본 실험 probe_answer 와 같은 규칙: Arm A 문구 → greedy 40토큰, \\boxed{} 닫히면 멈춤. 끝나면 캐시 되돌림."""
        prior = cache.get_seq_length()
        lg = run(cache, suffix)
        answer_ids, text, stop = [], "", "probe_budget"
        for _ in range(legacy.PROBE_TOKENS):
            token = int(lg.argmax())
            if token in eos_ids or token == end_id:
                stop = "probe_special_stop"
                break
            answer_ids.append(token)
            text = tok.decode(answer_ids, skip_special_tokens=True)
            if team.close_brace(text) is not None:
                stop = "boxed_close"
                break
            lg = run(cache, [token])
        ans = team.close_brace(text)
        team.rollback(cache, prior)
        require(cache.get_seq_length() == prior, "강제 답 뒤 캐시 길이가 되돌아가지 않음")
        return (text if ans is None else ans).strip(), stop

    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        done = {json.loads(l)["item_id"] for l in a.out.open() if l.strip()}
    fo = a.out.open("a")
    rows = [json.loads(l) for l in a.out.open() if l.strip()] if done else []
    for k, f in enumerate(todo, 1):
        r = json.loads(f.read_text())
        uid = r["item_id"]
        if uid in done:
            print(f"[건너뜀] {k}/{len(todo)} {uid}", flush=True)
            continue
        t0 = time.perf_counter()
        ev = r["evaluation"][CAP]
        gen = r["generated_ids"]
        L = len(gen)
        probes = sorted((p for p in r["probes"] if p["t"] <= L), key=lambda p: p["t"])
        last = probes[-1] if probes else None
        gold = parse_int(r["gold"])
        cache = team.DynamicCache()
        with torch.inference_mode():
            t_last = last["t"] if last else 0
            lg = run(cache, r["prompt_ids"] + gen[:t_last])
            chk_raw, chk_stop = forced(cache, lg) if last else (None, None)
            lg = run(cache, gen[t_last:L])
            raw, stop = forced(cache, lg)
        del cache
        torch.cuda.empty_cache()
        stored = (last.get("answer") or "").strip() if last else None
        row = dict(item_id=uid, gold=gold, cap_t=L, status=(ev.get("commit_timing") or {}).get("status"),
                   last_probe_t=t_last, last_probe_stored=stored, last_probe_recomputed=chk_raw,
                   selfcheck_same=(chk_raw == stored) if last else None,
                   last_probe_ok=parse_int(stored) == gold if last else False,
                   forced_raw=raw, forced_stop=stop, forced_ans=parse_int(raw) if stop == "boxed_close" else None)
        row["forced_ok"] = row["forced_ans"] is not None and row["forced_ans"] == gold
        row["seconds"] = round(time.perf_counter() - t0, 1)
        fo.write(json.dumps(row, ensure_ascii=False) + "\n")
        fo.flush()
        rows.append(row)
        print(f"[완료] {k}/{len(todo)} {uid}  정답 {gold}  마지막 probe(t={t_last}) {stored}"
              f"{' ✓' if row['last_probe_ok'] else ''}  잘린 지점 강제 답 {raw!r}{' ✓' if row['forced_ok'] else ''}"
              f"  자체점검 {'같음' if row['selfcheck_same'] else '다름 (' + repr(chk_raw) + ')'}  {row['seconds']}초", flush=True)
    fo.close()

    if a.limit:
        rows = [x for x in rows if x["item_id"] in {f.stem for f in todo}]
    n = len(rows)
    if not n:
        return
    nb = [x for x in rows if x["status"] != "commit_observed"]
    print("\n" + "=" * 80)
    print(f"[요약] 잘린 체인 {n}개 (그중 정착 없음 = 팀 B {len(nb)}개)")
    print(f"  자체점검: 마지막 probe 위치에서 다시 받은 답이 저장된 답과 같음 {sum(bool(x['selfcheck_same']) for x in rows)}/{n}")
    for lab, S in (("전체", rows), ("정착 없음(B)", nb)):
        if S:
            print(f"  {lab}: 마지막 probe 정답 {sum(x['last_probe_ok'] for x in S)}/{len(S)}  →  "
                  f"잘린 지점 강제 답 정답 {sum(x['forced_ok'] for x in S)}/{len(S)}  "
                  f"(강제 답이 \\boxed 로 안 닫힘 {sum(x['forced_stop'] != 'boxed_close' for x in S)})")
    flip_up = [x["item_id"] for x in rows if x["forced_ok"] and not x["last_probe_ok"]]
    flip_dn = [x["item_id"] for x in rows if x["last_probe_ok"] and not x["forced_ok"]]
    print(f"  마지막 probe 는 틀렸는데 강제 답은 맞음: {flip_up or '없음'}")
    print(f"  마지막 probe 는 맞았는데 강제 답은 틀림: {flip_dn or '없음'}")
    print(f"[저장] {a.out}")


if __name__ == "__main__":
    main()