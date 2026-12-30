#!/usr/bin/env python3
"""aime_vnoise.py — AIME 32k trace 의 모든 Arm A probe 지점에서 검증 신호를 잰다 (GPU).

MATH 용 vnoise_curve.py 와 같은 측정을 AIME 결과 JSON(문항당 1파일)에 맞춘 판이다.
  - 같은 닫기 문구(Arm A), 같은 노이즈(헤드·토큰별 RMS × c, 지배 V 채널 제외), 같은 KL 정의
  - 칸은 회의 결정대로 L18, c = 2 하나(바꾸려면 --cells)
  - 같은 forward 에서 노이즈 없는 분포의 log(1 − p_top) 도 저장 → KL 과 log clean 을 한 번에
  - 문항당 체인 전체를 한 번 prefill 하고, 지점마다 앞부분 캐시를 잘라 쓴다

자체점검 두 가지
  1. 첫 문항 중간 지점: 잘라 쓴 캐시 vs 새 prefill 의 분포 (vnoise_curve 와 같음)
  2. 모든 지점: 노이즈 없는 분포의 argmax 가 저장된 probe 답 첫 토큰과 같은지 → 일치율 출력
     (95% 이상이 아니면 t 의미나 토큰열이 어긋난 것이니 결과를 쓰지 말 것)

출력 jsonl, 문항 한 줄:
  {item_id, think_end, n_prompt, points: [{t, p_top, log_u, argmax, stored_tok,
                                          cells: {"18|2": {kl, qa, flip}}}]}

여러 폴더·여러 GPU: --results 쉼표로, --shard i --num-shards N, 조각마다 --save 를 따로.
이미 잰 문항은 --skip-from 기존.jsonl 로 건너뜀.

사용 (CUDA_VISIBLE_DEVICES 로 GPU 지정):
  CUDA_VISIBLE_DEVICES=5 nohup python -u aime_vnoise.py --model Qwen/Qwen3-8B \\
      --results /home2/yejin/aime_l36_transfer32k_001/results \\
      --save ~/reasoning-early-stop/results/aime/aime_vnoise.jsonl > ~/reasoning-early-stop/results/aime/aime_vnoise.log 2>&1 &
"""
import argparse
import glob
import json
import os
import time

import numpy as np

ARM_A = "\n</think>\n\nFinal Answer: \\boxed{"


def resolve_model_dir(m):
    if os.path.isdir(m):
        return m
    from huggingface_hub import snapshot_download
    return snapshot_download(m, local_files_only=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--results", required=True, help="문항별 JSON 폴더, 쉼표로 여러 개")
    ap.add_argument("--save", required=True)
    ap.add_argument("--cells", default="18:2.0")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=0, help="앞 n 문항만 (0 = 전부, 시험용)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-from", default="", help="이미 잰 jsonl(쉼표로 여러 개): 여기 있는 문항은 건너뜀. 없는 파일은 무시")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    md = resolve_model_dir(a.model)
    tok = AutoTokenizer.from_pretrained(md)
    close_ids = tok(ARM_A, add_special_tokens=False).input_ids

    files = sorted(f for d in a.results.split(",") if d.strip()
                   for f in glob.glob(os.path.join(os.path.expanduser(d.strip()), "*.json")))
    skip = set()
    for sf in [x.strip() for x in a.skip_from.split(",") if x.strip()]:
        sf = os.path.expanduser(sf)
        if os.path.exists(sf):
            got = {json.loads(l)["item_id"] for l in open(sf) if l.strip()}
            print(f"[건너뜀] {sf} 에 이미 있는 {len(got)}문항")
            skip |= got
        else:
            print(f"[건너뜀] {sf} 없음 → 무시")
    files = [f for f in files if os.path.basename(f)[:-5] not in skip][a.shard::a.num_shards]
    if a.n:
        files = files[:a.n]
    print(f"[대상] 조각 {a.shard}/{a.num_shards}: {len(files)}문항")
    os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.save))) or ".", exist_ok=True)
    a.save = os.path.expanduser(a.save)
    done = set()
    if a.resume and os.path.exists(a.save):
        done = {json.loads(l)["item_id"] for l in open(a.save) if l.strip()}

    model = AutoModelForCausalLM.from_pretrained(
        md, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    NL = model.config.num_hidden_layers
    CELLS = []
    for spec in a.cells.split(","):
        g, c = spec.split(":")
        Ls = list(range(NL)) if g == "all" else [int(g)]
        CELLS.append((g, float(c), Ls))
    print(f"[설정] 닫기 문구 {len(close_ids)}토큰, 칸 {[f'{g}:{c:g}' for g, c, _ in CELLS]} × 노이즈 {a.reps}회")
    gen = torch.Generator(device="cuda").manual_seed(a.seed)

    def kv_of(cache, L):
        if hasattr(cache, "layers"):
            return cache.layers[L].keys, cache.layers[L].values
        return cache.key_cache[L], cache.value_cache[L]

    @torch.no_grad()
    def dist(Ks, Vs):
        cache = DynamicCache()
        for L in range(NL):
            cache.update(Ks[L], Vs[L], L)
        o = model(input_ids=torch.tensor([close_ids], device="cuda"),
                  past_key_values=cache, use_cache=True, logits_to_keep=1)
        return torch.log_softmax(o.logits[0, -1].float(), -1)

    match = {"n": 0, "ok": 0}

    @torch.no_grad()
    def run(d, check=False):
        pids, gids = list(d["prompt_ids"]), list(d["generated_ids"])
        te = d.get("think_end") or len(gids)
        probes = {p["t"]: p for p in d.get("probes", []) if 1 <= p["t"] <= min(te, len(gids))}
        ts = sorted(probes)
        if not ts:
            return None
        npr = len(pids)
        ids = torch.tensor([pids + gids[:max(ts)]], device="cuda")
        base = model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
        K, V = zip(*[kv_of(base, L) for L in range(NL)])
        pts = []
        for ti, t in enumerate(ts):
            n = npr + t
            Ks = [k[:, :, :n] for k in K]
            Vs = [v[:, :, :n] for v in V]
            lp0 = dist(Ks, Vs)
            p0 = lp0.exp()
            top = int(lp0.argmax())
            oth = lp0.double().clone()
            oth[top] = float("-inf")
            log_u = float(torch.logsumexp(oth, 0))
            st = (probes[t].get("token_ids") or [None])[0]
            if st is not None:
                match["n"] += 1
                match["ok"] += int(st == top)

            if check and ti == len(ts) // 2:
                fresh = model(input_ids=ids[:, :n], use_cache=True, logits_to_keep=1).past_key_values
                Kf, Vf = zip(*[kv_of(fresh, L) for L in range(NL)])
                lpf = dist(list(Kf), list(Vf))
                kl_sf = float((lpf.exp() * (lpf - lp0)).sum())
                print(f"  [자체점검] {d['item_id']} t={t}: 잘라 쓴 캐시 vs 새 prefill — KL {kl_sf:.2e}, "
                      f"argmax {'같음' if int(lpf.argmax()) == top else '다름'}, "
                      f"저장된 probe 첫 토큰과 {'같음' if st == top else '다름'}")
                del fresh, Kf, Vf

            cells = {}
            for g, c, Ls in CELLS:
                prep = []
                for L in Ls:
                    v = Vs[L][0]
                    vf = v.float()
                    rms = vf.pow(2).mean(-1, keepdim=True).sqrt()
                    kk = vf.pow(2).sum(1).argmax(-1)
                    msk = torch.ones_like(v, dtype=torch.bool)
                    msk[torch.arange(v.shape[0], device=v.device), :, kk] = False
                    prep.append((L, rms, msk))
                kl, qa, fl = [], [], []
                for _ in range(a.reps):
                    Vn = list(Vs)
                    for L, rms, msk in prep:
                        eps = torch.randn(Vs[L][0].shape, generator=gen, device="cuda",
                                          dtype=torch.float32) * (c * rms)
                        eps = eps.masked_fill(~msk, 0.0)
                        Vn[L] = Vs[L] + eps.unsqueeze(0).to(Vs[L].dtype)
                    lp1 = dist(Ks, Vn)
                    kl.append(float((p0 * (lp0 - lp1)).sum()))
                    qa.append(float(lp1[top].exp()))
                    fl.append(float(int(lp1.argmax()) != top))
                cells[f"{g}|{c:g}"] = dict(kl=float(np.mean(kl)), qa=float(np.mean(qa)),
                                           flip=float(np.mean(fl)))
            pts.append(dict(t=int(t), p_top=float(p0[top]), log_u=log_u, argmax=top,
                            stored_tok=st, cells=cells))
        del base, K, V
        torch.cuda.empty_cache()
        return dict(item_id=d["item_id"], think_end=d.get("think_end"), n_prompt=npr, points=pts)

    os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
    fo = open(a.save, "a" if a.resume else "w")
    todo = [f for f in files if os.path.basename(f)[:-5] not in done]
    print(f"[데이터] {len(files)}문항 중 이미 저장 {len(files) - len(todo)}개 → 이번에 {len(todo)}개")
    t0 = time.time()
    for i, f in enumerate(todo):
        d = json.load(open(f))
        out = run(d, check=(i == 0))
        if out is None:
            print(f"  건너뜀 {d['item_id']} (probe 지점 없음)")
            continue
        fo.write(json.dumps(out) + "\n")
        fo.flush()
        el = time.time() - t0
        rate = match["ok"] / max(match["n"], 1) * 100
        print(f"  {i+1}/{len(todo)} {d['item_id']} 지점 {len(out['points'])}  probe 첫 토큰 일치 {rate:.1f}%  "
              f"경과 {el/60:.1f}분, 남은 예상 {el/(i+1)*(len(todo)-i-1)/60:.0f}분", flush=True)
    fo.close()
    print(f"\n저장 → {a.save}   probe 첫 토큰 일치 {match['ok']}/{match['n']}")


if __name__ == "__main__":
    main()