#!/usr/bin/env python3
"""
저장된 풀이를 다시 읽는다: ① 새 읽기 문구 `\\boxed`  ② 모든 층 hidden state 저장 (2026-12-30, GPU 1장)

풀이는 새로 만들지 않는다. sig_para500.jsonl 의 text 를 그대로 모델에 넣으므로 풀이, 길이, 읽는 지점 t 가 기존과 같고
hidden state 도 기존 덤프와 같은 행(ex_id, t)에서 뜬다. 기존 분석과 행 단위로 바로 비교할 수 있다.

읽기 문구
  기존 : "\\n</think>\\n\\nFinal Answer: \\boxed{"   → 모델은 답부터 쓴다. `{-`, `{\\`, `{(` 가 한 토큰이라 음수·분수를 평소처럼 시작하지 못한다
  새것 : "\\n</think>\\n\\nFinal Answer: \\boxed"    → 모델이 `{` 부터 직접 쓴다

확신도 (conf 파일의 p_top, 작을수록 확실한 log(1−p) 는 l1mp)
  답의 첫 숫자나 글자가 나올 때까지 고른 토큰들의 확률을 곱한 값. \\frac, \\text 같은 명령어 이름은 글자로 세지 않는다.
  토큰마다 확률과 상위 5개 후보도 steps 에 남긴다. 정의를 바꾸거나 같은 답의 다른 표기를 합칠 때 GPU 없이 다시 계산할 수 있다

만드는 파일 (--out data/sig_para500_boxed.jsonl 일 때). 앞의 네 개는 기존 스크립트가 그대로 읽는 형식이다
  .jsonl            기존 기록에서 probes 만 새 문구의 답으로 바꾼 것. 기존 답은 probes_old
  .jsonl.h.f16      [행, 층, 4096] fp16.  .jsonl.meta.jsonl 행의 ex_id, t.  .jsonl.dumpinfo.json 담긴 층
  .jsonl.conf.jsonl 새 문구의 확신도. vnoise_curve.jsonl 과 같은 모양 {ex_id, points: [{t, p_top, l1mp, ans, steps}]} (KL 은 없음)

처음 --check 문제에서는 기존 문구로도 읽어 저장된 답과 비교하고, hidden state 를 기존 6층 덤프와 비교한다.
맞지 않으면 멈춘다. 토큰이 밀렸거나 모델이 다르다는 뜻이므로 결과를 쓰면 안 된다.

실행 (저장소 최상위). 끊기면 --resume 을 붙여 이어서 돌린다
  python -u src/reread_boxed.py --model Qwen/Qwen3-8B --src data/sig_para500.jsonl --data-file <수집 때 쓴 문제 파일> \\
      --out data/sig_para500_boxed.jsonl | tee results/collect/para500_boxed.log
  먼저 3문제만: --n 3 --out data/smoke_boxed.jsonl
  답만 다시 읽기: --no-dump      hidden state 만 저장: --no-read
요약 (CPU)
  CAVES_GRADER=eq_math3 python src/reread_boxed.py --analyze data/sig_para500_boxed.jsonl
"""
import argparse, json, math, os, re, shutil, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OLD = "\n</think>\n\nFinal Answer: \\boxed{"
NEW = "\n</think>\n\nFinal Answer: \\boxed"


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def first_char(txt):
    """답의 첫 숫자나 글자가 나왔나. LaTeX 명령어 이름은 뺀다 (\\frac 의 f 는 글자가 아님)."""
    return re.search(r"[^\W_]", re.sub(r"\\[A-Za-z]*", " ", txt)) is not None


def conf_of(steps):
    """steps = [[토큰, log p, log(1−p), 상위 후보], ...] → log(1 − 곱). 첫 숫자나 글자까지 곱한다.
    \\frac / \\dfrac / \\tfrac 은 같은 답이므로 그 갈림(역슬래시 다음의 d, t, frac)은 세지 않고, 닫는 괄호도 답이 아니므로 뺀다."""
    s, txt = 0.0, ""
    for tk, lp, _, alt in steps:
        if tk.strip()[:1] == "}":
            break
        if not (txt.endswith("\\") and tk in ("d", "t", "frac") and alt and alt[0][0] in ("d", "t", "frac")):
            s += lp
        txt += tk
        if first_char(txt):
            break
    return math.log(max(-math.expm1(s), 1e-30))


def load_boxed(path):
    """conf.jsonl 의 steps 로 확신도를 다시 계산한다 → {ex_id: {t: log(1−p)}}"""
    return {c["ex_id"]: {p["t"]: conf_of(p["steps"]) for p in c["points"]} for c in jl(path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", default=None)
    ap.add_argument("--model", default="Qwen/Qwen3-8B"); ap.add_argument("--src", default="data/sig_para500.jsonl")
    ap.add_argument("--data-file", default=None, help="수집 때와 같은 문제 파일. 없으면 HuggingFace 에서 받는다"); ap.add_argument("--data-n", type=int, default=500, help="수집 때의 --n")
    ap.add_argument("--out", default="data/sig_para500_boxed.jsonl"); ap.add_argument("--n", type=int, default=0, help="앞의 몇 문제만. 0 = 전부")
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="저장할 층. 기본은 1..마지막 전부 (0 은 임베딩)")
    ap.add_argument("--probe-tokens", type=int, default=48); ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--check", type=int, default=10, help="기존 답·덤프와 비교할 문제 수"); ap.add_argument("--force", action="store_true", help="비교가 어긋나도 계속")
    ap.add_argument("--no-dump", action="store_true"); ap.add_argument("--no-read", action="store_true"); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()
    if a.analyze:
        return analyze(a.analyze)
    if os.path.abspath(a.out) == os.path.abspath(a.src):
        sys.exit("--out 이 원본과 같다. 원본을 덮어쓰지 않도록 다른 이름을 줄 것")
    if os.path.exists(a.out) and not a.resume:
        sys.exit(f"{a.out} 이 이미 있다. 이어서 돌리려면 --resume, 새로 만들려면 다른 --out")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    from run_commit_math import build_prompt, close_brace, commit_features, last_boxed, load_math500, rollback
    rows = jl(a.src); rows = rows[:a.n] if a.n else rows
    ds = load_math500(a.data_file, None, a.data_n); by_uid = {d.get("unique_id"): d for d in ds}
    for r in rows:                                               # 문제 짝을 uid 로 찾고 정답까지 같은지 본다
        d = by_uid.get(r.get("uid")) if r.get("uid") is not None else (ds[r["ex_id"]] if r["ex_id"] < len(ds) else None)
        if d is None or str(d["answer"]) != str(r["gold"]):
            sys.exit(f"ex_id {r['ex_id']} 의 문제를 찾지 못했다. --data-file 이 수집 때와 같은 파일인지 볼 것")
        r["_ex"] = d
    want = {}
    for m in jl(a.src + ".meta.jsonl"):
        want.setdefault(m["ex_id"], []).append(m)
    nrow = sum(len(want.get(r["ex_id"], [])) for r in rows)

    tok = AutoTokenizer.from_pretrained(a.model)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    old, new = enc(OLD), enc(NEW); show = lambda x: [tok.decode([i]) for i in x]
    print(f"기존 문구 {len(old)}토큰 {show(old)}\n새 문구   {len(new)}토큰 {show(new)}")
    if old[:-1] != new:
        sys.exit("새 문구가 기존 문구에서 마지막 `{` 만 뺀 것이 아니다. 토크나이저를 확인할 것")
    print("  '{' 와 한 토큰으로 묶이는 시작: " + ", ".join(repr(s) for s in ("{-", "{\\", "{(", "{1", "{x") if len(enc(s)) == 1))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype), device_map=dev).eval()
    NL, hid = model.config.num_hidden_layers, model.config.hidden_size
    LAY = a.layers or list(range(1, NL + 1))
    end = tok.convert_tokens_to_ids("</think>"); stop = {end, tok.eos_token_id} | {i for i in (tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")) if isinstance(i, int) and i >= 0}
    stop.discard(None)

    # ── 이어 돌리기: 끝난 문제까지만 남기고 뒤에 쓰다 만 것은 잘라 낸다
    F = {k: a.out + s for k, s in dict(h=".h.f16", mt=".meta.jsonl", cf=".conf.jsonl").items()}; done = set(); info = dict(dump_layers=LAY, n_layers_all=NL + 1, hidden=hid, phrase=NEW, src=a.src)
    if a.resume and os.path.exists(a.out):
        done = {r["ex_id"] for r in jl(a.out)}
        if not a.no_dump:
            if json.load(open(a.out + ".dumpinfo.json"))["dump_layers"] != LAY:
                sys.exit("이전 실행과 층 목록이 다르다")
            keep = [m for m in jl(F["mt"]) if m["ex_id"] in done]; size = len(keep) * len(LAY) * hid * 2
            if os.path.getsize(F["h"]) < size:
                sys.exit("h.f16 이 meta 보다 짧다. 새 --out 으로 다시 돌릴 것")
            with open(F["mt"] + ".tmp", "w") as f:
                f.writelines(json.dumps(m) + "\n" for m in keep)
            os.replace(F["mt"] + ".tmp", F["mt"]); os.truncate(F["h"], size)
        if not a.no_read:
            keep = [c for c in jl(F["cf"]) if c["ex_id"] in done]
            with open(F["cf"] + ".tmp", "w") as f:
                f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in keep)
            os.replace(F["cf"] + ".tmp", F["cf"])
        print(f"이어서 쓴다: {len(done)}문제 완료")
    if not a.no_dump:
        left = sum(len(want.get(r["ex_id"], [])) for r in rows if r["ex_id"] not in done) * len(LAY) * hid * 2
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(a.out))).free
        print(f"덤프: {nrow:,}행 × {len(LAY)}층 × {hid} = {nrow*len(LAY)*hid*2/1e9:.1f}GB  (남은 양 {left/1e9:.1f}GB, 디스크 여유 {free/1e9:.1f}GB)")
        if free < left * 1.05:
            sys.exit("디스크가 모자란다. --out 을 다른 디스크로 옮기거나 --layers 로 줄일 것")
        json.dump(info, open(a.out + ".dumpinfo.json", "w"), indent=1)
    fo = {k: open(p, "ab" if k == "h" else "a") for k, p in F.items() if not ((a.no_dump and k in ("h", "mt")) or (a.no_read and k == "cf"))}
    fo["out"] = open(a.out, "a")

    # ── 비교용 기존 덤프와 확신도 (있으면)
    OH = None
    if os.path.exists(a.src + ".h.f16") and os.path.exists(a.src + ".dumpinfo.json"):
        ol = json.load(open(a.src + ".dumpinfo.json"))["dump_layers"]; om = jl(a.src + ".meta.jsonl"); OH = np.memmap(a.src + ".h.f16", np.float16, "r").reshape(len(om), len(ol), hid)
        oi = {(m["ex_id"], m["t"]): i for i, m in enumerate(om)}
    chk = dict(same=0, n=0, cos=[], stored={}); skip = []

    @torch.no_grad()
    def fwd(ids, cache, hs=False):
        return model(input_ids=torch.tensor([ids], device=dev), past_key_values=cache, use_cache=True, output_hidden_states=hs, logits_to_keep=1)

    def read(cache, phrase, opened):
        """문구를 붙이고 답이 닫힐 때까지 greedy 로 읽는다. 반환: 답, 토큰별 기록"""
        o = fwd(phrase, cache); got, txt, steps = [], "", []
        for _ in range(a.probe_tokens):
            lp = torch.log_softmax(o.logits[0, -1].double(), -1); v, ix = lp.topk(5); t = int(ix[0])
            rest = lp.clone(); rest[t] = -math.inf
            steps.append([tok.decode([t]), float(v[0]), float(torch.logsumexp(rest, -1)), [[tok.decode([int(i)]), round(float(x), 4)] for i, x in zip(ix[1:], v[1:])]])
            if t in stop:
                break
            got.append(t); txt = tok.decode(got, skip_special_tokens=True); s = txt.lstrip()
            if (close_brace(txt) is not None) if opened else (close_brace(s[1:]) is not None if s.startswith("{") else re.match(r"\S+\s", s)):
                break
            o = fwd([t], cache)
        if opened:
            c = close_brace(txt); return (c if c is not None else txt).strip(), steps
        return (last_boxed("\\boxed" + txt) or "").strip(), steps

    t0 = time.time(); nd = 0; over = 0; todo = [r for r in rows if r["ex_id"] not in done]
    for qi, r in enumerate(todo):
        ex = r.pop("_ex"); e = r["ex_id"]; p = list(build_prompt(tok, ex)); g = enc(r["text"]); L = r["think_len"]; miss = r["gen_len"] - len(g)
        # text 를 다시 토큰으로 바꾼 것이 생성 때와 같은지: 길이는 끝 토큰 하나까지만 차이 나야 하고 </think> 가 think_len 자리에 있어야 한다
        if len(p) != r["prompt_len"] or not 0 <= miss <= 1 or (r["fin"] and (len(g) <= L or g[L] != end)):
            skip.append(e); print(f"  ex{e} 건너뜀: 프롬프트 {len(p)}/{r['prompt_len']}토큰, 풀이 차이 {miss}"); continue
        W = want.get(e, []); pt = [x["t"] for x in r["probes"]]; need = max([m["t"] for m in W] + pt + [1]); ids = p + g[:need]; n0 = len(p)
        cache = DynamicCache(); at = np.array([n0 + m["t"] - 1 for m in W], int); H = np.empty((len(W), len(LAY), hid), np.float16)
        for s in range(0, len(ids), a.chunk):
            o = fwd(ids[s:s + a.chunk], cache, hs=not a.no_dump)
            if not a.no_dump:
                k = np.where((at >= s) & (at < s + a.chunk))[0]
                if len(k):
                    ix = torch.tensor(at[k] - s, device=dev)
                    X = torch.stack([o.hidden_states[l][0].index_select(0, ix) for l in LAY], 1).float(); over += int((X.abs() > 65504).sum())
                    H[k] = X.clamp(-65504, 65504).to(torch.float16).cpu().numpy()
            del o
        pts, ans, isc = [], {}, qi < a.check
        if not a.no_read:
            for t in sorted(set(pt), reverse=True):               # 뒤에서부터 캐시를 잘라 가며 읽는다. 접두사를 다시 계산하지 않는다
                rollback(cache, n0 + t); an, st = read(cache, new, False); ans[t] = an; lq = conf_of(st)
                pts.append(dict(t=t, p_top=1 - math.exp(lq), l1mp=lq, ans=an, steps=st))
                if isc:
                    rollback(cache, n0 + t); an, _ = read(cache, old, True); s0 = next(x["ans"] for x in r["probes"] if x["t"] == t); chk["n"] += 1; chk["same"] += an == (s0 or "")
        if isc and OH is not None and not a.no_dump:
            for l in set(ol) & set(LAY):
                A = H[:, LAY.index(l)].astype(np.float64); B = OH[[oi[(e, m["t"])] for m in W], ol.index(l)].astype(np.float64)
                chk["cos"] += list((A * B).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1))
        # 바이너리 → meta → jsonl 순서. 중간에 죽어도 jsonl 에 있는 문제는 앞의 파일이 다 있다
        if not a.no_dump:
            fo["h"].write(H.tobytes()); fo["h"].flush(); fo["mt"].writelines(json.dumps(m) + "\n" for m in W); fo["mt"].flush()
        if not a.no_read:
            fo["cf"].write(json.dumps(dict(ex_id=e, points=pts[::-1]), ensure_ascii=False) + "\n"); fo["cf"].flush()
            r["probes_old"] = r["probes"]; r["probes"] = [dict(t=x["t"], ans=ans[x["t"]]) for x in r["probes_old"]]
            r["feat"] = {**(r.get("feat") or {}), **commit_features(r["probes"], r["pred"], r["gold"], L)}
        fo["out"].write(json.dumps(r, ensure_ascii=False) + "\n"); fo["out"].flush(); nd += 1
        el = time.time() - t0
        print(f"  {qi+1}/{len(todo)} ex{e} 풀이 {L}토큰, 행 {len(W)}, 읽은 지점 {len(pt)} | {el/60:.1f}분, 남은 {el/nd*(len(todo)-qi-1)/60:.0f}분", flush=True)
        if qi + 1 == min(a.check, len(todo)) and (chk["n"] or chk["cos"]):
            sm = chk["same"] / chk["n"] if chk["n"] else None; cs = np.array(chk["cos"])
            print("\n[비교] " + (f"기존 문구로 다시 읽은 답이 저장된 답과 같음 {chk['same']}/{chk['n']} ({sm*100:.0f}%)  " if sm is not None else "")
                  + (f"기존 덤프와의 코사인: 중앙 {np.median(cs):.4f}, 하위 1% {np.quantile(cs,.01):.4f}" if len(cs) else "기존 덤프가 없어 hidden state 는 비교하지 못함"))
            bad = (sm is not None and sm < .9) or (len(cs) and np.median(cs) < .98)
            if bad and not a.force:
                sys.exit("기존 결과와 맞지 않는다. 모델이나 문제 파일을 확인할 것 (알고도 계속하려면 --force)")
            print("  " + ("어긋나지만 --force 로 계속" if bad else "맞음") + "\n", flush=True)
    print(f"\n완료 {nd}문제, {(time.time()-t0)/60:.0f}분.  건너뜀 {len(skip)} {skip}" + (f"  fp16 범위를 넘어 자른 값 {over}개" if over else ""))
    if not a.no_read:
        print(f"요약: CAVES_GRADER=eq_math3 python src/reread_boxed.py --analyze {a.out}")


def analyze(path):
    from quartile_paired import GRADER, evaluate
    from transfer_aime import build_EX, grp
    print(f"[채점] {GRADER}")
    if GRADER != "grade2.eq_math3":
        sys.exit("CAVES_GRADER=eq_math3 를 붙여서 실행할 것")
    R = jl(path); C = load_boxed(path + ".conf.jsonl")
    one = {r["ex_id"]: np.zeros(0, int) for r in R}
    E = {k: build_EX([{**r, "probes": r[f]} for r in R], one, one) for k, f in (("기존", "probes_old"), ("새것", "probes"))}
    G = {k: [grp(e) for e in v] for k, v in E.items()}
    print(f"\n문제 {len(R)}")
    for k, v in E.items():
        print(f"  {k} 문구: 끝까지 생성한 정답률 {evaluate(v, [None]*len(v))[1].mean()*100:.1f}%   " + "  ".join(f"{g} {G[k].count(g)}" for g in "ABC"))
    mv = {}
    for x, y in zip(G["기존"], G["새것"]):
        if x != y:
            mv[f"{x}→{y}"] = mv.get(f"{x}→{y}", 0) + 1
    print(f"  그룹이 바뀐 문제: {mv or '없음'}")
    kind = lambda s: "자연수" if re.fullmatch(r"\d+", s.strip()) else ("'{'와 묶이는 답 (- \\ ( 로 시작)" if s.strip()[:1] in ("-", "\\", "(") else "그 밖")
    print("\n새 문구 통과율 % (문제마다 구해 평균, A그룹). log(1−p) 가 기준 이하이면 통과. 숫자가 작은 −14 가 가장 엄격하다")
    print("  " + "구간".ljust(38) + "문제   " + "  ".join(f"≤{x:>4}" for x in (-14, -12, -10, -8)))
    def line(nm, sel):
        P = [np.array([C[e["ex_id"]][p["t"]] for p in e["probes"] if sel(e, p)]) for e, g in zip(E["새것"], G["새것"]) if g == "A"]; P = [x for x in P if len(x)]
        if P:
            print("  " + nm.ljust(38) + f"{len(P):4d}   " + "  ".join(f"{np.mean([(x <= c).mean() for x in P])*100:5.1f}" for c in (-14, -12, -10, -8)))
    for k in ("자연수", "'{'와 묶이는 답 (- \\ ( 로 시작)", "그 밖"):
        line("commit 후, " + k, lambda e, p, k=k: p["t"] >= e["commit"] and kind(str(e["pred"])) == k)
    line("commit 후, 전체", lambda e, p: p["t"] >= e["commit"]); line("commit 전, 전체 (낮을수록 좋음)", lambda e, p: p["t"] < e["commit"])


if __name__ == "__main__":
    main()
