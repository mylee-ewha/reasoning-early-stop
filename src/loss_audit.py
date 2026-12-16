#!/usr/bin/env python3
"""
detector 손실 미시분석. quartile_paired --dump-stops 출력(JSON)을 읽어
"베이스는 맞혔는데 detector 단독이 틀린 문제"를 하나씩 펼친다.

문제마다 보는 것
  · 어디서 멈췄나: 정지 지점 t, think 길이 대비 위치, commit 까지 남은 토큰
  · 그때 답: 정지 지점 probe 답 / 최종 답 / 정답
  · 왜 거기서: detector 점수가 τ 를 처음 넘은 행, 그 앞뒤 점수, τ 위에 머문 행 수
    (한 번 튄 것인지, 계속 높았는지)
  · 주변 probe 답: 정지 전후 probe 답열과 최종 답 일치 여부. 정지 때 답이
    몇 probe 동안 유지되고 있었는지(틀린 답으로 굳어 있었나, 스쳐 가는 중이었나)
  · KL 팔: 같은 문제에서 KL 팔이 발화한 지점마다 KL 값과 통과/거절, 최종 정지
  · (선택) --tok 를 주면 정지 지점 앞뒤 원문

사용:
  CAVES_GRADER=eq_math3 python -u src/quartile_paired.py data/sig_para500.jsonl --layer 36 --pca 256 \
      --targets 0.3,0.5 --no-diag --kl results/vnoise/vnoise_curve.jsonl --kl-cell "18|2" \
      --dump-stops results/deploy/stops_L36_g3_{tgt}.json
  CAVES_GRADER=eq_math3 python -u src/loss_audit.py results/deploy/stops_L36_g3_30.json \
      [--jsonl data/sig_para500.jsonl --tok Qwen/Qwen3-8B] | tee results/deploy/loss_audit_30.log
"""
import argparse, json, os, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quartile_paired import _eq, GRADER, ans_at, snap_up  # noqa: E402


def eq(a, b):
    return a is not None and b is not None and bool(_eq(a, b))


def run_len_at(probes, k):
    """k 번째 probe 답이 그 시점까지 몇 probe 연속 유지되고 있었나(뒤로 셈)."""
    a, n = probes[k]["ans"], 0
    j = k
    while j >= 0 and eq(probes[j]["ans"], a):
        n += 1; j -= 1
    return n


def classify(r, k_stop):
    ps, fin_ans = r["probes"], ref_answer(r)
    a = ps[k_stop]["ans"]
    rl = run_len_at(ps, k_stop)
    later = [p["ans"] for p in ps[k_stop + 1:]]
    if r["group"] == "C":
        kind = "C: 굳어 있던 S 구간에서 정지" if eq(a, ps[-1]["ans"]) else "C: 흔들리는 중 정지"
    elif r["commit"] is not None and r["stop_rule"] < r["commit"]:
        kind = "commit 전 정지"
    else:
        kind = "commit 이후/B"
    stable = "틀린 답으로 굳어 있던 중" if rl >= 3 and not eq(a, fin_ans) else \
             ("스쳐 가는 답" if rl == 1 else f"{rl} probe 유지 중")
    return kind, stable, rl, sum(eq(x, a) for x in later)


def ref_answer(r):
    return r["pred"] if r["fin"] else ans_at(r["probes"], r["think_len"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--jsonl", default=None, help="원문 스니펫용 (text 필드)")
    ap.add_argument("--tok", default=None, help="토크나이저 경로/이름. 주면 원문을 찍는다")
    ap.add_argument("--ctx", type=int, default=120, help="정지 지점 앞 토큰 수")
    ap.add_argument("--also-kl", action="store_true", help="KL 팔 손실도 같은 형식으로 펼친다")
    a = ap.parse_args()

    D = json.load(open(a.dump))
    R = D["records"]
    print(f"[채점] {GRADER}  [dump] {a.dump}  목표 {D['target']*100:.0f}%  검증 칸 {D['label']} thr={D['thr']:g}")

    texts, tok = {}, None
    if a.tok and a.jsonl:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tok)
        for l in open(a.jsonl):
            x = json.loads(l)
            if "text" in x:
                texts[x["ex_id"]] = x["text"]
        print(f"  원문 {len(texts)}개 로드")

    def show(r, stop_key, ok_key, title):
        ps, ts, sc = r["probes"], r["ts"], r["score"]
        t_stop = r[stop_key]
        k = max(i for i, p in enumerate(ps) if p["t"] <= t_stop)
        fin_ans = ref_answer(r)
        L = r["think_len"]
        tau = r["tau_rule"] if stop_key == "stop_rule" else r["tau_kl"]
        kind, stable, rl, later_same = classify(dict(r, stop_rule=t_stop), k)
        print("\n" + "─" * 100)
        print(f"{title}  ex {r['ex_id']}  [{r['group']}]  fold {r['fold']}  think {L:,}")
        cm = r["commit"]
        print(f"  정지 t={t_stop:,} ({t_stop / L:.2f})  │ commit "
              + (f"t={cm:,} ({cm / L:.2f}), 정지가 {cm - t_stop:+,} 토큰 앞" if cm is not None else "없음"))
        print(f"  답: 정지 {ps[k]['ans']!r}  │ 최종 {fin_ans!r}  │ 정답 {r['gold']!r}")
        print(f"  유형: {kind} / {stable} (이후 같은 답 재등장 {later_same}회)")
        # 점수: τ 를 처음 넘은 행
        hit = [i for i, s in enumerate(sc) if s > tau]
        if hit:
            h = hit[0]
            seg = range(max(0, h - 4), min(len(sc), h + 5))
            above = sum(1 for s in sc[h:] if s > tau)
            print(f"  점수: τ={tau:+.3f}, 처음 넘은 행 t={ts[h]:,} 점수 {sc[h]:+.3f}, "
                  f"그 전 최대 {max(sc[:h], default=float('nan')):+.3f}, 이후 τ 위 {above}/{len(sc) - h}행")
            print("        " + "  ".join(f"{ts[i]}:{sc[i]:+.2f}{'*' if i == h else ''}" for i in seg))
        # 주변 probe
        lo, hi = max(0, k - 4), min(len(ps), k + 5)
        print("  probe: " + "  ".join(
            f"{p['t']}:{str(p['ans'])[:14]}{'✓' if eq(p['ans'], fin_ans) else '·'}{'◀' if i == k else ''}"
            for i, p in enumerate(ps[lo:hi], start=lo)))
        if r["kl"] and stop_key == "stop_rule":
            fired, seen = [], set()
            for i, sv in enumerate(sc):
                if sv <= r["tau_kl"]:
                    continue
                t = snap_up(ps, int(ts[i]))
                if t is not None and t not in seen:
                    seen.add(t); fired.append(t)
            path = []
            for t in fired[:8]:
                v = r["kl"].get(str(t))
                path.append(f"{t}:{'—' if v is None else f'{v:.1e}'}{'✓' if v is not None and v <= D['thr'] else '✗'}")
            print(f"  KL 팔 (τ={r['tau_kl']:+.3f}): " + "  ".join(path)
                  + f"  → 정지 {r['stop_kl']}, {'맞힘' if r['kl_ok'] else '틀림'}")
        if tok is not None and r["ex_id"] in texts:
            ids = tok(texts[r["ex_id"]], add_special_tokens=False)["input_ids"]
            s0 = max(0, t_stop - a.ctx)
            print("  원문 …" + tok.decode(ids[s0:t_stop]).replace("\n", "⏎")[-600:] + " ‖[정지]")

    loss = [r for r in R if r["base_ok"] and not r["rule_ok"]]
    fix = [r for r in R if not r["base_ok"] and r["rule_ok"]]
    print(f"\n[detector 단독] 손실 {len(loss)}건, 고침 {len(fix)}건  "
          f"(그룹별 손실 {dict(Counter(r['group'] for r in loss))})")
    kinds = Counter()
    for r in sorted(loss, key=lambda r: (r["group"], r["ex_id"])):
        show(r, "stop_rule", "rule_ok", "■ 손실")
        ps = r["probes"]
        k = max(i for i, p in enumerate(ps) if p["t"] <= r["stop_rule"])
        kinds[classify(r, k)[:2]] += 1
    for r in sorted(fix, key=lambda r: r["ex_id"]):
        show(r, "stop_rule", "rule_ok", "□ 고침")

    if a.also_kl:
        kl_loss = [r for r in R if r["base_ok"] and not r["kl_ok"]]
        print(f"\n[detector + KL] 손실 {len(kl_loss)}건")
        for r in kl_loss:
            show(r, "stop_kl", "kl_ok", "■ KL 손실")

    print("\n" + "=" * 100)
    print("손실 유형 요약")
    for (k1, k2), v in kinds.most_common():
        print(f"  {v:>3}  {k1} / {k2}")


if __name__ == "__main__":
    main()