#!/usr/bin/env python3
"""aime_followup.py — AIME 후속 질문을 한 번에 본다 (CPU, 1~3분).

  [1] A(정착 있음) 문항: 답이 정착하는 위치가 전체 풀이 길이의 어디쯤인지
  [2] detector 가 멈춘 지점을 그룹별로 나누고, 그 지점에서 검증기(KL / log clean)가 승인했는지 거절했는지
      → "detector 가 잘못 멈춘 곳을 검증기가 막았나", "검증기가 맞는 멈춤까지 막았나"
      (detector 의 τ 는 목표 절감률마다 학습 폴드에서 고른 그대로. 검증기는 그 지점의 값만 본다)
  [3] 절감 목표를 올릴 때(기본 10 → 15 → 20%) 어떤 문항에서 정답을 잃는지
      fixed T / detector / detector+KL / detector+log 네 팔, fold 시드별로 몇 번 잃었는지
  [4] B(잘린 체인) 문항: probe 답이 중간에 한 답으로 수렴한 구간이 있었는지 + detector 점수 흐름 A vs B

aime_replay.py 의 함수(load, det_stop, veto_stop, fix_stop, pick, evaluate)를 그대로 가져다 쓴다.
→ aime_replay.py 와 같은 폴더(src)에 두고 실행.

그룹(이 스크립트의 간이 기준): A = 정착 관측됨 / B = 32k 에서 잘리고 정착 없음 / C = 나머지(자연 종료, 정착 없음)
팀 group_subdivide(eq_math3) 결과(A 122 / B 27 / C 1)와 1문항 정도 다를 수 있다(답 파싱 실패 문항).

사용 (150문항, fold 시드 3개)
  python /home/yejin/reasoning-early-stop/src/aime/aime_followup.py \\
     --cases /home2/yejin/aime150/cases150.json \\
     --oof /home2/yejin/aime150/oof150_seed42.json,/home2/yejin/aime150/oof150_seed43.json,/home2/yejin/aime150/oof150_seed44.json \\
     --results /home2/yejin/aime_l36_transfer32k_001/results,/home2/yejin/aime_ext32k_001/results \\
     --vnoise '/home/yejin/reasoning-early-stop/results/aime/aime_vnoise*.jsonl' \\
     --save /home2/yejin/aime150/followup.json
"""
import argparse
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np

import aime_replay as R

CAP = "32768"


def pct(x):
    return f"{100 * x:.0f}%"


def qtext(xs):
    xs = np.asarray(xs, float)
    if not len(xs):
        return "(없음)"
    q = np.quantile(xs, [0.1, 0.25, 0.5, 0.75, 0.9])
    return "10%·25%·50%·75%·90% 지점 = " + " · ".join(pct(v) for v in q)


def bar(n, total, width=30):
    k = 0 if total == 0 else int(round(width * n / total))
    return "█" * k


def load_extra(a, E):
    """결과 파일에서 잘림 여부를 읽는다 (aime_replay.load 는 이 값을 들고 있지 않음)."""
    term = {}
    for d in a.results.split(","):
        for f in glob.glob(os.path.join(os.path.expanduser(d.strip()), "*.json")):
            r = json.load(open(f))
            if r.get("item_id") in E:
                term[r["item_id"]] = r["evaluation"][CAP]["policies"]["baseline"]["termination"]
    for i, e in E.items():
        e["term"] = term.get(i)
        if e["commit"] is not None and e["commit"] < e["L"]:
            e["grp"] = "A"
        elif e["term"] == "max_new_tokens":
            e["grp"] = "B"
        else:
            e["grp"] = "C"


def load_verifier(a, ids):
    VK, VL = {}, {}
    files = []
    for pat in [x.strip() for x in (a.vnoise or "").split(",") if x.strip()]:
        got = sorted(glob.glob(os.path.expanduser(pat)))
        if not got:
            print(f"[검증기] 파일 없음, 건너뜀: {pat}")
        files += got
    print(f"[검증기] 읽는 파일: {', '.join(os.path.basename(f) for f in files)}")
    for vf in files:
        for l in open(vf):
            if l.strip():
                r = json.loads(l)
                VK[r["item_id"]] = {p["t"]: p["cells"][a.kl_cell]["kl"] for p in r["points"] if a.kl_cell in p["cells"]}
                VL[r["item_id"]] = {p["t"]: p["log_u"] for p in r["points"]}
    print(f"[검증기] {len(VK)}/{len(ids)}문항 측정값 있음 (없는 지점은 거절로 셈)")
    return VK, VL


def grid(a, tr):
    g = list(np.quantile(np.concatenate([e["sc"] for e in tr]), np.linspace(0.01, 0.999, 120)))
    if a.grid == "fine":
        tops = [float(e["m"][np.isfinite(e["m"])].max()) for e in tr if np.isfinite(e["m"]).any()]
        g = sorted(set(g) | {x - 1e-9 for x in tops})
    return g


def stops_for(a, E, folds, tgt, arm, VK, VL):
    """arm: fix / det / kl / log. 반환: {id: (stop 또는 None, τ 또는 T)}"""
    out = {}
    for f in folds:
        tr = [E[i] for i in f["train_ids"] if i in E]
        te = [E[i] for i in f["test_ids"] if i in E]
        if arm == "fix":
            mx = max(e["L"] for e in tr)
            c = R.pick(tr, tgt, list(range(128, mx + 128, 128)), lambda Es, T: [R.fix_stop(e, T) for e in Es])
            for e in te:
                out[e["id"]] = (R.fix_stop(e, c), c)
        elif arm == "det":
            c = R.pick(tr, tgt, grid(a, tr), lambda Es, tau: [R.det_stop(e, tau) for e in Es])
            for e in te:
                out[e["id"]] = (R.det_stop(e, c), c)
        else:
            V, thr = (VK, a.kl_thr) if arm == "kl" else (VL, a.log_thr)

            def mk(Es, tau, V=V, thr=thr):
                r = [R.veto_stop(e, tau, V.get(e["id"], {}), thr) for e in Es]
                return [x[0] for x in r], [x[1] * a.cost for x in r]
            c = R.pick(tr, tgt, grid(a, tr), mk)
            for e in te:
                out[e["id"]] = (R.veto_stop(e, c, V.get(e["id"], {}), thr)[0], c)
    return out


def stop_ok(e, s):
    if s is None:
        return e["base_ok"]
    return s[1] is not None and e["gold"] is not None and s[1] == e["gold"]


def longest_run(probes):
    """연속으로 같은 답(None 제외)이 이어진 가장 긴 구간: (길이, 답, 시작 t, 끝 t)"""
    best, cur = (0, None, None, None), (0, None, None, None)
    for p in probes:
        if p["ans"] is not None and p["ans"] == cur[1]:
            cur = (cur[0] + 1, cur[1], cur[2], p["t"])
        else:
            cur = (1, p["ans"], p["t"], p["t"]) if p["ans"] is not None else (0, None, None, None)
        if cur[0] > best[0]:
            best = cur
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--oof", required=True, help="쉼표로 여러 개 (fold 시드)")
    ap.add_argument("--results", required=True, help="결과 폴더, 쉼표로 여러 개")
    ap.add_argument("--vnoise", required=True, help="검증기 측정 jsonl, 쉼표로 여러 개 (* 패턴 가능, 따옴표로 감싸기)")
    ap.add_argument("--targets", default="0.1,0.15,0.2")
    ap.add_argument("--kl-cell", default="18|2")
    ap.add_argument("--kl-thr", type=float, default=8.33933e-08, help="MATH 기준")
    ap.add_argument("--log-thr", type=float, default=-12.0, help="log clean 기준 (음수는 --log-thr=-12 처럼)")
    ap.add_argument("--cost", type=float, default=12.0)
    ap.add_argument("--grid", choices=["quantile", "fine"], default="fine")
    ap.add_argument("--run-min", type=int, default=5, help="[4] '중간 수렴'으로 볼 연속 같은 답 probe 수")
    ap.add_argument("--save", default=None)
    a = ap.parse_args()

    E = R.load(a)
    load_extra(a, E)
    ids = sorted(E)
    VK, VL = load_verifier(a, ids)
    fold_sets = [json.load(open(os.path.expanduser(x.strip())))["folds"] for x in a.oof.split(",") if x.strip()]
    nseed = len(fold_sets)
    G = Counter(E[i]["grp"] for i in ids)
    print(f"[데이터] {len(ids)}문항, 그룹 A {G['A']} / B {G['B']} / C {G['C']} (간이 기준), "
          f"베이스 정답 {sum(E[i]['base_ok'] for i in ids)}, fold 시드 {nseed}개\n")
    save = {"n": len(ids), "groups": dict(G)}

    # ───────────── [1] 정착 위치 ─────────────
    print("=" * 88)
    print("[1] A 문항: 답이 정착하는 위치 (전체 풀이 길이 대비)")
    print("=" * 88)
    A = [E[i] for i in ids if E[i]["grp"] == "A"]
    r = np.array([e["commit"] / e["L"] for e in A])
    print(f"  A {len(A)}문항. {qtext(r)}")
    print(f"  정착 뒤 남은 길이(= 이상적으로 아낄 수 있는 몫) 중앙값 {pct(1 - np.median(r))}, "
          f"정착 시점 토큰 중앙값 {int(np.median([e['commit'] for e in A]))} / 전체 길이 중앙값 {int(np.median([e['L'] for e in A]))}")
    hist = np.histogram(r, bins=np.linspace(0, 1, 11))[0]
    for k, n in enumerate(hist):
        print(f"   {k*10:>3}–{k*10+10:<3}%  {n:>3}  {bar(n, len(A))}")
    for lab, sel in (("A 중 최종 정답", [e for e in A if e["base_ok"]]), ("A 중 최종 오답", [e for e in A if not e["base_ok"]])):
        if sel:
            print(f"  {lab} {len(sel)}문항: 중앙값 {pct(np.median([e['commit'] / e['L'] for e in sel]))}")
    save["commit_rel"] = {e["id"]: e["commit"] / e["L"] for e in A}
    print()

    # ───────────── [2] detector 멈춤 지점 + 검증기 판정 ─────────────
    targets = [float(x) for x in a.targets.split(",")]
    print("=" * 88)
    print("[2] detector 가 멈춘 지점을 나눠 보기 + 그 지점에서 검증기 판정 (fold 시드 평균, 단위: 문항)")
    print(f"    KL ≤ {a.kl_thr:.3g} 이면 승인 / log clean ≤ {a.log_thr:g} 이면 승인")
    print("=" * 88)
    cats = ["A 정착 전", "A 정착 후", "B", "C"]
    save["det_breakdown"] = {}
    for tgt in targets:
        T = defaultdict(lambda: Counter())
        late = []
        for folds in fold_sets:
            st = stops_for(a, E, folds, tgt, "det", VK, VL)
            for i, (s, _) in st.items():
                e = E[i]
                if s is None:
                    T["멈추지 않음"]["n"] += 1
                    continue
                if e["grp"] == "A":
                    cat = "A 정착 전" if s[0] < e["commit"] else "A 정착 후"
                    if s[0] >= e["commit"]:
                        late.append((s[0] - e["commit"]) / e["L"])
                else:
                    cat = e["grp"]
                ok = stop_ok(e, s)
                kl = VK.get(i, {}).get(s[0])
                lg = VL.get(i, {}).get(s[0])
                kl_acc = kl is not None and kl <= a.kl_thr
                lg_acc = lg is not None and lg <= a.log_thr
                c = T[cat]
                c["n"] += 1
                c["wrong"] += not ok
                c["lost"] += e["base_ok"] and not ok
                c["gain"] += (not e["base_ok"]) and ok
                c["kl_rej_wrong"] += (not ok) and not kl_acc
                c["kl_rej_right"] += ok and not kl_acc
                c["lg_rej_wrong"] += (not ok) and not lg_acc
                c["lg_rej_right"] += ok and not lg_acc
        print(f"\n  ── 목표 {tgt*100:.0f}% ──")
        print(f"  {'멈춘 곳':<12}{'멈춤':>6}{'답 틀림':>8}{'망침':>6}{'고침':>6}  │ {'KL 거절: 틀린 것':>15}{'맞은 것':>8}  │ {'log 거절: 틀린 것':>16}{'맞은 것':>8}")
        for cat in cats:
            c = T[cat]
            f = lambda k: c[k] / nseed
            print(f"  {cat:<12}{f('n'):>6.1f}{f('wrong'):>8.1f}{f('lost'):>6.1f}{f('gain'):>6.1f}  │ "
                  f"{f('kl_rej_wrong'):>15.1f}{f('kl_rej_right'):>8.1f}  │ {f('lg_rej_wrong'):>16.1f}{f('lg_rej_right'):>8.1f}")
        print(f"  {'멈추지 않음':<12}{T['멈추지 않음']['n'] / nseed:>6.1f}")
        if late:
            print(f"  A 정착 후에 멈춘 경우, 정착보다 늦은 정도(전체 길이 대비) 중앙값 {pct(np.median(late))}")
        save["det_breakdown"][str(tgt)] = {k: {kk: vv / nseed for kk, vv in v.items()} for k, v in T.items()}
    print("\n  읽는 법: '망침' = 베이스는 맞았는데 detector 가 멈춰서 틀린 문항. 'KL 거절: 틀린 것' 이 망침/답 틀림에 가까우면")
    print("          검증기가 잘못된 멈춤을 잘 막는 것이고, '맞은 것' 이 크면 맞는 멈춤까지 막아서 절감이 줄어든 것.\n")

    # ───────────── [3] 목표를 올릴 때 잃는 문항 ─────────────
    print("=" * 88)
    print("[3] 절감 목표를 올릴 때 정답을 잃는 문항 (베이스 정답 → 멈춘 답 오답). 값 = 잃은 fold 시드 수")
    print("=" * 88)
    arms = [("fixed T", "fix"), ("detector", "det"), ("det+KL", "kl"), (f"det+log{a.log_thr:g}", "log")]
    lost = {}       # (arm, tgt) -> Counter(id -> seeds lost)
    sav = {}
    for tgt in targets:
        for an, ak in arms:
            cnt, svs = Counter(), []
            for folds in fold_sets:
                st = stops_for(a, E, folds, tgt, ak, VK, VL)
                stops = [st[i][0] if i in st else None for i in ids]
                sv, ok = R.evaluate([E[i] for i in ids], stops)
                svs.append(sv)
                for i, s in zip(ids, stops):
                    if E[i]["base_ok"] and not stop_ok(E[i], s):
                        cnt[i] += 1
            lost[(an, tgt)] = cnt
            sav[(an, tgt)] = float(np.mean(svs))
    print(f"  {'팔':<14}" + "".join(f"{'목표 ' + format(t*100, '.0f') + '%':>22}" for t in targets))
    for an, _ in arms:
        print(f"  {an:<14}" + "".join(
            f"{'잃음 ' + format(sum(lost[(an, t)].values()) / nseed, '.1f') + ' / 절감 ' + pct(sav[(an, t)]):>22}" for t in targets))
    every = sorted({i for c in lost.values() for i in c})
    print(f"\n  한 번이라도 잃은 문항 {len(every)}개 (그룹 · 정착 위치 · 팔별로 목표 {'/'.join(format(t*100, '.0f') for t in targets)}% 에서 잃은 시드 수)")
    print(f"  {'문항':<16}{'그룹':>4}{'정착':>6}  " + "".join(f"{an:>16}" for an, _ in arms))
    for i in sorted(every, key=lambda i: (-sum(lost[(an, t)][i] for an, _ in arms for t in targets), i)):
        e = E[i]
        rel = pct(e["commit"] / e["L"]) if e["grp"] == "A" else "-"
        print(f"  {i:<16}{e['grp']:>4}{rel:>6}  " + "".join(
            f"{'/'.join(str(lost[(an, t)][i]) for t in targets):>16}" for an, _ in arms))
    save["lost"] = {f"{an}@{t}": dict(lost[(an, t)]) for an, _ in arms for t in targets}
    save["saving"] = {f"{an}@{t}": sav[(an, t)] for an, _ in arms for t in targets}
    print("\n  읽는 법: fixed T 에서만 잃는 문항 = 정착이 늦어서 길이로 자르면 손해 보는 문항.")
    print("          detector 에서 잃는데 det+검증기에서 안 잃으면 검증기가 그 문항을 지킨 것.\n")

    # ───────────── [4] B 체인 들여다보기 ─────────────
    print("=" * 88)
    print(f"[4] B 문항: probe 답이 중간에 수렴했던 구간 (같은 답이 {a.run_min}번 이상 연속이면 '중간 수렴')")
    print("=" * 88)
    B = [E[i] for i in ids if E[i]["grp"] == "B"]
    rows = []
    for e in B:
        n, ans, t0, t1 = longest_run(e["probes"])
        gold_ts = [p["t"] for p in e["probes"] if p["ans"] is not None and p["ans"] == e["gold"]]
        last = e["probes"][-1]["ans"] if e["probes"] else None
        rows.append(dict(id=e["id"], probes=len(e["probes"]), run=n, run_ans=ans,
                         run_span=((t1 - t0) / e["L"]) if n else 0.0, run_start=(t0 / e["L"]) if n else None,
                         run_gold=ans is not None and ans == e["gold"], ever_gold=bool(gold_ts),
                         first_gold=(gold_ts[0] / e["L"]) if gold_ts else None,
                         last_ok=last is not None and last == e["gold"], last_ans=last, gold=e["gold"]))
    rows.sort(key=lambda x: -x["run"])
    conv = [x for x in rows if x["run"] >= a.run_min]
    print(f"  B {len(B)}문항: 중간 수렴 {len(conv)} (그중 수렴한 답이 정답 {sum(x['run_gold'] for x in conv)}, "
          f"수렴 뒤 다른 답으로 바뀜 {sum(x['run_ans'] != x['last_ans'] for x in conv)}) / 계속 흔들림 {len(rows) - len(conv)}")
    print(f"  한 번이라도 정답을 낸 B {sum(x['ever_gold'] for x in rows)}문항, 마지막 probe 가 정답 {sum(x['last_ok'] for x in rows)}문항")
    print(f"\n  {'문항':<16}{'probe':>6}{'최장연속':>8}{'수렴 답':>8}{'시작':>6}{'구간':>6}{'정답':>6}{'첫 정답':>8}{'마지막':>8}")
    for x in rows:
        print(f"  {x['id']:<16}{x['probes']:>6}{x['run']:>8}{str(x['run_ans']):>8}"
              f"{(pct(x['run_start']) if x['run_start'] is not None else '-'):>6}{pct(x['run_span']):>6}"
              f"{str(x['gold']):>6}{(pct(x['first_gold']) if x['first_gold'] is not None else '-'):>8}"
              f"{(str(x['last_ans']) + (' ✓' if x['last_ok'] else '')):>8}")
    save["B"] = rows

    # detector 점수 흐름: 풀이 길이를 10칸으로 나눠 칸마다 평균 점수
    def prof(es, mask=None):
        acc = [[] for _ in range(10)]
        for e in es:
            for t, s in zip(e["ts"], e["sc"]):
                if mask is not None and not mask(e, t):
                    continue
                acc[min(int(10 * t / e["L"]), 9)].append(s)
        return [np.mean(x) if x else np.nan for x in acc]

    conv_ids = {x["id"] for x in conv}
    lines = [("A 전체", prof(A)),
             ("A 정착 전", prof(A, lambda e, t: t < e["commit"])),
             ("A 정착 후", prof(A, lambda e, t: t >= e["commit"])),
             ("B 전체", prof(B)),
             ("B 중간 수렴", prof([e for e in B if e["id"] in conv_ids])),
             ("B 계속 흔들림", prof([e for e in B if e["id"] not in conv_ids]))]
    print("\n  detector 점수 평균 (풀이 길이를 10칸으로 나눔. 칸 = 0–10%, 10–20%, …)")
    print(f"  {'':<14}" + "".join(f"{k*10:>6}%" for k in range(10)))
    for lab, v in lines:
        print(f"  {lab:<14}" + "".join(("     -" if np.isnan(x) else f"{x:>7.2f}") for x in v))
    save["score_profile"] = {lab: [None if np.isnan(x) else float(x) for x in v] for lab, v in lines}
    print("\n  읽는 법: B 점수가 'A 정착 후' 만큼 높으면 detector 는 B 를 정착한 체인처럼 보고 있는 것(잘못 멈출 위험),")
    print("          'A 정착 전' 수준이면 B 를 아직 안 정해진 체인으로 보고 있는 것.")

    if a.save:
        os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.save))), exist_ok=True)
        json.dump(save, open(os.path.expanduser(a.save), "w"), ensure_ascii=False, indent=1, default=float)
        print(f"\n[저장] {a.save}")


if __name__ == "__main__":
    main()