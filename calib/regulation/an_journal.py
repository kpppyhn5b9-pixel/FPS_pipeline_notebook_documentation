"""Lecture des journaux appr_<nom>.log de run_appr.py (une ligne par cycle), y compris pour un run arrete avant la fin.
usage: an_journal.py [noms...]"""
import os, sys, glob, re
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))
noms=sys.argv[1:] or sorted(os.path.basename(f)[5:-4] for f in glob.glob(D+'/appr_*.log'))
pat=re.compile(r"cycle\s+(\d+) \| k =\s*(\d+) \| tokens\s+(\d+)-\s*(\d+) \| quelque chose reste\s+(\d+) % \| cheri\s+(\d+) ;\s+(\d+) \| m max ([\d.]+) \| rappel : commence a\s+([\d.]+|nan), tient\s+(\d+) %, (\d+) reprise\(s\), lieu ([\d.]+|nan) \| (TENU|pas tenu) -> k = (\d+)")
for nom in noms:
    L=[pat.search(l) for l in open(D+f'/appr_{nom}.log')]; L=[m.groups() for m in L if m]
    if not L: continue
    fin=any(l.startswith('FIN') for l in open(D+f'/appr_{nom}.log'))
    print(f"\n=== {nom} : depart k = {L[0][1]}, {len(L)} cycles lus{'' if fin else ' (run arrete avant la fin)'} ===")
    print("  cycle |  k | tokens lus | quelque chose reste | voix cheries m>0.1 (nouvelles) ; m>0.3 | m max | rappel : commence a | tient | reprises | lieu | verdict")
    avant=0
    for c,k,t0,t1,il,v1,v3,mm,dl,tn,rp,li,vd,kn in L:
        print(f"   {int(c):3d}  | {int(k):2d} | {int(t1)-int(t0)+1:4d}       | {int(il):4d} %              | {int(v1):3d} ({int(v1)-avant:+3d}) ; {int(v3):3d}                       | {mm}  | {dl:>5s} u.t.          | {int(tn):3d} % | {int(rp):2d}       | {li:>4s} | {'tenu' if vd=='TENU' else 'PAS TENU'}")
        avant=int(v1)
    print(f"  chemin du tempo : {' -> '.join(x[1] for x in L)} -> ({L[-1][13]})")
