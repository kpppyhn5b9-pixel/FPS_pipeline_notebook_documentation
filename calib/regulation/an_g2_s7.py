import sys, os; sys.argv=[sys.argv[0]]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'an_g2.py')).read().split("if __name__=='__main__':")[0])
for cond in ('trouble','epuisant'):
    print(f"\n=== {cond} ===   graine 12345 puis graine 7 : ref > Gs3 (5 pas, gain 3)")
    for sfx in ('','_s7'):
        a=base(f'{cond}_ref{sfx}'); b=base(f'{cond}_Gs3{sfx}')
        print(f"  graine {'7' if sfx else '12345':5s} | surprise au repos {a['xr']:.3f} > {b['xr']:.3f} ({100*(b['xr']/a['xr']-1):+.0f} %) | pendant {a['xp']:.3f} > {b['xp']:.3f} ({100*(b['xp']/a['xp']-1):+.0f} %) | zone {a['xz']:.3f} > {b['xz']:.3f} | dehors {a['xh']:.3f} > {b['xh']:.3f} | erreur rel. pendant {a['ep']:.3f} > {b['ep']:.3f} ({100*(b['ep']/a['ep']-1):+.0f} %) | effort par voix x{a['efp']/a['efr']:.1f} > x{b['efp']/b['efr']:.1f} | fluidite {a['flp']:.3f} > {b['flp']:.3f} | cloche {a['cl_p']:.4f} > {b['cl_p']:.4f} | activite {a['ac_p']:.2f} > {b['ac_p']:.2f} | ondulation repos {a['ond']:.3f} > {b['ond']:.3f}")
print("\n=== calme : pan attention === ref > Gs3")
for sfx in ('','_s7'):
    a=attention(f'calme_ref{sfx}'); b=attention(f'calme_Gs3{sfx}')
    print(f"  graine {'7' if sfx else '12345':5s} | ilot {a['Ri']:.3f} > {b['Ri']:.3f} | dehors {a['Rh']:.3f} > {b['Rh']:.3f} | ilot au rappel {a['Rr']:.3f} > {b['Rr']:.3f} | m {a['m']:.2f} > {b['m']:.2f} | silence apres {a['ts']} > {b['ts']} | lieu {a['lieu']} > {b['lieu']} | porte {a['porte']:.2f} > {b['porte']:.2f} | garde min {a['garde']:.2f} > {b['garde']:.2f} | bien-etre {a['w']:.2f} > {b['w']:.2f} | cloche {a['cl']:.4f} > {b['cl']:.4f}")
