"""Matched rotation-cycle budget headroom; cross-validation avoids an in-sample oracle claim."""
from collections import defaultdict
import math


def rotation_headroom(iterations, budgets=(.03,.05,.10), period=4):
    windows=defaultdict(list)
    for r in iterations:
        if r.get('kind')=='iteration':
            windows[(r.get('run',''),r['window'])].append(r)
    sums=defaultdict(lambda:defaultdict(lambda:[0,0.0]))
    states=defaultdict(list)
    previous={}
    for (run,w),rows in sorted(windows.items()):
        budget=float(rows[0]['budget'])
        changed=previous.get(run)!=budget;previous[run]=budget
        if changed or len(rows)!=8 or budget not in budgets:
            continue
        rows=[r for r in rows if r['wall_s']>0 and r['batch_size']>0]
        if not rows:
            continue
        cycle=(run,w//(period*len(budgets)))
        sums[cycle][budget][0]+=sum(r['committed_tokens'] for r in rows)
        sums[cycle][budget][1]+=sum(r['wall_s'] for r in rows)
        states[cycle].extend((r['batch_size'],r['kv_tokens']/r['batch_size']) for r in rows)
    cycles=[]
    for key,values in sorted(sums.items()):
        if set(values)!=set(budgets) or any(t<=0 or n<=0 for n,t in values.values()):
            continue
        samples=states[key]
        state=(int(math.log2(sum(b for b,c in samples)/len(samples))),
               int(math.log2(sum(c for b,c in samples)/len(samples))))
        cycles.append(dict(state=state,throughput={s:n/t for s,(n,t) in values.items()},
                           work=sum(n for n,t in values.values())/len(budgets)))
    if len(cycles)<4:
        return dict(available=False,matched_cycles=len(cycles),reason='fewer than four complete rotation cycles')
    fixed={s:sum(c['work']/c['throughput'][s] for c in cycles) for s in budgets}
    cv=0.0
    for fold in (0,1):
        train=[c for i,c in enumerate(cycles) if i%2!=fold]
        test=[c for i,c in enumerate(cycles) if i%2==fold]
        costs=defaultdict(lambda:defaultdict(float))
        for c in train:
            for s in budgets:
                costs[c['state']][s]+=c['work']/c['throughput'][s]
        global_best=min(budgets,key=lambda s:sum(c['work']/c['throughput'][s] for c in train))
        for c in test:
            best=min(costs[c['state']],key=costs[c['state']].get) if c['state'] in costs else global_best
            cv+=c['work']/c['throughput'][best]
    by_state=defaultdict(lambda:defaultdict(float))
    for c in cycles:
        for s in budgets:
            by_state[c['state']][s]+=c['work']/c['throughput'][s]
    return dict(available=True,matched_cycles=len(cycles),
                fixed_gain_vs_005={f's={s:g}':fixed[.05]/t-1 for s,t in fixed.items()},
                oracle_twofold_gain_vs_005=fixed[.05]/cv-1,
                in_sample_gain_vs_005=fixed[.05]/sum(min(c['work']/c['throughput'][s] for s in budgets) for c in cycles)-1,
                by_state={f'B2^{b}/ctx2^{c}':dict(best_budget=min(v,key=v.get),
                          gain_vs_005=v[.05]/min(v.values())-1) for (b,c),v in by_state.items()},
                scope='Matched nearby rotation windows; first switch window excluded; twofold timing headroom, not an online policy.')
