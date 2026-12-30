
"""Analyse individual human opinion revision in one saved simulation experiment.

Run from simulation/: 
    python scripts/analyse_individual_opinion_revision.py --results results/adaptive_main --replicates 50

Also supports the static experiment's NPZ schema (centrality requires t=0 snapshots).
Dependencies: numpy, pandas, scipy, matplotlib. 
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

CONTROL = 'no_bot'
BOTS = ('random', 'preferential')
NULL = 'no_bot_null'
LABELS = {CONTROL: 'No bots', 'random': 'Random', 'preferential': 'Preferential', NULL: 'No-bot null (noise floor)'}
GROUPS = ['Bottom 50%', '50–90%', '90–99%', 'Top 1%']
COLS = ['q', 'replicate', 'condition', 't']
CHECKPOINTS = (0, 100, 300, 500, 750)
METRIC_LABELS = {
    'total_signed': 'Mean signed revision from initialization',
    'total_absolute': 'Mean absolute revision from initialization',
    'bot_signed': 'Mean signed bot-attributable revision',
    'bot_absolute': 'Mean absolute bot-attributable revision',
    'affected': 'Fraction influenced in either direction',
    'towards': 'Fraction influenced towards bot',
    'away': 'Fraction influenced away from bot',
    'towards_given_affected': 'Fraction of influenced humans moving towards bot',
    'away_given_affected': 'Fraction of influenced humans moving away from bot',
    'human_follower_change': 'Mean change in human followers since initialization',
    'human_follower_difference': 'Mean human follower difference vs no-bot control',
}


def discover(root: Path, expected: int | None):
    groups = defaultdict(dict)
    for path in sorted(root.rglob('*.npz')):
        with np.load(path, allow_pickle=False) as z:
            if not {'condition', 'replicate', 'q', 'x0', 'eps'}.issubset(z.files):
                continue
            c = str(z['condition'].item())
            if c not in (CONTROL, *BOTS, NULL):
                continue
            key = float(z['q']), int(z['replicate'])
            if c in groups[key]:
                raise ValueError(f'Duplicate {key}, {c}: {groups[key][c]} and {path}. Use a single experiment directory.')
            groups[key][c] = path
    if not groups:
        raise ValueError(f'No simulation NPZ files found under {root}')
    for key, group in groups.items():
        missing = set((CONTROL, *BOTS)) - group.keys()
        if missing:
            raise ValueError(f'Missing conditions {missing} at q, replicate={key}')
    qs = sorted({q for q, _ in groups})
    for q in qs:
        reps = sorted(r for qq, r in groups if qq == q)
        if expected is not None and reps != list(range(expected)):
            raise ValueError(f'q={q:g}: expected replicate IDs 0..{expected-1}; found {reps}')
    if len(qs)>1 and any({r for qq,r in groups if qq==q} != {r for qq,r in groups if qq==qs[0]} for q in qs):
        raise ValueError('Different replicate IDs across q values; use a complete experiment.')
    return groups, qs


def load(path):
    with np.load(path, allow_pickle=False) as z:
        if 'x_history' not in z:
            raise ValueError(f'{path}: missing x_history; cannot reconstruct opinion histories from summaries.')
        n, steps = int(z['n_humans']), int(z['steps'])
        h = z['x_history'].astype(np.float64)
        x0, final, eps = (z[k].astype(np.float64) for k in ('x0','x_final','eps'))
        if h.shape != (steps+1, n) or any(a.shape != (n,) for a in (x0, final, eps)):
            raise ValueError(f'Invalid array shapes in {path}')
        if not all(np.isfinite(a).all() for a in (h,x0,final,eps)) or np.any((h < -1e-7)|(h > 1+1e-7)):
            raise ValueError(f'Non-finite or out-of-range opinions in {path}')
        if not np.allclose(h[0], x0, rtol=0, atol=1e-7) or not np.allclose(h[-1],final,rtol=0,atol=1e-7):
            raise ValueError(f'History endpoints do not match saved x0/x_final in {path}')
        # Og metrics use float64 x0/x_final, not rounded float32 history endpoints.
        h[0], h[-1] = x0, final
        snapshots = {}
        initial_targets = None
        for key in z.files:
            if key.startswith('followees_t') and key[11:].isdigit():
                t = int(key[11:]); a = z[key][:n]
                if a.ndim != 2 or a.shape[0] != n or not 0 <= t <= steps:
                    raise ValueError(f'Invalid snapshot {key} in {path}')
                valid = (a >= 0) & (a < n)
                incoming = np.bincount(a[valid], minlength=n)
                snapshots[t] = incoming
                if t == 0:
                    rr, cc = np.nonzero(valid)
                    edges = np.sort(rr.astype(np.int64)*n + a[rr,cc])
                    initial_targets = (edges, (a >= n).sum(axis=1))
        return dict(h=h,x0=x0,eps=eps,activity=z['human_activity'] if 'human_activity' in z else None,
                    snapshots=snapshots,initial_targets=initial_targets,n_bots=int(z['n_bots']))


def check_pair(ctrl, run, key):
    if ctrl['h'].shape != run['h'].shape or not np.array_equal(ctrl['x0'],run['x0']) or not np.array_equal(ctrl['eps'],run['eps']):
        raise ValueError(f'Unmatched opinions, thresholds or history length: {key}')
    if (ctrl['activity'] is None) != (run['activity'] is None) or (ctrl['activity'] is not None and not np.array_equal(ctrl['activity'],run['activity'])):
        raise ValueError(f'Unmatched human activity: {key}')
    if ctrl['initial_targets'] is not None and run['initial_targets'] is not None:
        if not np.array_equal(ctrl['initial_targets'][0],run['initial_targets'][0]):
            raise ValueError(f'Unmatched initial human graph: {key}')

def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)

def metrics(h, x0, control, threshold):
    revision = h-x0
    values = {'total_signed':revision.mean(axis=1), 'total_absolute':np.abs(revision).mean(axis=1)}
    if control is not None:
        d = h-control
        # Match original paired_metrics: strictly greater than threshold, with bot opinion fixed at 1.
        towards, away = (d>threshold).mean(axis=1), (d < -threshold).mean(axis=1)
        affected = towards+away
        values.update(bot_signed=d.mean(axis=1),bot_absolute=np.abs(d).mean(axis=1),affected=affected,
                      towards=towards,away=away,towards_given_affected=ratio(towards,affected),away_given_affected=ratio(away,affected))
    return values

def frame(q,rep,c,t,values,**extra):
    return pd.DataFrame(dict(q=q,replicate=rep,condition=c,t=t,**extra,**values))

def ci_summary(df, keys, metric_cols):
    # Each row entering this aggregation is one replicate-level mean, not one human.
    out = df.melt(id_vars=keys+['replicate'],value_vars=metric_cols,var_name='metric',value_name='value')
    g=out.groupby(keys+['metric'],sort=False,dropna=False)['value']
    s=g.agg(mean='mean',sd='std',n_replicates='count').reset_index()
    half=stats.t.ppf(.975,s.n_replicates-1)*s.sd/np.sqrt(s.n_replicates.replace(0,np.nan))
    s['ci_low'],s['ci_high']=s['mean']-half,s['mean']+half
    return s

def groups_for(degree):
    # Fixed groups defined from the shared initial human-only graph. Ties broken by node ID.
    n=len(degree); order=np.lexsort((np.arange(n),degree)); rank=np.empty(n,dtype=int); rank[order]=np.arange(n)
    groups=np.empty(n,dtype=object)
    boundaries=[0,int(.5*n),int(.9*n),int(.99*n),n]
    for i,name in enumerate(GROUPS):
        groups[(rank>=boundaries[i])&(rank<boundaries[i+1])]=name
    return groups

def save_df(df,path):
    df.to_csv(path,index=False,float_format='%.9g')

def plot_lines(summary, qs, metric, output, conditions, title=None):
    sub=summary[summary.metric==metric]
    if sub.empty or not sub['mean'].notna().any(): return
    fig,axes=plt.subplots((len(qs)+1)//2, min(2,len(qs)),figsize=(11 if len(qs)>1 else 6.5,3.6*((len(qs)+1)//2)),squeeze=False,sharex=True,sharey=True)
    for ax,q in zip(axes.flat,qs):
        for c in conditions:
            a=sub[(sub.q==q)&(sub.condition==c)].sort_values('t')
            if a.empty: continue
            t,m,lo,hi=(a[k].to_numpy(float) for k in ('t','mean','ci_low','ci_high'))
            line,=ax.plot(t,m,label=LABELS[c]); ax.fill_between(t,lo,hi,color=line.get_color(),alpha=.15)
        if metric in ('bot_signed','total_signed'): ax.axhline(0,ls=':',color='gray',lw=.8)
        ax.set(title=f'q = {q:g}',xlabel='Timestep',ylabel='Fraction of humans' if metric in ('affected','towards','away','towards_given_affected','away_given_affected') else 'Opinion difference')
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(qs):]: ax.set_visible(False)
    fig.suptitle(title or METRIC_LABELS[metric]+' (95% pointwise replicate CIs)'); fig.tight_layout(); fig.savefig(output/f'{metric}.png',dpi=180); plt.close(fig)

def plot_distributions(dist,qs,output):
    for kind in ('bot_attributable','total'):
        cs=BOTS if kind=='bot_attributable' else (CONTROL,*BOTS)
        fig,axes=plt.subplots(len(qs),len(cs),figsize=(4.6*len(cs),2.9*len(qs)),squeeze=False,sharex=True,sharey=True)
        for i,q in enumerate(qs):
            for j,c in enumerate(cs):
                ax=axes[i,j]; a=dist[(dist.q==q)&(dist.condition==c)&(dist.revision_type==kind)].sort_values('t')
                if a.empty: continue
                t,p10,p25,med,p75,p90=(a[k].to_numpy(float) for k in ('t','p10','p25','median','p75','p90'))
                line,=ax.plot(t,med,label='Median'); ax.fill_between(t,p10,p90,color=line.get_color(),alpha=.13,label='10–90%'); ax.fill_between(t,p25,p75,color=line.get_color(),alpha=.28,label='25–75%')
                ax.axhline(0,color='gray',lw=.8,ls=':'); ax.set(title=f'{LABELS[c]}, q={q:g}',xlabel='Timestep',ylabel='Signed revision'); ax.grid(alpha=.2)
                if i==0 and j==0: ax.legend(fontsize=8)
        fig.suptitle(f'{kind.replace("_"," ").title()} revision: pooled individual percentiles (descriptive)'); fig.tight_layout(); fig.savefig(output/f'{kind}_percentiles.png',dpi=180); plt.close(fig)

def plot_final_hist(final_nodes,qs,output):
    fig,axes=plt.subplots((len(qs)+1)//2,min(2,len(qs)),figsize=(11 if len(qs)>1 else 6.5,3.6*((len(qs)+1)//2)),squeeze=False,sharex=True,sharey=True)
    bins=np.linspace(-1,1,81)
    for ax,q in zip(axes.flat,qs):
        for c in BOTS:
            a=final_nodes[(final_nodes.q==q)&(final_nodes.condition==c)].bot_attributable.to_numpy()
            ax.hist(a,bins=bins,weights=np.ones(len(a))/len(a),histtype='step',lw=1.5,label=LABELS[c])
        ax.axvline(0,color='gray',ls=':'); ax.set(title=f'q={q:g}',xlabel='Final bot-attributable revision',ylabel='Fraction per bin'); ax.legend(); ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(qs):]: ax.set_visible(False)
    fig.suptitle('Final individual bot-attributable revision (pooled, descriptive)'); fig.tight_layout(); fig.savefig(output/'final_revision_histogram.png',dpi=180); plt.close(fig)

def plot_centrality(summary,qs,output):
    for metric in ('bot_signed','bot_absolute','human_follower_change','human_follower_difference'):
        sub=summary[(summary.metric==metric)&(summary.group_type=='initial_centrality')]
        if sub.empty: continue
        fig,axes=plt.subplots(len(qs),2,figsize=(11,3*len(qs)),squeeze=False,sharex=True,sharey=True)
        for i,q in enumerate(qs):
            for j,c in enumerate(BOTS):
                ax=axes[i,j]
                for name in GROUPS:
                    a=sub[(sub.q==q)&(sub.condition==c)&(sub.group==name)].sort_values('t')
                    a=a.dropna(subset=["mean"])
                    if a.empty: continue
                    t,m,lo,hi=(a[k].to_numpy(float) for k in ('t','mean','ci_low','ci_high'))
                    line, = ax.plot(t,m,label=name,marker="o",markersize=3); ax.fill_between(t,lo,hi,color=line.get_color(),alpha=.12)
                ax.axhline(0,color='gray',lw=.8,ls=':'); ax.set(title=f'{LABELS[c]}, q={q:g}',xlabel='Timestep',ylabel=METRIC_LABELS[metric]); ax.grid(alpha=.2)
                if i==0 and j==0: ax.legend(fontsize=8)
        fig.suptitle('By initial human in-degree rank (95% pointwise replicate CIs)'); fig.tight_layout(); fig.savefig(output/f'centrality_{metric}.png',dpi=180); plt.close(fig)

def paired_tests(overall,qs):
    final=overall[overall.t==overall.groupby(['q','replicate','condition']).t.transform('max')]
    records=[]
    for q in qs:
        for metric in ('bot_signed','bot_absolute','affected','towards','away','towards_given_affected'):
            wide=final[final.q==q].pivot(index='replicate',columns='condition',values=metric)
            contrasts=[('preferential_minus_random',wide['preferential']-wide['random'])]
            if metric=='bot_signed':
                contrasts.extend((f'{c}_vs_zero',wide[c]) for c in BOTS)
            if NULL in wide and metric!='towards_given_affected':
                contrasts.extend((f'{c}_minus_null',wide[c]-wide[NULL]) for c in BOTS)
            for name,diff in contrasts:
                d=diff.dropna().to_numpy(float); n=len(d); mean=d.mean() if n else np.nan; sd=d.std(ddof=1) if n>1 else np.nan
                half=stats.t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else np.nan
                p=2*stats.t.sf(abs(mean/(sd/np.sqrt(n))),n-1) if n>1 and sd>0 else np.nan
                records.append(dict(q=q,metric=metric,contrast=name,n_replicates=n,mean_difference=mean,ci_low=mean-half,ci_high=mean+half,p_value=p,cohens_dz=mean/sd if sd>0 else np.nan))
    df=pd.DataFrame(records)
    # Holm adjustment within each metric/contrast family across q values
    df['p_holm_across_q']=np.nan
    for _,g in df.groupby(['metric','contrast']):
        p=g.p_value.dropna().sort_values(); adjusted=np.minimum(1,np.maximum.accumulate(p.to_numpy()*(len(p)-np.arange(len(p)))))
        df.loc[p.index,'p_holm_across_q']=adjusted
    return df

def analyse(args):
    runs,qs=discover(args.results,args.replicates)
    if args.q_values is not None and not np.array_equal(qs,sorted(set(args.q_values))):
        raise ValueError(f'Expected q values {args.q_values}; found {qs}')
    out=args.output or args.results/'individual_opinion_revision'; out.mkdir(parents=True,exist_ok=True)
    summaries=[]; checkpoints=[]; subgroup_summaries=[]; subgroup_checkpoints=[]; percentile_frames=[]; final_nodes=[]; test_frames=[]; validation=[]
    node_path=out/'individual_checkpoints.csv.gz'
    if node_path.exists(): node_path.unlink()
    node_header=True
    for q in qs:
        reps=sorted(r for qq,r in runs if qq==q)
        overall=[]; subgroups=[]; dist=defaultdict(list); expected_steps=None
        for rep in reps:
            paths=runs[q,rep]; ctrl=load(paths[CONTROL]); h0=ctrl['h']; n=h0.shape[1]; T=len(h0)-1
            if ctrl['n_bots']!=0: raise ValueError(f'Control contains bots at q={q}, rep={rep}')
            if expected_steps is None: expected_steps=T
            if T!=expected_steps: raise ValueError(f'Mixed simulation durations at q={q}')
            every=np.arange(T+1); sampled=np.unique(np.r_[np.arange(0,T+1,args.every),T]); saved=set(ctrl['snapshots']); checkpoints_t=sorted({0,T,*[t for t in CHECKPOINTS if t<=T],*saved})
            if args.node_every: checkpoints_t=sorted(set(checkpoints_t)|set(range(0,T+1,args.node_every)))
            indeg0=ctrl['snapshots'].get(0); centrality=groups_for(indeg0) if indeg0 is not None else None
            if centrality is None and rep==reps[0]: warnings.warn(f'q={q}: no initial snapshot; centrality/follower analyses may be unavailable.')
            for c in (CONTROL,*BOTS,*([NULL] if NULL in paths else [])):
                run=ctrl if c==CONTROL else load(paths[c]); h=run['h']; check_pair(ctrl,run,(q,rep,c))
                if c in BOTS and run['n_bots']<=0: raise ValueError(f'Bot condition has no bots: {q}, {rep}, {c}')
                if c==NULL and run['n_bots']!=0: raise ValueError('Null condition contains bots')
                base=None if c==CONTROL else h0
                vals=metrics(h,run['x0'],base,args.threshold)
                f=frame(q,rep,c,every,vals); overall.append(f)
                dist[c,'total'].append((h[sampled]-run['x0']).astype(np.float32))
                if c!=CONTROL: dist[c,'bot_attributable'].append((h[sampled]-h0[sampled]).astype(np.float32))
                groupings=[]
                if centrality is not None: groupings.append(('initial_centrality',centrality))
                # Initial-opinion bins: fixed across arms, and initial bot-follow status: arm-specific descriptive comparison.
                op=np.minimum((run['x0']*4).astype(int),3)
                groupings.append(('initial_opinion',np.array(['[0,.25)','[.25,.5)','[.5,.75)','[.75,1]'])[op]))
                initial_bot_follows=run['initial_targets'][1] if run['initial_targets'] is not None else None
                if initial_bot_follows is not None and c in BOTS:
                    groupings.append(('initial_bot_follow',np.where(initial_bot_follows>0,'Directly follows bot','No direct bot follow')))
                for group_type,labels in groupings:
                    for name in np.unique(labels):
                        mask=labels==name
                        if not mask.any(): continue
                        v=metrics(h[np.ix_(sampled,mask)],run['x0'][mask],None if base is None else base[np.ix_(sampled,mask)],args.threshold)
                        subgroups.append(frame(q,rep,c,sampled,v,group_type=group_type,group=name,n_humans=int(mask.sum())))
                        if indeg0 is not None:
                            ts=sorted(set(run['snapshots'])&set(ctrl['snapshots']))
                            if ts:
                                changes=[(run['snapshots'][t][mask]-indeg0[mask]).mean() for t in ts]
                                differences=[(run['snapshots'][t][mask]-ctrl['snapshots'][t][mask]).mean() for t in ts]
                                subgroups.append(frame(q,rep,c,ts,{'human_follower_change':changes,'human_follower_difference':differences},group_type=group_type,group=name,n_humans=int(mask.sum())))
                for t in sorted(set(checkpoints_t)|set(run['snapshots'])):
                    revision=h[t]-run['x0']; d=h[t]-h0[t]
                    # For control, bot-attributable metrics are intentionally undefined.
                    node=pd.DataFrame(dict(q=q,replicate=rep,condition=c,t=t,human_id=np.arange(n),initial_opinion=run['x0'],confidence_threshold=run['eps'],opinion=h[t],control_opinion=h0[t],individual_revision=revision,abs_individual_revision=np.abs(revision),bot_attributable=d if c!=CONTROL else np.nan,abs_bot_attributable=np.abs(d) if c!=CONTROL else np.nan,revision_direction=np.where(d>args.threshold,'towards',np.where(d < -args.threshold,'away','below_or_at_threshold')) if c!=CONTROL else 'not_applicable'))
                    node['initial_human_indegree']=indeg0 if indeg0 is not None else np.nan
                    node['initial_centrality_group']=centrality if centrality is not None else None
                    node['initial_bot_followees']=initial_bot_follows if initial_bot_follows is not None else np.nan
                    node['human_indegree']=run['snapshots'].get(t,np.full(n,np.nan))
                    node['control_human_indegree']=ctrl['snapshots'].get(t,np.full(n,np.nan))
                    node['human_follower_change']=node.human_indegree-node.initial_human_indegree
                    node['human_follower_difference']=node.human_indegree-node.control_human_indegree
                    node.to_csv(node_path,mode='a',header=node_header,index=False,compression='gzip',float_format='%.9g'); node_header=False
                    if t==T: final_nodes.append(node[['q','condition','bot_attributable']])
                validation.append(dict(q=q,replicate=rep,condition=c,steps=T,n_humans=n,n_bots=run['n_bots'],initial_graph_checked=ctrl['initial_targets'] is not None and run['initial_targets'] is not None,edge_snapshot_times=';'.join(map(str,sorted(run['snapshots']))),file=str(paths[c])))
        overall=pd.concat(overall,ignore_index=True)
        metric_cols=[c for c in METRIC_LABELS if c in overall.columns]
        summaries.append(ci_summary(overall,['q','condition','t'],metric_cols))
        checkpoints.append(overall[overall.t.isin([*CHECKPOINTS,T])]); test_frames.append(overall[overall.t==T])
        if subgroups:
            sg=pd.concat(subgroups,ignore_index=True)
            # Combine separate opinion and structural measurements sharing the same key (without averaging people across replicates).
            group_keys=['q','replicate','condition','t','group_type','group','n_humans']
            sg=sg.groupby(group_keys,as_index=False,sort=False).first()
            sm=[c for c in METRIC_LABELS if c in sg.columns]
            subgroup_summaries.append(ci_summary(sg,['q','condition','t','group_type','group'],sm))
            subgroup_checkpoints.append(sg[sg.t.isin([*CHECKPOINTS,T])])
        for (c,kind),arrays in dist.items():
            pooled=np.concatenate(arrays,axis=1)
            p=np.quantile(pooled,[.1,.25,.5,.75,.9],axis=1).T
            percentile_frames.append(pd.DataFrame(dict(q=q,condition=c,t=sampled,revision_type=kind,p10=p[:,0],p25=p[:,1],median=p[:,2],p75=p[:,3],p90=p[:,4],n_human_observations=pooled.shape[1])))
        print(f'q={q:g}: analysed {len(reps)} matched replicates ({T} steps)',flush=True)
    summary=pd.concat(summaries,ignore_index=True); dist=pd.concat(percentile_frames,ignore_index=True)
    save_df(summary,out/'revision_timeseries.csv'); save_df(pd.concat(checkpoints),out/'revision_per_replicate_checkpoints.csv'); save_df(dist,out/'individual_revision_percentiles.csv')
    tests=paired_tests(pd.concat(test_frames),qs); save_df(tests,out/'final_paired_tests.csv')
    save_df(summary[summary.t==summary.groupby(['q','condition','metric']).t.transform('max')],out/'final_revision_summary.csv')
    save_df(pd.DataFrame(validation),out/'run_validation.csv')
    for metric in ('total_signed','total_absolute','bot_signed','bot_absolute','affected','towards','away','towards_given_affected','away_given_affected'):
        plot_lines(summary,qs,metric,out,(CONTROL,*BOTS) if metric.startswith('total_') else (*BOTS,NULL))
    plot_distributions(dist,qs,out); plot_final_hist(pd.concat(final_nodes,ignore_index=True),qs,out)
    if subgroup_summaries:
        sg=pd.concat(subgroup_summaries,ignore_index=True); save_df(sg,out/'subgroup_timeseries.csv'); save_df(pd.concat(subgroup_checkpoints),out/'subgroup_per_replicate_checkpoints.csv'); plot_centrality(sg,qs,out)
    (out/'README.txt').write_text(f'''Individual opinion analysis\nThreshold: strictly > {args.threshold:g}, matching original paired_metrics.\nBot opinion assumed fixed at 1 (positive revision means towards bot).\nIndividual revision = x(t)-x(0). Bot-attributable = x_bot(t)-x_control(t).\nBoth are differences in the model, not observed real-world causation.\nAffected/towards/away denominators: all humans (or all humans in subgroup).\nConditional towards/away fractions: affected humans only; undefined if none, excluded from replicate averages (see n_replicates).\nConfidence intervals are pointwise 95% Student t intervals across independent replicate summaries; not simultaneous bands.\nFinal paired tests use replicate-level differences, Holm adjusted across q within each metric/contrast family. Only signed effects are tested against zero; nonnegative deviation is not evidence of persuasion. Optional no_bot_null contrasts represent a stochastic noise-floor comparison, not bot effects. Degenerate tests have missing p-values.\nPooled percentiles and histogram are descriptive; humans are not independent replicates.\nInitial centrality bins use ranks of human-to-human in-degree, with node-ID tie breaks; fixed across conditions/time. Static missing snapshots skip centrality.\nInitial bot-follow groups are condition-specific descriptive groups, not randomized subgroups.\nFollower differences use saved snapshots only; missing entries mean no snapshot, not zero.\nFull history is summarized every timestep; subgroup/percentile series sampled every {args.every} steps plus final.\nNode CSV is gzip compressed, one row per human/replicate/condition/checkpoint (set --node-every 1 for every step, large output).\nOriginal float64 initial/final opinions replace rounded float32 history endpoints for consistency with existing metrics.\nOne experiment directory per execution. Initial graph pairing checked only when snapshots exist.\n''',encoding='utf-8')
    print(f'Analysis saved to {out}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=Path('results/adaptive_main'))
    p.add_argument('--output',type=Path)
    p.add_argument('--replicates',type=int,default=None,help='Require exactly IDs 0..N-1 for each q; use 50 for main experiment.')
    p.add_argument('--q-values',type=float,nargs='+',help='Require these exact q values to be present.')
    p.add_argument('--threshold',type=float,default=.1)
    p.add_argument('--every',type=int,default=10,help='Interval for subgroup/percentile curves; overall metrics use all steps.')
    p.add_argument('--node-every',type=int,default=0,help='Extra interval for per-human CSV (0 = only checkpoints; 1 = every step, large).')
    args=p.parse_args()
    if not args.results.is_dir(): p.error(f'Results directory not found: {args.results}')
    if not 0<args.threshold<1 or args.every<1 or args.node_every<0 or (args.replicates is not None and args.replicates<1): p.error('Invalid threshold, interval or replicate count')
    analyse(args)
