"""Conditional positive-export diel modelling. Run python code/toolkit.py --help."""
import os, sys, json, argparse
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='2'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import diel_design as D
import model_math as C
from date_blocks import with_campaign,draw_indices,inner_splits
SPEC=dict(diel=4,annual=2,station=True,lam=200.,solar=False,season_dummies=False)
SOLVER_TOL=1e-6  # stable stopping threshold for the released workflow; checked against 1e-9 fits
Y='candidate_label_richness'
KEY=['site_id_std','date','hour']

def read_input_csv(path, role):
    """Read CSV exports using strict decoding and report which input needs repair."""
    path = Path(path).expanduser()
    label = f'{role} ({path.name})'
    try:
        with path.open('rb') as source:
            prefix = source.read(4096)
        if prefix.startswith((b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1', b'PK\x03\x04')):
            raise ValueError(f'{label} is a workbook or archive. Export the sheet as CSV UTF-8 (Comma delimited).')
        if prefix.startswith((b'\xff\xfe', b'\xfe\xff')):
            encodings = ('utf-16',)
        elif b'\x00' in prefix:
            raise ValueError(f'{label} contains binary data. Export a comma-delimited CSV UTF-8 file.')
        else:
            encodings = ('utf-8-sig', 'gb18030')
        for encoding in encodings:
            try:
                return pd.read_csv(path, dtype={'site_id_std': str}, encoding=encoding)
            except UnicodeDecodeError:
                continue
    except OSError as exc:
        raise ValueError(f'Cannot open {label}. Check the file path and access permissions.') from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f'Cannot parse {label}. Export a nonempty comma-delimited CSV with a header.') from exc
    raise ValueError(f'Cannot decode {label}. Save it as CSV UTF-8 (Comma delimited) and try again.')

def prepare_target_keys(targets):
    """Normalize target keys and reject duplicate keys before fitting."""
    missing = [key for key in KEY if key not in targets]
    if missing:
        raise ValueError('Target CSV is missing fields: ' + ', '.join(missing) + '. Use a comma-delimited CSV.')
    try:
        keys = prepare(targets[KEY])
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValueError(f'Invalid target CSV: {exc}') from exc
    if keys.duplicated(KEY).any():
        raise ValueError('Duplicate site-date-hour keys in target CSV.')
    return keys

def prepare_truth(train, targets, truth):
    """Check held-out observations against the target and training keys."""
    fields = [*KEY, Y]
    missing = [field for field in fields if field not in truth]
    if missing:
        raise ValueError('Held-out truth CSV is missing fields: ' + ', '.join(missing)
                         + '. Leave the truth field blank if you only want predictions.')
    qc = check(truth[fields])
    if qc['errors']:
        raise ValueError('Invalid held-out truth CSV: ' + '; '.join(qc['errors']))
    observed = prepare(truth[fields])[fields]
    target_keys = pd.MultiIndex.from_frame(targets[KEY])
    truth_keys = pd.MultiIndex.from_frame(observed[KEY])
    if len(target_keys) != len(truth_keys) or not target_keys.isin(truth_keys).all():
        raise ValueError('Held-out truth and target CSV must contain exactly the same site-date-hour keys.')
    if truth_keys.isin(pd.MultiIndex.from_frame(train[KEY])).any():
        raise ValueError('Held-out truth overlaps the analysis CSV. Remove these observations from training before evaluating.')
    return observed

def load_prediction_inputs(train, target_path, truth_path):
    if truth_path and not target_path:
        raise ValueError('Select the target CSV that matches the held-out truth, or clear the truth field to run without scoring.')
    if not target_path:
        return None, None
    targets = prepare_target_keys(read_input_csv(target_path, 'Target CSV'))
    truth = prepare_truth(train, targets, read_input_csv(truth_path, 'Held-out truth CSV')) if truth_path else None
    return targets, truth

def prepare(d):
    d=d.copy()
    if d.empty:raise ValueError('empty input')
    if d.site_id_std.isna().any() or d.site_id_std.astype(str).str.strip().eq('').any():raise ValueError('empty station identifier')
    d['date']=pd.to_datetime(d.date,errors='raise',format='mixed')
    if d.date.isna().any() or d.date.dt.tz is not None:raise ValueError('date must be a nonmissing local calendar date without timezone')
    if (d.date!=d.date.dt.normalize()).any(): raise ValueError('date must be local midnight; provide hour separately')
    d['site_id_std']=d.site_id_std.astype(str).str.strip()
    d['hour']=pd.to_numeric(d.hour,errors='raise')
    if not (d.hour.notna()&d.hour.between(0,23)&(d.hour%1==0)).all():raise ValueError('invalid hour')
    d['hour']=d.hour.astype(int)
    if Y in d:d[Y]=pd.to_numeric(d[Y],errors='raise')
    d['time_of_day']=d.hour+.5; d['day_of_year']=d.date.dt.dayofyear
    d['season']=d.date.dt.month.map({12:'winter',1:'winter',2:'winter',3:'spring',4:'spring',5:'spring',6:'summer',7:'summer',8:'summer',9:'autumn',10:'autumn',11:'autumn'})
    if 'sunrise_hour' in d: d['hfs_phase']=(d.time_of_day-d.sunrise_hour)%24
    d=d.drop(columns=['campaign'],errors='ignore')
    return with_campaign(d.sort_values(KEY).reset_index(drop=True))

def check(d):
    errors=[]; warnings=[]
    required=KEY+[Y]
    missing=sorted(set(required)-set(d.columns))
    if missing:return dict(errors=['missing columns: '+str(missing)],warnings=[],route='c')
    if d.empty:return dict(errors=['empty input'],warnings=[],route='c')
    h=pd.to_numeric(d.hour,errors='coerce'); y=pd.to_numeric(d[Y],errors='coerce')
    if not (h.notna() & h.between(0,23) & (h%1==0)).all():errors.append('hour must be integer 0..23')
    if not (y.notna() & (y>=1) & (y%1==0)).all():errors.append('positive-export response must be positive integer; do not fill unknown with zero')
    try:
        dates=pd.to_datetime(d.date,errors='coerce',format='mixed')
        if dates.isna().any() or dates.dt.tz is not None or (dates!=dates.dt.normalize()).any():errors.append('invalid/nonlocal date or date contains time')
        canonical=pd.DataFrame({'site':d.site_id_std.astype(str).str.strip(),'date':dates,'hour':h})
        if canonical.duplicated().any():errors.append('duplicate canonical station-date-hour')
    except (ValueError,AttributeError,TypeError):errors.append('invalid or mixed timezones in date')
    if d.site_id_std.isna().any() or d.site_id_std.astype(str).str.strip().eq('').any():errors.append('empty station identifier')
    for col,lo,hi in [('longitude',-180,180),('latitude',-90,90)]:
        if col not in d:warnings.append(col+' missing; solar-time validation unavailable');continue
        x=pd.to_numeric(d[col],errors='coerce');present=d[col].notna()
        if (~present).any():warnings.append(col+' partly missing; solar-time validation incomplete')
        if not x[present].between(lo,hi).all():errors.append('invalid '+col)
        if (x.groupby(d.site_id_std).nunique()>1).any():errors.append('inconsistent fixed-station '+col)
    if 'site_name_raw' not in d:warnings.append('station names absent; verify ID dictionary')
    elif (d.site_name_raw.fillna('').astype(str).str.strip().str.casefold().groupby(d.site_id_std).nunique()>1).any():warnings.append('multiple names for one station ID; verify dictionary')
    if 'effort_verified' not in d or not d.effort_verified.astype(str).str.lower().eq('true').all():warnings.append('effort not verified: no absent-hour zero filling or unconditional inference')
    support=d.groupby('site_id_std').agg(n=(Y,'size'),dates=('date','nunique'),hours=('hour','nunique')).reset_index()
    warnings.append('support thresholds are screening rules, not empirically universal cutoffs; route requires matched validation')
    return dict(errors=errors,warnings=warnings,route='c' if errors else 'pending_validation',support=support.to_dict('records'))

def fit(d,**kw):
    s={**SPEC,**{k:v for k,v in kw.items() if k!='alpha'}}
    means=D.diel_means(d,s['diel'],s['solar'])
    f=D.fit_spec(d,s,means=means,alpha=kw.get('alpha',1.),solver_tol=SOLVER_TOL)
    if not(f.get('ok') and f.get('converged')):raise RuntimeError('fit failed: '+str(f.get('reason','nonconvergence')))
    return dict(f=f,means=means,spec=s,sites=sorted(d.site_id_std.unique()),min_date=d.date.min(),max_date=d.date.max())

def predict(m,d):
    if not set(d.site_id_std)<=set(m['sites']):raise ValueError('unknown site: fixed intercept unavailable')
    s=m['spec']; X=D.build_design(d,diel_order=s['diel'],annual_order=s['annual'],station_phase=s['station'],solar=s['solar'],means=m['means'])
    X=X.reindex(columns=m['f']['columns'],fill_value=0)
    return np.exp(np.clip(np.asarray(X)@np.asarray(m['f']['params']),-30,30))

def curves(m,reference):
    grid=np.arange(0,24,.25)
    cr,eq=D.standardized_curve(m['f']['params'],m['f']['columns'],m['spec'],reference,m['means'],grid)
    return cr,eq

def scores(y,p):
    y=np.asarray(y);p=np.asarray(p)
    return dict(MAE=float(np.mean(abs(y-p))),RMSE=float(np.sqrt(np.mean((y-p)**2))),NB2_deviance=float(C.nb2_deviance(y,p,1)/len(y)))

def baselines(tr,te):
    te=te.reset_index(drop=True)
    out={}
    for name,cols,agg in [('mean',[], 'mean'),('site_mean',['site_id_std'],'mean'),('site_median',['site_id_std'],'median'),('site_hour',['site_id_std','hour'],'mean')]:
        if not cols:p=np.repeat(tr[Y].mean(),len(te))
        else:
            a=tr.groupby(cols)[Y].agg(agg).rename('p').reset_index()
            p=te[cols].merge(a,on=cols,how='left')['p'].fillna(te.site_id_std.map(tr.groupby('site_id_std')[Y].mean())).fillna(tr[Y].mean()).to_numpy()
        out[name]=p
    p=[]
    for r in te.itertuples():
        g=tr[tr.site_id_std.eq(r.site_id_std)].groupby('hour')[Y].mean()
        p.append(np.interp(r.hour,g.index,g.values,period=24) if len(g) else tr[Y].mean())
    out['cyclic_linear']=np.array(p)
    return out

def decide(support,validation=None,tolerance=.05,baseline='cyclic_linear',max_rmse=None):
    """Predeclared comparator; no test-set baseline selection and no absolute guarantee."""
    if not np.isfinite(tolerance) or tolerance<0 or (max_rmse is not None and (not np.isfinite(max_rmse) or max_rmse<=0)):raise ValueError('invalid decision tolerance')
    if support.get('errors'):return 'c', 'input_invalid'
    if validation is None:return 'pending_validation','do not infer suitability from missing fraction alone'
    if validation.empty or not {'method','RMSE'}<=set(validation):return 'pending_validation','missing validation results'
    if validation.method.duplicated().any():raise ValueError('aggregate validation by method first')
    if not {baseline,'joint'}<=set(validation.method):return 'pending_validation','predeclared comparator unavailable'
    base=validation[validation.method==baseline].iloc[0];joint=validation[validation.method=='joint'].iloc[0]
    if not np.isfinite([joint.RMSE,base.RMSE]).all():return 'c','nonfinite_validation'
    prefer_simple=base.RMSE<=joint.RMSE*(1+tolerance)
    chosen=base.RMSE if prefer_simple else joint.RMSE
    if max_rmse is not None and chosen>max_rmse:
        if joint.RMSE<=max_rmse:prefer_simple=False
        else:return 'c','both_methods_exceed_declared_absolute_error_limit'
    return ('a_candidate' if prefer_simple else 'b_candidate'),'relative comparison only; target support, matching missingness and absolute accuracy require separate assessment'

def complete(m,train,targets):
    """Never replace observations. Unsupported targets receive NA and an explicit c flag."""
    if not set(KEY)<=set(targets):raise ValueError('target keys missing')
    if targets[KEY].duplicated().any():raise ValueError('duplicate targets')
    h=pd.to_numeric(targets.hour,errors='coerce')
    if not (h.notna()&h.between(0,23)&(h%1==0)).all():raise ValueError('invalid target hour')
    q=prepare(targets);q['conditional_prediction']=np.nan;q['route']='c';q['reason']=''
    if q[KEY].duplicated().any():raise ValueError('duplicate canonical targets')
    q['observation_status']='unknown_not_zero';q['is_model_estimate']=False
    for i,r in q.iterrows():
        same=train[train.site_id_std==r.site_id_std]
        if ((same.date==r.date)&(same.hour==r.hour)).any():
            q.loc[i,'route']='observed';q.loc[i,'reason']='already_observed_not_imputed';q.loc[i,'observation_status']='observed_positive';continue
        if same.empty:reason='unknown_site'
        elif not m['min_date']<=r.date<=m['max_date']:reason='outside_training_dates'
        elif not same.date.min()<=r.date<=same.date.max():reason='outside_site_training_dates'
        elif not (train.hour==r.hour).any():reason='hour_unsupported_at_all_sites'
        elif r.season not in set(same.season):reason='site_season_unsupported'
        elif same.date.nunique()<3:reason='fewer_than_3_site_dates_screening_rule'
        else:reason=''
        q.loc[i,'reason']=reason or 'conditional_only_requires_matched_validation'
        if not reason:
            q.loc[i,'conditional_prediction']=predict(m,q.loc[[i]])[0];q.loc[i,'route']='pending_validation';q.loc[i,'is_model_estimate']=True
    return q

def score_completion(train, completion, truth):
    """Compare methods on identical, supported targets with held-out observations."""
    observed = prepare_truth(train, completion, truth)
    paired = completion.merge(observed, on=KEY, how='left', validate='one_to_one')
    supported = np.isfinite(paired.conditional_prediction)
    scored = paired.loc[supported].reset_index(drop=True)
    if scored.empty:
        raise ValueError('No supported held-out target is available for scoring.')
    predictions = baselines(train, scored)
    predictions['joint'] = scored.conditional_prediction.to_numpy()
    rows = []
    for method, pred in predictions.items():
        rows.append(dict(method=method, n_scored=len(scored), n_requested=len(paired),
                         bias=float(np.mean(pred - scored[Y])), **scores(scored[Y], pred)))
        paired.loc[supported, f'prediction_{method}'] = pred
    return paired, pd.DataFrame(rows)

def main(argv=None):
    ap=argparse.ArgumentParser();ap.add_argument('input');ap.add_argument('--output',required=True);ap.add_argument('--bootstrap',type=int,default=100);ap.add_argument('--targets');ap.add_argument('--baseline',choices=['mean','site_mean','site_median','site_hour','cyclic_linear'],default='cyclic_linear');ap.add_argument('--tolerance',type=float,default=.05);ap.add_argument('--max-rmse',type=float)
    ap.add_argument('--validation', choices=['blocked', 'none'], default='blocked')
    ap.add_argument('--target-truth', help='Held-out observed responses for the target keys')
    a=ap.parse_args(argv);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if a.bootstrap<0:ap.error('--bootstrap must be nonnegative')
    if a.target_truth and (not a.targets or a.validation != 'none'):
        ap.error('--target-truth requires --targets and --validation none')
    d=read_input_csv(a.input, 'Analysis CSV');qc=check(d)
    if qc['errors']:raise ValueError(qc['errors'])
    d=prepare(d)
    keys, truth = load_prediction_inputs(d, a.targets, a.target_truth)
    for stale in ['reference_bootstrap.csv','bootstrap_status.json','completion.csv','conditional_curves.csv','blocked_validation.csv','decision.json','curves.png','target_validation.csv','target_validation_predictions.csv']:(out/stale).unlink(missing_ok=True)
    (out/'quality.json').write_text(json.dumps(qc,ensure_ascii=False,indent=2),encoding='utf-8')
    m = fit(d)
    cr, eq = curves(m, d)
    cr.to_csv(out/'conditional_curves.csv', index=False)
    eq.rename('pred').to_csv(out/'overall_conditional_curve.csv')
    if keys is not None:
        prediction = complete(m, d, keys)
        prediction.to_csv(out/'completion.csv', index=False)
        if truth is not None:
            paired, metrics = score_completion(d, prediction, truth)
            paired.to_csv(out/'target_validation_predictions.csv', index=False)
            metrics.to_csv(out/'target_validation.csv', index=False)
    if a.validation == 'blocked':
        rows=[]
        for fold,(tr,te) in enumerate(inner_splits(d,3,2)):
            train,test=d.iloc[tr],d.iloc[te];pp=baselines(train,test);pp['joint']=predict(fit(train),test)
            for name,p in pp.items():
                rows.append(dict(fold=fold,method=name,n=len(te),bias=float(np.mean(p-test[Y])),**scores(test[Y],p)))
        v=pd.DataFrame(rows,columns=['fold','method','n','MAE','RMSE','NB2_deviance','bias']);v.to_csv(out/'blocked_validation.csv',index=False)
        route=decide(qc,v.groupby('method',as_index=False)[['RMSE']].mean(),a.tolerance,a.baseline,a.max_rmse) if len(v) else ('pending_validation','no valid date-block split')
        (out/'decision.json').write_text(json.dumps(dict(route=route[0],reason=route[1],baseline=a.baseline,tolerance=a.tolerance,max_rmse=a.max_rmse),indent=2))
    rng=np.random.default_rng(20261106);draw=[];fail=[]
    for b in range(a.bootstrap):
        try:
            db=d.iloc[draw_indices(d,rng,3)].reset_index(drop=True);mb=fit(db);cb,eb=curves(mb,d);draw.append(eb.to_numpy())
        except Exception as e:fail.append(dict(iter=b,error=str(e)))
    if draw:
        q=np.percentile(draw,[2.5,97.5],axis=0);pd.DataFrame({'hour':eq.index,'mean':eq.values,'low':q[0],'high':q[1]}).to_csv(out/'reference_bootstrap.csv',index=False)
    (out/'bootstrap_status.json').write_text(json.dumps(dict(requested=a.bootstrap,success=len(draw),failures=fail),indent=2))
    if a.bootstrap and len(draw)<max(2,int(np.ceil(.9*a.bootstrap))):
        (out/'reference_bootstrap.csv').unlink(missing_ok=True)
        raise RuntimeError('insufficient successful bootstrap fits; interval withheld')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    for s,g in cr.groupby('site_id_std'):ax.plot(g.t,g.pred,label=s)
    ax.plot(eq.index, eq.values, color='black', linewidth=2, label='Overall')
    ax.set(xlabel='Local hour',ylabel='Conditional mean label count');ax.legend(ncol=3);fig.tight_layout();fig.savefig(out/'curves.png',dpi=180)
    plt.close(fig)
if __name__=='__main__':main()
