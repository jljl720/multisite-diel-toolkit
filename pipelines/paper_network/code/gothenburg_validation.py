"""Fixed-test validation for the paper example and compatible user data."""
import hashlib
import json
from pathlib import Path

import toolkit as T
from toolkit import Y, np, pd

PAPER_SHA256 = 'f255f67315a67bfbba0f69024639e8ba0f3f512aad4ee184de155d2a78b7d9d6'
NETWORK_LEVELS = (0, .5, .9, .95)
CALIBRATION_LEVELS = (1, 3, 7, 14, -1)
PATTERNS = ('all_hours', 'no_dawn')
METHODS = ('joint', 'cyclic_linear', 'site_mean', 'site_median')
REPEATS = 3
SEED = 2026110700
OUTPUT_DIRS = {True: 'paper_gothenburg', False: 'application_pathways'}


def make_report(summary, coverage, paper, test_n, site_n, reference_n):
    title = 'Paper Gothenburg' if paper else 'User data'
    lines = [
        f'{title}: network random thinning and new-site calibration',
        f'Fixed test set: {test_n:,} observed rows across {site_n} sites.',
        f'New-site validation: {reference_n} reference site(s) per target, {REPEATS} repeats.',
        'RMSE is averaged across paired site tasks within each condition.',
        'Coverage shows scored / planned site tasks. NA indicates no paired scores.',
    ]
    for path, pattern, heading, levels in (
        ('network', 'random', '1. Existing network: random training-row removal', NETWORK_LEVELS),
        ('new_site', 'all_hours', '2a. New site: local calibration, all observed hours', CALIBRATION_LEVELS),
        ('new_site', 'no_dawn', '2b. New site: local calibration with 04:00–07:59 excluded', CALIBRATION_LEVELS),
    ):
        lines.extend(['', heading, f'{"Condition":<12}{"Joint":>10}{"Cyclic":>10}{"Site mean":>12}{"Median":>10}{"Scored":>11}'])
        for level in levels:
            label = f'{level:.0%}' if path == 'network' else ('ALL' if level == -1 else f'{level} day(s)')
            keep = (summary.path == path) & (summary.pattern == pattern) & (summary.level == level)
            rmse = summary.loc[keep].set_index('method').RMSE
            c = coverage.loc[(coverage.path == path) & (coverage.pattern == pattern) & (coverage.level == level)].iloc[0]
            values = [(f'{rmse[m]:.4f}' if np.isfinite(rmse[m]) else 'NA') for m in METHODS]
            lines.append(f'{label:<12}{values[0]:>10}{values[1]:>10}{values[2]:>12}{values[3]:>10}{f"{c.scored}/{c.planned}":>11}')
    lines.extend([
        '',
        'ALL uses every available local training date. Test dates always stay held out.',
        'Cyclic = periodic linear interpolation. Median = site median.',
        'See results/acoustic_summary.csv for MAE and bias, results/coverage.csv for coverage,',
        'and audit/acoustic_splits.csv.gz for the actual dates and support by task.',
    ])
    return '\n'.join(lines)


def run(input_csv, output, *, paper=True):
    input_csv = Path(input_csv)
    with input_csv.open('rb') as source:
        input_hash = hashlib.file_digest(source, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(source.read()).hexdigest()
    if paper and input_hash != PAPER_SHA256:
        raise ValueError('The paper example needs the bundled 3,136-row acoustic_hour_subset.csv. Select Validate application pathways (own CSV) for a different dataset.')
    raw = T.read_input_csv(input_csv, 'Analysis CSV')
    quality = T.check(raw)
    if quality['errors']:
        raise ValueError('Input check failed: ' + '; '.join(quality['errors']))
    q = T.prepare(raw)
    q['rid'] = np.arange(len(q))
    sites = sorted(q.site_id_std.unique())
    if len(sites) < 2:
        raise ValueError('Pathway validation requires at least two sites. Fit and predict targets is available for individual sites.')
    days = q[['site_id_std', 'date']].drop_duplicates().sort_values(['site_id_std', 'date'])
    short = days.groupby('site_id_std').size()
    short = short[short < 3]
    if not short.empty:
        raise ValueError('At least three recorded dates per site are required for this split. Sites below this minimum: ' + ', '.join(short.index))
    days['test'] = days.groupby('site_id_std').cumcount() % 5 == 2
    q = q.merge(days, on=['site_id_std', 'date'], validate='many_to_one')
    pool, test = q[~q.test], q[q.test]
    reference_n = min(7, len(sites) - 1)
    folder = Path(output)/OUTPUT_DIRS[paper]
    for sub in ['data', 'results', 'audit']:
        (folder/sub).mkdir(parents=True, exist_ok=True)
    rows, ledger, status, predictions = [], [], [], []

    def evaluate(train, targets, path, level, repeat, pattern, support_error=''):
        train_ids = set(train.rid)
        if not train_ids.isdisjoint(targets.rid):
            raise RuntimeError('Training and test record IDs overlap.')
        model, fit_status = None, support_error or 'ok'
        if not support_error:
            try:
                model = T.fit(train)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                fit_status = str(exc)
        status.append(dict(path=path, level=level, rep=repeat, pattern=pattern, status=fit_status))
        for site, target in targets.groupby('site_id_std'):
            meta = dict(path=path, level=level, rep=repeat, pattern=pattern, site=site)
            local = train[train.site_id_std == site]
            task_predictions = {}
            if model is not None and not local.empty:
                task_predictions = T.baselines(train, target)
                task_predictions['joint'] = T.predict(model, target)
            paired = all(m in task_predictions and np.isfinite(task_predictions[m]).all() for m in METHODS)
            reason = 'ok' if paired else fit_status if fit_status != 'ok' else 'no_local_calibration_rows' if local.empty else 'nonfinite_prediction'
            ledger.append(dict(
                **meta, scored=paired, reason=reason,
                train_ids=';'.join(map(str, train.rid)), test_ids=';'.join(map(str, target.rid)),
                reference_sites=';'.join(sorted(set(train.site_id_std) - {site})),
                local_n=len(local), local_dates=local.date.nunique(), local_hours=local.hour.nunique(),
                unsupported_hours=len(set(target.hour) - set(train.hour)),
            ))
            for method in METHODS:
                pred = task_predictions[method] if paired else np.full(len(target), np.nan)
                errors = T.scores(target[Y], pred) if paired else dict(RMSE=np.nan, MAE=np.nan, NB2_deviance=np.nan)
                rows.append(dict(**meta, method=method, n=len(target), available=paired,
                                 **errors, bias=float(np.mean(pred-target[Y]))))
                predictions.extend(dict(**meta, method=method, rid=int(rid), y=float(y), prediction=float(v))
                                   for rid,y,v in zip(target.rid, target[Y], pred))

    for repeat in range(REPEATS):
        random_rank = np.random.default_rng(SEED+repeat).random(len(pool))
        for level in NETWORK_LEVELS:
            evaluate(pool[random_rank >= level], test, 'network', level, repeat, 'random')

    for i, site in enumerate(sites):
        local_pool, target = pool[pool.site_id_std == site], test[test.site_id_std == site]
        # Reference selection is fixed before fitting and independent of test outcomes.
        references = [other for other in sites if other != site][:reference_n]
        donor = q[q.site_id_std.isin(references)]
        for repeat in range(REPEATS):
            dates = np.random.default_rng(SEED+i*10+repeat).permutation(sorted(local_pool.date.unique()))
            for level in CALIBRATION_LEVELS:
                chosen = dates if level == -1 else dates[:level]
                local = local_pool[local_pool.date.isin(chosen)]
                for pattern in PATTERNS:
                    calibration = local if pattern == 'all_hours' else local[~local.hour.between(4,7)]
                    error = 'insufficient_training_dates_for_budget' if not paper and level != -1 and len(dates) < level else ''
                    evaluate(pd.concat([donor, calibration]), target, 'new_site', level, repeat, pattern, error)

    task = pd.DataFrame(rows)
    keys = ['path', 'pattern', 'level']
    summary = task.groupby(keys+['method'])[['RMSE','MAE','bias','available']].mean().reset_index()
    split = pd.DataFrame(ledger)
    coverage = split.groupby(keys).scored.agg(scored='sum', planned='size').reset_index()
    summary.to_csv(folder/'results/acoustic_summary.csv', index=False)
    coverage.to_csv(folder/'results/coverage.csv', index=False)
    task.to_csv(folder/'results/acoustic_metrics.csv', index=False)
    pd.DataFrame(predictions).to_csv(folder/'results/acoustic_predictions.csv.gz', index=False)
    split.to_csv(folder/'audit/acoustic_splits.csv.gz', index=False)
    pd.DataFrame(status).to_csv(folder/'audit/acoustic_fits.csv', index=False)
    q[['rid', *T.KEY, 'test']].to_csv(folder/'data/row_keys.csv', index=False)
    metadata = dict(
        input_sha256=input_hash, paper=paper, rows=len(q), test_records=len(test), sites=sites,
        references_per_target=reference_n, test_unit='every fifth recorded date per site, starting at the third',
        reference_selection='first up to seven other site IDs in sorted order', repeats=REPEATS, seed_base=SEED,
        network_removal=list(NETWORK_LEVELS), calibration_dates=['ALL' if b == -1 else b for b in CALIBRATION_LEVELS],
        calibration_patterns=list(PATTERNS), model=T.SPEC, input_quality=quality,
    )
    (folder/'audit/protocol.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    report = make_report(summary, coverage, paper, len(test), len(sites), reference_n)
    (folder/'report.txt').write_text(report, encoding='utf-8')
    return report


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Validate both application pathways.')
    parser.add_argument('input')
    parser.add_argument('--output', required=True)
    parser.add_argument('--protocol', choices=('gothenburg', 'own'), default='own')
    args = parser.parse_args()
    print(run(args.input, args.output, paper=args.protocol == 'gothenburg'))
