"""Audit domestic futures coverage and build a separate TRAIN/VAL replacement panel."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'data/train_val'
HORIZONS = (1, 5, 10, 20)
REPLACEMENTS = {'LU': 'RU', 'SC': 'TA', 'PG': 'L', 'SN': 'P'}
EXCLUDED = {
    'AU': 'Unresolved vendor date evidence in Research23',
    'AG': 'Unresolved vendor date evidence in Research23',
    'WH': 'Legacy symbol mapping review required in source registry',
}
PROTOCOL = 'CHINA_RESEARCH23_FUTURES_COVERAGE_V1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def array(name):
    return np.load(FROZEN / f'{name}.npy', mmap_mode='r', allow_pickle=False)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def date_presence(path, dates):
    """Read the ISO date prefix only, including for the later coverage interval."""
    with gzip.open(path, 'rt', encoding='utf-8-sig') as handle:
        if next(handle).partition(',')[0] != 'date':
            raise ValueError(f'Expected date-first source: {path}')
        observed = {line.partition(',')[0].strip('"') for line in handle}
    return np.isin(dates, sorted(observed))


def label_mask(quotes, splits):
    """All h+1 quotes valid, including both endpoints, in the same split."""
    mask = np.zeros((*quotes.shape, len(HORIZONS)), dtype=bool)
    for h_index, horizon in enumerate(HORIZONS):
        windows = np.lib.stride_tricks.sliding_window_view(quotes, horizon + 1, axis=0)
        mask[:-horizon, :, h_index] = windows.all(-1) & (splits[:-horizon] == splits[horizon:])[:, None]
    return mask


def make_labels(prices, mask):
    labels = np.zeros(mask.shape, dtype=np.float32)
    for h_index, horizon in enumerate(HORIZONS):
        origin, commodity = np.where(mask[:, :, h_index])
        labels[origin, commodity, h_index] = prices[origin + horizon, commodity] / prices[origin, commodity] - 1
    if not np.isfinite(labels).all():
        raise ValueError('Nonfinite label')
    return labels


def coverage(dates, splits, quotes, mask):
    rows = []
    for split in ('TRAIN', 'VAL'):
        selected = splits == split
        present, labels = quotes[selected], mask[selected]
        report = dict(split=split, reference_sessions=len(present),
                      full_quote_dates=int(present.all(1).sum()),
                      any_quote_dates=int(present.any(1).sum()),
                      no_quote_dates=dates[selected][~present.any(1)].tolist(),
                      supervised_origins=int(labels.any(axis=(1, 2)).sum()))
        report['valid_labels'] = dict(zip(HORIZONS, labels.sum((0, 1)).tolist()))
        report['all_targets_valid_origins'] = dict(zip(HORIZONS, labels.all(1).sum(0).tolist()))
        rows.append(report)
    return rows


def collect(triweave, dates, splits, late_dates, original_ids, original_mask, quarantine):
    from triweave import after_close as ac
    from triweave.universe import sha256_file

    definitions = pd.read_csv(triweave / 'configs/futures_universe_38_plus4.csv', keep_default_na=False)
    sources = read(triweave / 'experiments/phase_d_continuous/provenance.json')['source_files']
    sources = {row['parameters']['symbol'][:-1]: row for row in sources
               if row['source_id'] == 'sina_continuous_exploratory_v1'}
    assert set(sources) == set(definitions.loc[definitions.role != 'bond_future', 'variety'])
    rows, frames, masks, late_presence = [], {}, {}, {}
    for row in definitions.loc[definitions.role != 'bond_future'].itertuples():
        code = row.variety
        src = sources[code]
        path = triweave / src['standardized_file']
        if sha256_file(path) != src['standardized_sha256']:
            raise ValueError(f'Standardized snapshot changed: {code}')
        frame = ac.safe_csv(path).sort_values('date', kind='stable').reset_index(drop=True)
        if not frame.asset_id.eq('FUT_' + code).all():
            raise ValueError(f'Wrong source identity for {code}')
        _, valid = ac.quote_quality(frame, ac.KINDS[3])
        dates_allowed = frame.loc[valid, 'date']
        observed = np.isin(dates, frame.date)
        accepted = np.isin(dates, dates_allowed)
        for rule in quarantine:
            if rule['asset_id'] == 'FUT_' + code:
                accepted[dates == rule['date']] = False
        if code in original_ids:
            np.testing.assert_array_equal(accepted, original_mask[:, original_ids.index(code)])
        late_present = date_presence(path, late_dates)
        late_presence[code] = late_present
        frames[code], masks[code] = frame, accepted
        report = dict(variety=code, exchange=row.exchange, name_en=row.name_en,
                      currently_used=code in original_ids, vendor_symbol=row.vendor_symbol,
                      first_valid=dates[accepted][0] if accepted.any() else '',
                      last_valid=dates[accepted][-1] if accepted.any() else '',
                      later_dates_present=int(late_present.sum()), later_reference_dates=len(late_dates),
                      exclusion=EXCLUDED.get(code, ''))
        m = label_mask(accepted[:, None], splits)
        for split in ('TRAIN', 'VAL'):
            s = splits == split
            valid_indices = np.flatnonzero(accepted[s])
            report[f'{split}_valid_quotes'] = int(accepted[s].sum())
            report[f'{split}_quote_coverage'] = float(accepted[s].mean())
            report[f'{split}_leading_missing'] = int(valid_indices[0]) if len(valid_indices) else int(s.sum())
            report[f'{split}_absent_rows'] = int((~observed[s]).sum())
            report[f'{split}_present_but_invalid'] = int((observed[s] & ~accepted[s]).sum())
            for k, horizon in enumerate(HORIZONS):
                report[f'{split}_{horizon}d_labels'] = int(m[s, 0, k].sum())
        rows.append(report)
    return rows, frames, masks, late_presence, sources


def verify_replacement_sources(triweave, frames, sources):
    from triweave import after_close as ac
    from triweave.assets import ALL_FUTURES
    from triweave.normalize import normalize_continuous
    from triweave.research23 import raw_csv
    from triweave.sourceqa_investigate import FIELDS
    from triweave.universe import sha256_file

    codes = set(REPLACEMENTS.values())
    specs = {spec.variety: spec for spec in ALL_FUTURES}
    timing = pd.read_csv(triweave / 'experiments/phase_e_sourceqa/all_exact_vendor_official_fingerprints.csv')
    anomalies = pd.read_csv(triweave / 'experiments/phase_d_continuous/continuous_price_anomalies.csv')
    records = {}
    for code in sorted(codes):
        src = sources[code]
        for key in ('manifest', 'raw_file', 'standardized_file'):
            if sha256_file(triweave / src[key]) != src[key.removesuffix('_file') + '_sha256']:
                raise ValueError(f'{code} {key} digest mismatch')
        raw = raw_csv(triweave / src['raw_file'])
        replay = normalize_continuous(raw, specs[code], ac.SPLITS['TRAIN'][0], ac.END)
        frame = frames[code]
        np.testing.assert_array_equal(frame[['asset_id', 'date']], replay[['asset_id', 'date']])
        for field in FIELDS:
            left, right = [pd.to_numeric(f[field], errors='coerce').to_numpy(float) for f in (frame, replay)]
            equal = (left == right) | (np.isnan(left) & np.isnan(right))
            close = np.isfinite(left) & np.isfinite(right) & (np.abs(left - right) <= 2 * np.spacing(np.maximum(np.abs(left), np.abs(right))))
            if not (equal | close).all():
                raise ValueError(f'{code} {field} differs from the archived raw replay')
        verified = timing.loc[timing.variety.eq(code)]
        if verified.reference_session_difference.gt(0).any():
            raise ValueError(f'{code} has unresolved forward fingerprint evidence')
        warnings = anomalies.loc[anomalies.asset_id.eq('FUT_' + code) & anomalies.date.le(ac.END)]
        warnings = [dict(date=row.date, flagged_adjacent_change=float(row.candidate_adjacent_price_change),
                         archived_same_date_contracts=sorted(verified.loc[
                             verified.date_vendor.eq(row.date) & verified.reference_session_difference.eq(0),
                             'contract'].unique())) for row in warnings.itertuples()]
        records[code] = dict(source=src, raw_replay_rows=len(replay), same_date_fingerprint_dates=int(
            verified.loc[verified.reference_session_difference.eq(0), 'date_vendor'].nunique()),
            forward_matches_in_archive=0, large_move_flags=warnings)
    return records


def build_panel(out, dates, calendar, splits, assets, targets, protocol, frames, masks, sources, old_quote):
    from triweave import after_close as ac
    from triweave.universe import sha256_file
    from cmgm_c4.data.panel import MarketPanel

    old_labels_mask = label_mask(old_quote, splits)
    old_prices = array('aligned_values')[:, -len(targets):]
    old_labels = make_labels(old_prices, old_labels_mask)
    for split in ('train', 'val'):
        origins = np.flatnonzero((splits == split.upper()) & old_labels_mask.any(axis=(1, 2)))
        np.testing.assert_array_equal(origins, array(f'{split}_origin_indices'))
        np.testing.assert_array_equal(old_labels_mask[origins].transpose(0, 2, 1), array(f'{split}_label_valid_mask'))
        np.testing.assert_array_equal(old_labels[origins].transpose(0, 2, 1), array(f'{split}_targets'))

    target_ids = [item['variety'] for item in targets]
    future_offset = len(assets) - len(targets)
    old_assets = list(assets)
    replaced_positions = [future_offset + i for i, code in enumerate(target_ids) if code in REPLACEMENTS]
    replacement_codes = [REPLACEMENTS[code] for code in target_ids if code in REPLACEMENTS]
    full_sources = read(FROZEN / 'source_manifest.json')
    new_frames = {}
    for position, code in zip(replaced_positions, replacement_codes):
        frame = frames[code].assign(__source=len(full_sources))
        full_sources.append(sources[code])
        member = dict(assets[position], asset_id='FUT_' + code)
        assets[position] = member
        i = position - future_offset
        targets[i] = dict(order=i, asset_id=member['asset_id'], variety=code, exchange=str(frame.exchange.iloc[0]),
                          name_en=next(item.name_en for item in ac_futures() if item.variety == code),
                          role='input_and_target', vendor_symbol=code + '0', source_id=sources[code]['source_id'])
        new_frames[member['asset_id']] = frame
    new_assets = [assets[j] for j in replaced_positions]
    new, _ = ac.align_sources(new_frames, new_assets, calendar, protocol)
    np.testing.assert_array_equal(new['dates'], dates)
    np.testing.assert_array_equal(new['valid'], np.column_stack([masks[c] for c in replacement_codes]))
    assert (new['age_days'][new['valid']] == 0).all()
    assert (new['available_at'][new['valid']] <= np.broadcast_to(new['decision_time'][:, None], new['valid'].shape)[new['valid']]).all()

    # The shared feature builder requires the bond term-spread inputs. Supply the
    # frozen bond block, then take only its newly computed futures columns.
    bond_indices = [i for i, asset in enumerate(assets) if asset['market'] == 'bond']
    bond_fields = {'value': 'aligned_values', 'valid': 'input_valid_mask',
                   'age_days': 'age_days', 'observation_day': 'observation_day'}
    feature_input = {}
    for field in ('value', 'valid', 'age_days', 'observation_day', 'volume', 'open_interest', 'amount', 'turnover', 'high', 'low'):
        values = array(bond_fields[field])[:, bond_indices] if field in bond_fields else np.full((len(dates), len(bond_indices)), np.nan)
        feature_input[field] = np.concatenate((values, new[field]), axis=1)
    raw, valid, app = ac.feature_panel(feature_input, [assets[i] for i in bond_indices] + new_assets)
    new_count = len(replacement_codes)
    raw_all, valid_all = array('unscaled_features').copy(), array('unscaled_feature_valid_mask').copy()
    app_all = array('feature_applicable_mask').copy()
    raw_all[:, replaced_positions] = raw[:, -new_count:]
    valid_all[:, replaced_positions] = valid[:, -new_count:]
    app_all[replaced_positions] = app[-new_count:]
    params = ac.fit_scaler(raw_all, valid_all, dates, assets, protocol)
    features, feature_mask = ac.transform(raw_all, valid_all, assets, params)
    np.testing.assert_array_equal(features[:, :future_offset], array('features')[:, :future_offset])
    np.testing.assert_array_equal(feature_mask[:, :future_offset], array('feature_valid_mask')[:, :future_offset])
    np.testing.assert_array_equal(features[~feature_mask], 0)

    full_quotes = array('input_valid_mask').copy()
    full_quotes[:, replaced_positions] = new['valid']
    quotes = full_quotes[:, future_offset:]
    prices = old_prices.copy()
    prices[:, np.array(replaced_positions) - future_offset] = np.where(new['valid'], new['value'], 0.)
    mask = label_mask(quotes, splits)
    labels = make_labels(prices, mask)
    retained = [i for i, code in enumerate(target_ids) if code not in REPLACEMENTS]
    np.testing.assert_array_equal(mask[:, retained], old_labels_mask[:, retained])
    np.testing.assert_array_equal(labels[:, retained], old_labels[:, retained])

    panel = out / 'panel'
    panel.mkdir()
    for name, value in dict(reference_dates=dates, split=splits, features=features, input_valid_mask=full_quotes,
                            feature_valid_mask=feature_mask, feature_applicable_mask=app_all,
                            labels=labels, label_valid_mask=mask, futures_close=prices).items():
        np.save(panel / f'{name}.npy', value, allow_pickle=False)
    # Preserve per-observation lineage for new columns and inherited columns.
    for field in ('observation_day', 'available_at', 'source_index', 'age_days', 'new_observation', 'trading_status'):
        values = array(field).copy()
        values[:, replaced_positions] = new[field]
        np.save(panel / f'{field}.npy', values, allow_pickle=False)
    accepted = array('source_observation_acceptance_mask').copy()
    accepted[:, replaced_positions] = True
    np.save(panel / 'source_observation_acceptance_mask.npy', accepted, allow_pickle=False)
    panel_assets = [dict(asset, market='commodity') if asset['market'] == 'future' else asset for asset in assets]
    ac.write_json(panel / 'asset_manifest.json', panel_assets)
    ac.write_json(panel / 'target_manifest.json', dict(protocol_id=PROTOCOL, target_ids=[a['asset_id'] for a in targets],
                  horizons=list(HORIZONS), label_type='decimal_return', targets=targets))
    ac.write_json(panel / 'protocol.json', dict(protocol, protocol_id=PROTOCOL, target_order=[t['variety'] for t in targets],
                  target_replacements=REPLACEMENTS, executed_splits=['TRAIN', 'VAL'],
                  source_replay='Frozen Research23 retained columns plus raw-replayed replacements'))
    ac.write_json(panel / 'scaler_params.json', params)
    ac.write_json(panel / 'source_manifest.json', full_sources)
    ac.write_json(panel / 'source_quarantine_manifest.json', [rule for rule in read(FROZEN / 'source_quarantine_manifest.json')
                  if rule['asset_id'] in {a['asset_id'] for a in assets}])
    (panel / 'feature_registry.json').write_bytes((FROZEN / 'feature_registry.json').read_bytes())
    shape = dict(nodes=len(assets), stocks=263, bonds=len(bond_indices), targets=len(targets), features=features.shape[-1])
    before = coverage(dates, splits, old_quote, old_labels_mask)
    after = coverage(dates, splits, quotes, mask)
    ac.write_json(panel / 'coverage.json', dict(protocol_id=PROTOCOL, st_shape=shape, feature_shape=list(features.shape),
                  full_target_coverage=True, split_summary=after, numerical_test_rows=0))
    loaded = MarketPanel(panel)
    for split, summary in zip(('train', 'val'), after):
        for neutral in (False, True):
            ds = loaded.dataset(split, neutral=neutral)
            assert len(ds) == summary['supervised_origins']
            for sample in (ds[0], ds[-1]):
                assert sample['X'].shape == (20, len(targets) + 4 if neutral else len(assets), features.shape[-1])
                assert sample['Y'].shape == (4, len(targets))
    assert len(loaded.indices['test']) == 0
    write_csv(out / 'target_slots.csv', [dict(target_index=i, old=old['asset_id'], new=n['asset_id'])
              for i, (old, n) in enumerate(zip(old_assets[future_offset:], assets[future_offset:]))])
    audit = dict(status='PASS', shape=shape, reference_calendar_unchanged=True,
                 original_labels_and_masks_reproduced=True, retained_labels_and_masks_exact=True,
                 stock_bond_features_bitwise_identical=True, train_only_scaler=True,
                 model_input_loaders_verified=['C4', 'Deep V3'], numeric_test_rows=0,
                 training_audit=loaded.training_audit(), old=before, replacement=after,
                 panel_sha256={f.name: sha256_file(f) for f in sorted(panel.iterdir())})
    return audit


def ac_futures():
    from triweave.assets import ALL_FUTURES
    return ALL_FUTURES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--triweave', type=Path, default=ROOT.parent / 'TriWeave')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    triweave, destination = args.triweave.resolve(), args.output.resolve()
    if destination.exists():
        parser.error(f'Output already exists: {destination}')
    sys.path[:0] = [str(ROOT / 'src'), str(triweave / 'src')]
    from triweave import after_close as ac
    from triweave.universe import sha256_file

    protocol = read(FROZEN / 'protocol.json')
    assets = read(FROZEN / 'asset_manifest.json')
    targets = read(FROZEN / 'target_manifest.json')['targets']
    count = len(targets)
    old = [t['variety'] for t in targets]
    assert [a['asset_id'] for a in assets[-count:]] == [t['asset_id'] for t in targets]
    manifest = read(FROZEN / 'dataset_manifest.json')
    for file, entry in manifest['files'].items():
        if sha256_file(FROZEN / file) != entry['sha256']:
            raise ValueError(f'Base panel fingerprint changed: {file}')
    dates = array('reference_dates').astype('U10')
    splits = np.where(dates <= protocol['splits']['TRAIN'][1], 'TRAIN', 'VAL')
    calendar_path = triweave / 'data/manifests/baseline15y/reference_trading_calendar.csv'
    calendar = pd.read_csv(calendar_path, dtype=str).date.tolist()
    np.testing.assert_array_equal(dates, [d for d in calendar if protocol['splits']['TRAIN'][0] <= d <= ac.END])
    late_start, late_end = protocol['splits']['TEST']
    late = np.array([d for d in calendar if late_start <= d <= late_end])
    old_quote = array('input_valid_mask')[:, -count:]
    rules = read(FROZEN / 'source_quarantine_manifest.json')
    rows, frames, masks, presence, sources = collect(triweave, dates, splits, late, old, old_quote, rules)
    ranked = sorted(rows, key=lambda r: (-r['TRAIN_5d_labels'], r['variety']))
    eligible = [r for r in ranked if not r['currently_used'] and not r['exclusion']
                and r['TRAIN_leading_missing'] <= 4 and r['TRAIN_quote_coverage'] >= .99]
    weakest = sorted((r for r in rows if r['currently_used']), key=lambda r: (r['TRAIN_5d_labels'], r['variety']))
    if {r['variety'] for r in weakest[:4]} != set(REPLACEMENTS) or {r['variety'] for r in eligible[:4]} != set(REPLACEMENTS.values()):
        raise ValueError('The recorded replacement plan no longer matches the frozen source ranking')
    print('TRAIN coverage shortlist', [(r['variety'], r['TRAIN_5d_labels']) for r in eligible], flush=True)
    sources_audit = verify_replacement_sources(triweave, frames, sources)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.build-futures-', dir=destination.parent) as temporary:
        out = Path(temporary) / 'delivery'
        out.mkdir()
        write_csv(out / 'futures_coverage.csv', ranked)
        mapping = {r['variety']: r for r in rows}
        write_csv(out / 'replacement_plan.csv', [dict(old=old_code, new=new_code,
                  old_train_5d=mapping[old_code]['TRAIN_5d_labels'], new_train_5d=mapping[new_code]['TRAIN_5d_labels'],
                  old_val_5d=mapping[old_code]['VAL_5d_labels'], new_val_5d=mapping[new_code]['VAL_5d_labels'],
                  new_later_source_dates=mapping[new_code]['later_dates_present'], later_calendar_dates=len(late))
                  for old_code, new_code in REPLACEMENTS.items()])
        audit = build_panel(out, dates, calendar, splits, assets, targets, protocol, frames, masks, sources, old_quote)
        for key, codes in [('old', old), ('replacement', [REPLACEMENTS.get(code, code) for code in old])]:
            audit[f'{key}_later_date_presence_only'] = dict(calendar_dates=len(late), first_date=late[0], last_date=late[-1],
                full_quote_row_presence_dates=int(np.column_stack([presence[c] for c in codes]).all(1).sum()),
                source_rows_by_variety={c: int(presence[c].sum()) for c in codes})
        audit.update(replacements=REPLACEMENTS, replacement_source_quality=sources_audit,
                     selection='Four lowest TRAIN 5d label counts replaced with top TRAIN 5d eligible unused varieties',
                     eligibility='First valid quote within first five TRAIN sessions, >=99% valid TRAIN quotes, exclude unresolved source/identity review cases',
                     val_use='Coverage validation only', later_dates_use='Date prefixes only; no price validation or labels',
                     calendar_sha256=sha256_file(calendar_path), parent_dataset_manifest_sha256=sha256_file(FROZEN / 'dataset_manifest.json'),
                     code_sha256=sha256_file(Path(__file__)), source_reference=str(triweave),
                     source_archive_fingerprints_sha256=sha256_file(triweave / 'experiments/phase_e_sourceqa/all_exact_vendor_official_fingerprints.csv'),
                     commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
        ac.write_json(out / 'audit.json', audit)
        out.rename(destination)
    print(f'Wrote {destination}', flush=True)


if __name__ == '__main__':
    main()
