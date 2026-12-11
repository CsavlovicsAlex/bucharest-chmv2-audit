"""Score independently defined optical/OSM building strata on common support.

Controls must be prepared separately from CHMv2 predictions. Optical vegetation
screening is exploratory and does not establish absolute tree-height accuracy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Sequence

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml

from rq3_pixel_metrics import summarize_zones

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger('rq3_audit')


def resolve(path: Path) -> Path:
    """Resolve relative paths from the repository, irrespective of launch cwd."""
    return path if path.is_absolute() else ROOT / path


def fingerprint(path: Path) -> dict:
    """Record immutable input identity with a streaming checksum."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a union schema so empty-zone records retain every metric column."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def paired_changes(rows: list[dict]) -> list[dict]:
    """Match each radiometric condition across dates without implying causation."""
    indexed = {(r['ndvi_threshold'], r['zone'], r['prediction_id']): r for r in rows}
    output = []
    for (threshold, zone, name), a in indexed.items():
        if '20210729' not in name:
            continue
        b_name = name.replace('20210729', '20220719')
        b = indexed.get((threshold, zone, b_name))
        if b is None:
            continue
        record = {'ndvi_threshold': threshold, 'zone': zone,
                  'prediction_a': name, 'prediction_b': b_name,
                  'sign': '2022 minus 2021 on joint valid pixels',
                  'interpretation': 'observational prediction sensitivity; dates, geometry and radiometry confounded'}
        for field in a:
            if field.startswith('fraction_') and field in b and a[field] is not None and b[field] is not None:
                record['delta_' + field] = b[field] - a[field]
        output.append(record)
    return output


def plot_rates(rows: list[dict], output: Path, surface_kind: str = 'building') -> None:
    """Plot pooled exceedance sensitivity; every point comes from the saved table."""
    fields = sorted({k for r in rows for k in r if k.startswith('fraction_') and 'above' in k})
    if not fields:
        return
    fig, axes = plt.subplots(1, len(fields), figsize=(7 * len(fields), 5), squeeze=False)
    names = sorted({r['prediction_id'] for r in rows})
    for ax, field in zip(axes.flat, fields):
        for name in names:
            for zone, style in [('zone1', '-o'), ('zone2', '--s')]:
                values = sorted((r for r in rows if r['prediction_id'] == name and r['zone'] == zone
                                 and r.get(field) is not None and math.isfinite(r[field])), key=lambda r: r['ndvi_threshold'])
                if values:
                    label = name.replace('kompsat_east_', '').replace('_0p60m_', ' ').replace('_chmv2', '')
                    ax.plot([r['ndvi_threshold'] for r in values], [100*r[field] for r in values], style,
                            label=f'{label} {zone}')
        ax.set(xlabel='Exploratory radiance NDVI threshold', ylabel=f'Valid {surface_kind} pixels above height threshold (%)',
               title=field.replace('_', ' '))
        maximum = max((100*r[field] for r in rows if r.get(field) is not None and math.isfinite(r[field])), default=0)
        ax.set_ylim(0, min(100, max(5, math.ceil(maximum * 1.15 / 5) * 5)))
        ax.grid(alpha=0.2)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle('Independent OSM / optical control definitions; common prediction support')
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config/paths_and_constants.yaml')
    parser.add_argument('--controls-dir', type=Path, required=True)
    parser.add_argument('--ndvi-thresholds', type=float, nargs='+', required=True)
    parser.add_argument('--predictions', type=Path, nargs='+', required=True)
    parser.add_argument('--cloud-mask', type=Path, required=True)
    parser.add_argument('--surface-kind', choices=['building', 'road'], default='building')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    config_path = resolve(args.config)
    config = yaml.safe_load(config_path.read_text())
    output = resolve(args.output_dir) if args.output_dir else ROOT / config['paths']['processed'] / 'role3_rq3_scoring'
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f'Output is not empty: {output}; choose a new run or --overwrite')
    predictions = {p.stem: resolve(p) for p in args.predictions}
    if len(predictions) != len(args.predictions):
        raise ValueError('Prediction stems must be unique')
    if not args.ndvi_thresholds or any(not -1 < t < 1 for t in args.ndvi_thresholds):
        raise ValueError('NDVI thresholds must be finite and inside (-1,1)')
    cloud = resolve(args.cloud_mask)
    output.mkdir(parents=True, exist_ok=True)
    rows, feature_counts, inputs = [], [], [config_path, cloud, *predictions.values()]
    controls_dir = resolve(args.controls_dir)
    protocol_path = controls_dir / 'vegetation_protocol.json'
    if not protocol_path.is_file():
        raise FileNotFoundError(f'Missing independent vegetation protocol: {protocol_path}')
    protocol = json.loads(protocol_path.read_text())
    if protocol.get('model_predictions_used_for_selection') is not False:
        raise ValueError('Protocol must explicitly exclude model predictions from control selection')
    if not math.isclose(float(protocol['buffer_m']), float(config['controls']['vegetation_buffer_m'])):
        raise ValueError('Control vegetation buffer differs from configured buffer')
    if any(t not in protocol['thresholds'] for t in args.ndvi_thresholds):
        raise ValueError('Requested threshold missing from independent vegetation protocol')
    inputs.append(protocol_path)
    for threshold in args.ndvi_thresholds:
        directory = controls_dir / ('threshold_' + f'{threshold:g}'.replace('.', 'p'))
        zones = {}
        for zone, filename in [('zone1', 'zone1_pure_builtup.geojson'), ('zone2', 'zone2_canopy_spillover.geojson')]:
            path = directory / filename
            frame = gpd.read_file(path)
            if frame.crs != config['crs']:
                raise ValueError(f'Control CRS must match {config["crs"]}: {path}')
            if not frame.empty:
                if not frame.geometry.is_valid.all() or frame.geometry.is_empty.any():
                    raise ValueError(f'Invalid/empty control geometries: {path}')
                if not frame.geometry.geom_type.isin(['Polygon', 'MultiPolygon']).all():
                    raise ValueError(f'Control geometry must be polygonal: {path}')
                if not (frame['zone'] == zone).all():
                    raise ValueError(f'Unexpected zone labels: {path}')
                if not (frame['ndvi_threshold'] == threshold).all():
                    raise ValueError(f'Control NDVI threshold differs from requested threshold: {path}')
                if not (frame['coverage_status'] == 'verified_present').all():
                    raise ValueError(f'Controls require documented operational optical coverage: {path}')
            zones[zone] = list(frame.geometry)
            feature_counts.append({'ndvi_threshold': threshold, 'zone': zone, 'feature_count': len(frame),
                                   'summed_feature_area_m2': float(frame.area.sum())})
            inputs.append(path)
        LOG.info('Scoring independent strata at NDVI threshold %g', threshold)
        result = summarize_zones(zones, predictions, thresholds=config['controls']['fpr_thresholds_m'],
                                 expected_crs=config['crs'], cloud_mask_path=cloud, temporary_dir=output)
        for row in result:
            row['ndvi_threshold'] = threshold
            row['surface_kind'] = args.surface_kind
        rows.extend(result)
    write_csv(output / 'pooled_control_statistics.csv', rows)
    write_csv(output / 'control_feature_counts.csv', feature_counts)
    write_csv(output / 'paired_date_changes.csv', paired_changes(rows))
    plot_rates(rows, output / 'threshold_sensitivity.png', args.surface_kind)
    if args.ndvi_thresholds:
        middle = sorted(args.ndvi_thresholds)[len(args.ndvi_thresholds) // 2]
        all_path = controls_dir / ('threshold_' + f'{middle:g}'.replace('.', 'p')) / 'all_controls.geojson'
        if all_path.is_file():
            mapped = gpd.read_file(all_path)
            fig, ax = plt.subplots(figsize=(9, 7))
            for zone, color in [('unknown', 'gray'), ('zone2', 'tab:orange'), ('zone1', 'tab:blue')]:
                group = mapped[mapped.zone == zone]
                if not group.empty:
                    group.plot(ax=ax, color=color, label=f'{zone}: {len(group)} footprints')
                    ax.scatter([], [], color=color, label=f'{zone}: {len(group)} footprints')
            ax.set(xlabel='Easting (m)', ylabel='Northing (m)', title=f'Independent operational {args.surface_kind} strata, NDVI > {middle:g}')
            ax.legend()
            fig.tight_layout()
            fig.savefig(output / 'control_locations.png', dpi=300)
            plt.close(fig)
    provenance = {'inputs': [fingerprint(p) for p in inputs], 'config': config, 'surface_kind': args.surface_kind,
                  'control_definition': 'whole building minimum distance to union of two-date optical vegetation pixels',
                  'support': 'joint valid support across every supplied prediction and cloud exclusion',
                  'independence': 'OSM and optical definition excludes CHMv2 and WRI height selection',
                  'source_code': [fingerprint(Path(__file__)), fingerprint(Path(__file__).with_name('rq3_pixel_metrics.py'))]}
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2, default=str))
    note = ['# RQ3 independent operational negative controls', '',
            'Controls use OSM geometry and optical radiance NDVI, with no CHMv2 height-based selection. '
            'Independence of the definition does not establish vegetation-mask recall or true zero canopy height.', '',
            'Zone 1: whole footprint more than configured vegetation buffer from mapped vegetation. '
            'Zone 2: whole footprint within or touching that buffer; crown overhang is plausible. '
            'These are feature strata, not pixelwise distance bands.', '',
            'Pooled counts use unique pixel centers and joint prediction-valid/cloud-clear support. '
            'Cross-zone overlap pixels are excluded. Negative predictions remain unchanged. '
            'Threshold exceedance uses strict > and is an operational FPR-style rate, not proven absolute error.', '',
            'NDVI thresholds are exploratory sensitivity settings. Radiance NDVI is not surface-reflectance NDVI. '
            'Current OSM can differ from 2021/2022 buildings; vegetation dates, shadow, registration and '
            'spectral errors can change membership. No causal fraction of hallucination versus spillover is identified.', '',
            'The PICF roofs used for radiometric fitting must be removed from evaluation geometry to avoid '
            'calibration-sample selection bias. Roads require independent surface polygons or an explicitly '
            'justified width; no arbitrary road buffering is performed.', '',
            'See pooled_control_statistics.csv for exact denominators, valid area, pooled mean/P95 and exceedance counts; '
            'control_feature_counts.csv retains feature counts; paired_date_changes.csv uses 2022 minus 2021.', '']
    note.extend(['## Pooled measurements', '',
                 '| NDVI threshold | Prediction | Zone | Valid pixels | Valid area (m²) | Mean (m) | P95 (m) |',
                 '|---|---|---|---:|---:|---:|---:|'])
    for row in rows:
        mean = f'{row["mean_m"]:.3f}' if row['mean_m'] is not None else 'NA'
        p95 = f'{row["p95_m"]:.3f}' if row['p95_m'] is not None else 'NA'
        note.append(f'| {row["ndvi_threshold"]:g} | {row["prediction_id"]} | {row["zone"]} | '
                    f'{row["valid_pixel_count"]} | {row["valid_area_m2"]:.2f} | {mean} | {p95} |')
    text = '\n'.join(note) + '\n'
    if args.surface_kind == 'road':
        text = text.replace('building', 'road surface').replace('Building', 'Road surface')
        text += '\nRoad surfaces are the few explicitly mapped OSM polygons; they do not represent the road network.\n'
    (output / 'SUMMARY.md').write_text(text)
    LOG.info('RQ3 outputs: %s', output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
