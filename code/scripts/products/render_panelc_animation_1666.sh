#!/usr/bin/env bash
set -u
ROOT=/aisi-nas/researcher/personal/pap-h2
PY=/aisi-nas/researcher/conda_env/deepmd-v2.2.9/bin/python
export PYTHONPATH="$ROOT/algorithm/MatterVis"
OUT="$ROOT/figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_animations"
RUN="$OUT/_runtime/panelc1666"
MEAN="$ROOT/data/heating/ft_iter7/reacnet-si01-10fs/plots/bx6_geometry.csv"
BYSEED="$ROOT/data/heating/ft_iter7/reacnet-si01-10fs/plots/bx6_geometry_by_seed.csv"
STRUCT="$ROOT/manifests/structures_manifest.yaml"
run_one() {
  material="$1"; seed="$2"; stem="$3"
  trajectory="$ROOT/runtime/heating/ft_iter7/$material/T1666/seed-$seed/dump_nvt_freq-100.lammpstrj"
  "$PY" "$ROOT/scripts/products/render_heating_panelc_mp4.py" \
    --material "$material" --temperature 1666 --seed "$seed" \
    --trajectory "$trajectory" --structures-manifest "$STRUCT" \
    --validity-ledger "$RUN/$stem.npz" \
    --panel-c-mean "$MEAN" --panel-c-by-seed "$BYSEED" \
    --output "$OUT/log_$stem.mp4" --receipt "$RUN/log_$stem.json" \
    --frame-range 0:10001:1 --time-scale log --output-frames 600 --log-start-ps 0.1 \
    --fps 24 --width 900 --height 720 --panel-width 520 --scale 1 --workers 8 \
    > "$RUN/log_$stem.stdout.log" 2> "$RUN/log_$stem.stderr.log"
  printf '%s\trender_done\n' "$stem" >> "$RUN/render_status.tsv"
}
: > "$RUN/render_status.tsv"
run_one DAP-2 26083101 DAP_2 &
run_one PAP-2 26083102 PAP_2 &
run_one PAP-H2 26083101 PAP_H2 &
wait
"$PY" - "$ROOT" <<'PY'
import hashlib, json, sys
from pathlib import Path
root=Path(sys.argv[1])
out=root/'figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_animations'
run=out/'_runtime/panelc1666'
items={}
for stem in ('DAP_2','PAP_2','PAP_H2'):
    receipt=run/f'log_{stem}.json'
    video=out/f'log_{stem}.mp4'
    if not receipt.is_file() or not video.is_file():
        raise SystemExit(f'missing render output: {stem}')
    data=json.loads(receipt.read_text())
    items[stem]={
        'path':video.name,
        'bytes':video.stat().st_size,
        'sha256':hashlib.sha256(video.read_bytes()).hexdigest(),
        'frames':data['output_frames'],
        'unique_source_frames':data['unique_source_frames'],
        'width':data['width'],
        'height':data['height'],
        'temperature_K':data['temperature_K'],
        'seed':data['seed'],
        'panel_c_threshold_time_ps':data['panel_c']['support_threshold_time_ps'],
        'first_metrics':data['polyhedron_counts'][0],
        'middle_metrics':data['polyhedron_counts'][len(data['polyhedron_counts'])//2],
        'last_metrics':data['polyhedron_counts'][-1],
    }
manifest={
    'schema':'pap-h2.heating-polyhedron-animations/v3',
    'temperature_K':1666,
    'source_time_range_ps':[0.0,100.0],
    'time_scale':'log',
    'log_start_ps':0.1,
    'requested_output_frames':600,
    'fps':24,
    'panel_c':{
        'mean_table':'data/heating/ft_iter7/reacnet-si01-10fs/plots/bx6_geometry.csv',
        'by_seed_table':'data/heating/ft_iter7/reacnet-si01-10fs/plots/bx6_geometry_by_seed.csv',
        'definition':'main panel (c): BX6 excess CShM plus BX6 count',
        'mean_sem':'three-seed mean and SEM',
        'marker_rule':'nearest previous 0.5 ps row; no interpolation',
        'support_threshold_count':19.2,
    },
    'videos':items,
}
(out/'log_animation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
PY
