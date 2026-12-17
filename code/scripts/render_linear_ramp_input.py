#!/usr/bin/env python3
"""Render an explicit fixed-volume linear-temperature-ramp LAMMPS input."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--structure-manifest', required=True)
    p.add_argument('--material', required=True)
    p.add_argument('--experiment-seed', required=True, type=int)
    p.add_argument('--start-restart', required=True)
    p.add_argument('--target-temperature', required=True, type=float)
    p.add_argument('--ramp-ps', required=True, type=float)
    p.add_argument('--production-ps', type=float, default=100.0)
    p.add_argument('--timestep-fs', type=float, default=0.1)
    p.add_argument('--dump-every-steps', type=int, default=100)
    p.add_argument('--thermo-every-steps', type=int, default=1000)
    p.add_argument('--models', required=True, nargs='+')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    if args.ramp_ps <= 0 or args.production_ps <= 0:
        raise ValueError('ramp and production durations must be positive')
    if args.timestep_fs <= 0 or args.dump_every_steps <= 0 or args.thermo_every_steps <= 0:
        raise ValueError('time and output intervals must be positive')
    structure_path = Path(args.structure_manifest).resolve()
    restart = Path(args.start_restart).resolve()
    if not restart.is_file():
        raise FileNotFoundError(restart)
    manifest = json.loads(structure_path.read_text(encoding='utf-8'))
    record = manifest['materials'][args.material]
    data = Path(record['lammps_data']).resolve()
    elements = list(record['elements_by_lammps_type'])
    masses = list(record['masses_by_lammps_type'])
    if sha256(data) != record['lammps_data_sha256']:
        raise ValueError('LAMMPS data SHA256 mismatch')
    model_paths = [Path(x).resolve() for x in args.models]
    if len(model_paths) < 2 or any(not x.is_file() for x in model_paths):
        raise ValueError('at least two existing frozen models are required')
    timestep_ps = args.timestep_fs / 1000.0
    ramp_steps = int(round(args.ramp_ps / timestep_ps))
    production_steps = int(round(args.production_ps / timestep_ps))
    if ramp_steps <= 0 or production_steps <= 0:
        raise ValueError('duration is shorter than one timestep')
    total_steps = ramp_steps + production_steps
    expected_frames = total_steps // args.dump_every_steps + 1
    mass_lines = '\n'.join(f'mass {i} {mass:.12g}' for i, mass in enumerate(masses, 1))
    element_map = ' '.join(elements)
    model_text = ' '.join(str(x) for x in model_paths)
    text = f'''variable target_temp equal {args.target_temperature:.10g}
variable ramp_steps equal {ramp_steps}
variable production_steps equal {production_steps}

units metal
atom_style atomic
boundary p p p
atom_modify map yes
read_restart {restart}

{mass_lines}
pair_style deepmd {model_text} out_freq {args.thermo_every_steps} out_file model_devi.out relative 1.0
pair_coeff * * {element_map}

neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 8.0
timestep {timestep_ps:.10g}

variable fmag atom sqrt(fx*fx+fy*fy+fz*fz)
compute fmax all reduce max v_fmag
thermo {args.thermo_every_steps}
thermo_style custom step atoms temp pe ke etotal press vol density c_fmax
thermo_modify flush yes lost error

reset_timestep 0
print "LINEAR_RAMP_MD_BEGIN"
dump trajectory all custom {args.dump_every_steps} trajectory.lammpstrj id type element xu yu zu
dump_modify trajectory element {element_map} sort id
restart 100000 restart.linear.*
fix ramp all nvt temp 300.0 ${{target_temp}} 0.01
run {ramp_steps}
unfix ramp
fix target all nvt temp ${{target_temp}} ${{target_temp}} 0.01
run {production_steps}
unfix target
write_restart restart.final-{total_steps}
undump trajectory
'''
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding='utf-8')
    input_manifest = {
        'schema_version': 1, 'campaign': 'heating', 'variant_family': 'si-linear-ramp',
        'material': args.material, 'experiment_seed': args.experiment_seed,
        'start_restart': str(restart), 'start_restart_sha256': sha256(restart),
        'start_restart_seed': 26090101, 'target_temperature_K': args.target_temperature,
        'ramp_ps': args.ramp_ps, 'production_ps': args.production_ps,
        'timestep_fs': args.timestep_fs, 'dump_every_steps': args.dump_every_steps,
        'thermo_every_steps': args.thermo_every_steps, 'ramp_steps': ramp_steps,
        'production_steps': production_steps, 'total_steps': total_steps,
        'expected_frames': expected_frames,
        'structure_manifest': str(structure_path), 'structure_manifest_sha256': sha256(structure_path),
        'lammps_data': str(data), 'lammps_data_sha256': sha256(data),
        'models': [{'path': str(x), 'sha256': sha256(x)} for x in model_paths],
        'elements_by_lammps_type': elements, 'lammps_input': str(output),
        'scientific_contract': {'ensemble': 'NVT after 300 K NPT restart', 'fixed_volume': True,
                               'ramp_temperature_K': [300.0, args.target_temperature],
                               'persistent_window_fs': 500, 'frame_fs': args.dump_every_steps * args.timestep_fs}
    }
    output.with_name('input_manifest.json').write_text(json.dumps(input_manifest, indent=2) + '\n', encoding='utf-8')

if __name__ == '__main__':
    main()
