from pathlib import Path
import sys,subprocess,gzip
import os
os.environ["PYTHONUTF8"]="1"
for p in Path('data').rglob('*.gz'):
 if p.name in ('source_residence_atom_stages.csv.gz','parity.csv.gz'): continue
 p.with_suffix('').write_bytes(gzip.decompress(p.read_bytes()))
def run(*args):
 print(args,flush=True)
 subprocess.run([sys.executable,*args],check=True)
h='data/heating/ft_iter7/reacnet-si01-10fs'
import shutil
shutil.copytree('data/structures','figures/S21',dirs_exist_ok=True)
run('scripts/products/compose_si_structure_panels.py','panel-grid','--panel-dir','figures/S21')
run('scripts/products/compose_polyhedra_reaction_snapshot.py','--asset-manifest','data/snapshot/snapshot-assets.manifest.json','--output-dir','figures/F1')
run('scripts/products/reflow_main_channels_a4.py','--source-png','data/channels/original-main-channels.png','--config','data/channels/main-channels.config.json','--expected-source-sha256','a02a52fb3c25b8703855f5334e7ed5832801cae5fcaf8b952c8c42124d6047ff','--output-dir','figures/F2')
run('scripts/products/make_toc.py')
run('scripts/dp_test_pipeline.py')
run('scripts/compose_fukui_figure.py')
run('scripts/plot_si_reactions.py','--skip-render','--panel-dir','data/schemes','--output-dir','figures/schemes')
run('scripts/plot_init_decomp_relaxed.py')
for items in ['main-evo,main-arrhenius,si_arrhenius,si_temperature_sensitivity','si_revision_controls']:
 run('scripts/plot_heating.py','--data-dir',h,'--output-dir','figures/heating','--items',items,'--temperature','1666','--temperatures','1818,2000,2222,2500')
run('scripts/products/plot_low_temperature_check.py','--output-dir','figures/S22')
run('scripts/plot_experimental_zwj.py','all')
run('scripts/plot_experimental_si.py','--data-dir','data/experimental','--output-root','figures')
run('scripts/products/plot_paph2_evolved_gas.py','--analysis-manifest','data/experimental/thermal_analysis/dsc_tg_ms_ftir/plots/analysis_manifest.json','--output-dir','figures/S11')
base=h+'/dft_neb_o112/'
Path('figures/S20').mkdir(exist_ok=True,parents=True)
run('scripts/products/plot_si_dft_vs_dp.py','--transfer-xi',base+'transfer_xi_compare.csv','--cn-short',base+'cn_short_compare_all.csv','--cn-long',base+'cn_long_compare_all.csv','--out-prefix','figures/S20/si_dft_vs_dp')
run('scripts/plot_heating.py','--data-dir',h,'--output-dir','figures/heating','--items','source_residence','--source-residence-selection',h+'/plots/source_residence_selection_manifest.json')
import pandas as pd
sys.path.insert(0,'scripts')
from products.plot_product_evidence_split import draw_md_figure
figure,_,_=draw_md_figure(pd.read_csv(h+'/plots/product_species_evolution.csv'))
Path('figures/S13').mkdir(exist_ok=True,parents=True)
for ext in ['png','svg','pdf']:
 figure.savefig('figures/S13/product_evolution.'+ext,dpi=600 if ext=='png' else None,facecolor='white')
