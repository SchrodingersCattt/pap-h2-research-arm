"""Render revision controls exclusively from precomputed plot tables."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
import pandas as pd
from .contracts import file_record

MATERIALS = ('DAP-2', 'PAP-2', 'PAP-H2')
MATERIAL_SLUG = {'DAP-2': 'DAP_2', 'PAP-2': 'PAP_2', 'PAP-H2': 'PAP_H2'}
SALT_COLORS = {'DAP-2': '#4A90C4', 'PAP-2': '#C97A50', 'PAP-H2': '#3DA882'}
ORIENTATION_TEMPERATURES = ((300, '--'), (1666, '-'))
ORIENTATION_MATRIX = 'anion_orientation_matrix'
ORIENTATION_SEEDS = {'300': ('26090101', '26090102', '26090103'),
                     '1666': ('26083101', '26083102', '26083103')}
ORIENTATION_MIN_SURVIVING = 0.10


def configure():
    font_manager.findfont('Arial', fallback_to_default=False)
    plt.rcParams.update({'font.family':'Arial','font.size':10,
        'axes.labelsize':10,'axes.titlesize':10,'xtick.labelsize':10,
        'ytick.labelsize':10,'legend.fontsize':10,'figure.titlesize':10,
        'mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic',
        'mathtext.bf':'Arial:bold','mathtext.cal':'Arial','pdf.fonttype':42,'ps.fonttype':42,
        'svg.fonttype':'none','savefig.dpi':600,'axes.linewidth':0.8})


def save(fig, output: Path, stem: str, inputs: list[Path], claim: str, entry: Path):
    dest=output/stem; dest.mkdir(parents=True,exist_ok=True)
    fig.canvas.draw()
    texts=[obj for obj in fig.findobj(Text) if obj.get_visible() and obj.get_text().strip()]
    wrong=[(obj.get_text(),obj.get_fontsize()) for obj in texts if abs(obj.get_fontsize()-10.0)>1e-6]
    if wrong: raise ValueError(f'visible text is not 10 pt: {wrong}')
    paths=[]
    for ext in ('pdf','svg','png'):
        target=dest/f'{stem}.{ext}'; fig.savefig(target,dpi=600); paths.append(target)
    plt.close(fig)
    manifest={'schema':'pap-h2.figure-manifest/v1','canonical_stem':stem,
      'generated_utc':datetime.now(timezone.utc).isoformat(),
      'style':{'width_mm':210.0,'font_family':'Arial','font_size_pt':10,'png_dpi':600},
      'inputs':[file_record(x) for x in inputs], 'plotter':file_record(entry),
      'helper':file_record(Path(__file__)), 'outputs':[file_record(x) for x in paths],
      'claim_boundary':claim}
    (dest/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return paths


def render(data: Path, output: Path, entry: Path):
    configure(); plots=data/'plots'; rendered=[]
    matrix=plots/ORIENTATION_MATRIX
    orientation_files=[matrix/f'anion_orientation_{MATERIAL_SLUG[material]}_{temperature}K_seed-{seed}.csv'
        for material in MATERIALS for temperature,_ in ORIENTATION_TEMPERATURES
        for seed in ORIENTATION_SEEDS[str(temperature)]]
    orientation_files.append(matrix/'anion_orientation_matrix_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(210/25.4,3.6),layout='constrained')
    for material in MATERIALS:
        for temperature,linestyle in ORIENTATION_TEMPERATURES:
            frames=[pd.read_csv(matrix/f'anion_orientation_{MATERIAL_SLUG[material]}_{temperature}K_seed-{seed}.csv')
                for seed in ORIENTATION_SEEDS[str(temperature)]]
            length=min(len(frame) for frame in frames)
            surviving=np.array([frame['surviving_fraction'].to_numpy()[:length] for frame in frames]).mean(axis=0)
            keep=int(np.count_nonzero(surviving >= ORIENTATION_MIN_SURVIVING))
            if keep < 8: raise ValueError(f'too few surviving lags for {material} at {temperature} K')
            lag=np.array(frames[0]['tau_fs'][:keep])/1000.0
            for ax,column in zip(axes,('C1','P2')):
                stack=np.array([frame[column].to_numpy()[:keep] for frame in frames])
                ax.fill_between(lag,stack.min(axis=0),stack.max(axis=0),
                    color=SALT_COLORS[material],alpha=0.18,lw=0)
                ax.plot(lag,stack.mean(axis=0),lw=1.25,color=SALT_COLORS[material],ls=linestyle)
    for ax,title in zip(axes,(r'(a) $C_1$',r'(b) $P_2$')):
        ax.set_title(title,loc='left'); ax.set_xscale('log')
        ax.set_xlabel('Lag time / ps'); ax.set_ylim(-0.05,1.02)
        ax.set_xlim(0.05,100)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Orientational correlation')
    axes[1].axhline(1/2.718281828459045,color='#888888',ls=':',lw=.8)
    handles=[Line2D([],[],color=SALT_COLORS[material],lw=1.25,label=material) for material in MATERIALS]
    handles+=[Line2D([],[],color='#444444',lw=1.25,ls='--',label='300 K'),
              Line2D([],[],color='#444444',lw=1.25,ls='-',label='1666 K')]
    axes[0].legend(handles=handles,frameon=False,loc='center right',fontsize=10,ncol=2)
    rendered+=save(fig,output,'si_anion_orientation',orientation_files,
       'Cl–O orientational correlation restricted to pairs bonded across the whole lag window, shown while at least 10% of the initial pairs remain; not a model melting or transition temperature.',entry)

    threshold_path=plots/'revision_cshm_sensitivity.csv'; d=pd.read_csv(threshold_path)
    fig,axes=plt.subplots(1,3,figsize=(210/25.4,3.6),layout='constrained',sharey=True)
    colors={100:'#C97A50',500:'#4A90C4',1000:'#3DA882'}
    for ax,material in zip(axes,MATERIALS):
        for shell,ls in [('A-X12','-'),('B-X6','--')]:
            for duration in (100,500,1000):
                sub=d[(d.material==material)&(d['shell']==shell)&(d.persistence_fs==duration)].sort_values('quantile')
                if len(sub)!=4: raise ValueError(f'incomplete threshold plot group {material}/{shell}/{duration}')
                ax.plot(sub['quantile'].astype(str),sub.percent_flagged,ls=ls,color=colors[duration],marker='o',ms=3,lw=1.0)
        ax.set_title(material,loc='left'); ax.set_xlabel('Threshold quantile')
        ax.set_ylim(-0.5,20.5); ax.spines[['top','right']].set_visible(False)
        ax.tick_params(axis='x',labelrotation=30)
    axes[0].set_ylabel('Sites flagged / %')
    handles=[Line2D([],[],color=colors[t],lw=1.2,label=f'{t} fs') for t in (100,500,1000)]
    handles += [Line2D([],[],color='#444444',ls=ls,label=label) for ls,label in [('-', r'$\mathrm{AX_{12}}$'),('--',r'$\mathrm{BX_6}$')]]
    axes[-1].legend(handles=handles,frameon=False,loc='upper right',fontsize=10,ncol=1)
    rendered+=save(fig,output,'si_cshm_threshold_sweep',[threshold_path,data/'revision_controls_analysis_manifest.json'],
       'CShM threshold crossings at 1666 K are separate from the K–Cl6 support-loss clock.',entry)

    residual_path=plots/'revision_channel_residuals.csv'; d=pd.read_csv(residual_path)
    fig,axes=plt.subplots(1,3,figsize=(210/25.4,3.2),layout='constrained',sharey=True)
    styles=[('PX-NH','N–H','#4A90C4','o'),('PX-CH','C–H','#3DA882','s'),('PX-CN','C–N','#C97A50','^')]
    for ax,material in zip(axes,MATERIALS):
        for family,label,color,marker in styles:
            sub=d[(d.material==material)&(d.channel_id==family)].sort_values('temperature_K')
            if len(sub)!=5: raise ValueError(f'incomplete residual plot group {material}/{family}')
            ax.plot(sub.temperature_K,sub.residual_log_rate,color=color,marker=marker,ms=4,lw=1.0,label=label)
        ax.axhline(0,color='#888888',lw=.7); ax.set_title(material,loc='left'); ax.set_xlabel('Temperature / K')
        ax.set_xticks([1666,2000,2500]); ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Residual of ln k')
    axes[-1].legend(frameon=False,loc='best',fontsize=10)
    rendered+=save(fig,output,'si_channel_projection',[residual_path,plots/'channel_fit_range_sensitivity.csv',data/'revision_controls_analysis_manifest.json'],
       'Residuals of the five-temperature apparent first-exit fits; they do not validate lower-temperature predictions.',entry)
    return rendered
