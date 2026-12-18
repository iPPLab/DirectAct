"""Rebuild README figures: python scripts/render_web_figures.py (requires matplotlib)."""
from pathlib import Path
import json
from paper_palette import FM_FILL, DIRECT_FILL, DIRECT_TEXT, ENDPOINT_LINE, MEAN_LINE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET
from svg_media import NS, element, text, rasterize

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / 'docs/media'
DATA = json.loads((MEDIA / 'web-results.json').read_text())
INK, MUTED, LINE = '#182839', '#596B7C', '#DCE2E8'
plt.rcParams['svg.hashsalt'] = 'directact'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK,
                     'axes.labelcolor': MUTED, 'svg.fonttype': 'path', 'savefig.facecolor': '#FFFFFF'})

def save(fig, name):
    for ext in ['svg', 'png']:
        target = MEDIA / f'{name}.{ext}'
        fig.savefig(target, dpi=160, facecolor='white', metadata={'Date': None} if ext=='svg' else {})
        if ext == 'svg':
            target.write_text('\n'.join(x.rstrip() for x in target.read_text().splitlines())+'\n')
    plt.close(fig)

def speed():
    # Two labelled columns, with matched bar scales within each comparison.
    ink, muted = '#182839', '#596B7C'
    root=ET.Element('{'+NS+'}svg',{'width':'1200','height':'710','viewBox':'0 0 1200 710',
                                 'font-family':'DejaVu Sans, sans-serif'})
    element(root,'rect',width=1200,height=710,fill='white')
    text(root,24,38,'Less time to act.',size=30,weight='bold',color=ink)
    text(root,24,70,'DirectAct vs. ten-step FlowMatching · measured time per action chunk',size=17,color=muted)
    for x,label,color in [(817,'FlowMatching',FM_FILL),(1022,'DirectAct',DIRECT_FILL)]:
        element(root,'rect',x=x,y=25,width=14,height=14,rx=3,fill=color)
        text(root,x+23,38,label,size=17,color=ink)
    for x,title,subtitle in [(216,'FULL POLICY','Observation → action chunk'),
                             (708,'ACTION EXPERT ONLY','Cached conditions → action chunk')]:
        element(root,'rect',x=x,y=97,width=466,height=531,rx=16,fill='#F6F8FB' if x==216 else '#FCF5F2')
        text(root,x+24,133,title,size=24,weight='bold',color=ink)
        text(root,x+24,159,subtitle,size=16,color=muted)
    for i,row in enumerate(DATA['latency']):
        top=190+i*145
        text(root,24,top+48,row['setting'],size=24,weight='bold',color=ink)
        text(root,24,top+75,row['model'],size=16,color=muted)
        text(root,24,top+99,row['hardware'],size=15,color=muted)
        for x,metric in [(216,'full'),(708,'expert')]:
            f,d=row[f'fm_{metric}_ms'],row[f'directact_{metric}_ms']
            saved=(1-d/f)*100
            # Numerical reduction and explicit arrow make the gain readable
            # without decoding the bars or mistaking expert time for policy time.
            text(root,x+24,top+18,f'{f:.2f} → {d:.2f} ms',size=18,weight='bold',color=ink)
            text(root,x+442,top+16,f'{f/d:.2f}×',size=30,weight='bold',color=DIRECT_TEXT,anchor='end')
            text(root,x+442,top+42,f'{saved:.1f}% less time',size=15,color=DIRECT_TEXT,anchor='end')
            start=x+24;scale=282/max(r[f'fm_{metric}_ms'] for r in DATA['latency'])
            element(root,'rect',x=start,y=top+46,width=f*scale,height=20,rx=3,fill=FM_FILL)
            element(root,'rect',x=start,y=top+81,width=d*scale,height=20,rx=3,fill=DIRECT_FILL)
            text(root,start+f*scale+10,top+62,f'{f:.2f}',size=15,color=muted)
            text(root,start+d*scale+10,top+97,f'{d:.2f}',size=15,color=DIRECT_TEXT)
            if i<2:element(root,'path',d=f'M {x+24} {top+124} H {x+442}',stroke='#DFE4EB',stroke_width=1)
    text(root,24,666,'Mean of 10,000 calls · batch 1 · after warmup · lower is better',size=16,color=muted)
    text(root,24,692,'Each column uses a shared millisecond scale. Full policy and cached-condition expert are timed separately.',size=14,color=muted)
    svg=ET.tostring(root,encoding='utf-8')
    (MEDIA/'speed-comparison.svg').write_bytes(svg)
    rasterize(svg,MEDIA/'speed-comparison.png',1200,710,scale=1.5)

def success():
    fig = plt.figure(figsize=(12, 4.55))
    fig.text(.055, .9, 'One-step generation. Strong control.', fontsize=25, weight='bold')
    fig.text(.055, .835, 'Fast-WAM / RoboTwin · average success across Clean and Randomized', fontsize=12, color=MUTED)
    rows = [DATA['success'][i] for i in [0,3,1,2]]
    ax=fig.add_axes([.205,.21,.69,.51])
    for i,r in enumerate(rows):
        y=3-i;v=r['robotwin_average'];c=[FM_FILL, DIRECT_FILL, ENDPOINT_LINE, MEAN_LINE][i]
        ax.barh(y,100,height=.54,color='#F1F5F5');ax.barh(y,v,height=.54,color=c)
        ax.text(-2,y,r['method'],ha='right',va='center',fontsize=12,
                weight='bold' if r['method']=='DirectAct' else 'normal',color=INK)
        ax.text(102,y,f'{v:.2f}%',va='center',fontsize=13,weight='bold',color=DIRECT_TEXT if r['method']=='DirectAct' else INK)
        ax.text(v-1.5,y,'10 calls' if r['calls']==10 else '1 call',ha='right',va='center',fontsize=10,
                color='white' if r['method']=='Endpoint FM' else INK)
    ax.set_xlim(0,110);ax.set_ylim(-.6,3.6);ax.set_yticks([]);ax.set_xticks([0,25,50,75,100])
    ax.tick_params(axis='x',length=0,labelcolor=MUTED,labelsize=10,pad=7)
    for s in ax.spines.values():s.set_visible(False)
    fig.text(.055,.09,'50 tasks · 66 episodes per task and condition · H32 / K24',fontsize=10,color=MUTED)
    fig.text(.055,.045,'Success and latency are reported separately; recipes and checkpoint identities are available in the repository.',fontsize=9,color=MUTED)
    save(fig,'control-comparison')

if __name__=='__main__':speed();success()
