"""Animate conditioning, MoT attention, and Euler updates in paper Figure 1.

Requires Pillow and system librsvg/cairo. Optional --figure-renderer points to
the FigureSpec renderer to rebuild the editable call-counter overlay.
Heatmaps are a deterministic illustrative trajectory, not recorded inference.
Each update obeys x_next = x + delta_sigma * velocity, with Fast-WAM's shifted
time grid. The declining correction sizes illustrate one possible trajectory;
they are not an empirical claim or a property guaranteed by flow matching.
The measured bars retain their endpoints. Their fills reveal the latency ratio
within each benchmark, independently of the schematic expert-call animation.
"""
import argparse
import copy
import hashlib
import json
import math
import random
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as E

from PIL import Image
from paper_palette import FM_TEXT, DIRECT_TEXT, FM_LINE, DIRECT_LINE
from svg_media import NS, element, rasterize, text

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / 'docs/media'
SPEC = MEDIA / 'specs'
BLUE, RED = FM_TEXT, DIRECT_TEXT
HEIGHT = 576
FPS, SECONDS = 24, 12
CALL_START, CALL_SECONDS = 1.9, .68
_ABLATION = json.loads((MEDIA/'web-results.json').read_text())['fm_integration_ablation']
FM_SUCCESS_STEPS = list(zip(_ABLATION['steps'], _ABLATION['average_success']))
Q = '{'+NS+'}'
CACHE_STYLE = json.loads((SPEC/'method-conditioning.json').read_text())


def blend(a, b, f):
    f = max(0, min(1, f))
    rgb = [round(int(a[j:j+2],16)*(1-f)+int(b[j:j+2],16)*f) for j in (1,3,5)]
    return '#'+''.join(f'{x:02x}' for x in rgb)


def clip(x):
    return max(0., min(1., x))


def ease(x):
    x = clip(x)
    return x*x*(3-2*x)


def trajectory():
    """A reproducible 5x10 visual example; never used as evaluation data."""
    rng = random.Random(41)
    noise = [max(-2., min(2., rng.gauss(0., .95))) for _ in range(50)]
    goal = [.8*math.sin(c*.59 + r*1.2) + .16*math.cos(c*.22-r)
            for r in range(5) for c in range(10)]
    # The exact ten-step sigma schedule used by Fast-WAM / RoboTwin (shift=5).
    times = [5*u/(1+4*u) for u in [1-k/10 for k in range(11)]]
    residual = [1., .64, .40, .25, .15, .09, .05, .025, .010, .003, 0.]
    states = [[a + r*(n-a) + .25*r*(1-r)*math.sin(j*1.7+k*.8)
               for j,(a,n) in enumerate(zip(goal,noise))]
              for k,r in enumerate(residual)]
    velocities = [[(b-a)/(times[k+1]-times[k]) for a,b in zip(states[k],states[k+1])]
                  for k in range(10)]
    # Use a SINGLE range per quantity, never renormalize each displayed frame.
    return {'times':times, 'states':states, 'velocities':velocities,
            'action_scale':max(abs(x) for row in states for x in row),
            'velocity_scale':max(abs(x) for row in velocities for x in row)}


TRACE = trajectory()


def heat(values, scale):
    return [blend('#F3F1ED', '#B15E4F' if v>=0 else '#3D719B', abs(v)/scale)
            for v in values]


def mix(a,b,f):
    return [x+(y-x)*f for x,y in zip(a,b)]


def dot(root, points, f, color, radius=5):
    """Move with constant distance along the selected piece of the data path."""
    lengths=[math.hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip(points,points[1:])]
    distance=clip(f)*sum(lengths)
    for a,b,length in zip(points,points[1:],lengths):
        if distance<=length:
            u=distance/length if length else 0
            x,y=a[0]+(b[0]-a[0])*u,a[1]+(b[1]-a[1])*u
            element(root,'circle',cx=x,cy=y,r=radius+3,fill=color,opacity=.12)
            element(root,'circle',cx=x,cy=y,r=radius,fill=color,stroke='white',stroke_width=1.2)
            return
        distance-=length


def highlight(root, points, color):
    element(root,'polyline',points=' '.join(f'{x},{y}' for x,y in points),
            fill='none',stroke=color,stroke_width=3.5,stroke_opacity=.55,
            stroke_linejoin='round',stroke_linecap='round')


def points(polyline, fixed_x=None):
    pts = [tuple(map(float, pair.split(','))) for pair in polyline.get('points').split()]
    return [(fixed_x, y) for _, y in pts] if fixed_x is not None else pts


def animate_mot(root, children, t, progress):
    """Condition once; query the same per-layer K/V on every expert call."""
    for wi, ai, color, direct in [(30,32,FM_LINE,False),(39,41,DIRECT_LINE,True)]:
        # Follow the original diagram as the manuscript layout changes.
        top = float(children[wi].get('y'))
        bottom = top + float(children[wi].get('height'))
        label_y = top + 20
        wm_x=float(children[wi].get('x')); ae_x=float(children[ai].get('x'))
        phase=progress%1
        running=0<=progress<(1 if direct else 10)
        cached=t>=1.65
        prefill=clip((t-.75)/.85)
        reading=running and CACHE_STYLE['read_phase'][0]<=phase<CACHE_STYLE['read_phase'][1]
        pulse=math.sin(math.pi*clip((phase-.08)/.365)) if reading else 0.
        children[wi].set('stroke',color if reading else BLUE if cached or t>=.75 else '#9AABB9')
        children[wi].set('stroke-width',str(2+1.5*pulse))
        children[wi].set('fill',blend(children[wi].get('fill'),color,.18*pulse))
        children[wi].set('data-cache-state','reading' if reading else 'cached' if cached else 'prefill')
        if reading:
            element(root,'rect',x=wm_x-2,y=top-2,width=132,height=bottom-top+4,rx=10,
                    fill='none',stroke=color,stroke_width=7,stroke_opacity=.12*pulse)
        children[ai].set('stroke',color)
        children[ai].set('stroke-width','2.5' if running else '2')
        # Three visible bands stand for corresponding transformer layers.
        for layer,y in enumerate([bottom-20, bottom-37, bottom-54]):
            in_layer=running and (.1+layer*.115)<=phase<(.215+layer*.115)
            encoded=prefill >= (layer+1)/3
            wf=color if in_layer else blend('#C8DCEB',color,.22*pulse) if encoded else '#F4F7FA'
            projected=progress>=0 and (not running or phase>=.1+layer*.115)
            af=color if in_layer else '#D9CFEB' if projected else '#F7F4FA'
            # Paired K/V slots are written during prefill and read during calls.
            # Pulsing denotes memory access, never recomputing the WM/VLM tower.
            for slot,dx in [('K',7),('V',66)]:
                element(root,'rect',x=wm_x+dx,y=y,width=55,height=11,rx=2,fill=wf)
                if encoded:
                    text(root,wm_x+dx+27.5,y+8.7,slot,size=9,weight='bold',
                         color='white' if in_layer else '#49667D',anchor='middle')
            # Current-action projections are recomputed together at every call;
            # unlike the conditioning K/V, these are not a persistent cache.
            for slot,dx in [('Q',6),('K',41),('V',76)]:
                element(root,'rect',x=ae_x+dx,y=y,width=30,height=11,rx=2,
                        fill=af,data_action_projection=slot,
                        data_projection_state='computing' if in_layer else 'ready' if projected else 'pending')
                if projected:
                    text(root,ae_x+dx+15,y+8.7,slot,size=9,weight='bold',
                         color='white' if in_layer else '#65527A',anchor='middle')
            edge_color=color if in_layer else '#A4B4C4'
            element(root,'path',d=f'M {wm_x+128} {y+5.5} H {ae_x-3}',
                    stroke=edge_color,stroke_width=2 if in_layer else 1.3,fill='none')
            element(root,'polygon',points=f'{ae_x-1},{y+5.5} {ae_x-6},{y+2.5} {ae_x-6},{y+8.5}',fill=edge_color)
            if in_layer:
                dot(root,[(wm_x+128,y+5.5),(ae_x-3,y+5.5)],
                    (phase-.1-layer*.115)/.115,color,3.1)
            if .75<t<1.6 and layer/3<=prefill<(layer+1)/3:
                element(root,'rect',x=wm_x+7,y=y,width=114*ease(prefill*3-layer),
                        height=11,rx=2,fill='#82AEC9')
        text(root,wm_x+64,label_y,'WM / VLM',size=16,weight='bold',anchor='middle')
        text(root,ae_x+56,label_y,'Action Expert',size=13,weight='bold',anchor='middle')
        text(root,wm_x+2,top-11,CACHE_STYLE['label'],size=15,
             color=color if reading else '#566D80',weight='bold')
        # Observation and instruction enter the conditioning tower only once.
        if .15<t<.8:
            for x in [wm_x+29,wm_x+99]:
                highlight(root,points(children[12 if direct else 4], x),BLUE)
                dot(root,points(children[12 if direct else 4], x),(t-.15)/.65,BLUE)
        if running and phase<.1:
            highlight(root,points(children[18 if direct else 10]),color)
            dot(root,points(children[18 if direct else 10]),phase/.1,color)
        if running and .445<=phase<.56:
            highlight(root,points(children[25 if direct else 20]),color)
            dot(root,points(children[25 if direct else 20]),(phase-.445)/.115,color)


def animate_results(root, children, t):
    """Animate the fills, not the measured values or endpoint geometry."""
    # Use the RoboTwin step-count ablation as a visual easing curve. Labels and
    # ghost outlines always denote FINAL measurements, including other datasets;
    # this does not assign intermediate success measurements to LIBERO/Franka.
    progress=(t-CALL_START)/CALL_SECONDS
    call_index=max(0,min(9,int(progress)))
    revealed=call_index+ease((progress-call_index-.56)/.26) if progress>=0 else 0
    if progress>=10:revealed=10
    if revealed<1:
        fm_fraction=FM_SUCCESS_STEPS[0][1]/91.26*revealed
    else:
        fm_fraction=1.
        for (a,va),(b,vb) in zip(FM_SUCCESS_STEPS,FM_SUCCESS_STEPS[1:]):
            if a<=revealed<=b:
                fm_fraction=(va+(vb-va)*(revealed-a)/(b-a))/91.26
                break
    da_fraction=ease((progress-.445)/.115)
    for column,base in enumerate([321,332,343]):
        success_y = points(children[base-1])[0][1]
        latency_y = points(children[base+4])[0][1]
        for idx,success_progress in [(base,fm_fraction),(base+2,da_fraction)]:
            bar=children[idx]
            # A pale outline always shows the measured endpoint.
            fill=copy.deepcopy(bar)
            height=float(bar.get('height'))*success_progress
            fill.set('height',str(height));fill.set('y',str(success_y-height))
            if success_progress<1:fill.set('stroke','none')
            bar.set('fill','#F5F4F7');bar.set('stroke','#CFD2D8')
            root.append(fill)
        fm,da=children[base+5],children[base+7]
        ratio=float(fm.get('height'))/float(da.get('height'))
        for bar,duration in [(fm,4.9),(da,4.9/ratio)]:
            p=clip((t-2.1)/duration)
            fill=copy.deepcopy(bar)
            h=float(bar.get('height'))*p
            fill.set('height',str(h));fill.set('y',str(latency_y-h))
            if p<1:fill.set('stroke','none')
            bar.set('fill','#F5F4F7');bar.set('stroke','#CFD2D8')
            root.append(fill)
            if 0<p<1:
                element(root,'path',d=f'M {bar.get("x")} {latency_y-h} h 48',
                        stroke=BLUE if bar is fm else RED,stroke_width=2.5)
        badge=children[base+9]
        badge.set('opacity',str(ease((t-7.45)/.45)))
        # Draw the reduction only AFTER both measured latency bars finish.
        cap,stem,head=children[355+3*column:358+3*column]
        reveal=ease((t-7.)/.65)
        cap.set('opacity',str(reveal));stem.set('opacity',str(reveal));head.set('opacity',str(reveal))
        x,y0=map(float,stem.get('points').split()[0].split(','))
        _,y1=map(float,stem.get('points').split()[1].split(','))
        end=y0+(y1-y0)*reveal
        stem.set('points',f'{x},{y0} {x},{end}')
        head.set('transform', f'translate(0 {end-y1})')
    text(root,930,HEIGHT-25,'7.74–9.47× action-expert speedup',size=19,
         color=RED,weight='bold',anchor='middle',opacity=ease((t-7.45)/.45))


def make_spec():
    spec = {'title':'Figure 1 generation-call counters', 'canvas':{'width':1200,'height':HEIGHT},
            'style':{'font_family':'DejaVu Sans, sans-serif','bg_color':'#FFFFFF'},
            'nodes':[], 'labels':[], 'edges':[]}
    for name, x, color, fill, label in [('fm',165,BLUE,'#EDF3F9','10 / 10 expert calls'),
                                       ('da',505,RED,'#FCF0EB','1 / 1 · chunk ready')]:
        spec['nodes'].append({'id':name,'label':label,'x':x,'y':HEIGHT-32,'width':300,'height':40,
            'shape':'rounded','fill':fill,'stroke':color,'text_color':color,'font_size':19})
    (SPEC/'method-web.json').write_text(json.dumps(spec,indent=2)+'\n')
    return spec


def frame(source, t, overlay):
    root = copy.deepcopy(source)
    root.set('height',str(HEIGHT));root.set('viewBox',f'0 0 1200 {HEIGHT}')
    root.set('font-family','DejaVu Sans, sans-serif')
    children = list(root)
    children[0].set('height',str(HEIGHT))
    # Replace the single tower-to-tower arrow with per-layer attention paths.
    for idx in [8,9,16,17,31,33,34,40,42,43,353,354]:
        root.remove(children[idx])
    children[1].text='FlowMatching';children[1].set('fill',BLUE)
    children[2].set('fill',RED)
    children[29].text='repeat ×9';children[29].set('font-size','16')
    children[24].text='x ← x + Δt · v';children[24].set('font-size','15')
    children[203].text='Zero content';children[203].set('font-size','20')

    progress=(t-CALL_START)/CALL_SECONDS
    completed=min(10,max(0,int(progress)))
    k=min(9,completed)
    phase=progress%1 if progress>=0 else 0
    active=0<=progress<10
    direct_done=progress>=.56
    states,velocities=TRACE['states'],TRACE['velocities']
    children[99].text='Gaussian noise' if completed==0 else 'Updated actions'
    children[99].set('font-size','20')
    # A call first reads x_k, then predicts v_k, then performs the Euler update.
    f=ease((phase-.56)/.26) if active else (1 if completed==10 else 0)
    current=states[k]
    updated=mix(states[k],states[k+1],f)
    previous_v=velocities[max(0,k-1)] if k else [0.]*50
    velocity=mix(previous_v,velocities[k],ease((phase-.445)/.115))
    if completed==10:velocity=velocities[-1]
    for e,color in zip(children[49:99],heat(current,TRACE['action_scale'])):
        e.set('fill',color)
    for e,color in zip(children[101:151],heat(updated,TRACE['action_scale'])):
        e.set('fill',color if progress>=.56 else '#F3F1ED')
    for e,color in zip(children[257:307],heat(velocity,TRACE['velocity_scale'])):
        e.set('fill',color if progress>=.445 else '#F3F1ED')
    for e,color in zip(children[205:255],heat(states[-1],TRACE['action_scale'])):
        e.set('fill',color if direct_done else '#F3F1ED')
    if direct_done:
        children[204].set('stroke',RED);children[204].set('stroke-width','3')
        children[255].set('fill',RED)
    if completed==10:
        children[100].set('stroke',BLUE);children[100].set('stroke-width','3')
    if active and .56<=phase<.82:
        children[256].set('stroke',BLUE)
        children[100].set('stroke',BLUE)
        dot(root,points(children[22]),(phase-.56)/.26,BLUE)
    if active and phase>=.82 and completed<9:
        # Only nine feedback passes: the tenth output is already the final chunk.
        highlight(root,points(children[27]),BLUE)
        dot(root,points(children[27]),(phase-.82)/.18,BLUE)
    animate_mot(root,children,t,progress)
    animate_results(root,children,t)
    # Editable, deterministic FigureSpec counter cards.
    for e in list(overlay)[2:]:root.append(copy.deepcopy(e))
    labels=[e for e in root.iter(Q+'text') if e.text in ['10 / 10 expert calls','1 / 1 · chunk ready']]
    count=min(10,max(0,int(progress+.44)))
    labels[0].text=f'{count} / 10 expert calls'
    labels[1].text='1 / 1 · chunk ready' if direct_done else '0 / 1 expert calls'
    if t<CALL_START:
        labels[0].text=labels[1].text='Encoding conditions' if t<1.65 else 'KV cache ready'
    return E.tostring(root,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure-renderer',type=Path)
    args=parser.parse_args()
    make_spec()
    if args.figure_renderer:
        subprocess.run(['python3',str(args.figure_renderer),'validate',str(SPEC/'method-web.json')],check=True)
        subprocess.run(['python3',str(args.figure_renderer),'render',str(SPEC/'method-web.json'),
                        '--output',str(SPEC/'method-counter-overlay.svg')],check=True)
    overlay=E.parse(SPEC/'method-counter-overlay.svg').getroot()
    source=E.parse(SPEC/'figure1-source.svg').getroot()
    if len(source)!=364 or source[312].text!='Task success rate (%) ↑':
        raise ValueError('Update Figure 1 animation anchors for the new SVG layout.')
    static=frame(source,10.5,overlay)
    (MEDIA/'method-web.svg').write_bytes(static)
    rasterize(static,MEDIA/'method-web.png',1200,HEIGHT,scale=1.5)
    with tempfile.TemporaryDirectory(prefix='directact-animation-') as temp:
        images=[]
        for i in range(round(FPS*SECONDS)):
            output=Path(temp)/f'{i:03}.png'
            rasterize(frame(source,i/FPS,overlay),output,1200,HEIGHT)
            with Image.open(output) as im:images.append(im.convert('RGB'))
        images[0].save(MEDIA/'method-web.webp',save_all=True,append_images=images[1:],
                       duration=[round((i+1)*1000/FPS)-round(i*1000/FPS) for i in range(len(images))],
                       loop=0,lossless=True,method=4)
    meta={'source':'specs/figure1-source.svg','source_version':'Figure 1; source identified by SHA-256',
          'source_sha256':hashlib.sha256((SPEC/'figure1-source.svg').read_bytes()).hexdigest(),
          'fps':FPS,'duration_seconds':SECONDS,'width':1200,'height':HEIGHT,
          'meaning':'Illustrative Euler trajectory, not recorded inference. Conditions prefill once; layerwise cached K/V condition every action-expert call. Measured result labels and bar endpoints remain fixed; fills reveal their ratios.',
          'trajectory_file':'specs/method-trajectory.json',
          'scope':'Layer bands denote repeated MoT layers, not a three-layer architecture. Conceptual conditioning paths omit model-specific auxiliary conditioning.',
          'cache_visualization':'Paired K/V slots prefill once. Cache border, slots and attention paths pulse on each action-expert read; this does not represent WM/VLM recomputation.',
          'action_projection_visualization':'Each action-expert layer explicitly shows Q, K and V. All three light together when that layer recomputes projections from the current action tokens, on every call; action K/V are not cached across denoising rounds. Empty slots precede computation; labels appear layer by layer after condition prefill and reset at the next call.',
          'cache_style_source':'specs/method-conditioning.json',
          'success_fill_easing':'RoboTwin step 1/2/4/8/10 success ratios, interpolated; visual fill only for other benchmarks',
          'latency_arrow_reveal_seconds':[7.0,7.65],
          'conditioning_seconds':CALL_START,'expert_call_seconds':CALL_SECONDS,
          'full_policy_speedup_claim':False,'script':'scripts/build_method_animation.py'}
    (SPEC/'method-animation.json').write_text(json.dumps(meta,indent=2)+'\n')
    (SPEC/'method-trajectory.json').write_text(json.dumps({
        'kind':'illustrative_not_measured','update':'x_next = x + delta_sigma * velocity',
        'schedule':'sigma = 5*u/(1+4*u), u = 1-k/10',
        'note':'Declining corrections are chosen for legibility, not guaranteed by flow matching.',
        **TRACE},indent=2)+'\n')
    print('Built paper-derived method animation and static SVG/PNG.')


if __name__=='__main__':main()
