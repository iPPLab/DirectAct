"""Build paper-backed training and real-robot panels for the homepage.

Requires ffmpeg and system librsvg/cairo. Robot thumbnails are extracted from
the existing approved film, never synthesized. Run from any working directory.
"""
import base64
from paper_palette import FM_FILL, DIRECT_FILL, FM_TEXT, DIRECT_TEXT, ENDPOINT_LINE, MEAN_LINE
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as E

from svg_media import NS, element, text, rasterize

MEDIA=Path(__file__).resolve().parents[1]/'docs/media'
DATA=json.loads((MEDIA/'web-results.json').read_text())
INK,MUTED='#182839','#596B7C'


def canvas(height):
    r=E.Element('{'+NS+'}svg',{'width':'1200','height':str(height),
        'viewBox':f'0 0 1200 {height}','font-family':'DejaVu Sans, sans-serif'})
    element(r,'rect',width=1200,height=height,fill='white')
    return r


def save(root,name,height):
    svg=E.tostring(root,encoding='utf-8')
    (MEDIA/f'{name}.svg').write_bytes(svg)
    rasterize(svg,MEDIA/f'{name}.png',1200,height,scale=1.5)


def training():
    root=canvas(440)
    text(root,24,36,'Lower training cost than MeanFlow.',size=29,weight='bold')
    text(root,24,65,'Endpoint FM, MeanFlow and DirectAct generate actions in one expert call.',size=17,color=MUTED)
    for column,row in enumerate(DATA['training_cost']):
        x=24+column*600
        element(root,'rect',x=x,y=88,width=552,height=300,rx=14,fill='#F7F8FB')
        text(root,x+20,119,row['setting'],size=23,weight='bold')
        text(root,x+20,144,row['hardware']+' · seconds / training update ↓',size=15,color=MUTED)
        max_value=max(row[k] for k in ['flow_matching','endpoint_fm','meanflow','directact'])
        for i,(key,label,color) in enumerate([('flow_matching','FlowMatching',FM_FILL),
                ('endpoint_fm','Endpoint FM',ENDPOINT_LINE),('meanflow','MeanFlow',MEAN_LINE),
                ('directact','DirectAct',DIRECT_FILL)]):
            label_color={'directact':DIRECT_TEXT,'flow_matching':FM_TEXT}.get(key,INK)
            y=164+i*41;value=row[key];width=268*value/max_value
            text(root,x+20,y+17,label,size=17,color=label_color,weight='bold' if key=='directact' else 'normal')
            element(root,'rect',x=x+163,y=y,width=268,height=24,rx=3,fill='#EAEDEF')
            element(root,'rect',x=x+163,y=y,width=width,height=24,rx=3,fill=color)
            text(root,x+452,y+18,f'{value:.3f}',size=18,weight='bold' if key=='directact' else 'normal',color=label_color)
        saving=(1-row['directact']/row['meanflow'])*100
        text(root,x+20,362,f'{saving:.1f}% less time per update vs. MeanFlow',size=19,color=DIRECT_TEXT,weight='bold')
    text(root,24,427,"Close to FlowMatching's training cost. No teacher distillation.",size=20,color=DIRECT_TEXT,weight='bold')
    save(root,'training-cost',440)


def robots():
    root=canvas(690)
    text(root,24,36,'Similar averages. Different task strengths.',size=29,weight='bold')
    text(root,24,65,'Franka · 50 trials per task and method · bold: best · underline: second',size=17,color=MUTED)
    sources=[]
    for row,caption in enumerate(['Grasping · DirectAct leads in these tasks',
                                   'Alignment · FlowMatching leads in these tasks']):
        text(root,24,102+row*276,caption,size=20,weight='bold',color=DIRECT_TEXT if row==0 else FM_TEXT)
    for i,task in enumerate(DATA['franka_tasks']):
        x=24+(i%2)*600;y=117+(i//2)*276
        element(root,'rect',x=x,y=y,width=552,height=233,rx=14,
                fill='#FAF8FC' if i<2 else '#F7F9FC',stroke='#E2E6EE')
        text(root,x+18,y+32,task['name'],size=23,weight='bold')
        thumbnail=MEDIA/f'franka-task-{task["id"]}.jpg'
        # Right-hand DirectAct main-camera view from the approved side-by-side
        # video. No model comparison is inferred from a selected frame.
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-ss',str(task['video_seconds']),
            '-i',str(MEDIA/'real-world-demo.mp4'),'-frames:v','1',
            '-vf','crop=888:672:984:248,scale=480:-2','-q:v','3','-threads','1',str(thumbnail)],check=True)
        blob=base64.b64encode(thumbnail.read_bytes()).decode()
        picture=element(root,'image',x=x+18,y=y+49,width=218,height=165,
                        preserveAspectRatio='xMidYMid meet')
        picture.set('{http://www.w3.org/1999/xlink}href','data:image/jpeg;base64,'+blob)
        for j,(key,label,color) in enumerate([('fm','FlowMatching',FM_TEXT),('directact','DirectAct',DIRECT_TEXT)]):
            yy=y+70+j*77;v=task[key];best=v==max(task['fm'],task['directact'])
            text(root,x+258,yy,label,size=16,color=color)
            text(root,x+258,yy+35,f'{100*v/task["total"]:.0f}%',size=31,
                 color=color,weight='bold' if best else 'normal',
                 text_decoration='none' if best else 'underline')
            text(root,x+380,yy+34,f'{v}/{task["total"]}',size=18,color=MUTED)
        delta=100*(task['directact']-task['fm'])/task['total']
        text(root,x+258,y+215,f'DirectAct {delta:+.0f} pp',size=16,color=DIRECT_TEXT if delta>0 else MUTED)
        sources.append({'file':thumbnail.name,'video_seconds':task['video_seconds'],
            'crop_xywh':[984,248,888,672],'view':'DirectAct main camera; illustrative successful trial',
            'sha256':hashlib.sha256(thumbnail.read_bytes()).hexdigest()})
    text(root,24,673,'Overall: FlowMatching 89.5% · DirectAct 88.5% · 200 trials per method',size=18,color=MUTED)
    save(root,'franka-task-results',690)
    (MEDIA/'specs/franka-task-frames.json').write_text(json.dumps({
        'source_video':'real-world-demo.mp4',
        'source_sha256':hashlib.sha256((MEDIA/'real-world-demo.mp4').read_bytes()).hexdigest(),
        'frames':sources},indent=2)+'\n')


if __name__=='__main__':
    training()
    robots()
    print('Built training-cost and four-task robot panels.')
