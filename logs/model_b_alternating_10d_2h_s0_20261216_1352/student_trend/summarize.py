"""Summarize comparable student gate replays, training windows, and the separate final evaluation."""
import csv
import json
from pathlib import Path
from statistics import mean
from PIL import Image, ImageDraw, ImageFont

out = Path(__file__).resolve().parent
run = out.parent
def read_csv(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write_csv(name, rows):
    with (out / name).open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

clips=read_csv(out/'clips.csv')
assert len(clips)==1036
groups={}
measures=[]
for file in sorted(out.glob('[0-9]*.json')):
    d=json.loads(file.read_text())
    assert d['rollouts']==len(clips)==len(d['outcomes']) and d['weights']=='deployed'
    row=dict(iteration=d['iteration'],trial='B' if '_b' in file.stem else 'A',n=d['rollouts'])
    for k,col in enumerate(('tracking','physical','survival')):
        row[col+'_ok']=sum(item[k] for item in d['outcomes'])
        row[col+'_pct']=100*row[col+'_ok']/d['rollouts']
    for stage,(n,s,p,_) in d['per_stage'].items():
        row[stage+'_n']=n
        row[stage+'_tracking_ok']=s
        row[stage+'_physical_ok']=p
    groups.setdefault(d['iteration'],[]).append(row)
    measures.append(row)
assert [len(rows) for rows in groups.values()]==[1,1,1,2,2,2]
write_csv('checkpoint_results.csv',measures)
records={}
for name in ('train_log','alternating_metrics','shadow_metrics'):
    for r in read_csv(run/(name+'.csv')):
        records.setdefault(int(r['iteration']),{}).update(r)
windows=[]
for end in (5700,6700,7700):
    rs=[row for i,row in records.items() if end-1000<i<=end]
    assert len(rs)==10 and all(float(r['stage'])==3 for r in rs)
    w=dict(start=end-999,end=end)
    for k in ('ep_ret_norm','term_frac','ep_len','sim_rew','action_rms','cosine','dagger_loss','wm_err8','pi_lr','wm_lr','cmd_lr'):
        w[k]=mean(float(r[k]) for r in rs)
    windows.append(w)
write_csv('training_windows.csv',windows)

official=json.loads((run/'eval_student_full.json').read_text())
assert {c['name'] for c in clips}==set(official['per_clip'])
carry=[c for c in clips if c['stage']=='02_carry_move']
failed=set(official['failed'])
bins=[]
for label,lo,hi in [('少于 8 秒',0,400),('8 至不足 20 秒',400,1000),('至少 20 秒',1000,100000)]:
    ids=[c['name'] for c in carry if lo<=int(c['length'])-1<hi]
    bins.append((label,sum(i not in failed for i in ids),len(ids)))
assert sum(a for _,a,b in bins)==376 and sum(b for _,a,b in bins)==501
print(bins)

scale=2
img=Image.new('RGB',(1500*scale,1000*scale),'#F2F5F7')
pen=ImageDraw.Draw(img)
ink='#182F3D'; muted='#4C6571'; blue='#2759B3'; teal='#007665'; warm='#A14729'; rule='#DEE6EB'
def rect(x,y,X,Y,color,r=0):
    pen.rounded_rectangle(tuple(t*scale for t in (x,y,X,Y)),r*scale,fill=color)
def line(points,color,width=1):
    pen.line([(x*scale,y*scale) for x,y in points], fill=color,width=width*scale,joint='curve')
fonts={}
def txt(x,y,s,size=19,color=ink,bold=False,anchor='lm'):
    key=size,bold
    if key not in fonts:
        weight='Bold' if bold else 'Regular'
        fonts[key]=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc',size*scale,index=2)
    pen.text((x*scale,y*scale),s,font=fonts[key],fill=color,anchor=anchor)
txt(48,40,'BLINKMIMIC    /    MODEL B    /    STAGE 3',16,teal,True)
txt(48,88,'学生微调前期跟踪改善，最后 855 轮没有净提升',34,ink,True)
txt(1450,83,'1,036 条动作   ·   10 维指令   ·   种子 0',19,muted,False,'rm')
rect(42,137,1458,569,'white',18)
txt(73,176,'学生全库闭环复测',23,ink,True)
txt(1422,176,'前 3 个检查点各测 1 次，后 3 个各测 2 次。圆点表示均值，竖线表示两次结果的范围。',17,muted,False,'rm')
cx=lambda i:260+(i-4600)*1108/3104
cy=lambda v:495-(v-74)*10.3
rect(cx(6849)-50,208,1420,513,'#F0F6FB',9)
for y in range(75,96,5):
    line([(219,cy(y)),(1421,cy(y))],rule)
    txt(200,cy(y),f'{y}%',16,muted,False,'rm')
for label,k,color in [('物理完成','physical_pct',teal),('严格跟踪','tracking_pct',blue)]:
    points=[(cx(i),cy(mean(r[k] for r in rows))) for i,rows in groups.items()]
    txt(71,points[0][1],label,18,color,True)
    line(points,color,3)
    for ((i,rows),(x,y)) in zip(groups.items(),points):
        vals=[r[k] for r in rows]
        if len(vals)>1:
            for u in vals:
                line([(x-8,cy(u)),(x+8,cy(u))],color,2)
            line([(x,cy(min(vals))),(x,cy(max(vals)))],color,2)
        rect(x-5,y-5,x+5,y+5,color,5)
        txt(x,y-25,f'{mean(vals):.2f}%',18,color,True,'mm')
for i in groups:
    txt(cx(i),533,f'{i:,}',18,muted,False,'mm')
txt(71,533,'训练轮次',17,muted)
rect(42,591,813,937,'white',18)
txt(73,633,'训练日志   /   每 1,000 轮的均值',22,ink,True)
cols=[73,350,490,620,775]
def table_row(y,items,header=False):
    for j,(x,item) in enumerate(zip(cols,items)):
        txt(x,y,item,17 if header else 19, muted if header else ink,False,'rm' if j else 'lm')
table_row(689,['轮次','归一化回报','终止占比','回合步数','动作 RMS'],True)
for j,w in enumerate(windows):
    y=743+52*j
    line([(73,y-26),(778,y-26)],rule)
    table_row(y,[f"{w['start']:,} – {w['end']:,}",f"{w['ep_ret_norm']:.4f}",f"{w['term_frac']:.2%}",f"{w['ep_len']:.1f}",f"{w['action_rms']:.4f}"])
txt(73,900,'训练终止占比按已结束的回合统计，与全库跟踪失败率口径不同。',16,muted)
rect(835,591,1458,937,'white',18)
txt(865,633,'持箱移动   /   末轮正式评估的严格通过率',22,ink,True)
for j,(label,a,b) in enumerate(bins):
    y=707+61*j
    txt(865,y,label,18)
    rect(1032,y-7,1230,y+7,'#ECF0F3',6)
    rect(1032,y-7,1032+198*a/b,y+7,blue if j==0 else warm,6)
    txt(1324,y,f'{a/b:.1%}',20,ink,True,'rm')
    txt(1426,y,f'{a}/{b}',17,muted,False,'rm')
txt(865,900,'持箱移动共 125 条跟踪失败，其中 105 条因箱体位置偏差超过 25 cm。',15,muted)
txt(47,967,'上图使用训练门控评估器及部署权重。右下图来自独立的末轮正式评估，两种评估的结果分开统计。',17,muted)
img.resize((1500,1000),Image.Resampling.LANCZOS).save(out/'student_trend.png')
