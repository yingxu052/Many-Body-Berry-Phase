"""Write the finite-size table, windowed log-linear fits, and vector figure."""
from pathlib import Path
import numpy as np
import csv,json
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

folder=Path(__file__).parent
data=folder/'data'
floor=1e-13
rows=[]
for L in range(6,51,2):
    for m in (-5,-2):
        load=lambda filename:json.loads((data/filename).read_text())
        coarse=load(f'{L}_{m}_12_18_4.json')
        fine=load(f'{L}_{m}_18_28_6.json')
        common=load(f'common_{L}_{m}.json')
        R=-sum((np.array(coarse['legs'][str((a,0))]) for a in (0,1)),np.array(common))/np.pi
        anchor=.5 if m==-2 else 0.
        for j,g in enumerate(('straight','bent')):
            residual=fine[g+'_residual']
            ref=sum(R[:j+1])
            rows.append(dict(L=L,m_over_t=m,geometry=g,lambda_value=.1,physical_C_over_pi=ref+anchor+residual,
                 physical_R_over_pi=ref,subtracted_over_pi=anchor+residual,anchor_over_pi=anchor,
                 residual_over_pi=residual,quadrature_change_over_pi=abs(residual-coarse[g+'_residual']),
                 resolved=abs(residual)>=floor))
def save(name,table):
    with (folder/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=table[0].keys());w.writeheader();w.writerows(table)
save('berry_size_scaling.csv',rows)
fits=[]
for m in (-5,-2):
    for geom in ('straight','bent'):
        for lo,hi in [(16,30),(20,34),(24,36)]+([(30,50)] if m==-5 else []):
            pts=[r for r in rows if r['m_over_t']==m and r['geometry']==geom and lo<=r['L']<=hi and r['resolved']]
            x=np.array([r['L'] for r in pts]); y=np.log(np.abs([r['residual_over_pi'] for r in pts]))
            slope,intercept=np.polyfit(x,y,1)
            fits.append(dict(m_over_t=m,geometry=geom,L_min=lo,L_max=hi,points=len(x),xi_cells=-1/slope,
                             maximum_log_residual=max(abs(y-(slope*x+intercept)))))
save('effective_lengths.csv',fits)
# Draw in PDF points. Blank symbols at the threshold indicate unresolved values.
c=Canvas(str(folder/'scaling.pdf'),pagesize=(720,370))
c.setTitle('Size dependence of the reference-subtracted Berry phase')
def label(x,y,s,size=10,col='#243748',bold=False):
    c.setFillColor(HexColor(col));c.setFont('Helvetica-Bold' if bold else 'Helvetica',size);c.drawString(x,y,s)
label(40,340,'Finite-size error of the reference-subtracted Berry phase',20,bold=True)
label(40,318,'Complex seam pairing, lambda = 0.1    |    Absolute phase error in units of pi',11)
colors=['#12668a','#cc642e']
for im,m in enumerate((-5,-2)):
    left=58+im*349; bottom=68;width=282;height=193
    x=lambda L:left+(L-6)*width/44
    y=lambda v:bottom+(np.log10(v)+13)*height/9
    label(left,280,f'm/t = {m}   |   '+('trivial' if m==-5 else 'Majorana Chern number 2'),13,bold=True)
    for exp in (-13,-10,-7,-4):
        yy=y(10.**exp);c.setStrokeColor(HexColor('#d1d9dc'));c.line(left,yy,left+width,yy)
        label(left-39,yy-3,'1e'+str(exp),9)
    for L in (6,10,20,30,40,50):label(x(L)-4,bottom-16,str(L),9)
    label(left+91,bottom-32,'Torus side length L',10)
    for j,geom in enumerate(('straight','bent')):
        col=HexColor(colors[j]);last=None
        for r in rows:
            if r['m_over_t']!=m or r['geometry']!=geom:continue
            xx=x(r['L']);yy=y(max(abs(r['residual_over_pi']),floor))
            c.setStrokeColor(col);c.setFillColor(col)
            if r['resolved']:
                if last:c.setLineWidth(1);c.line(*last,xx,yy)
                if j:c.circle(xx,yy,2.3,fill=0)
                else:c.rect(xx-1.45,yy-1.45,2.9,2.9,fill=1)
                last=(xx,yy)
            else:
                last=None;c.line(xx-2,yy+2+j*2,xx,yy-1+j*2);c.line(xx,yy-1+j*2,xx+2,yy+2+j*2)
label(40,12,'Blue squares: straight cuts     Orange circles: bent cuts     Open chevrons: below the reporting floor (1e-13).',10)
c.save()
