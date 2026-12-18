"""Build uncompressed diagrams.net drawings and render their mxCells with PyMuPDF."""
import base64,json,math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pymupdf as pdf
P=Path(__file__).resolve().parent
rows=json.loads((P/'sample_cases.json').read_text())
fields=np.load(P/'sample_density.npz')
ink='#173954';green='#007768';red='#cc402c';gold='#b17a1f';light='#e8f1f6'
def start(title,h):
 global doc,root
 doc=ET.Element('mxfile',host='app.diagrams.net')
 model=ET.SubElement(ET.SubElement(doc,'diagram',name=title,id='domain'),'mxGraphModel',page='1',pageWidth='1000',pageHeight=str(h),background='#ffffff')
 root=ET.SubElement(model,'root')
 ET.SubElement(root,'mxCell',id='0');ET.SubElement(root,'mxCell',id='1',parent='0')
def cell(x,y,w,h,fill,stroke='none',t='',extra=''):
 c=ET.SubElement(root,'mxCell',id=str(len(root)),parent='1',vertex='1',value=t,style=f'fillColor={fill};strokeColor={stroke};{extra}')
 ET.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'})
def txt(x,y,t,size=23,col=ink,w=620):
 cell(x,y-size*.65,w,size*1.3,'none',t=t,extra=f'text;align=left;spacing=0;fontSize={size};fontColor={col};fontFamily=Arial;')
def arrow(x,y,u,v):
 c=ET.SubElement(root,'mxCell',id=str(len(root)),parent='1',edge='1',style=f'endArrow=block;endFill=1;strokeWidth=3;strokeColor={red};')
 g=ET.SubElement(c,'mxGeometry',relative='1',**{'as':'geometry'})
 for i,j,k in [(x,y,'sourcePoint'),(u,v,'targetPoint')]:ET.SubElement(g,'mxPoint',x=str(i),y=str(j),**{'as':k})
def grid(x,y,s,n,border):
 cell(x,y,s,s,'#f6fafc',border)
 for i in range(1,n):
  cell(x+i*s/n,y,.7,s,'#bcd1de');cell(x,y+i*s/n,s,.7,'#bcd1de')
def bc(x,y,s,r):
 grid(x,y,s,64 if s>200 else 4,'#829bac')
 for key in ['support','load']:
  dense=len(r[key])>10
  for i,(a,b,u,v) in enumerate(r[key]):
   X=x+s*a/r['n'];Y=y+s*(1-b/r['n'])
   if key=='support':
    d=6 if dense else 13
    w=d if v else 4;h=d if u else 4
    cell(X-w/2,Y-h/2,w,h,green)
   else:
    if not dense or i%5==0 or i==len(r[key])-1 or math.dist((a,b),r[key][i-1][:2])>2:
     scale=s*(.14 if dense else .18)/math.hypot(u,v)
     dx,dy=scale*u,-scale*v
     if x-5<=X+dx<=x+s+5 and y-5<=Y+dy<=y+s+5:arrow(X,Y,X+dx,Y+dy)
     else:arrow(X-dx,Y-dy,X,Y)
    d=5 if dense else 9
    cell(X-d/2,Y-d/2,d,d,red,extra='ellipse;')
def save(name):
 path=P/(name+'.drawio')
 ET.indent(doc);ET.ElementTree(doc).write(path,encoding='utf-8')
 model=ET.parse(path).find('.//mxGraphModel')
 out=pdf.open();p=out.new_page(width=1000,height=int(model.get('pageHeight')))
 def rgb(c):return None if c=='none' else tuple(bytes.fromhex(c[1:])[i]/255 for i in range(3))
 def point(g):return pdf.Point(float(g.get('x')),float(g.get('y')))
 for c in model.findall('.//mxCell')[2:]:
  st=c.get('style');a=dict(t.split('=',1) for t in st.split(';') if '=' in t)
  g=c[0];line=rgb(a['strokeColor'])
  if c.get('edge'):
   u,v=map(point,g);d=(v-u)/abs(v-u);b=v-d*10;l=pdf.Point(-d.y,d.x)*5
   p.draw_line(u,b,color=line,width=3);p.draw_polyline([b+l,v,b-l,b+l],fill=line,color=line)
   continue
  x,y,w,h=[float(g.get(k)) for k in ['x','y','width','height']]
  rect=pdf.Rect(x,y,x+w,y+h)
  if c.get('value'):
   t=c.get('value');sz=float(a['fontSize'])
   font='china-s' if any(ord(i)>255 for i in t) else 'helv'
   p.insert_text((x,y+h/2+.34*sz),t,fontname=font,fontsize=sz,color=rgb(a['fontColor']))
  elif 'image' in a:p.insert_image(rect,stream=base64.b64decode(a['image'].split(',')[1]))
  else:(p.draw_oval if 'ellipse;' in st else p.draw_rect)(rect,color=line,fill=rgb(a['fillColor']))
 out.subset_fonts();out.save(path.with_suffix('.pdf'),deflate=True,garbage=4)
 p.get_pixmap(matrix=pdf.Matrix(2,2)).save(path.with_suffix('.png'))
start('设计域及网格',400)
bc(42,57,288,rows[0])
txt(42,24,'设计域与边界条件',26,w=310)
txt(12,58,'1',w=25);txt(12,344,'0',w=25);txt(319,370,'1',w=25)
txt(12,190,'y',w=25);txt(184,371,'x',w=25)
cell(258,93,36,36,'#ffe19a',gold)
txt(63,111,'uy = 0',21,green,120);txt(66,322,'ux = uy = 0',21,green,130)
txt(138,190,'v = 0.1773',22,w=160);txt(252,291,'f',25,red,40)
for x,n in [(400,8),(720,32)]:
 txt(x+39,24,f'{8*n} × {8*n} mesh',26,w=235);grid(x,75,248,n,gold)
 txt(x+44,362,f'{n} × {n} elements',23,w=215)
save('design_domain')
for k,name in enumerate(['dataset_examples','dataset_transfer']):
 start(name,424)
 for i in range(6):
  r=rows[6*k+i];y=(i//3)*216;x=10+337*(i%3)
  if i%3==0:
   cell(0,y,1000,40,light)
   txt(14,y+20,r['dataset']+f"     {r['n']} × {r['n']}",26,w=345)
  else:
   cell(x-16,y+50,1.5,154,'#c0d1dc')
  y+=52
  bc(x,y,148,r)
  rho=fields[r['key']][::-1];n=len(rho)
  png=pdf.Pixmap(pdf.csGRAY,n,n,np.rint(255*(1-rho)).clip(0,255).astype('uint8').tobytes(),0).tobytes()
  cell(x+160,y,148,148,'none',extra='shape=image;image=data:image/png,'+base64.b64encode(png).decode()+';')
  cell(x+160,y,148,148,'none','#829bac')
 save(name)
