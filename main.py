from bisect import bisect_left as bl
from math import log
from statistics import median as M
import json,os
I,N,L,S,U="insufficient_data","no_change",len,sorted,sum
D=lambda a,m:1.4826*M([abs(x-m)for x in a])
F=lambda a:D([y-x for x,y in zip(a,a[1:])],0)
def classify_series(ts,vs):
 if L(vs)<15:return I,None
 sv=S(vs);n=L(sv);b_=bs=0
 for i in range(2,n-3):
  l,h=sv[i],sv[i+1];ml,mh=sv[i>>1],sv[i+n+1>>1];r=mh/ml
  if h>1.35*l and l-sv[i//10]<=(mh-ml)*.25 and r>=3+(ml>.25)*2 and(c:=h/l*r)>bs:bs,b_=c,.5*(l+h)
 ta,va=zip(*((t,v)for t,v in zip(ts,vs)if v>b_))
 if(la:=L(ta))<15 or ta[-1]-ta[0]<14:return I,None
 lv=[log(v)for v in va];th=max(.7,4.5*F(lv))
 tc,vc=zip(*((ta[i],va[i])for i,x in enumerate(lv)if(i and abs(x-lv[i-1])<=.42)or(i<la-1 and abs(x-lv[i+1])<=.42)or abs(x-M(lv[max(0,i-4):i+5]))<=th))
 if(lt:=L(tc))<12 or tc[-1]-tc[0]<14:return I,None
 bt,bv,i=[],[],0
 while i<lt:
  e=tc[0]+int(tc[i]-tc[0])+1;j=i
  while i<lt and tc[i]<e:i+=1
  bt+=M(tc[j:i]),;bv+=M(vc[j:i]),
 if(nb:=L(bt))<4:return N,None
 mb=max(F(bv),1e-6)
 def G(a):s=S(a[::max(1,L(a)//80)]);k=L(s);b=s[k>>1];return b,max(D(s,b),mb,.02*b),s[k//5],s[k*9//10]
 st=max(1,nb//80);R=range(2,nb-2);bc=ob=0
 V=lambda t:5<(i:=bl(ta,t))<la-6 and ta[i-1]-ta[0]>=10-1e-9 and ta[-1]-ta[i]>=14-1e-9
 T=lambda k:.5*(bt[k-1]+bt[k])
 for k in S({*R[::st],*S(R,key=bv.__getitem__)[-6:]}):
  if V(T(k)):
   b0,m0,p2,p9=G(bv[:k]);b1,m1,q2,_=G(q:=bv[k:]);pk,ep=max(q),M(w:=q[:3])
   if ep>b0+1.5*m0 and(pk>b0+max(.25*b0,4*m0)and ep>1.2*b0 or b1>=1.16*b0 and(b1-b0)**2>=16*(m0*m0+m1*m1)/min(k,nb-k,12))and not(k>3 and max(b1,ep)<=1.12*p9 and q2<=1.25*p2):
    bc=bc or k
    if not ob and min(w)>b0+max(.16*b0,2.4*m0):ob=k
 if not bc:
  for tk in 6,5,4,3,2:
   pv,tv=vc[:-tk],vc[-tk:];b0,m0,*_=G(pv)
   if min(tv)>b0+max(.22*b0,2.8*m0)>=pv[-1]:ia=bl(ta,tc[-tk]);mt=M(tv);return(N if(ta[ia]-ta[ia-1]>=1.2 and tv[-1]<=tv[0]*.92)or U(v>=mt*.88 for v in pv)>max(3,.1*(lt-tk))else I),None
  return N,None
 oa=T(ob:=ob or bc);pt,pv=bt[ob:],bv[ob:];b0,m0,*_=G(bv[:ob]);q=nb-ob;pk=max(pv);ts=max(pv.index(pk)+1,q*13//20);t=q//3
 if ts<q and pk>b0+max(.2*b0,3*m0)and pk-M(pv[ts:])>=.62*(pk-b0):return"spike_recovery",oa
 lv=pv[min(t,bl(pt,pt[0]+6)):];h=L(lv)>>1;q3=M(pv[2*t:])
 sr=h and M(lv[h:])-M(lv[:h])>max(.12*(q3-b0),2.5*mb,.08*M(lv))and q3>=.95*M(pv[t:2*t])
 tn=oa;l0,l1=bl(bt,oa-(11 if sr else 17)-st),bl(bt,oa+(16 if sr else 22));bs=1e99
 for k in range(max(2,l0+3),min(nb-2,l1-4,bl(bt,oa+8)+1)):
  if V(c:=T(k)):
   yq,xq=bv[k:l1],bt[k:l1];bp=U(bv[l0:k])/(k-l0);e0=U((y-bp)**2 for y in bv[l0:l1])
   for p in((1,2)if sr else(.01,11)):
    us=[(x-c)**p if sr else min(1,(x-c)/p)for x in xq];w=U((y-bp)*u for y,u in zip(yq,us));se=e0-(w>0 and w*w/U(u*u for u in us))
    if p<1:s0=se
    elif p>9:se+=8*s0/(l1-l0)
    if w>0 and se<bs:bs,tn=se,c
 return("sustained_rise"if sr else"step_stable"),tn
if __name__=="__main__":
 e=os.getenv;i,o=e("MAKEFUN_INPUT_DIR","/input"),e("MAKEFUN_OUTPUT_DIR","/output");os.makedirs(o,511,1)
 for f in os.listdir(i):
  if f[-3:]==".in":d=json.load(open(i+"/"+f));l,x=classify_series(d["timestamps"],d["values"]);json.dump({"label":l,"onset_time":x},open(f"{o}/{f[:-3]}.out","w"))
