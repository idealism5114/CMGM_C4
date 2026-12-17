from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
import numpy as np
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans'})
D=Path(__file__).parent
ink='#182d43'; gray='#476077'; blue='#2461a4'; teal='#08796f'; orange='#b2511e'; purple='#72449d'
cols=[blue,'#3d839b',teal,purple]
def txt(x,y,s,n=16,c=ink,b=False,align='center'):
    ax.text(x,y,s,fontsize=n*.72,color=c,ha=align,va='center',weight='bold' if b else 'normal',zorder=6)
def box(x,y,w,h,fc='white',ec='#adbdcb',r=8,l=1.3):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=fc,ec=ec,lw=l,zorder=1))
def line(points,c=gray,arrow=True,dash=False,l=1.7):
    x,y=zip(*points)
    ax.plot(x,y,color=c,lw=l,ls=(0,(3,3)) if dash else '-',zorder=3)
    if arrow:ax.add_patch(FancyArrowPatch(points[-2],points[-1],color=c,arrowstyle='-|>',lw=0,mutation_scale=15,shrinkA=0,shrinkB=0,zorder=4))
def go(x,y,u,v,c=gray):line([(x,y),(u,v)],c)
def dot(x,y,c,r=5):ax.add_patch(Circle((x,y),r,fc=c,ec='white',lw=1,zorder=5))
def panel(x,y,w,h,title,c,fc):
    box(x,y,w,h,fc,c,10,1.2);txt(x+15,y+24,title,19,c,True,'left')
def block(x,y,w,h,a,b,c=blue):
    box(x,y,w,h,'white',c);txt(x+w/2,y+h/2-12,a,16,c,True);txt(x+w/2,y+h/2+13,b,15)
def graph(x,y,k):
    xy=np.array([[-34,2],[-14,-25],[20,-22],[36,6],[9,25],[-21,25],[0,0]])+[x,y]
    for a,b in [(0,1),(1,2),(3,4),(4,5),(5,0),(6,k),(6,k+2),(6,k+3),(1,4),(3,2)]:
        line([xy[a],xy[b]],'#80aaa9',False,l=1.3)
    for i,(u,v) in enumerate(xy): dot(u,v,[blue,teal,orange][i%3],6)
def make(v):
    global ax
    four=v==4
    fig=plt.figure(figsize=(16,8.3));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,1600),ylim=(830,0));ax.axis('off')
    txt(14,31,'ST V'+str(v),30,ink,True,'left')
    txt(138,32,'Regime-aware sparse routing for five-day returns' if four else 'Horizon-conditioned dense routing for multi-horizon returns',23,ink,False,'left')
    txt(1585,32,'US-Market V1     /     32 commodity futures',17,gray,False,'right')
    panel(12,66,216,634,'(a)  Market panel',gray,'#f3f6f9')
    for i,(name,num,c) in enumerate([('Equities',701,blue),('Fixed income',38,teal),('Futures',32,orange)]):
        y=125+106*i
        txt(28,y,name,17,c,True,'left');txt(210,y,str(num),17,c,True,'right')
        box(28,y+17,182,60,'white','#cbd8e1',4)
        for j in range(3):
            z=np.random.default_rng(i*4+j).normal(size=60).cumsum()
            ax.plot(np.linspace(34,204,60),y+71-47*(z-z.min())/np.ptp(z),color=c,alpha=1-j*.29,lw=1.2)
    txt(120,444,'60 trading days',17,ink,True)
    txt(120,472,'28 features + 28 masks',15)
    go(120,488,120,512)
    block(26,513,188,85,'Market encoders','56 → 64 per node',gray)
    go(120,598,120,620)
    txt(120,641,'Encoded tokens X',17,ink,True)
    txt(120,671,'60 × 771 × 64',17)
    panel(262,66,630,316,'(b)  Temporal dynamics',blue,'#eff6fd')
    panel(262,404,630,296,'(c)  Regime-conditioned spatial graph',teal,'#edf8f5')
    line([(228,555),(245,555),(245,180),(278,180)])
    line([(245,555),(245,610),(278,610)]);dot(245,555,gray,4)
    block(279,130,175,100,'Market pooling','Attention + std.')
    go(454,180,480,180)
    box(481,121,182,118,'white',blue)
    txt(572,143,'Causal Transformer',15,blue,True)
    for j in range(5):
        for i in range(5):
            ax.add_patch(Rectangle((507+i*10,157+j*10),9,9,fc=plt.cm.Blues(.4+.5*((j+i)%4)/3) if i<=j else '#e2ebf4',ec='none'))
    txt(605,178,'2 layers',15);txt(605,198,'4 heads',15);txt(572,222,'128-D history',15)
    go(663,180,694,180,blue)
    block(695,139,180,82,'Macro  M','Last state → 64',blue)
    line([(677,180),(677,254),(379,254),(379,272)],blue);dot(677,180,blue,4)
    block(279,273,200,86,'Markov filter','3 regime probabilities',blue)
    go(479,316,517,316,blue)
    box(518,273,357,86,'white',cols[1])
    txt(697,291,'Commodity dynamics  →  Micro  U',16,cols[1],True)
    txt(697,328,r'$u_{i,t}=\sum_{k=1}^{3}\pi_{t,k}\, f_k(h_t,x_{i,t},e_i,u_{i,t-1})$',17)

    line([(379,359),(379,392),(552,392)],orange,False,True);line([(606,392),(797,392),(797,459)],orange,True,True)
    box(552,381,54,22,'white','white',0,0);txt(579,392,r'$\pi_T$',17,orange,True)
    box(279,460,245,91,'white',teal)
    for j in range(3):graph(324+77*j,497,j)
    txt(401,537,'3 learned graph priors',15,teal,True)
    go(524,503,542,503,teal)
    box(543,460,332,91,'white',teal)
    txt(709,483,'Mix directed adjacency matrices',16,teal,True)
    txt(709,521,r'$A_T=\Sigma_{k=1}^{3}\pi_{T,k}\,A^{(k)}$',20)
    block(279,572,201,81,'Temporal pooling','Node attention + ID',teal)
    go(480,610,501,610,teal)
    block(502,572,204,81,'Edge-aware MixHop','2 blocks · 8 heads',teal)
    go(603,551,603,572,teal)
    go(706,610,725,610,teal)
    block(726,572,149,81,'Spatial  S','32 futures',teal)
    txt(577,677,'Each block combines 0-, 1- and 2-hop messages using the graph prior.',15,teal)
    panel(923,66,262,634,'(d)  Four experts',purple,'#f7f3fb')
    for yy,cc in [(180,blue),(316,cols[1]),(610,teal)]:go(892,yy,923,yy,cc)
    txt(1054,132,'Feature construction',16,purple,True)
    txt(1054,165,r'$T=\mathrm{MLP}([M,U])$',18)
    txt(1054,199,r'$I=\mathrm{MLP}([T,S,T\odot S])$',17)
    line([(938,222),(1170,222)],'#cabbdf',False,l=1)
    txt(1054,247,'Independent heads',16,purple,True)
    txt(1054,273,'Add commodity ID to each',15)
    for j,(name,k) in enumerate(zip(['Macro','Micro','Spatial','Interaction'],'MUSI')):
        y=297+j*66;c=cols[j]
        box(938,y,232,51,'white',c,6)
        txt(948,y+25,name,16,c,True,'left')
        txt(1082,y+25,r'$'+k+'$',17,c)
        go(1098,y+25,1125,y+25,c)
        txt(1147,y+25,r'$s_'+str(j+1)+'$',18,c)
    txt(1054,581,'Each head',16,ink,True)
    txt(1054,609,'64 → 32 → '+('1' if four else '4'),17)
    txt(1054,647,'One score per expert' if four else 'Four scores per expert',16,purple,True)
    txt(1054,675,'5 trading days' if four else '1, 5, 10 and 20 days',15)
    panel(1216,66,372,634,'(e)  '+('Top-p routing' if four else 'Dense routing'),orange,'#fff6ed')
    go(1185,167,1216,167,purple)
    box(1231,113,342,128,'white',orange)
    txt(1402,136,'Router inputs  ·  '+('330' if four else '336')+' dimensions',17,orange,True)
    txt(1402,164,'[M, U, S, I] + commodity ID',16)
    if four:
        txt(1402,191,'Regime probabilities + 20-day volatility',15)
        txt(1402,216,'Expert scores, std. and range (detached)',15)
    else:
        txt(1402,193,'+ 16-D horizon embedding',16)
        txt(1402,218,'A separate gate for each (commodity, h)',15)
    go(1402,241,1402,260,orange)
    block(1231,261,342,68,'MLP + softmax','330 → 128 → 64 → 4' if four else '336 → 64 → 4',orange)
    go(1402,329,1402,347,orange)
    box(1231,348,342,157,'white',orange)
    txt(1402,370,'Sort by probability  ·  p = 0.70' if four else 'Retain all four experts',16,orange,True)
    for j,(val,k) in enumerate(zip([.42,.31,.17,.10] if four else [.28,.17,.32,.23],[3,0,2,1] if four else range(4))):
        x=1284+j*79; c=cols[k] if not four or j<2 else '#b8c3ce'
        ax.add_patch(Rectangle((x-19,452-val*125),38,val*125,color=c))
        txt(x,442-val*125,f'{val:.2f}',14,c if j<2 or not four else gray)
        txt(x,466,'MUSI'[k],14,c,True)
    txt(1402,490,'Example: 0.42 + 0.31 ≥ p → renormalize' if four else 'Example weights at one horizon',15)
    go(1402,505,1402,529,orange)
    go(1185,553,1230,553,purple)
    box(1231,530,342,69,'white',orange);txt(1402,548,'Weighted sum + return rescaling',16,orange,True)
    txt(1402,578,r'$\hat y_i=\sigma_i\Sigma_{k\in S_p} w_{ik}s_{ik}$' if four else r'$\hat y_{ih}=\sigma_{ih}\Sigma_{k=1}^{4} w_{ihk}s_{ihk}$',18)
    go(1402,599,1402,619,orange)
    box(1231,620,342,65,ink,ink)
    txt(1402,641,'5-day cumulative returns' if four else 'Multi-horizon cumulative returns',17,'white',True)
    txt(1402,668,'32 commodities' if four else '4 horizons × 32 commodities',16,'white')
    box(12,718,1576,63,'#f1f4f8','#bcc8d3')
    txt(32,749,'Training only',18,ink,True,'left')
    txt(203,749,'5-day MAE   +   expert MAE   +   router KL (before truncation)   +   cross-sectional IC loss   +   regime KL' if four else 'Commodity-macro MAE across 1, 5, 10 and 20 days   (weights 0.15, 0.55, 0.15, 0.15)   +   regime KL',18,ink,False,'left')
    txt(15,805,'Illustrative traces, graphs and gate weights',15,gray,False,'left')
    txt(1584,805,'π = regime probabilities      •      ⊙ = elementwise product      •      σ = training-set return standard deviation',15,gray,False,'right')
    for ext in ['svg','pdf','png']:fig.savefig(D/f'ST_V{v}.{ext}',dpi=300)
    fig.savefig(D/f'preview{v}.png',dpi=85);plt.close(fig)
for v in (3,4):make(v)
