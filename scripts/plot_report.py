from report_paths import *
import pandas as pd, numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ink='#152f43';pal=['#086e82','#cc5929','#544598']
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b6c7d0','text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink})
def publish(fig,name,title,note):
 fig.suptitle(title,x=.03,y=.975,ha='left',fontsize=15,weight='bold')
 fig.text(.03,.023,note,fontsize=9,ha='left',color='#344e62')
 fig.tight_layout(rect=[.02,.065,.99,.92])
 fig.savefig(G/(name+'.png'),dpi=300)
 plt.close(fig)
def clean(ax,axis='y'):
 ax.grid(axis=axis,color='#dfe7eb',linewidth=.7);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
df=pd.read_csv(REF/'tables'/'metrics.csv').query("scenario=='full'").set_index('model_id')
keys=['persistence','ridge']+[f'{m}_seed{s}' for m in ('gru','lstm','usad') for s in [42,43,44]]
colors=['#637988']*2+[x for x in pal for _ in range(3)]
fig,axes=plt.subplots(1,3,figsize=(11.1,5.7),sharey=True)
for ax,(k,title,top) in zip(axes,[('event_f1','Event F1',.9),('event_recall','Event Recall',1.05),('normal_fa_events_per_hour','Báo giả / giờ bình thường',5.65)]):
 vals=df.loc[keys,k];ax.barh(range(11),vals,color=colors,height=.59)
 for i,v in enumerate(vals):ax.text(v+top*.02,i,f'{v:.3f}'.replace('.',','),va='center',fontsize=9)
 ax.set(xlim=(0,top),ylim=(10.65,-.65));ax.set_title(title,loc='left',weight='bold',fontsize=11)
 ax.xaxis.set_major_locator(MaxNLocator(5));clean(ax,'x')
axes[0].set_yticks(range(11),[k.upper().replace('_SEED',' ') if '_' in k else k.title() for k in keys])
publish(fig,'so_sanh_11_cau_hinh','HAI 21.03   /   Kết quả trên 50 sự kiện của năm phiên test','401.855 target  •  Q99,9 riêng theo cấu hình  •  USAD quan sát cả mẫu hiện tại khi tái tạo, GRU và LSTM dự báo từ quá khứ.')
fig,ax=plt.subplots(figsize=(8.6,4.6))
for s,c in zip([42,43,44],pal):
 d=pd.read_csv(H/f'usad_seed{s}.csv')
 ax.plot(d.epoch,d.validation_mean_score,label=f'Seed {s}',color=c,lw=2,marker='o')
ax.set(xticks=[1,2,3,4],xlabel='Epoch',ylabel='Điểm tái tạo trung bình',yscale='log')
ax.legend(frameon=False,loc='upper left');clean(ax)
publish(fig,'usad_validation','USAD   /   Điểm validation trên train3','Trục dọc logarit  •  Cả ba seed chọn epoch 1 và dừng tại epoch 4. Điểm càng thấp càng tốt.')
if all((H/f'NEW_RUN_{s}/training.json').exists() for s in [42,43,44]):
 for key,title,out in [('train_loss_mse','MSE trên train1 và train2','train_mse'),('val_mean_rmse_s5','RMSE trung bình trên train3','val_rmse')]:
  fig,axes=plt.subplots(3,1,figsize=(9.3,7.5),sharex=True)
  for ax,s,c in zip(axes,[42,43,44],pal):
   base=H/f'NEW_RUN_{s}';cfg=read(base/'training.json')['result'];d=pd.read_csv(base/'training_history.csv')
   best=cfg['best_epoch'];stop=cfg['stop_epoch']
   ax.plot(d.epoch,d[key],color=c,lw=1.8,marker='.',ms=5)
   for ep,marker in [(best,'o'),(stop,'X')]:
    ax.scatter(ep,d[key].iloc[ep-1],s=52,color=c,marker=marker,zorder=4)
    ax.axvline(ep,color=c,ls=':',lw=1)
   ax.set_title(f'Seed {s}     •     Tốt nhất {best}     /     Dừng {stop}',fontsize=10,weight='bold',loc='left')
   clean(ax);ax.xaxis.set_major_locator(MaxNLocator(integer=True))
  axes[-1].set_xlabel('Epoch')
  publish(fig,'NEW_RUN_'+out,'GRU W30   /   NEW_RUN   /   '+title,'Học bổ sung  •  Tròn = checkpoint validation tốt nhất, dấu X = epoch dừng  •  Stride 5  •  Tách khỏi benchmark gốc.')

print('files',[f.name for f in G.glob('*.png')])
from report_paths import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
ink='#173247'
fig,ax=plt.subplots(figsize=(10,3.65))
ax.set_xlim(-9.7,32);ax.set_ylim(-1.8,4.2);ax.axis('off')
ax.text(-9.4,3.53,'Căn chỉnh mẫu tại thời điểm chấm t',fontsize=16,weight='bold',color=ink)
for x,label in [(0,'t − 30'),(1,'t − 29'),(29,'t − 1'),(30,'t')]:
 ax.text(x+.5,2.74 if x in (0,30) else 2.33,label,ha='center',fontsize=10,color=ink)
for y,name,l,h,c in [(1.5,'GRU / LSTM',0,30,'#096877'),(.35,'USAD',1,31,'#66528c'),(-.8,'Loại trùng',0,31,'#52697b')]:
 ax.text(-9.4,y,name,fontsize=11,weight='bold',va='center',color=c)
 for i in range(31):
  ax.add_patch(Rectangle((i,y-.32),.97,.64,ec='white',lw=.8,facecolor=c if l<=i<h else '#e0e8ea'))
 if y==1.5:ax.add_patch(Rectangle((30,y-.32),.97,.64,facecolor='#cc5929'))
ax.text(-9.4,-1.61,'Mỗi ô ứng với một giây. Ô cam là đích dự báo. USAD tái tạo cả mẫu t. Chỉ giữ cửa sổ khi cả 31 hàng đều không trùng.',fontsize=9.4,color=ink)
fig.tight_layout()
fig.savefig(G.parent/'diagrams/alignment.png',dpi=300)
fig.savefig(G.parent/'diagrams/alignment.svg')
print('diagram exported')
