import sys, numpy as np, pandas as pd, pickle
sys.path.insert(0,'/tmp/amPEPpy')
from amPEPpy.amPEP import score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from Bio import SeqIO
D='/home/user/rea/cloud-gpu/results/dualamp-v6-r5-20261130-f55/'
def load(p): return [(r.id,str(r.seq)) for r in SeqIO.parse(p,'fasta')]
pos=load(D+'v6_test_positives_test.fasta'); weak=load(D+'v6_test_negatives_test.fasta'); mat=load(D+'v6_test_matched_test.fasta')
ind=load('/home/user/rea/cloud-gpu/results/v6-eval-s3b-20261130-f17/gate_c_independent_negatives.fasta')

# amPEPpy training set: replace its long random negatives with length-matched fragments of them.
tp=load('/tmp/amPEPpy/training_data/M_model_train_AMP_sequence.numbered.fasta')
tn=load('/tmp/amPEPpy/training_data/M_model_train_nonAMP_sequence.numbered.randomsubsample.fasta')
rng=np.random.default_rng(7)
tn_short=[]
for _,(i,s) in enumerate(tn):
    L=int(rng.integers(15,51))
    if len(s)<=L: tn_short.append((i,s)); continue
    st=int(rng.integers(0,len(s)-L+1)); tn_short.append((i,s[st:st+L]))
ln=[len(s) for _,s in tn_short]; lp=[len(s) for _,s in tp]
print(f'before: amPEPpy neg median len {np.median([len(s) for _,s in tn]):.0f}  after {np.median(ln):.0f} (pos median {np.median(lp):.0f})')

def build(recs,cls,tag):
    with open(f'/tmp/amp/{tag}.fa','w') as fh:
        for i,(_,s) in enumerate(recs): fh.write(f'>{tag}{i}\n{s}\n')
    with open(f'/tmp/amp/{tag}.fa') as fh: df=score(fh)
    df['classi']=cls; return df
tr=pd.concat([build(tp,1,'tpos'), build(tn_short,0,'tneg')]).sample(frac=1.0,random_state=42)
clf=RandomForestClassifier(n_estimators=160,oob_score=True,random_state=42,n_jobs=-1)
clf.fit(tr.drop(columns=['classi']),tr.classi)
print('length-matched amPEPpy oob:',round(clf.oob_score_,4))
def scr(recs,tag):
    with open(f'/tmp/amp/{tag}.fa','w') as fh:
        for i,(_,s) in enumerate(recs): fh.write(f'>{tag}{i}\n{s}\n')
    with open(f'/tmp/amp/{tag}.fa') as fh: df=score(fh)
    return clf.predict_proba(df)[:,1]
P=scr(pos,'p'); outs={}
for nm,neg in (('vs_weak_background',weak),('vs_composition_matched',mat),('vs_independent_pool',ind)):
    Nn=scr(neg,'n'+nm[:4]); y=np.r_[np.ones(len(P)),np.zeros(len(Nn))]; s=np.r_[P,Nn]
    r=np.random.default_rng(11); b=[]
    for _ in range(1000):
        i=r.integers(0,len(y),len(y))
        if len(set(y[i]))<2: continue
        b.append(roc_auc_score(y[i],s[i]))
    thr=np.quantile(Nn,0.99)
    outs[nm]={'auroc':round(float(roc_auc_score(y,s)),4),'ci':[round(float(x),4) for x in np.percentile(b,[2.5,97.5])],
              'sens1':round(float((P>=thr).mean()),4)}
    print(f'  len-matched amPEPpy {nm:24s} AUROC {outs[nm]["auroc"]} CI {outs[nm]["ci"]} sens@1% {outs[nm]["sens1"]}')
import json; json.dump(outs,open('/tmp/amp/res_lenmatched.json','w'),indent=1)
