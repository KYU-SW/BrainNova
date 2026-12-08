
# -*- coding: utf-8 -*-
STEP='27-103-15B-LVO-CHECK'
VERSION='27-103-15B-empty-lvo-frozen-policy-audit-v1'
print(STEP,flush=True)
print(VERSION,flush=True)
from pathlib import Path
from datetime import datetime
import json,csv,hashlib,ast,traceback,re,os
import numpy as np
import nibabel as nib

DATA=Path(r'D:\Brain(Dataset)\Brain')
BASE=DATA/'ISLES24_outputs_v7'/'atlas_batch'/'20261105_231601'
PROJECT=Path(r'C:\Users\konyang\Documents\ChatGPT\3-2 융합설계 (Brain)')
OLD=BASE/'27_103_15B_holdout_eval_20261206_074333_658799'
CACHE=BASE/'27_103_13_image_pilot_training_20261205_225606_192161'/'patient_cache'
SCALER=BASE/'27_102_v2_time_conditioned_architecture_20261204_212711_734280'/'04_Fold별_조건정규화.json'
SPLIT=BASE/'27_25_exploratory_baseline_20261115_042915_671523'/'27_25_patient_split.csv'
FOLDS=SPLIT.with_name('27_25_development_folds.csv')
SOURCE14=BASE/'27_103_14_frozen_time_head_20261206_040901_907684'
OUT=BASE/('27_103_15B_LVO_CHECK_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
HOLDOUT={'sub-stroke'+x for x in ('0017','0019','0020','0028','0043','0071','0073','0082','0092','0093','0096','0099','0100','0110','0115','0118','0119','0188')}
DONE=set(sorted(HOLDOUT)[:12])
THS={'FROZEN_V31':.3,'IMAGE_HEAD':.15,'TIME_HEAD':.15}
def require(ok,msg):
    if not bool(ok): raise RuntimeError(str(msg))
def readj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def savej(x,p):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def mask(s):
    folder=DATA/'train'/'derivatives'/s/'ses-01'
    p=folder/f'{s}_ses-01_space-ncct_lvo-msk.nii.gz'
    n=DATA/'train'/'raw_data'/s/'ses-01'/f'{s}_ses-01_ncct.nii.gz'
    ref=nib.load(str(n)); im=nib.load(str(p))
    require(len(im.shape)==3 and im.shape==ref.shape and np.allclose(im.affine,ref.affine,atol=1e-4,rtol=0),f'{s}: LVO grid mismatch')
    arr=np.asarray(im.dataobj)
    require(np.isfinite(arr).all() and np.isin(arr,[0,1]).all(),f'{s}: LVO not binary')
    return p,int(np.count_nonzero(arr)),tuple(ref.shape),ref.affine
def train_probe(s,shape,affine):
    d=CACHE/s;m=readj(d/'metadata.json')
    require(m['subject']==s and len(m['channel_order'])==16 and m['channel_order'][12]=='LVO_DISTANCE' and tuple(m['original_shape'])==shape and np.allclose(m['affine'],affine,atol=1e-4,rtol=0),s+' Train cache provenance mismatch')
    f=np.load(d/'features.npy',mmap_mode='r',allow_pickle=False)
    require(f.ndim==4 and f.shape[0]==16 and all(f.shape[j+1]>=shape[j] for j in range(3)),s+' cache shape mismatch')
    x=f[(12,)+tuple(slice(0,n) for n in shape)]
    require(np.isfinite(x).all(),s+' Train LVO channel nonfinite')
    result={'subject':s,'minimum':float(x.min()),'maximum':float(x.max()),'all_minus_one':bool(np.all(x==-1)),'all_zero':bool(np.all(x==0)),'all_one':bool(np.all(x==1)),'metadata_sha256':sha(d/'metadata.json'),'features_sha256':sha(d/'features.npy')}
    del x,f
    return result
def inventory():
    # Read source text only. Never execute discovered scripts or read notebooks' outputs.
    roots=[]
    for parent in (BASE,PROJECT):
        for p in parent.iterdir():
            if p.is_dir() and re.search(r'27[_-]103[_-]1[23](?:\D|$)',p.name,re.I):
                roots.append(p)
    candidates=set()
    for root in roots:
        candidates.update(p for p in root.rglob('*.py') if p.is_file() and not any(x.startswith('.') for x in p.relative_to(root).parts))
        candidates.update(p for p in root.rglob('*.ipynb') if p.is_file() and not any(x.startswith('.') for x in p.relative_to(root).parts))
    for p in PROJECT.iterdir():
        if p.is_file() and p.suffix in ('.py','.ipynb') and re.search(r'27[_-]103[_-]1[23](?:\D|$)',p.name,re.I):candidates.add(p)
    snippets=[]; files=[]
    for p in sorted(candidates):
        if p.stat().st_size>12*1024**2:continue
        try:
            text=p.read_text(encoding='utf-8-sig')
            if p.suffix=='.ipynb':
                text='\n\n'.join(''.join(c.get('source',[])) for c in json.loads(text).get('cells',[]) if c.get('cell_type')=='code')
        except (OSError,UnicodeError,ValueError):continue
        if not re.search(r'LVO_DISTANCE|distance_transform_edt|LVO.*(?:empty|missing)|lvo\.any',text,re.I):continue
        files.append({'path':str(p),'sha256':sha(p)})
        lines=text.splitlines()
        hits=[i for i,l in enumerate(lines) if re.search(r'LVO_DISTANCE|distance_transform_edt|lvo\.any|(?:lvo|폐색).{0,100}(?:-1|empty|missing|빈|결측)',l,re.I)]
        intervals=[]
        for i in hits:
            a,b=max(0,i-12),min(len(lines),i+18)
            if intervals and a<=intervals[-1][1]:intervals[-1][1]=max(intervals[-1][1],b)
            else:intervals.append([a,b])
        for a,b in intervals:
            if b-a>160:b=a+160
            snippets.append({'path':str(p),'start_line':a+1,'end_line':b,'code':'\n'.join(lines[a:b])})
    return files,snippets
def run():
    OUT.mkdir(parents=False,exist_ok=False)
    result={'STEP':STEP,'VERSION':VERSION,'technical_pass':False,'decision':'AUDIT_ONLY','output':str(OUT),'holdout_labels_accessed':0,'outer_labels_accessed':0,'predictions_generated':0,'model_retrained':False,'thresholds_tuned':False,'original_files_modified':False}
    try:
        require(not (BASE/'27_103_15_HOLDOUT_LABEL_ACCESS_LOCK.json').exists(),'Holdout label lock exists: stop')
        old=readj(OLD/'23_최종검증요약.json')
        require(old['STEP']=='27-103-15B' and old['technical_pass'] is False and old['holdout_labels_accessed']==old['outer_labels_accessed']==0 and old['thresholds']==THS and old['model_retrained'] is False and old['thresholds_tuned'] is False,'old evaluation state mismatch')
        with (OLD/'11_자료접근기록.csv').open(encoding='utf-8-sig',newline='') as f:access=list(csv.DictReader(f))
        require(access and all(r['split'] in ('TRAIN_PARITY','HOLDOUT') and r['stage'] in ('ACUTE_INPUT_BUILD','CLINICAL_CHECK') and r['role'] not in ('FINAL_LESION','target.npy','global_target.npy') for r in access),'prior access audit mismatch')
        require(sha(SPLIT)=='b6eeb93ebf150e0a91748a1939a9e36445c9dd6d836a80d29a0182896e58e740' and sha(FOLDS)=='5b233a52a03503abadb256968627843ee3e72ba94a7b40014052a6510e24f553','split hash mismatch')
        with SPLIT.open(encoding='utf-8-sig',newline='') as f:sp=list(csv.DictReader(f))
        sc=readj(SCALER)['1'];train=set(sc['train_ids']); inner=set(sc['inner_ids']);outer=set(sc['outer_ids'])
        require(len(train)==46 and len(inner)==10 and len(outer)==15 and len(train|inner|outer|HOLDOUT)==89 and HOLDOUT=={r['subject'] for r in sp if r['split']=='보관평가자료'},'fixed split mismatch')
        require(train==set(readj(SOURCE14/'02_조건설정.json')['train_ids']),'Train provenance mismatch')
        # Preserve the old predictions; inventory hashes only, no re-inference.
        pred=OLD/'predictions'/'HOLDOUT'
        require({d.name for d in pred.iterdir() if d.is_dir()}==DONE,'old completed prediction folders differ from log')
        old_hashes={}
        for s in sorted(DONE):
            for fn in ('FROZEN_V31.npy','IMAGE_HEAD.npy','TIME_HEAD.npy','brain.npy','observed.npy','metadata.json'):
                p=pred/s/fn;require(p.is_file(),f'old prediction missing {p}');old_hashes[str(p)]=sha(p)
        savej(old_hashes,OUT/'02_기존12명_예측SHA256.json')
        result['preserved_prediction_files']=len(old_hashes)
        print('[PASS] Existing prediction inventory 12/18; 72 files',flush=True)
        counts=[];probes=[]
        for group,ids in [('TRAIN',train),('HOLDOUT',HOLDOUT)]:
            for s in sorted(ids):
                p,n,shape,affine=mask(s); counts.append({'split':group,'subject':s,'positive_voxels':n,'empty':n==0,'path':str(p),'sha256':sha(p)})
                if n==0 and group=='TRAIN':
                    probes.append(train_probe(s,shape,affine))
                if n==0:print('[EMPTY LVO]',group,s,flush=True)
        savej(counts,OUT/'01_LVO_입력검사.json')
        savej(probes,OUT/'03_Train_빈LVO_채널검증.json')
        fs,snips=inventory()
        savej({'files':fs,'snippets':snips},OUT/'04_원본전처리코드_근거.json')
        result.update(train_empty=[r['subject'] for r in counts if r['split']=='TRAIN' and r['empty']],holdout_empty=[r['subject'] for r in counts if r['split']=='HOLDOUT' and r['empty']],train_cache_probes=probes,source_files_found=len(fs),source_snippets_found=len(snips))
        require('sub-stroke0100' in result['holdout_empty'],'reported empty mask not reproduced')
        require(not (BASE/'27_103_15_HOLDOUT_LABEL_ACCESS_LOCK.json').exists(),'Holdout lock changed during audit')
        require(all(sha(Path(p))==h for p,h in old_hashes.items()),'prior prediction file modified')
        result.update(technical_pass=True,decision='AUDIT_COMPLETE_REVIEW_EMPTY_LVO_POLICY_BEFORE_RESUME')
    except Exception as exc:
        result.update(error=str(exc),traceback=traceback.format_exc())
        print(result['traceback'],flush=True)
    finally:
        savej(result,OUT/'99_LVO_검증요약.json')
        print('[TECHNICAL_PASS]',result['technical_pass'],flush=True)
        print('[SUMMARY]',OUT/'99_LVO_검증요약.json',flush=True)
    return result['technical_pass']
if __name__=='__main__':raise SystemExit(0 if run() else 2)
