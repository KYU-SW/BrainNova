STEP='27-103-15B'
VERSION='27-103-15B-frozen-holdout18-resume-v2'
# STEP / VERSION printed by launcher
from pathlib import Path
from datetime import datetime, time as clock_time, timedelta
from importlib.metadata import version
import os, gc, json, time, hashlib, itertools, traceback, re
import numpy as np
import pandas as pd
import nibabel as nib
import torch
from scipy import ndimage as ndi
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, average_precision_score
START=time.perf_counter()
DATA_ROOT=Path(r'D:\Brain(Dataset)\Brain')
BASE=DATA_ROOT/'ISLES24_outputs_v7'/'atlas_batch'/'20261105_231601'
RUN=BASE/'27_103_13_v3_1_windowed_unet_fixed_20261206_025404_081992'
CACHE_DIR=BASE/'27_103_13_image_pilot_training_20261205_225606_192161'/'patient_cache'
SPLIT_DIR=BASE/'27_25_exploratory_baseline_20261115_042915_671523'
SCALER_FILE=BASE/'27_102_v2_time_conditioned_architecture_20261204_212711_734280'/'04_Fold별_조건정규화.json'
MODEL_FILE=BASE/'27_103_13_v3_independent_3d_unet_20261206_015331_778075'/'independent_residual_unet3d.py'
OUT=OUT_B
# Optional explicit verified per-patient table: subject, imaging_to_recanalization_min, nihss_admission (optional).
# Set only if the source/time definition has been checked. Default reads original baseline phenotype XLSX files.
CLINICAL_TABLE=None
# Numeric durations without explicit units are rejected, not guessed.
NUMERIC_BASELINE_DURATION_UNIT=None  # set 'min' only after verifying the local data dictionary
LOCAL_PATCH=(64,96,96); LOCAL_STRIDE=(32,48,48); INFERENCE_BATCH=4
BRAIN_INDEX,OBSERVED_INDEX,UNKNOWN_INDEX=15,10,11
MAX_METRIC_SAMPLE=200000
INFERENCE_STAGES={'FULL_VOLUME_INFERENCE'}; TARGET_ROLES={'target.npy','global_target.npy','FINAL_LESION'}
CACHE_META={}; ACCESS_LOG=[]; GPU_ROWS=[]; ERRORS=[]; CLINICAL=[]; RESULTS=[]; THROWS=[]; SCENARIOS=[]
CHANNELS=['NCCT_RAW','CTA_ALIGNED','CBF_ALIGNED','CBV_ALIGNED','MTT_ALIGNED','Tmax_ALIGNED','CBF_VALID','CBV_VALID','MTT_VALID','Tmax_VALID','CTP_INTERSECTION','PERFUSION_UNKNOWN','LVO_DISTANCE','RELATIVE_ABNORMALITY_SCORE','ABNORMAL_MAP_COUNT','BRAIN_DOMAIN']
axes=[np.maximum(np.hanning(k),.05) for k in LOCAL_PATCH]
BLEND_WEIGHT=(axes[0][:,None,None]*axes[1][None,:,None]*axes[2][None,None,:]).astype(np.float32); BLEND_WEIGHT/=BLEND_WEIGHT.max()

def require(ok, msg):
    if not bool(ok): raise RuntimeError(msg)

def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,Path): return str(x)
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,np.generic): return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x): return None
    return x

def read_json(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def read_csv(p):
    d=pd.read_csv(p,encoding='utf-8-sig'); d.columns=[str(c).strip().lstrip('\ufeff') for c in d.columns]; return d

def save_json(x,p):
    p=Path(p); t=p.with_name(p.name+'.tmp'); t.write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8'); os.replace(t,p)

def save_csv(x,p):
    p=Path(p); t=p.with_name(p.name+'.tmp'); pd.DataFrame(x).to_csv(t,index=False,encoding='utf-8-sig'); os.replace(t,p)

def sha256_file(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def stable_seed(s): return int(hashlib.sha256(s.encode()).hexdigest()[:8],16)

def safe_div(a,b): return float(a/b) if b>0 else np.nan

def finite_mean(a):
    a=np.asarray(a,dtype=float); a=a[np.isfinite(a)]; return float(a.mean()) if a.size else np.nan

def release_memory():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def result_count(result, kind):
    for name in (f'n_{kind}_instances',f'num_{kind}_instances'):
        try: value=getattr(result,name)
        except AttributeError: continue
        if value is not None:
            value=int(value); require(value>=0,'음수 병변 개수'); return value
    raise RuntimeError(f'Panoptica {kind} count API unsupported; version={PANOPTICA_VERSION}')

def official_metrics(target,prediction,voxel_ml):
    target=np.asarray(target); prediction=np.asarray(prediction)
    require(target.shape==prediction.shape and target.ndim==3,'공식 평가 Shape 오류')
    require(np.isin(target,[0,1]).all() and np.isin(prediction,[0,1]).all(),'Binary Mask 오류')
    require(np.isfinite(voxel_ml) and voxel_ml>0,'복셀 부피 오류')
    target=target.astype(np.uint8,copy=False); prediction=prediction.astype(np.uint8,copy=False)
    nt=int(np.count_nonzero(target)); npred=int(np.count_nonzero(prediction))
    dice=2*np.count_nonzero(target & prediction)/(nt+npred) if nt+npred else 1.
    if nt+npred==0:
        nr=nn=0; f1=1.
    else:
        evaluated=official_evaluator.evaluate(prediction,target,verbose=False)
        result=evaluated['ungrouped'] if isinstance(evaluated,dict) else evaluated
        if isinstance(result,(tuple,list)): result=result[0]
        nr=result_count(result,'ref'); nn=result_count(result,'pred')
        require((nr>0)==(nt>0) and (nn>0)==(npred>0),'Panoptica count mismatch')
        f1=0. if nr==0 or nn==0 else float(result.rq)
    require(np.isfinite(f1) and 0<=f1<=1,'Panoptica RQ 오류')
    return {'official_dice':float(dice),'official_lesion_f1':f1,'official_alcd':abs(nr-nn),'official_avd_mL':abs(nt-npred)*float(voxel_ml)}

def evaluator_preflight():
    a=np.zeros((12,12,12),np.uint8); a[3:7,3:7,3:7]=1
    z=np.zeros_like(a); b=z.copy(); b[5:9,3:7,3:7]=1
    d=z.copy(); d[8:12,8:12,8:12]=1; extra=a|d
    cases=[('IDENTICAL',a,a,1,1,0,0),('PARTIAL',a,b,.5,1,0,0),('DISJOINT',a,d,0,0,0,0),('EXTRA_FP',a,extra,2/3,2/3,1,.064),('EMPTY_PRED',a,z,0,0,1,.064),('EMPTY_TARGET',z,a,0,0,1,.064),('BOTH_EMPTY',z,z,1,1,0,0)]
    rows=[]
    for name,t,p,ds,f,al,av in cases:
        r=official_metrics(t,p,.001)
        require(np.allclose([r['official_dice'],r['official_lesion_f1'],r['official_alcd'],r['official_avd_mL']],[ds,f,al,av],atol=1e-7),f'{name} 평가 검증 실패: {r}')
        rows.append({'case':name,**r,'passed':True}); print('[PASS]',name,flush=True)
    save_json({'panoptica_version':PANOPTICA_VERSION,'matching_threshold':.2,'tests':rows,'passed':True},OUT/'00_Panoptica_API_검증.json')

def check_subject(s): require(s in ALLOWED, f'허용 범위 외 환자: {s}')
def subject_split(s):
    check_subject(s)
    return 'TRAIN_PARITY' if s in TRAIN else 'OUTER' if s in OUTER else 'HOLDOUT'
def audit(s,role,p,stage):
    check_subject(s)
    if role in TARGET_ROLES:
        require(stage == 'POST_INFERENCE_EVALUATION' and s in PREDICTED, '정답 접근 제한 위반')
    ACCESS_LOG.append(dict(subject=s,split=subject_split(s),role=role,path=str(p),stage=stage))
def original_slices(s): return tuple(slice(0,int(n)) for n in CACHE_META[s]['original_shape'])
def load_inputs(s,stage):
    check_subject(s); require(stage=='FULL_VOLUME_INFERENCE','입력 단계 오류')
    f,a=INPUTS[s]; return f,a

def patch_slices(o): return tuple(slice(o[i],o[i]+LOCAL_PATCH[i]) for i in range(3))

def crop_slices(o,shape):
    length=tuple(min(LOCAL_PATCH[i],shape[i]-o[i]) for i in range(3))
    return tuple(slice(o[i],o[i]+length[i]) for i in range(3)),tuple(slice(0,n) for n in length)

def crop_patch(f,a,o,shape):
    x=np.zeros((16,*LOCAL_PATCH),np.float32); src,dst=crop_slices(o,shape); x[(slice(0,6),)+dst]=a[(slice(None),)+src]; x[(slice(6,16),)+dst]=f[(slice(6,16),)+src]; return x

def make_input_batch(f,a,origins,shape):
    x=np.stack([crop_patch(f,a,o,shape) for o in origins]); require(np.isfinite(x).all(),'input NaN/Inf'); return torch.from_numpy(x).to(DEVICE)

def axis_starts(n,p,s):
    v=list(range(0,n-p+1,s)); require(v,'invalid sliding grid'); return v if v[-1]==n-p else v+[n-p]

def sliding_origins(shape): return list(itertools.product(*(axis_starts(n,p,s) for n,p,s in zip(shape,LOCAL_PATCH,LOCAL_STRIDE))))

@torch.inference_mode()
def infer_full_volume(s):
    check_subject(s); model.eval(); start=time.perf_counter(); f,a=load_inputs(s,'FULL_VOLUME_INFERENCE'); shape=tuple(CACHE_META[s]['original_shape']); full=tuple(CACHE_META[s]['new_full_shape']); origins=sliding_origins(full); ps=np.zeros(full,np.float32); ws=np.zeros(full,np.float32); batch=INFERENCE_BATCH; i=0; torch.cuda.reset_peak_memory_stats(DEVICE)
    while i<len(origins):
        oo=origins[i:i+batch]; x=o=None; failed=False
        try:
            x=make_input_batch(f,a,oo,shape)
            with torch.autocast(device_type='cuda',dtype=AMP_DTYPE): o=model(x)
            pr=o['logits'].float().sigmoid()[:,0].cpu().numpy()
        except torch.cuda.OutOfMemoryError: failed=True
        finally: x=o=None
        if failed:
            release_memory(); require(batch>1,'inference batch 1 OOM'); batch//=2; print('[INFERENCE OOM RETRY]',batch,flush=True); continue
        require(np.isfinite(pr).all(),'inference NaN/Inf')
        for k,origin in enumerate(oo): sl=patch_slices(origin); ps[sl]+=pr[k]*BLEND_WEIGHT; ws[sl]+=BLEND_WEIGHT
        i+=len(oo); del pr
    require((ws>0).all(),'sliding coverage 오류'); np.divide(ps,ws,out=ps); pr=np.array(ps[original_slices(s)],copy=True); np.clip(pr,0,1,out=pr); torch.cuda.synchronize(); elapsed=time.perf_counter()-start
    GPU_ROWS.append(dict(stage='FULL_VOLUME_INFERENCE',subject=s,split=subject_split(s),windows=len(origins),inference_batch=batch,runtime_seconds=elapsed,peak_gpu_allocated_GB=torch.cuda.max_memory_allocated(DEVICE)/1024**3)); return pr,elapsed

def segmentation_metrics(p,t,v):
    p=p.astype(bool,copy=False); t=t.astype(bool,copy=False); tp=int((p&t).sum()); pn=int(p.sum()); tn=int(t.sum()); fp=pn-tp; fn=tn-tp; neg=t.size-tn; true_neg=neg-fp
    return dict(dice=safe_div(2*tp,pn+tn) if pn+tn else 1.,iou=safe_div(tp,tp+fp+fn) if tp+fp+fn else 1.,precision=safe_div(tp,pn) if pn else 0. if tn else np.nan,sensitivity=safe_div(tp,tn),specificity=safe_div(true_neg,neg),tp=tp,fp=fp,fn=fn,tn=true_neg,true_volume_mL=tn*v,predicted_volume_mL=pn*v,absolute_volume_error_mL=abs(pn-tn)*v,volume_ratio=safe_div(pn,tn))

def probability_metrics(s,p,t,brain):
    ids=np.flatnonzero(brain.ravel()); r=np.random.default_rng(stable_seed(s+'_fixed_metric_sample'))
    if len(ids)>MAX_METRIC_SAMPLE: ids=r.choice(ids,MAX_METRIC_SAMPLE,replace=False)
    y=t.ravel()[ids].astype(np.uint8); q=p.ravel()[ids]; both=np.unique(y).size==2
    return dict(auroc=float(roc_auc_score(y,q)) if both else np.nan,average_precision=float(average_precision_score(y,q)) if both else np.nan,brier_score=finite_mean((q-y)**2),prevalence=finite_mean(y),sample_voxels=len(ids))

# Clinical schema is verified before GPU inference. No follow-up outcome files are opened.
def key(s): return re.sub(r'[^a-z0-9]','',str(s).lower())
# ISLES24 official data dictionary: Door to imaging and Door to recanalization
# are durations in hh:mm. Excel time and timedelta types are decoded explicitly.
TIME_REC={'doortorecanalization','doortorecanalizationmin','doortorecanalizationminutes','doortorecanalizationhhmm','doortorecanalisation','doortorecanalisationmin','doortorecanalisationhhmm','doortorecanalisationminutes'}
TIME_IMG={'doortoimaging','doortoimagingmin','doortoimagingminutes','doortoimaginghhmm'}
NIHSS_KEYS={'nihssatadmission','nihssadmission','nihssatadmissioninhospital','nihssscoreatadmission'}

def duration(v, column):
    if isinstance(v, timedelta): return v.total_seconds()/60
    if isinstance(v, clock_time): return v.hour*60+v.minute+v.second/60+v.microsecond/60000000
    s=str(v).strip()
    m=re.fullmatch(r'(\d+):(\d{2})(?::(\d{2})(?:\.\d+)?)?',s)
    if m:
        h,mi,se=map(int,(m[1],m[2],m[3] or 0)); require(mi<60 and se<60,'invalid hh:mm'); return 60*h+mi+se/60
    if re.fullmatch(r'\d+(?:\.\d+)?',s) and (key(column).endswith(('min','minutes')) or NUMERIC_BASELINE_DURATION_UNIT=='min'): return float(s)
    raise ValueError(f'Unverified duration format: {column}={s} ({type(v).__name__})')

def get_field(fields, aliases, optional=False):
    matches=[(k,v) for k,v in fields.items() if key(k) in aliases and pd.notna(v)]
    if optional and not matches: return None,None
    require(len(matches)==1,f'Expected unique field {aliases}; found {[k for k,v in matches]}')
    return matches[0]

def parse_baseline_rows(rows):
    # Accept the two standard table layouts: one patient row under column headers,
    # or a vertical field/value table. Never read outcome workbooks.
    rows=[tuple(r) for r in rows if any(v is not None and str(v).strip() for v in r)]
    allkeys=TIME_REC|TIME_IMG|NIHSS_KEYS
    candidates=[]
    for i,row in enumerate(rows[:-1]):
        if any(key(v) in TIME_REC for v in row) and any(key(v) in TIME_IMG for v in row):
            fields={str(k):v for k,v in zip(row,rows[i+1]) if key(k) in allkeys}
            candidates.append(fields)
    vertical={}; duplicate=False
    for row in rows:
        cells=[(i,v) for i,v in enumerate(row) if v is not None and str(v).strip()]
        for j,(idx,v) in enumerate(cells):
            if key(v) in allkeys and j+1<len(cells):
                # Do not mistake a header row for a vertical data row.
                nxt=cells[j+1][1]
                if key(nxt) in allkeys: continue
                if key(v) in {key(k) for k in vertical}: duplicate=True
                vertical[str(v)]=nxt
    if not duplicate and any(key(k) in TIME_REC for k in vertical) and any(key(k) in TIME_IMG for k in vertical): candidates.append(vertical)
    require(candidates,'No recognized time field layout; inspect baseline headers')
    parsed=[]; errors=[]
    for fields in candidates:
        try:
            kc,vc=get_field(fields,TIME_REC); ki,vi=get_field(fields,TIME_IMG)
            kn,vn=get_field(fields,NIHSS_KEYS,True)
            a,b=duration(vc,kc),duration(vi,ki)
            try: ni=float(vn) if vn is not None else np.nan
            except (ValueError,TypeError): ni=np.nan
            parsed.append((a,b,ni,kc,ki))
        except Exception as e: errors.append(str(e))
    require(parsed,'; '.join(errors))
    first=parsed[0]
    require(all(np.allclose(x[:3],first[:3],equal_nan=True) for x in parsed),'Conflicting clinical table layouts')
    return first

def read_baseline(s, paths):
    require(len(paths)==1,f'{s}: expected one baseline phenotype, found {len(paths)}')
    p=paths[0]; audit(s,'CLINICAL_BASELINE',p,'CLINICAL_CHECK')
    if p.suffix.lower()=='.xlsx':
        from openpyxl import load_workbook
        wb=load_workbook(p,read_only=True,data_only=True)
        parsed=[]; errors=[]
        try:
            for sheet in wb:
                try: parsed.append(parse_baseline_rows(sheet.iter_rows(values_only=True)))
                except Exception as e: errors.append(f'{sheet.title}: {e}')
        finally: wb.close()
        require(parsed,' | '.join(errors))
        first=parsed[0]
        require(all(np.allclose(x[:3],first[:3],equal_nan=True) for x in parsed),'Conflicting workbook sheets')
        a,b,ni,kc,ki=first
    else:
        d=pd.read_csv(p,sep=None,engine='python',encoding='utf-8-sig',header=None)
        a,b,ni,kc,ki=parse_baseline_rows(d.where(pd.notna(d),None).itertuples(index=False,name=None))
    require(np.isfinite(a) and np.isfinite(b) and a>=0 and b>=0,'Invalid source durations')
    return a-b,ni,str(p),f'{kc} minus {ki}'
def feature_block(prob,f,a,indices,subject,t,conditional):
    shape=tuple(CACHE_META[subject]['original_shape']); ix=np.unravel_index(indices,shape)
    z=logit(np.clip(prob.ravel()[indices],1e-5,1-1e-5)); risk=np.asarray(f[(13,)+ix],dtype=np.float32)
    arr=[z,risk,np.asarray(f[(14,)+ix]),np.asarray(f[(10,)+ix]),np.asarray(f[(11,)+ix])]
    for j in range(2,6): arr.extend([np.asarray(a[(j,)+ix],dtype=np.float32),np.asarray(f[(j+4,)+ix])])
    if USE_NIHSS:
        n=clinical.loc[subject,'nihss']; missing=not np.isfinite(n); arr.extend([np.full(len(ix[0]),0 if missing else (n-NI_MEAN)/NI_STD),np.full(len(ix[0]),missing)])
    if conditional:
        ts=(t-T_MEAN)/T_STD; arr.extend([np.full(len(z),ts),ts*z,ts*risk])
    x=np.column_stack(arr).astype(np.float32); require(np.isfinite(x).all(),'head features nonfinite'); return x

def map_from_head(s,prob,f,a,t,head,conditional):
    out=np.empty(prob.size,np.float32)
    for start in range(0,prob.size,200000):
        ids=np.arange(start,min(start+200000,prob.size)); x=feature_block(prob,f,a,ids,s,t,conditional); out[start:start+len(ids)]=expit(x@head['coef']+head['intercept'])
    return out.reshape(prob.shape)
def save_map(s,arr,name):
    p=OUT/'maps'/s; p.mkdir(parents=True,exist_ok=True); im=nib.Nifti1Image(arr,np.asarray(CACHE_META[s]['affine'])); im.header.set_xyzt_units('mm'); nib.save(im,str(p/name))

# ============================================================
# 27-103-15: frozen protocol / no fitting or threshold search
# ============================================================
SOURCE14=BASE/'27_103_14_frozen_time_head_20261206_040901_907684'
PERF_ROOT=BASE/'27_90C_hdctbet_perfusion_reconstruction_20261201_211329_306776'/'perfusion_candidates'
EXPECTED_CK='3e1723691e78819e742d4d9ced325f34c352dc5e2946a78bd43623865091d86c'
EXPECTED_MODEL='64b4a35563951e830a98b5f2b3b1fed493d08e898275fc2f9a774bf5dae4849f'
THS={'FROZEN_V31':.3,'IMAGE_HEAD':.15,'TIME_HEAD':.15}
PRIMARY='TIME_HEAD'
# Outer and holdout are evaluated separately; no pooling to hide differences.
# If an entire group cannot be prepared, do not read any labels in that group.
GROUPS_TO_EVALUATE=('HOLDOUT',)
EXPECTED_CFG={'train_ids': ['sub-stroke0001', 'sub-stroke0005', 'sub-stroke0006', 'sub-stroke0007', 'sub-stroke0008', 'sub-stroke0009', 'sub-stroke0010', 'sub-stroke0011', 'sub-stroke0012', 'sub-stroke0014', 'sub-stroke0022', 'sub-stroke0025', 'sub-stroke0033', 'sub-stroke0036', 'sub-stroke0045', 'sub-stroke0053', 'sub-stroke0057', 'sub-stroke0062', 'sub-stroke0075', 'sub-stroke0076', 'sub-stroke0077', 'sub-stroke0078', 'sub-stroke0080', 'sub-stroke0081', 'sub-stroke0083', 'sub-stroke0084', 'sub-stroke0087', 'sub-stroke0091', 'sub-stroke0094', 'sub-stroke0095', 'sub-stroke0097', 'sub-stroke0098', 'sub-stroke0102', 'sub-stroke0103', 'sub-stroke0105', 'sub-stroke0107', 'sub-stroke0108', 'sub-stroke0109', 'sub-stroke0112', 'sub-stroke0113', 'sub-stroke0114', 'sub-stroke0116', 'sub-stroke0183', 'sub-stroke0184', 'sub-stroke0185', 'sub-stroke0189'], 'inner_ids': ['sub-stroke0013', 'sub-stroke0015', 'sub-stroke0026', 'sub-stroke0027', 'sub-stroke0049', 'sub-stroke0068', 'sub-stroke0074', 'sub-stroke0104', 'sub-stroke0111', 'sub-stroke0186'], 'time_mean': 133.436231884058, 'time_std': 76.36796766471439, 'time_min': 48.966666666666676, 'time_max': 429.73333333333335, 'use_nihss': True, 'nihss_mean': 13.181818181818182, 'nihss_std': 5.989419847172866, 'source_checkpoint_sha256': '3e1723691e78819e742d4d9ced325f34c352dc5e2946a78bd43623865091d86c', 'definition': 'imaging to last angiography/recanalization proxy; observed association only'}
EXPECTED_HEADS={'IMAGE_HEAD': {'coef': [0.8080863952636719, -0.02388725057244301, 0.08635102212429047, 0.07905292510986328, 0.01541320700198412, -0.010383673012256622, 0.07905292510986328, 0.07777883112430573, 0.07905292510986328, -0.017867516726255417, 0.11691902577877045, 0.007037586998194456, 0.07905338704586029, 0.5943384170532227, -0.061064429581165314], 'intercept': -1.4365001916885376}, 'TIME_HEAD': {'coef': [0.8101104497909546, -0.030347570776939392, 0.08212275058031082, 0.07829210162162781, 0.013966599479317665, -0.011210059747099876, 0.07829210162162781, 0.07367155700922012, 0.07829210162162781, -0.016832133755087852, 0.11505729705095291, 0.011515449732542038, 0.07829210162162781, 0.6195810437202454, -0.07961537688970566, 0.14763972163200378, -0.0012989408569410443, -0.12242107838392258], 'intercept': -1.4376671314239502}}
EXPECTED_NORM={'NCCT_RAW': {'method': 'FIXED_CT_WINDOW', 'lower': 0.0, 'upper': 80.0, 'mean': 30.667081832885742, 'std': 15.960190773010254, 'train_patients': 46, 'sample_count': 1380000, 'lower_clipped_fraction': 0.0006239130434782608, 'upper_clipped_fraction': 0.06473260869565217}, 'CTA_ALIGNED': {'method': 'FIXED_CT_WINDOW', 'lower': 0.0, 'upper': 90.0, 'mean': 45.953704833984375, 'std': 21.590293884277344, 'train_patients': 46, 'sample_count': 1380000, 'lower_clipped_fraction': 0.014434057971014493, 'upper_clipped_fraction': 0.07616086956521739}, 'CBF_ALIGNED': {'method': 'TRAIN_POOLED_ROBUST_WINDOW', 'lower': 1.0132789611816406e-06, 'upper': 164.75, 'mean': 21.441123142267163, 'std': 23.64625295402294, 'train_patients': 46, 'sample_count': 1380000, 'lower_clipped_fraction': 0.0013195652173913044, 'upper_clipped_fraction': 0.009985507246376812}, 'CBV_ALIGNED': {'method': 'TRAIN_POOLED_ROBUST_WINDOW', 'lower': -8.640625, 'upper': 39.03125, 'mean': 4.5548817511427515, 'std': 5.845150916984658, 'train_patients': 46, 'sample_count': 1380000, 'lower_clipped_fraction': 0.009994202898550724, 'upper_clipped_fraction': 0.00999927536231884}, 'MTT_ALIGNED': {'method': 'TRAIN_POOLED_ROBUST_WINDOW', 'lower': -65.25, 'upper': 28.875, 'mean': 11.191779750850058, 'std': 11.240414956719686, 'train_patients': 46, 'sample_count': 1380000, 'lower_clipped_fraction': 0.009997101449275363, 'upper_clipped_fraction': 0.009977536231884057}, 'Tmax_ALIGNED': {'method': 'TRAIN_POOLED_ROBUST_WINDOW', 'lower': -30.0, 'upper': 24.15625, 'mean': 2.1791779642426032, 'std': 7.631852829664753, 'train_patients': 46, 'sample_count': 1380000, 'lower_clipped_fraction': 0.0, 'upper_clipped_fraction': 0.009990579710144927}}
INPUTS={}; PREDICTED=set(); PATH_ROWS=[]; PARITY=[]; COMPONENTS=[]; COVERAGE=[]; BOOT=[]; PAIRED=[]; GROUP_STATUS={}; PROTECTED={}
LVO_MODE=None
RISK_MODE=None
PERF_NAMES=['CBF','CBV','MTT','Tmax']
STRUCTURE26=ndi.generate_binary_structure(3,3)
METRICS=['dice','official_lesion_f1','official_alcd','official_avd_mL','precision','sensitivity','auroc','average_precision','brier_score']

def protect(p):
    p=Path(p); require(p.is_file(),f'필수 파일 없음: {p}'); PROTECTED[str(p)]=sha256_file(p); return PROTECTED[str(p)]

def exact_file(p):
    p=Path(p); candidates=[p]
    if p.name.endswith('.nii.gz'): candidates.append(p.with_name(p.name[:-3]))
    found=[q for q in candidates if q.is_file()]; require(len(found)==1,f'파일 없음/중복: {p}'); return found[0]

def acute(root,s):
    pp=[root/s/k for k in ['ses-01','ses-1','ses-0001'] if (root/s/k).is_dir()]; require(len(pp)==1,f'급성기 폴더 없음/중복: {root/s}'); return pp[0]

def suffix_file(folder,s,suffix):
    pp=[p for p in folder.iterdir() if p.is_file() and p.name.startswith(s+'_') and any(p.name.lower().endswith(suffix.lower()+e) for e in ('.nii.gz','.nii'))]; require(len(pp)==1,f'{s} {suffix}: {len(pp)} files in {folder}'); return pp[0]

def paths_for(s):
    check_subject(s); raw=acute(DATA_ROOT/'train'/'raw_data',s); der=acute(DATA_ROOT/'train'/'derivatives',s); pr=(PREPROCESS_B/'perfusion_candidates' if s in HOLDOUT else PERF_ROOT)/s
    paths={'NCCT_RAW':suffix_file(raw,s,'_ncct'),'CTA_ALIGNED':suffix_file(der,s,'_space-ncct_cta'),'LVO':suffix_file(der,s,'_space-ncct_lvo-msk')}
    for name in PERF_NAMES:
        paths[name+'_ALIGNED']=suffix_file(der/'perfusion-maps',s,'_space-ncct_'+name.lower())
        paths[name+'_VALID']=exact_file(pr/(name+'_valid_PRIMARY.nii.gz'))
    for role,fn in {'BRAIN_DOMAIN':'brain_domain_hdctbet.nii.gz','CTP_INTERSECTION':'ctp_intersection_within_brain.nii.gz','PERFUSION_UNKNOWN':'perfusion_unknown.nii.gz','RELATIVE_ABNORMALITY_SCORE':'relative_abnormality_score_PRIMARY.nii.gz','ABNORMAL_MAP_COUNT':'abnormal_map_count_PRIMARY.nii.gz'}.items(): paths[role]=exact_file(pr/fn)
    for role,p in paths.items():
        require(s in p.parent.parts and not set(p.parent.parts)&{'ses-02','ses-2','ses-0002'} and 'lesion-msk' not in p.name.lower(),f'급성기 출처 오류: {p}'); PATH_ROWS.append(dict(subject=s,split=subject_split(s),role=role,path=str(p),status='AVAILABLE'))
    return paths

def baseline_for(s):
    root=DATA_ROOT/'train'/'phenotype'/s
    pp=[p for p in root.rglob('*demographic_baseline.*') if p.suffix.lower() in {'.xlsx','.csv'} and p.name.startswith(s+'_') and p.parent.name in {'ses-01','ses-1','ses-0001'} and p.parent.parent.name==s]
    t,ni,p,definition=read_baseline(s,pp); require(np.isfinite(t) and 0<=t<=1440,'invalid duration'); ni=ni if np.isfinite(ni) and 0<=ni<=42 else np.nan
    return dict(subject=s,split=subject_split(s),time_min=t,nihss=ni,source=p,definition=definition,status='OK',time_in_training_range=T_LOW<=t<=T_HIGH)

def image(s,role,p,ref=None):
    audit(s,role,p,'ACUTE_INPUT_BUILD'); im=nib.load(str(p)); require(len(im.shape)==3 and im.header.get_xyzt_units()[0]=='mm',f'{s} {role}: spatial header 오류'); require(np.isfinite(im.affine).all() and abs(np.linalg.det(im.affine[:3,:3]))>0,'invalid affine')
    if ref is not None: require(im.shape==ref.shape and np.allclose(im.affine,ref.affine,atol=1e-4,rtol=0),f'{s} {role}: grid 불일치')
    return im

def arr(im): return np.asarray(im.dataobj,dtype=np.float32)
def binary(im):
    a=arr(im); require(np.isin(a,[0,1]).all(),'nonbinary acute mask'); return a.astype(bool)

def robust(a,mask,mode):
    v=a[mask]; require(v.size>0,'relative score empty'); lo,hi=np.percentile(v,[1,99]); out=np.zeros(a.shape,np.float32)
    if hi>lo: out[mask]=2*(np.clip(v,lo,hi)-lo)/(hi-lo)-1
    elif mode=='constant_minus_one': out[mask]=-1
    return out

def distance_feature(lvo,brain,spacing,mode):
    if not lvo.any(): return np.full(lvo.shape,-1,np.float32)
    d=ndi.distance_transform_edt(~lvo,sampling=spacing)
    d=np.clip(d/150.,0,1).astype(np.float32)
    if mode.startswith('inverse'): d=1-d
    if mode.endswith('brain'): d[~brain]=0
    elif mode.endswith('outside_one'): d[~brain]=1
    elif mode.endswith('outside_minus_one'): d[~brain]=-1
    return d

def compare_channel(s,j,got,expected):
    diff=float(np.max(np.abs(got.astype(np.float32)-expected.astype(np.float32))))
    ok=bool(np.allclose(got,expected,atol=2e-5,rtol=1e-5)); PARITY.append(dict(subject=s,channel=CHANNELS[j],max_abs_difference=diff,passed=ok)); return ok

def build_inputs(s,paths,parity=False):
    global LVO_MODE,RISK_MODE
    ref=image(s,'NCCT_RAW',paths['NCCT_RAW']); shape=tuple(ref.shape); spacing=tuple(float(x) for x in ref.header.get_zooms()[:3]); affine=ref.affine
    CACHE_META[s]=dict(original_shape=shape,new_full_shape=tuple(max(n,p) for n,p in zip(shape,LOCAL_PATCH)),affine=affine.tolist(),voxel_volume_mL=abs(float(np.linalg.det(affine[:3,:3])))/1000,spacing_mm=spacing)
    # Use a temporary per-patient disk-backed cache, never write to original cache.
    work=OUT/'input_work'; work.mkdir(exist_ok=True); pf=work/f'{s}_features.npy'; pa=work/f'{s}_improved.npy'
    f=np.lib.format.open_memmap(pf,mode='w+',dtype=np.float32,shape=(16,*shape)); a=np.lib.format.open_memmap(pa,mode='w+',dtype=np.float16,shape=(6,*shape))
    f[:6]=0 # those channels are replaced by the improved 6 channels in the exact STEP14 crop function
    brain=binary(image(s,'BRAIN_DOMAIN',paths['BRAIN_DOMAIN'],ref)); obs=binary(image(s,'CTP_INTERSECTION',paths['CTP_INTERSECTION'],ref)); unknown=binary(image(s,'PERFUSION_UNKNOWN',paths['PERFUSION_UNKNOWN'],ref)); require(brain.any() and np.array_equal(unknown,brain&~obs) and not (obs&~brain).any(),'brain/CTP masks mismatch')
    f[15]=brain; f[10]=obs; f[11]=unknown
    for k,name in enumerate(PERF_NAMES): f[k+6]=binary(image(s,name+'_VALID',paths[name+'_VALID'],ref))
    risk=arr(image(s,'RELATIVE_ABNORMALITY_SCORE',paths['RELATIVE_ABNORMALITY_SCORE'],ref)); mask=brain&obs&np.isfinite(risk); require(np.array_equal(mask,obs),'relative validity mismatch')
    count=arr(image(s,'ABNORMAL_MAP_COUNT',paths['ABNORMAL_MAP_COUNT'],ref)); require(np.isfinite(count).all() and np.isin(count,[0,1,2,3,4]).all(),'abnormal map count invalid'); f[14]=count/4.
    lvo=binary(image(s,'LVO',paths['LVO'],ref))
    old=None; olda=None
    if parity:
        m=read_json(CACHE_DIR/s/'metadata.json'); require(m['subject']==s and m['channel_order']==CHANNELS and tuple(m['original_shape'])==shape and np.allclose(m['affine'],affine,atol=1e-4,rtol=0),'Train cache provenance mismatch'); old=np.load(CACHE_DIR/s/'features.npy',mmap_mode='r'); olda=np.load(NEW_CACHE/f'{s}_images.npy',mmap_mode='r')
        # Resolve only on known TRAIN cache, never using evaluation labels or scores.
        if LVO_MODE is None:
            require(lvo.any(),'first parity patient needs LVO'); matches=[]
            for mode in ['direct_all','direct_brain','direct_outside_one','direct_outside_minus_one','inverse_all','inverse_brain','inverse_outside_one','inverse_outside_minus_one']:
                d=distance_feature(lvo,brain,spacing,mode)
                if np.allclose(d,old[(12,)+original_slices(s)],atol=2e-5,rtol=1e-5): matches.append(mode)
                del d
            require(len(matches)==1,f'LVO reconstruction not uniquely verified: {matches}'); LVO_MODE=matches[0]
        if RISK_MODE is None:
            # Full-volume percentile candidate must match the original cache on all probes.
            RISK_MODE='constant_zero'
    require(LVO_MODE is not None and RISK_MODE is not None,'preprocessing parity not established')
    # Empty LVO handling was recorded as -1 sentinel in STEP12 config; require nonempty here
    # rather than guessing whether the STEP13 implementation used identical missing handling.
    if not lvo.any():
        require(not parity and s in EMPTY_B and s in HOLDOUT,'unexpected empty LVO')
        print('[EMPTY LVO] frozen STEP12 sentinel -1.0; out-of-training-support',s,flush=True)
    f[12]=distance_feature(lvo,brain,spacing,LVO_MODE); f[13]=robust(risk,mask,RISK_MODE)
    del risk,count,lvo,mask,obs,unknown
    for j,role in enumerate(CHANNELS[:6]):
        v=arr(ref if j==0 else image(s,role,paths[role],ref)); valid=brain&np.isfinite(v)
        if j>=2: valid &= (f[j+4]>.5)&(np.abs(v)!=65504.)
        n=NORM[role]; z=np.zeros(shape,np.float32); z[valid]=(np.clip(v[valid],n['lower'],n['upper'])-n['mean'])/n['std']; require(np.isfinite(z).all() and np.max(np.abs(z))<65504,'normalized value invalid'); a[j]=z.astype(np.float16); del v,z,valid
    f.flush(); a.flush()
    if parity:
        ok=[]
        for j in range(6): ok.append(compare_channel(s,j,a[j],olda[j]))
        for j in range(6,16): ok.append(compare_channel(s,j,f[j],old[(j,)+original_slices(s)]))
        save_csv(PARITY,OUT/'02_Train_전처리재현검증.csv'); require(all(ok),f'{s}: preprocessing parity failed; see 02; evaluation labels not accessed')
        del old,olda
    INPUTS[s]=(f,a)
    return pf,pa

def cleanup_inputs(s,files):
    INPUTS.pop(s,None); gc.collect()
    for p in files: Path(p).unlink(missing_ok=True)

def target_path(s):
    base=DATA_ROOT/'train'/'derivatives'/s
    folders=[base/k for k in ('ses-02','ses-2','ses-0002') if (base/k).is_dir()]; require(len(folders)==1,f'{s}: followup session unavailable')
    return suffix_file(folders[0],s,'_space-ncct_lesion-msk')

def get_target(s):
    require(s in HOLDOUT and PREDICTED==HOLDOUT and (BASE/'27_103_15_HOLDOUT_LABEL_ACCESS_LOCK.json').is_file(),'정답 접근 금지'); p=target_path(s); audit(s,'FINAL_LESION',p,'POST_INFERENCE_EVALUATION'); im=nib.load(str(p)); m=CACHE_META[s]; require(im.shape==tuple(m['original_shape']) and np.allclose(im.affine,m['affine'],atol=1e-4,rtol=0) and im.header.get_xyzt_units()[0]=='mm','target grid mismatch'); return binary(im)

def atomic_lock(group):
    require(group=='HOLDOUT' and PREDICTED==HOLDOUT,'label lock scope mismatch')
    lock=BASE/f'27_103_15_{group}_LABEL_ACCESS_LOCK.json'
    # Exclusive create: prevents accidental repeated use of independent labels.
    with lock.open('x',encoding='utf-8') as h: json.dump(dict(run=str(OUT),group=group,protocol=str(OUT/'00_고정평가계획.json')),h,ensure_ascii=False,indent=2)
    return lock

def evaluate_group(group,ids,paths):
    require(group=='HOLDOUT' and set(ids)==HOLDOUT,'Outer evaluation forbidden')
    import shutil
    # Estimate uncompressed disk requirement from acute NCCT header shapes only.
    need=0; peak=0
    for s in ids:
        im=image(s,'NCCT_RAW',paths[s]['NCCT_RAW']); n=int(np.prod(im.shape)); need+=14*n; peak=max(peak,76*n)
    require(shutil.disk_usage(OUT).free>need+peak+2*1024**3,'insufficient disk space for frozen maps and temporary cache')
    # First generate and save every prediction for the group; labels remain unopened.
    for i,s in enumerate(sorted(ids),1):
        if s in DONE_B:
            reuse_prediction(s,paths[s],group)
            print(f'[REUSE {group} {i}/{len(ids)}] {s}',flush=True)
            continue
        files=build_inputs(s,paths[s]); prob,_=infer_full_volume(s); f,a=INPUTS[s]; t=float(clinical.loc[s,'time_min']); outdir=OUT/'predictions'/group/s; outdir.mkdir(parents=True,exist_ok=False)
        for name in THS:
            q=prob if name=='FROZEN_V31' else map_from_head(s,prob,f,a,t,heads[name],name=='TIME_HEAD')
            require(np.isfinite(q).all() and q.min()>=0 and q.max()<=1,'invalid predicted map'); np.save(outdir/f'{name}.npy',q); del q
        np.save(outdir/'brain.npy',np.asarray(f[15]>.5,dtype=np.uint8)); np.save(outdir/'observed.npy',np.asarray(f[10]>.5,dtype=np.uint8)); save_json(CACHE_META[s],outdir/'metadata.json'); PREDICTED.add(s); del f,a,prob; cleanup_inputs(s,files); print(f'[PREDICT {group} {i}/{len(ids)}] {s}',flush=True)
    # Before first label read, persist proof of frozen prediction files and create lock.
    require(REUSED_B==DONE_B and PREDICTED-DONE_B==HOLDOUT-DONE_B,'resume scope mismatch')
    for p,h in RESUME_HASHES_B.items(): require(sha256_file(p)==h,'original prediction changed before label access')
    save_json(dict(reused_subjects=sorted(REUSED_B),newly_predicted_subjects=sorted(PREDICTED-DONE_B),empty_lvo_subjects=sorted(EMPTY_B),lvo_missing_sentinel=-1.0,train_empty_lvo=0,empty_lvo_empirically_validated=False),OUT/'04_복구_예측출처.json')
    require(PREDICTED==HOLDOUT and len(PREDICTED)==18,'전체 예측 저장 전 정답 접근 금지')
    prediction_hashes={}
    for s in sorted(HOLDOUT):
        d=OUT/'predictions'/group/s
        for name in [*THS,'brain','observed']:
            p=d/f'{name}.npy'; x=np.load(p,mmap_mode='r'); require(tuple(x.shape)==tuple(CACHE_META[s]['original_shape']),'saved prediction grid mismatch'); require(np.isfinite(x).all(),'saved prediction nonfinite'); del x
            prediction_hashes[str(p)]=sha256_file(p)
        p=d/'metadata.json'; prediction_hashes[str(p)]=sha256_file(p)
    require(len(prediction_hashes)==108,'prediction file count mismatch')
    for p,h in PROTECTED.items(): require(sha256_file(p)==h,'protected input changed before label access: '+p)
    save_json(prediction_hashes,OUT/'04_정답접근전_예측_SHA256.json')
    save_json(sorted(PREDICTED),OUT/'04_정답접근전_예측완료.json'); lock=atomic_lock(group)
    GROUP_STATUS[group]['label_lock']=str(lock)
    for i,s in enumerate(sorted(ids),1):
        t=get_target(s); m=CACHE_META[s]; v=m['voxel_volume_mL']; outdir=OUT/'predictions'/group/s; brain=np.load(outdir/'brain.npy',mmap_mode='r')>0; obs=np.load(outdir/'observed.npy',mmap_mode='r')>0; labels,n=ndi.label(t,structure=STRUCTURE26); sizes=np.bincount(labels.ravel(),minlength=n+1)
        for name,th in THS.items():
            q=np.load(outdir/f'{name}.npy',mmap_mode='r'); mask=q>=th; row=dict(subject=s,split=group,model=name,threshold=th,time_min=float(clinical.loc[s,'time_min']),time_in_training_range=bool(clinical.loc[s,'time_in_training_range']),**segmentation_metrics(mask,t,v),**official_metrics(t,mask,v),**probability_metrics(s,q,t,brain)); RESULTS.append(row)
            overlap=np.bincount(labels[mask],minlength=n+1)
            for k in range(1,n+1):
                vol=sizes[k]*v; frac=overlap[k]/sizes[k]; COMPONENTS.append(dict(subject=s,split=group,model=name,component_id=k,true_volume_mL=vol,size_group='<1mL' if vol<1 else '1-10mL' if vol<10 else '>=10mL',overlap_fraction=frac,detected_any=frac>0,detected_10pct=frac>=.1))
            for rn,region in [('CTP_OBSERVED',obs),('CTP_UNKNOWN',brain&~obs),('OUTSIDE_BRAIN',~brain)]: COVERAGE.append(dict(subject=s,split=group,model=name,region=rn,true_voxels=int((t&region).sum()),overlap_voxels=int((t&mask&region).sum()),predicted_voxels=int((mask&region).sum())))
            if name==PRIMARY:
                for label,aa in [('risk',np.asarray(q)),('mask',mask.astype(np.uint8))]:
                    im=nib.Nifti1Image(aa,np.asarray(m['affine'])); im.header.set_xyzt_units('mm'); nib.save(im,str(outdir/f'TIME_HEAD_{label}.nii.gz'))
            del q,mask
        del t,labels,brain,obs
        save_csv(RESULTS,OUT/'05_독립환자별_평가.csv'); save_csv(COMPONENTS,OUT/'06_병변별_평가.csv'); save_csv(COVERAGE,OUT/'07_관측영역별_평가.csv'); print(f'[EVAL {group} {i}/{len(ids)}] {s}',flush=True)
    GROUP_STATUS[group]['status']='COMPLETE'

def bootstrap():
    d=pd.DataFrame(RESULTS)
    if d.empty: return
    rng=np.random.default_rng(20261206)
    for group,part in d.groupby('split'):
        if GROUP_STATUS[group]['status']!='COMPLETE': continue
        for metric in METRICS:
            wide=part.pivot(index='subject',columns='model',values=metric)
            for name in THS:
                a=wide[name].to_numpy(float); a=a[np.isfinite(a)]
                if len(a):
                    dist=a[rng.integers(len(a),size=(5000,len(a)))].mean(axis=1); BOOT.append(dict(split=group,model=name,metric=metric,n=len(a),mean=a.mean(),ci_low=np.quantile(dist,.025),ci_high=np.quantile(dist,.975)))
            for other in ['FROZEN_V31','IMAGE_HEAD']:
                a=(wide[PRIMARY]-wide[other]).to_numpy(float); a=a[np.isfinite(a)]
                if len(a):
                    dist=a[rng.integers(len(a),size=(5000,len(a)))].mean(axis=1); PAIRED.append(dict(split=group,comparison=f'{PRIMARY} minus {other}',metric=metric,n=len(a),mean_difference=a.mean(),ci_low=np.quantile(dist,.025),ci_high=np.quantile(dist,.975)))
    save_csv(BOOT,OUT/'08_모델별_신뢰구간.csv'); save_csv(PAIRED,OUT/'09_동일환자_차이신뢰구간.csv')


REUSED_B=set()
def reuse_prediction(s,paths,group):
    import shutil
    require(group=='HOLDOUT' and s in DONE_B and s not in PREDICTED,'reuse scope mismatch')
    old=OLD_B/'predictions'/group/s; new=OUT/'predictions'/group/s
    ref=image(s,'NCCT_RAW',paths['NCCT_RAW']); shape=tuple(ref.shape)
    m=read_json(old/'metadata.json'); spacing=tuple(float(x) for x in ref.header.get_zooms()[:3])
    require(tuple(m['original_shape'])==shape and np.allclose(m['affine'],ref.affine,atol=1e-4,rtol=0) and np.allclose(m['spacing_mm'],spacing,atol=1e-6,rtol=0) and np.isclose(m['voxel_volume_mL'],abs(float(np.linalg.det(ref.affine[:3,:3])))/1000,atol=1e-10,rtol=1e-6),'prior prediction metadata mismatch')
    prior=read_csv(OLD_B/'03_임상시간검증.csv'); pr=prior.loc[prior.subject==s]; require(len(pr)==1,'old clinical row missing')
    pr=pr.iloc[0]; cur=clinical.loc[s]
    require(pr['status']==cur['status']=='OK' and np.allclose([float(pr['time_min']),float(pr['nihss'])],[float(cur['time_min']),float(cur['nihss'])],atol=1e-9,rtol=0,equal_nan=True) and str(pr['source'])==str(cur['source']) and str(pr['definition'])==str(cur['definition']),'old clinical inputs differ')
    for fn in sorted(PRED_FILES_B):
        p=old/fn; expected=RESUME_HASHES_B[str(p)]
        require(sha256_file(p)==expected,'old prediction SHA mismatch')
        if fn.endswith('.npy'):
            a=np.load(p,mmap_mode='r',allow_pickle=False)
            require(tuple(a.shape)==shape and np.isfinite(a).all(),'prior prediction array invalid')
            if fn in ('brain.npy','observed.npy'):
                role='BRAIN_DOMAIN' if fn=='brain.npy' else 'CTP_INTERSECTION'
                require(np.isin(a,[0,1]).all() and np.array_equal(a,binary(image(s,role,paths[role],ref))),'old prediction mask differs from verified acute mask')
            else: require(a.min()>=0 and a.max()<=1,'prior probability out of range')
            del a
    new.mkdir(parents=True,exist_ok=False)
    for fn in sorted(PRED_FILES_B):
        source=old/fn; target=new/fn; shutil.copy2(source,target)
        require(sha256_file(target)==RESUME_HASHES_B[str(source)],'copied prediction hash mismatch')
    CACHE_META[s]=m; PREDICTED.add(s); REUSED_B.add(s)

OUT.mkdir(parents=False,exist_ok=True)
TRAIN=set(); INNER=set(); OUTER=set(); HOLDOUT=set(); ALLOWED=set(); stage='START'; summary={}
try:
    stage='FREEZE'
    PROTECTED.update(VERIFIED_B)
    sf=SPLIT_DIR/'27_25_patient_split.csv'; ff=SPLIT_DIR/'27_25_development_folds.csv'
    require(protect(sf)=='b6eeb93ebf150e0a91748a1939a9e36445c9dd6d836a80d29a0182896e58e740','split SHA mismatch'); require(protect(ff)=='5b233a52a03503abadb256968627843ee3e72ba94a7b40014052a6510e24f553','fold SHA mismatch'); protect(SCALER_FILE)
    sp=read_csv(sf); fo=read_csv(ff); sc=read_json(SCALER_FILE)['1']; TRAIN=set(sc['train_ids']); INNER=set(sc['inner_ids']); OUTER=set(sc['outer_ids']); HOLDOUT=set(sp.loc[sp.split=='보관평가자료','subject']); ALLOWED=TRAIN|HOLDOUT
    require((len(TRAIN),len(INNER),len(OUTER),len(HOLDOUT))==(46,10,15,18) and len(TRAIN|INNER|OUTER|HOLDOUT)==89 and OUTER==set(fo.loc[fo.validation_fold==1,'subject']) and TRAIN|INNER|OUTER==set(sp.loc[sp.split=='개발자료','subject']),'split mismatch')
    for p in [RUN/'23_최종검증요약.json',SOURCE14/'23_최종검증요약.json',SOURCE14/'02_조건설정.json',SOURCE14/'03_경량모델_가중치.json']: protect(p)
    source=read_json(RUN/'23_최종검증요약.json'); result14=read_json(SOURCE14/'23_최종검증요약.json'); require(source['technical_pass'] and result14['technical_pass'] and source['outer_images_accessed']==source['holdout_images_accessed']==result14['outer_images_accessed']==result14['holdout_images_accessed']==0,'source provenance mismatch'); require(result14['selected_thresholds']==THS,'threshold mismatch')
    cfg=read_json(SOURCE14/'02_조건설정.json'); require(cfg==EXPECTED_CFG and set(cfg['train_ids'])==TRAIN and set(cfg['inner_ids'])==INNER,'condition settings differ from uploaded final settings'); heads=read_json(SOURCE14/'03_경량모델_가중치.json'); require(heads==EXPECTED_HEADS,'head weights differ from uploaded final weights'); NORM=source['normalization']; require(NORM==EXPECTED_NORM,'normalization settings mismatch')
    for h in heads.values(): h['coef']=np.asarray(h['coef'],np.float32)
    require(len(heads['IMAGE_HEAD']['coef'])==15 and len(heads['TIME_HEAD']['coef'])==18,'head schema mismatch')
    T_MEAN=cfg['time_mean']; T_STD=cfg['time_std']; T_LOW=cfg['time_min']; T_HIGH=cfg['time_max']; USE_NIHSS=cfg['use_nihss']; NI_MEAN=cfg['nihss_mean']; NI_STD=cfg['nihss_std']; require(T_STD>0 and NI_STD>0,'invalid fixed scaler')
    ckpath=RUN/'checkpoints'/'best_model.pt'; require(protect(ckpath)==EXPECTED_CK==source['best_checkpoint_sha256']==cfg['source_checkpoint_sha256'],'checkpoint SHA mismatch'); require(protect(MODEL_FILE)==EXPECTED_MODEL==source['model_source_sha256'],'model source SHA mismatch'); NEW_CACHE=Path(source['improved_cache_source']); require(NEW_CACHE.is_dir(),'parity cache missing')
    save_json(dict(primary=PRIMARY,comparators=['FROZEN_V31','IMAGE_HEAD'],thresholds=THS,groups=GROUPS_TO_EVALUATE,train_ids=sorted(TRAIN),inner_ids=sorted(INNER),outer_ids=sorted(OUTER),holdout_ids=sorted(HOLDOUT),normalization=NORM,conditions=cfg,heads=heads,sha256=PROTECTED,bootstrap_replicates=5000,no_fit=True,no_tuning=True,prior_independent_access_history_fully_audited=False),OUT/'00_고정평가계획.json')
    stage='API_MODEL_PREFLIGHT'
    from panoptica import InputType,Panoptica_Evaluator,ConnectedComponentsInstanceApproximator,NaiveThresholdMatching
    PANOPTICA_VERSION=version('panoptica'); require(PANOPTICA_VERSION=='2.1.7','Panoptica version differs from STEP14; use the same venv'); official_evaluator=Panoptica_Evaluator(expected_input=InputType.SEMANTIC,instance_approximator=ConnectedComponentsInstanceApproximator(),instance_matcher=NaiveThresholdMatching(matching_threshold=.2)); evaluator_preflight()
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16 unavailable'); DEVICE=torch.device('cuda:0'); AMP_DTYPE=torch.bfloat16
    ns={}; exec(compile(MODEL_FILE.read_text(encoding='utf-8-sig'),str(MODEL_FILE),'exec'),ns); model=ns['IndependentResidualUNet3D'](in_channels=16,base=16).to(DEVICE); ck=torch.load(ckpath,map_location='cpu',weights_only=True); require(ck['model_source_sha256']==EXPECTED_MODEL and set(ck['training_config']['train_ids'])==TRAIN and set(ck['training_config']['inner_ids'])==INNER,'checkpoint provenance mismatch'); model.load_state_dict(ck['model_state_dict'],strict=True); del ck; model.requires_grad_(False); model.eval()
    stage='TRAIN_INPUT_PARITY'
    for s in sorted(TRAIN)[:3]:
        files=build_inputs(s,paths_for(s),parity=True); cleanup_inputs(s,files); print('[PASS] TRAIN input parity',s,flush=True)
    save_json(dict(lvo_mode=LVO_MODE,relative_mode=RISK_MODE,train_probes=sorted(TRAIN)[:3],all_channels_passed=True),OUT/'02_전처리재현설정.json')
    stage='EVALUATION_INPUT_PREFLIGHT'
    require(HOLDOUT==EXPECTED_HOLDOUT and not (BASE/'27_103_15_HOLDOUT_LABEL_ACCESS_LOCK.json').exists(),'Holdout scope / lock mismatch')
    all_paths={}
    for group,ids in [('OUTER',OUTER),('HOLDOUT',HOLDOUT)]:
        if group not in GROUPS_TO_EVALUATE: continue
        lock=BASE/f'27_103_15_{group}_LABEL_ACCESS_LOCK.json'
        if lock.exists(): GROUP_STATUS[group]=dict(status='BLOCKED_PREVIOUS_LABEL_ACCESS',expected=len(ids),label_lock=str(lock)); continue
        bad=[]
        for s in sorted(ids):
            try:
                all_paths[s]=paths_for(s); target_path(s)  # existence only; no label content read
                CLINICAL.append(baseline_for(s))
            except Exception as e: bad.append(s); PATH_ROWS.append(dict(subject=s,split=group,status='REVIEW',error=str(e))); CLINICAL.append(dict(subject=s,split=group,status='REVIEW',error=str(e)))
        GROUP_STATUS[group]=dict(status='READY' if not bad else 'BLOCKED_MISSING_INPUT',expected=len(ids),unavailable=bad)
        print('[INPUT PREFLIGHT]',group,GROUP_STATUS[group],flush=True)
    save_csv(PATH_ROWS,OUT/'01_독립평가_입력경로검증.csv'); save_csv(CLINICAL,OUT/'03_임상시간검증.csv'); save_json(GROUP_STATUS,OUT/'03_평가군상태.json'); clinical=pd.DataFrame(CLINICAL).set_index('subject') if CLINICAL else pd.DataFrame()
    for group,ids in [('OUTER',OUTER),('HOLDOUT',HOLDOUT)]:
        if GROUP_STATUS.get(group,{}).get('status')!='READY': continue
        stage='EVALUATE_'+group
        try: evaluate_group(group,ids,all_paths)
        except Exception as e:
            GROUP_STATUS[group]['status']='INCOMPLETE'; ERRORS.append(dict(stage=stage,error=str(e),traceback=traceback.format_exc())); print(traceback.format_exc(),flush=True)
        save_json(GROUP_STATUS,OUT/'03_평가군상태.json')
    stage='SUMMARIZE'; bootstrap()
    if RESULTS:
        d=pd.DataFrame(RESULTS); d=d[d['split'].map(lambda g: GROUP_STATUS[g]['status']=='COMPLETE')]
        if not d.empty:
            means=d.groupby(['split','model'])[METRICS].mean().reset_index(); save_csv(means,OUT/'12_독립평가_모델비교.csv'); print(means.to_string(index=False),flush=True)
            summary['independent_metrics']=means.to_dict(orient='records')
    for p,h in PROTECTED.items(): require(sha256_file(p)==h,'protected source modified: '+p)
    require(not any(r['subject'] in OUTER for r in ACCESS_LOG),'Outer access forbidden')
    require(GROUP_STATUS.get('HOLDOUT',{}).get('status')!='COMPLETE' or len(RESULTS)==54,'incomplete Holdout results')
    summary.update(technical_pass=all(GROUP_STATUS.get(g,{}).get('status')=='COMPLETE' for g in GROUPS_TO_EVALUATE),decision='FIXED_INDEPENDENT_EVALUATION_COMPLETE' if all(GROUP_STATUS.get(g,{}).get('status')=='COMPLETE' for g in GROUPS_TO_EVALUATE) else 'REVIEW_INDEPENDENT_EVALUATION_INCOMPLETE')
except Exception as e:
    ERRORS.append(dict(stage=stage,error=str(e),traceback=traceback.format_exc())); print(traceback.format_exc(),flush=True); summary.update(technical_pass=False,decision='REVIEW_'+stage)
finally:
    save_csv(PATH_ROWS,OUT/'01_독립평가_입력경로검증.csv'); save_csv(PARITY,OUT/'02_Train_전처리재현검증.csv'); save_csv(CLINICAL,OUT/'03_임상시간검증.csv'); save_csv(RESULTS,OUT/'05_독립환자별_평가.csv'); save_csv(COMPONENTS,OUT/'06_병변별_평가.csv'); save_csv(COVERAGE,OUT/'07_관측영역별_평가.csv'); save_csv(BOOT,OUT/'08_모델별_신뢰구간.csv'); save_csv(PAIRED,OUT/'09_동일환자_차이신뢰구간.csv'); save_json(ERRORS,OUT/'10_오류및검토필요사항.json'); save_csv(ACCESS_LOG,OUT/'11_자료접근기록.csv'); save_json(GROUP_STATUS,OUT/'03_평가군상태.json')
    target_seen={r['subject'] for r in ACCESS_LOG if r['role'] in TARGET_ROLES}; summary.update(reused_prediction_subjects=sorted(REUSED_B),newly_predicted_subjects=sorted(PREDICTED-DONE_B),empty_lvo_subjects=sorted(EMPTY_B),lvo_missing_sentinel=-1.0,empty_lvo_train_cases=0,empty_lvo_empirically_validated=False,STEP=STEP,VERSION=VERSION,primary=PRIMARY,thresholds=THS,group_status=GROUP_STATUS,outer_labels_accessed=len(target_seen&OUTER),holdout_labels_accessed=len(target_seen&HOLDOUT),model_retrained=False,thresholds_tuned=False,prior_independent_access_history_fully_audited=False,overfitting_excluded=False,causal_effect_verified=False,errors_recorded=len(ERRORS),runtime_minutes=(time.perf_counter()-START)/60,output=str(OUT)); save_json(summary,OUT/'23_최종검증요약.json'); print(json.dumps(clean(summary),ensure_ascii=False,indent=2),flush=True)