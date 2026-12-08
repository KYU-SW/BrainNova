# -*- coding: utf-8 -*-
STEP='27-103-16'
VERSION='27-103-16-frozen-spatial-time-scenarios-v1'
print(STEP,flush=True)
print(VERSION,flush=True)
from pathlib import Path
from datetime import datetime
import hashlib, json, os, time, traceback, shutil, gc, re
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.special import expit, logit

START=time.perf_counter()
DATA=Path(r'D:\Brain(Dataset)\Brain')
BASE=DATA/'ISLES24_outputs_v7'/'atlas_batch'/'20261105_231601'
EVAL=BASE/'27_103_15B_resume_20261206_081010_065616'
OLD=BASE/'27_103_15B_holdout_eval_20261206_074333_658799'
PERF=BASE/'27_103_15A_v5_holdout_perfusion_20261206_063946_945124'/'perfusion_candidates'
HEAD=BASE/'27_103_14_frozen_time_head_20261206_040901_907684'
OUT=BASE/f'27_103_16_spatial_time_maps_{datetime.now():%Y%m%d_%H%M%S_%f}'
IDS=tuple('sub-stroke'+x for x in ('0017','0019','0020','0028','0043','0071','0073','0082','0092','0093','0096','0099','0100','0110','0115','0118','0119','0188'))
EMPTY={'sub-stroke0100'}
TIMES=(60,90,120,180,240,300,360,420)
TH=0.15
MAPS=('CBF','CBV','MTT','Tmax')
MODELS=('FROZEN_V31','IMAGE_HEAD','TIME_HEAD')
FILES=tuple(m+'.npy' for m in MODELS)+('brain.npy','observed.npy','metadata.json')
PINNED={'00_고정평가계획.json':'7dd853daa8ccdb424df66e54075463591907925617fd07822d56f48cd3727e6b','23_최종검증요약.json':'c6cc33ef1b0c0fe8c2a7564071647e9eb4d4ff7803f5faa08f4e3b011a14f95b','04_복구_예측출처.json':'c812ddacf62272ef65d15e76c580fc8899fd847497fcc7756f52c0340c0ac4a1'}
EXPECTED_CK='3e1723691e78819e742d4d9ced325f34c352dc5e2946a78bd43623865091d86c'
EXPECTED_MODEL='64b4a35563951e830a98b5f2b3b1fed493d08e898275fc2f9a774bf5dae4849f'
EXPECTED_TIME={'sub-stroke0017':160.75,'sub-stroke0019':81.,'sub-stroke0020':76.1,'sub-stroke0028':87.71666666666667,'sub-stroke0043':84.75,'sub-stroke0071':117.61666666666667,'sub-stroke0073':107.53333333333333,'sub-stroke0082':95.1,'sub-stroke0092':65.26666666666667,'sub-stroke0093':129.25,'sub-stroke0096':144.81666666666666,'sub-stroke0099':109.9,'sub-stroke0100':96.65,'sub-stroke0110':169.23333333333332,'sub-stroke0115':141.5,'sub-stroke0118':146.91666666666666,'sub-stroke0119':199.36666666666667,'sub-stroke0188':98.06666666666666}
PROTECTED={}; ACCESS=[]; PARITY=[]; SCENARIOS=[]; SENS=[]; MANIFEST=[]; PATIENTS=[]; COMPLETED=[]
STAGE='START'; SUBJECT=None

def require(ok,msg):
    if not bool(ok): raise RuntimeError(str(msg))

def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,np.generic): return clean(x.item())
    if isinstance(x,Path): return str(x)
    if isinstance(x,float) and not np.isfinite(x): return None
    return x

def jread(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def jwrite(p,obj):
    p=Path(p); temp=p.with_name(p.name+'.tmp'); temp.write_text(json.dumps(clean(obj),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8'); os.replace(temp,p)
def cwrite(p,rows):
    p=Path(p); temp=p.with_name(p.name+'.tmp'); pd.DataFrame(rows).to_csv(temp,index=False,encoding='utf-8-sig'); os.replace(temp,p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def safe_path(p):
    p=Path(p).resolve(); require(p.is_relative_to(DATA.resolve()),f'path outside data root: {p}')
    require(not set(x.lower() for x in p.parts)&{'ses-02','ses-2','ses-0002'},f'followup access forbidden: {p}')
    require(not any(x in p.name.lower() for x in ('lesion-msk','infarct','dwi','adc','target.npy','global_target','final_lesion')),f'outcome path forbidden: {p}')
    return p

def protect(p,expected=None):
    p=safe_path(p); require(p.is_file(),f'missing {p}')
    k=str(p)
    if k in PROTECTED:
        require(expected is None or expected==PROTECTED[k],f'conflicting hash {p}'); return p
    h=sha(p); require(expected is None or h==expected,f'SHA256 mismatch: {p}'); PROTECTED[k]=h; return p

def from_plan(p):
    p=safe_path(p); require(str(p) in PLAN_HASHES,f'no frozen source hash: {p}'); return protect(p,PLAN_HASHES[str(p)])

def audit(s,role,p):
    require(s in IDS,'non-holdout subject'); p=safe_path(p); require(s in p.parts,'subject path mismatch'); require(str(p) in PROTECTED,'unverified input')
    ACCESS.append(dict(subject=s,role=role,path=str(p),sha256=PROTECTED[str(p)],stage='FROZEN_SCENARIO_INPUT'))
    return p

def nii(s,role,p,ref=None):
    im=nib.load(str(audit(s,role,p))); require(len(im.shape)==3 and im.header.get_xyzt_units()[0]=='mm','NIfTI spatial units/shape')
    require(np.isfinite(im.affine).all() and abs(np.linalg.det(im.affine[:3,:3]))>0,'invalid affine')
    if ref is not None: require(im.shape==ref.shape and np.allclose(im.affine,ref.affine,atol=1e-4,rtol=0),f'grid mismatch {s} {role}')
    return im

def raw(im): return np.asarray(im.dataobj,dtype=np.float32)
def binary(a):
    require(np.isin(a,[0,1]).all(),'non-binary mask'); return np.asarray(a,dtype=bool)
def npy(s,role,p,shape):
    a=np.load(audit(s,role,p),mmap_mode='r',allow_pickle=False); require(tuple(a.shape)==tuple(shape) and np.isfinite(a).all(),f'array invalid {s} {role}'); return a

def patient_paths(s):
    d=DATA/'train'/'derivatives'/s/'ses-01'; r=DATA/'train'/'raw_data'/s/'ses-01'; p=PERF/s; pred=EVAL/'predictions'/'HOLDOUT'/s
    result={'NCCT':from_plan(r/f'{s}_ses-01_ncct.nii.gz'),'LVO':from_plan(d/f'{s}_ses-01_space-ncct_lvo-msk.nii.gz')}
    for name in MAPS:
        result[name]=from_plan(d/'perfusion-maps'/f'{s}_ses-01_space-ncct_{name.lower()}.nii.gz')
        result[name+'_VALID']=from_plan(p/f'{name}_valid_PRIMARY.nii.gz')
    for role,fn in {'BRAIN':'brain_domain_hdctbet','OBS':'ctp_intersection_within_brain','UNKNOWN':'perfusion_unknown','RISK':'relative_abnormality_score_PRIMARY','COUNT':'abnormal_map_count_PRIMARY'}.items(): result[role]=from_plan(p/(fn+'.nii.gz'))
    for name in FILES: result[name]=protect(pred/name,PRED_HASHES[str((pred/name).resolve())])
    return result

def normalize_perf(v,brain,valid,n):
    # Exact STEP15 normalization including float16 storage and float32 restoration.
    keep=brain & np.isfinite(v) & valid & (np.abs(v)!=65504.)
    z=np.zeros(v.shape,np.float32); z[keep]=(np.clip(v[keep],n['lower'],n['upper'])-n['mean'])/n['std']
    require(np.isfinite(z).all() and np.max(np.abs(z))<65504,'invalid normalized perfusion')
    return z.astype(np.float16)

def robust(a,mask,mode):
    # Frozen evaluator implementation; do not fit cohort statistics or alter clipping.
    v=a[mask]; require(v.size>0,'relative score empty'); lo,hi=np.percentile(v,[1,99]); out=np.zeros(a.shape,np.float32)
    if hi>lo: out[mask]=2*(np.clip(v,lo,hi)-lo)/(hi-lo)-1
    elif mode=='constant_minus_one': out[mask]=-1
    return out

def feature_matrix(z,risk,count,obs,unknown,perfs,valids,nihss,missing,ts):
    # Original STEP15 feature ordering, including 3 time terms.
    cols=[z,risk,count,obs,unknown]
    for a,v in zip(perfs,valids): cols.extend([a.astype(np.float32),v])
    cols.extend([np.full(len(z),nihss),np.full(len(z),missing)])
    if ts is not None: cols.extend([np.full(len(z),ts),ts*z,ts*risk])
    x=np.column_stack(cols).astype(np.float32); require(np.isfinite(x).all(),'nonfinite head features'); return x

def analytic_terms(x,c,b,tstd):
    # z(t) = intercept_at_training_mean + slope_per_min * (t - train_mean).
    a=x[:,:15]@c[:15]+b
    slope=(c[15]+c[16]*x[:,0]+c[17]*x[:,1])/tstd
    return a.astype(np.float32),slope.astype(np.float32)

def scenario(a,slope,t,mean): return expit(a+slope*np.float32(t-mean)).astype(np.float32,copy=False)

def parity_update(name,got,expected,stats):
    require(got.shape==expected.shape and np.isfinite(got).all(),'parity shape/finite')
    diff=np.abs(got-expected); stats[name][0]=max(stats[name][0],float(diff.max())); stats[name][1]+=float(diff.astype(np.float64).sum()); stats[name][2]+=diff.size
    stats[name][3]+=int(np.count_nonzero(~np.isclose(got,expected,atol=2e-6,rtol=2e-5)))

def selftest():
    rng=np.random.default_rng(20261206); z=rng.uniform(-10,10,257).astype(np.float32); r=rng.uniform(-1,1,257).astype(np.float32)
    p=[rng.normal(size=257).astype(np.float16) for _ in MAPS]; v=[rng.integers(0,2,257).astype(bool) for _ in MAPS]; obs=v[0]; unknown=~obs; count=rng.integers(0,5,257).astype(np.float32)/4
    c=np.asarray(PLAN['heads']['TIME_HEAD']['coef'],np.float32); b=PLAN['heads']['TIME_HEAD']['intercept']; mean=CFG['time_mean']; std=CFG['time_std']; base=feature_matrix(z,r,count,obs,unknown,p,v,.3,False,0.)
    a,slope=analytic_terms(base,c,b,std)
    for t in TIMES:
        x=feature_matrix(z,r,count,obs,unknown,p,v,.3,False,(t-mean)/std)
        require(np.allclose(scenario(a,slope,t,mean),expit(x@c+b),atol=2e-6,rtol=2e-5),'synthetic time decomposition mismatch')
    t=120.; q=scenario(a,slope,t,mean); derivative=q*(1-q)*slope*60
    numeric=(scenario(a,slope,t+.25,mean)-scenario(a,slope,t-.25,mean))*120
    require(np.allclose(derivative,numeric,atol=3e-5,rtol=.01),'derivative finite-difference mismatch')
    print('[PASS] synthetic frozen head + analytic derivative',flush=True)

def save_nii(s,d,name,a,ref,unit,desc):
    require(tuple(a.shape)==tuple(ref.shape) and np.isfinite(a).all(),f'invalid map {name}')
    a=np.asarray(a); require(a.dtype in (np.dtype('float32'),np.dtype('uint8')),'output dtype')
    path=d/(name+'.nii.gz'); require(not path.exists(),'output exists')
    im=nib.Nifti1Image(a,ref.affine); im.set_data_dtype(a.dtype); im.header.set_xyzt_units('mm'); im.header['descrip']=desc.encode('ascii','replace')[:79]
    nib.save(im,str(path)); check=nib.load(str(path)); require(check.shape==ref.shape and np.allclose(check.affine,ref.affine,atol=1e-4,rtol=0) and check.get_data_dtype()==a.dtype and np.array_equal(np.asarray(check.dataobj),a),f'NIfTI roundtrip failed {name}')
    MANIFEST.append(dict(subject=s,name=name,path=str(OUT/'maps'/s/path.name),sha256=sha(path),shape='x'.join(map(str,a.shape)),dtype=str(a.dtype),unit=unit,description=desc,brain_mask_required=True))

def region_rows(s,t,q,brain,obs,voxel):
    for name,m in [('BRAIN',brain),('CTP_OBSERVED',obs),('CTP_UNKNOWN',brain&~obs)]:
        n=int(m.sum()); a=q[m]; SCENARIOS.append(dict(subject=s,time_min=t,region=name,region_voxels=n,region_volume_mL=n*voxel,mean_model_score=float(a.mean(dtype=np.float64)) if n else None,score_weighted_volume_mL=float(a.sum(dtype=np.float64)*voxel),above_fixed_threshold_voxels=int((a>=TH).sum()),above_fixed_threshold_volume_mL=float((a>=TH).sum()*voxel),threshold=TH,empty_lvo=s in EMPTY,interpretation='EXPLORATORY_NOT_CALIBRATED_OR_CAUSAL'))

def process(s,paths):
    ref=nii(s,'NCCT',paths['NCCT']); shape=tuple(ref.shape); n=int(np.prod(shape)); voxel=abs(float(np.linalg.det(ref.affine[:3,:3])))/1000
    meta=jread(audit(s,'PREDICTION_METADATA',paths['metadata.json'])); require(tuple(meta['original_shape'])==shape and np.allclose(meta['affine'],ref.affine,atol=1e-4,rtol=0) and np.isclose(meta['voxel_volume_mL'],voxel,atol=1e-10,rtol=1e-6),'metadata grid mismatch')
    brain=binary(raw(nii(s,'BRAIN',paths['BRAIN'],ref))); obs=binary(raw(nii(s,'CTP_OBSERVED',paths['OBS'],ref))); unknown=binary(raw(nii(s,'CTP_UNKNOWN',paths['UNKNOWN'],ref)))
    require(brain.any() and obs.any() and not (obs&~brain).any() and np.array_equal(unknown,brain&~obs),'domain masks mismatch')
    require(np.array_equal(brain,npy(s,'SAVED_BRAIN',paths['brain.npy'],shape)) and np.array_equal(obs,npy(s,'SAVED_OBSERVED',paths['observed.npy'],shape)),'saved masks mismatch')
    lvo=binary(raw(nii(s,'LVO_INPUT',paths['LVO'],ref))); require(bool(lvo.any())==(s not in EMPTY),'unexpected empty LVO'); del lvo
    prob=npy(s,'FROZEN_V31',paths['FROZEN_V31.npy'],shape); old_time=npy(s,'SAVED_TIME_HEAD',paths['TIME_HEAD.npy'],shape); old_image=npy(s,'SAVED_IMAGE_HEAD',paths['IMAGE_HEAD.npy'],shape)
    for a in (prob,old_time,old_image): require(a.dtype==np.float32 and a.min()>=0 and a.max()<=1,'saved probability range/dtype')
    r=raw(nii(s,'RELATIVE_ABNORMALITY_SCORE',paths['RISK'],ref)); mask=brain&obs&np.isfinite(r); require(np.array_equal(mask,obs),'relative validity mismatch'); risk=robust(r,mask,RISK_MODE); del r,mask
    count=raw(nii(s,'ABNORMAL_MAP_COUNT',paths['COUNT'],ref)); require(np.isfinite(count).all() and np.isin(count,[0,1,2,3,4]).all(),'abnormal map count invalid'); count=count/4.
    perfs=[]; valids=[]
    for k in MAPS:
        v=binary(raw(nii(s,k+'_VALID',paths[k+'_VALID'],ref))); require(not (v&~obs).any(),'perfusion validity outside observed')
        a=raw(nii(s,k+'_ALIGNED',paths[k],ref)); perfs.append(normalize_perf(a,brain,v,PLAN['normalization'][k+'_ALIGNED']).ravel()); valids.append(v.ravel()); del a,v
    clinical=CLIN.loc[s]; t=float(clinical['time_min']); ni=float(clinical['nihss']); missing=not np.isfinite(ni); nihss=0. if missing else (ni-CFG['nihss_mean'])/CFG['nihss_std']
    mean=CFG['time_mean']; std=CFG['time_std']; ts=(t-mean)/std; ct=np.asarray(PLAN['heads']['TIME_HEAD']['coef'],np.float32); ci=np.asarray(PLAN['heads']['IMAGE_HEAD']['coef'],np.float32); bt=PLAN['heads']['TIME_HEAD']['intercept']; bi=PLAN['heads']['IMAGE_HEAD']['intercept']
    # Flatten once: NIfTI arrays can be Fortran ordered; repeated ravel would copy each chunk.
    rf=risk.ravel(); cf=count.ravel(); of=obs.ravel(); uf=unknown.ravel(); pf=prob.ravel(); tf=old_time.ravel(); imf=old_image.ravel()
    a0=np.empty(n,np.float32); sl=np.empty(n,np.float32); stats={k:[0.,0.,0,0] for k in ('IMAGE_HEAD_DIRECT','TIME_HEAD_DIRECT','TIME_HEAD_ANALYTIC')}
    # Use the original chunk size and exact feature construction on the entire NCCT grid.
    # Parity is checked outside brain too; visualization masking occurs only afterwards.
    for st in range(0,n,200000):
        ix=slice(st,min(st+200000,n)); z=logit(np.clip(pf[ix],1e-5,1-1e-5)); x=feature_matrix(z,rf[ix],cf[ix],of[ix],uf[ix],[p[ix] for p in perfs],[v[ix] for v in valids],nihss,missing,ts)
        img=expit(x[:,:15]@ci+bi); ti=expit(x@ct+bt); a0[ix],sl[ix]=analytic_terms(x,ct,bt,std)
        parity_update('IMAGE_HEAD_DIRECT',img,imf[ix],stats); parity_update('TIME_HEAD_DIRECT',ti,tf[ix],stats); parity_update('TIME_HEAD_ANALYTIC',scenario(a0[ix],sl[ix],t,mean),tf[ix],stats)
    for name,(mx,total,nv,bad) in stats.items(): PARITY.append(dict(subject=s,check=name,max_abs_difference=mx,mean_abs_difference=total/nv,voxels=nv,mismatch_voxels=bad,passed=bad==0))
    cwrite(OUT/'02_실측시간_재현검증.csv',PARITY); require(all(x[3]==0 for x in stats.values()),f'{s}: frozen head parity failed; do not modify model')
    print('[PARITY PASS]',s,{k:round(v[0],9) for k,v in stats.items()},flush=True)
    del perfs,valids,risk,count,old_image,prob,rf,cf,of,uf,pf,tf,imf; gc.collect()
    a0=a0.reshape(shape); sl=sl.reshape(shape)
    # Output masks are explicit; zero outside brain is a display fill, not a risk prediction.
    d=OUT/'maps'/('.partial_'+s); d.mkdir(parents=True,exist_ok=False)
    def masked(x): return np.where(brain,x,0).astype(np.float32,copy=False)
    save_nii(s,d,'brain_mask',brain.astype(np.uint8),ref,'binary','Brain domain; 1=inside')
    save_nii(s,d,'ctp_observed_mask',obs.astype(np.uint8),ref,'binary','Observed perfusion domain')
    save_nii(s,d,'ctp_unknown_mask',unknown.astype(np.uint8),ref,'binary','Unknown perfusion within brain')
    save_nii(s,d,'logit_at_train_mean',masked(a0),ref,'logit','Frozen logit at train mean time; masked outside brain')
    save_nii(s,d,'logit_slope_per_min',masked(sl),ref,'logit/min','Model time coefficient per minute; not causal')
    save_nii(s,d,'risk_at_observed_time',masked(np.asarray(old_time)),ref,'model_score_0_1','Frozen score at recorded time; outside brain fill=0')
    del old_time
    q60=scenario(a0,sl,60,mean); q120=scenario(a0,sl,120,mean); q180=scenario(a0,sl,180,mean); q420=scenario(a0,sl,420,mean)
    save_nii(s,d,'delta_score_180_minus_060',masked(q180-q60),ref,'score_difference','Score at 180 minus 60 minutes; not causal')
    save_nii(s,d,'delta_score_420_minus_060',masked(q420-q60),ref,'score_difference','Score at 420 minus 60 minutes; not causal')
    deriv=q120*(1-q120)*sl*60
    save_nii(s,d,'score_derivative_per_hour_at_120',masked(deriv),ref,'score/hour','Local derivative at 120 minutes; not causal')
    # Retain negative changes if the frozen model has them, never enforce monotonicity.
    for name,m in [('BRAIN',brain),('CTP_OBSERVED',obs),('CTP_UNKNOWN',unknown)]:
        delta=(q420-q60)[m]; dv=deriv[m]; nreg=int(m.sum())
        SENS.append(dict(subject=s,region=name,region_voxels=nreg,mean_delta_60_to_420=float(delta.mean(dtype=np.float64)) if nreg else None,mean_derivative_per_hour_at_120=float(dv.mean(dtype=np.float64)) if nreg else None,positive_slope_voxels=int((sl[m]>0).sum()),negative_slope_voxels=int((sl[m]<0).sum()),zero_slope_voxels=int((sl[m]==0).sum()),empty_lvo=s in EMPTY))
    del q60,q120,q180,q420,deriv
    for t_s in TIMES:
        q=scenario(a0,sl,t_s,mean); require(np.isfinite(q).all() and q.min()>=0 and q.max()<=1,'scenario invalid')
        region_rows(s,t_s,q,brain,obs,voxel)
        save_nii(s,d,f'risk_t{t_s:03d}min',masked(q),ref,'model_score_0_1',f'Frozen model score at {t_s} min; not calibrated or causal'); del q
    # All 17 maps validated before publishing patient directory. No write to evaluation root.
    require(len([x for x in MANIFEST if x['subject']==s])==17,'patient map count mismatch')
    os.rename(d,OUT/'maps'/s)
    PATIENTS.append(dict(subject=s,recorded_time_min=t,nihss_missing=missing,shape=list(shape),affine=ref.affine.tolist(),voxel_volume_mL=voxel,brain_voxels=int(brain.sum()),observed_voxels=int(obs.sum()),unknown_voxels=int(unknown.sum()),empty_lvo=s in EMPTY,warning='EMPTY_LVO_OUT_OF_TRAINING_SUPPORT' if s in EMPTY else 'RESEARCH_ONLY_LOW_SEGMENTATION_ACCURACY',brain_mask_required=True,scenario_times_min=list(TIMES),fixed_threshold=TH,train_time_mean_min=mean,train_time_std_min=std,interpolation_formula='sigmoid(logit_at_train_mean + logit_slope_per_min*(time_min-train_time_mean_min))',time_definition=CFG['definition']))
    COMPLETED.append(s); persist(); del a0,sl,brain,obs,unknown; gc.collect()

def persist():
    cwrite(OUT/'02_실측시간_재현검증.csv',PARITY); cwrite(OUT/'03_시간별_공간위험요약.csv',SCENARIOS); cwrite(OUT/'04_시간민감도_요약.csv',SENS); cwrite(OUT/'05_공간지도_SHA256.csv',MANIFEST); jwrite(OUT/'06_UI_환자별_메타데이터.json',PATIENTS); cwrite(OUT/'07_자료접근기록.csv',ACCESS)

def main():
    global PLAN,PLAN_HASHES,CFG,PRED_HASHES,RISK_MODE,CLIN,STAGE,SUBJECT
    OUT.mkdir(parents=False,exist_ok=False); (OUT/'maps').mkdir(); print('[OUTPUT]',OUT,flush=True)
    summary={}
    try:
        STAGE='FROZEN_PROVENANCE'
        for fn,h in PINNED.items(): protect(EVAL/fn,h)
        report=jread(EVAL/'23_최종검증요약.json'); require(report['technical_pass'] is True and report['VERSION']=='27-103-15B-frozen-holdout18-resume-v2' and report['decision']=='FIXED_INDEPENDENT_EVALUATION_COMPLETE' and report['group_status']['HOLDOUT']['status']=='COMPLETE' and report['holdout_labels_accessed']==18 and report['outer_labels_accessed']==0 and report['model_retrained'] is False and report['thresholds_tuned'] is False,'15B result not frozen/complete')
        require(set(report['reused_prediction_subjects'])==set(IDS[:12]) and set(report['newly_predicted_subjects'])==set(IDS[12:]) and set(report['empty_lvo_subjects'])==EMPTY,'15B recovery scope')
        PLAN=jread(EVAL/'00_고정평가계획.json'); CFG=PLAN['conditions']; PLAN_HASHES={str(safe_path(k)):v for k,v in PLAN['sha256'].items()}; require(len(PLAN_HASHES)==652,'frozen plan hash count')
        require(PLAN['primary']=='TIME_HEAD' and PLAN['groups']==['HOLDOUT'] and PLAN['no_fit'] and PLAN['no_tuning'] and PLAN['thresholds']=={'FROZEN_V31':.3,'IMAGE_HEAD':.15,'TIME_HEAD':.15} and report['thresholds']==PLAN['thresholds'],'protocol mismatch')
        require(set(PLAN['holdout_ids'])==set(IDS) and len(set(PLAN['train_ids'])|set(PLAN['inner_ids'])|set(PLAN['outer_ids'])|set(IDS))==89,'split mismatch')
        require(CFG['use_nihss'] is True and CFG['time_std']>0 and CFG['nihss_std']>0 and all(CFG['time_min']<=t<=CFG['time_max'] for t in TIMES),'time domain/scaler mismatch')
        require(len(PLAN['heads']['TIME_HEAD']['coef'])==18 and len(PLAN['heads']['IMAGE_HEAD']['coef'])==15,'head dimensions')
        require(jread(from_plan(HEAD/'02_조건설정.json'))==CFG and jread(from_plan(HEAD/'03_경량모델_가중치.json'))==PLAN['heads'],'frozen conditions/head mismatch')
        # Hash model artifacts without importing/loading the GPU model.
        ck=BASE/'27_103_13_v3_1_windowed_unet_fixed_20261206_025404_081992'/'checkpoints'/'best_model.pt'; model=BASE/'27_103_13_v3_independent_3d_unet_20261206_015331_778075'/'independent_residual_unet3d.py'
        from_plan(ck); from_plan(model); require(PLAN_HASHES[str(ck.resolve())]==EXPECTED_CK==CFG['source_checkpoint_sha256'] and PLAN_HASHES[str(model.resolve())]==EXPECTED_MODEL,'checkpoint/source mismatch')
        lock=protect(BASE/'27_103_15_HOLDOUT_LABEL_ACCESS_LOCK.json'); lockinfo=jread(lock); require(Path(lockinfo['run']).resolve()==EVAL.resolve() and lockinfo['group']=='HOLDOUT' and Path(lockinfo['protocol']).resolve()==(EVAL/'00_고정평가계획.json').resolve(),'Holdout lock provenance mismatch'); from_plan(BASE/'27_103_15_OUTER_LABEL_ACCESS_LOCK.json')
        # Validate all 108 saved files against the manifest recorded before label access.
        PRED_HASHES={str(safe_path(k)):v for k,v in jread(protect(EVAL/'04_정답접근전_예측_SHA256.json')).items()}; require(set(PRED_HASHES)=={str((EVAL/'predictions'/'HOLDOUT'/s/f).resolve()) for s in IDS for f in FILES},'prediction manifest mismatch')
        require(set(jread(protect(EVAL/'04_정답접근전_예측완료.json')))==set(IDS),'predictions incomplete')
        for s in IDS[:12]:
            for fn in FILES:
                prior=str((OLD/'predictions'/'HOLDOUT'/s/fn).resolve()); new=str((EVAL/'predictions'/'HOLDOUT'/s/fn).resolve()); require(PRED_HASHES[new]==PLAN_HASHES[prior],'preserved prediction hash mismatch')
        # Use prior frozen clinical table (available for all 18 before inference), not outcome CSV.
        prior=pd.read_csv(from_plan(OLD/'03_임상시간검증.csv'),encoding='utf-8-sig').set_index('subject'); CLIN=pd.read_csv(protect(EVAL/'03_임상시간검증.csv'),encoding='utf-8-sig').set_index('subject')
        require(prior.index.is_unique and CLIN.index.is_unique and set(prior.index)==set(CLIN.index)==set(IDS),'clinical subject mismatch')
        for s in IDS:
            a=prior.loc[s]; b=CLIN.loc[s]; require(a['status']==b['status']=='OK' and a['split']==b['split']=='HOLDOUT' and np.allclose([float(a['time_min']),float(a['nihss'])],[float(b['time_min']),float(b['nihss'])],atol=1e-9,rtol=0,equal_nan=True) and abs(float(b['time_min'])-EXPECTED_TIME[s])<1e-6 and CFG['time_min']<=float(b['time_min'])<=CFG['time_max'] and str(a['definition'])==str(b['definition']) and str(a['source'])==str(b['source']),'clinical input changed '+s)
        mode=jread(from_plan(OLD/'02_전처리재현설정.json')); require(mode['all_channels_passed'] is True and mode['relative_mode']=='constant_zero','risk normalization not verified'); RISK_MODE=mode['relative_mode']
        print('[PASS] 15B fixed plan, heads, clinical time, locks and preserved prediction provenance',flush=True)
        STAGE='SYNTHETIC'; selftest()
        STAGE='INPUT_PREFLIGHT'; paths={}; vox=0; maxn=0
        for s in IDS:
            SUBJECT=s; paths[s]=patient_paths(s); m=jread(paths[s]['metadata.json']); n=int(np.prod(m['original_shape'])); require(n>0 and len(m['original_shape'])==3,'invalid shape'); vox+=n; maxn=max(maxn,n); print('[INPUT VERIFIED]',s,flush=True)
        require(shutil.disk_usage(OUT).free>vox*(14*4+3)+maxn*8+2*1024**3,'insufficient free disk for conservative uncompressed map budget')
        jwrite(OUT/'00_고정시간분석계획.json',dict(source_run=str(EVAL),holdout_ids=list(IDS),scenario_times_min=list(TIMES),time_range_min=[CFG['time_min'],CFG['time_max']],time_mean_min=CFG['time_mean'],time_std_min=CFG['time_std'],time_definition=CFG['definition'],threshold=TH,heads=PLAN['heads'],relative_mode=RISK_MODE,empty_lvo_subjects=sorted(EMPTY),empty_lvo_empirically_validated=False,scope='POST_EVALUATION_EXPLORATORY_FIXED_MODEL_SCENARIOS',no_fit=True,no_tuning=True,no_target_access=True,output_outside_brain_fill=0,brain_mask_required=True,scenario_scores_not_calibrated=True,causal_effect_verified=False,protected_files=PROTECTED))
        STAGE='SCENARIO_MAPS'
        for i,s in enumerate(IDS,1): SUBJECT=s; print(f'[SCENARIO {i}/18] {s}',flush=True); process(s,paths[s]); print(f'[COMPLETE {i}/18] {s}',flush=True)
        STAGE='FINAL_INTEGRITY'; SUBJECT=None
        require(COMPLETED==list(IDS) and len(PARITY)==54 and all(r['passed'] for r in PARITY) and len(SCENARIOS)==18*8*3 and len(SENS)==18*3 and len(MANIFEST)==18*17,'final count mismatch')
        require(len({r['path'] for r in MANIFEST})==len(MANIFEST),'duplicate output')
        for row in MANIFEST: require(sha(row['path'])==row['sha256'],'output hash changed')
        for p,h in PROTECTED.items(): require(sha(p)==h,'protected source changed: '+p)
        summary.update(technical_pass=True,decision='PASS_FIXED_EXPLORATORY_TIME_MAPS_READY_FOR_ROI')
    except Exception as e:
        summary.update(technical_pass=False,decision='ERROR_STOPPED_WITHOUT_LABEL_ACCESS',failure_stage=STAGE,failure_subject=SUBJECT,error_type=type(e).__name__,error_message=str(e),traceback=traceback.format_exc()); print(traceback.format_exc(),flush=True)
    finally:
        persist(); summary.update(STEP=STEP,VERSION=VERSION,output=str(OUT),completed_subjects=COMPLETED,expected_subjects=18,scenario_times_min=list(TIMES),scenario_maps=len([r for r in MANIFEST if r['name'].startswith('risk_t')]),total_nifti=len(MANIFEST),parity_checks=len(PARITY),parity_passed=sum(r['passed'] for r in PARITY),protected_files=len(PROTECTED),holdout_labels_accessed=0,outer_labels_accessed=0,outer_reevaluated=False,holdout_reevaluated=False,model_retrained=False,thresholds_tuned=False,model_inference_repeated=False,causal_effect_verified=False,calibrated_probability_verified=False,empty_lvo_empirically_validated=False,runtime_minutes=(time.perf_counter()-START)/60)
        jwrite(OUT/'99_최종검증요약.json',summary); print('[TECHNICAL_PASS]',summary['technical_pass'],flush=True); print('[SUMMARY]',OUT/'99_최종검증요약.json',flush=True)
    return 0 if summary['technical_pass'] else 2

if __name__=='__main__': raise SystemExit(main())
