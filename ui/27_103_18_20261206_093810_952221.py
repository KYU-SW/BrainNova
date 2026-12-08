
STEP='27-103-18'
VERSION='27-103-18-frozen-research-ui-integration-v1'
print(STEP,flush=True)
print(VERSION,flush=True)
from pathlib import Path
from datetime import datetime
import hashlib,json,time,traceback,os,gc
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DATA=Path(r'D:\Brain(Dataset)\Brain')
BASE=DATA/'ISLES24_outputs_v7'/'atlas_batch'/'20261105_231601'
RUN={
 '15':BASE/'27_103_15_independent_eval_20261206_053909_997280',
 '15B':BASE/'27_103_15B_resume_20261206_081010_065616',
 '16':BASE/'27_103_16_spatial_time_maps_20261206_083322_973509',
 '17':BASE/'27_103_17_roi_time_analysis_20261206_090302_791097',
 '17A':BASE/'27_103_17A_atlas_evidence_20261206_092559_226903'}
OUT=BASE/f'27_103_18_ui_integration_{datetime.now():%Y%m%d_%H%M%S_%f}'
HASHES={'15': {'23_최종검증요약.json': '76dea5ccede68ed3bee3c339adc970168cd2f4e396d9ffeab0b3374ceee73426'}, '15B': {'23_최종검증요약.json': 'c6cc33ef1b0c0fe8c2a7564071647e9eb4d4ff7803f5faa08f4e3b011a14f95b', '00_고정평가계획.json': '7dd853daa8ccdb424df66e54075463591907925617fd07822d56f48cd3727e6b', '12_독립평가_모델비교.csv': 'c6e1e7b5baa2a1f93d0e90ac15ccaa9538b264d4d6dbae4fd56df823c6d98acc', '08_모델별_신뢰구간.csv': 'c8183a393add9f86f2688c076df295d71c881457c19fe051794b7dde585434f9', '09_동일환자_차이신뢰구간.csv': '15c655a42b2a998e16e904b121c4b798b1923c260cd2df7841d6117e87f4ae6e'}, '16': {'00_고정시간분석계획.json': '4c8691dd06ded8f872448e71d3a72122056b45fece9b9de87690419ac2ea739f', '02_실측시간_재현검증.csv': 'acbaa0162eaef0365554d6af240d460dd6b33f9ea142b14c50a53a7acd66f79f', '03_시간별_공간위험요약.csv': '941ba170769b853ff229786f20da04ccedfeea85c2655af6f627ff1c671852a3', '04_시간민감도_요약.csv': 'ad095f1353c06a35bcfa30d5839efd5f0732bc92a0813d67cedd52dbbf85e729', '05_공간지도_SHA256.csv': 'ef4aa64b7e5eb40ceb1cda5729b6735531dbdba8a7efc0a9cbc3f2503d010ddd', '06_UI_환자별_메타데이터.json': 'd0c15407a853fbd3a60acf48f2f223962155e35b79a47720f354b4076e2a258c', '07_자료접근기록.csv': '85d47f15dd9b3af17fdce00b14fd076c6ee12eac5cab07ef25158037f3015390', '99_최종검증요약.json': '901ce1f3185b34e87fcc8a115218751607c14d43a8c8a87561160a918ac57646'}, '17': {'01_ROI_정의및출처.json': 'c0b4c6d4e739fa423d9f16a9d6ed3d9158ebc30c0611753bb25fd7d6f234db9b', '03_Atlas_격자및커버리지_QC.csv': '49af2ea71493f58aaf2f1335a1326eda7c01ab94c29848a8981578fd2f98c621', '08_ROI_시간곡선_환자평균.csv': 'f1fa7e86dcd9ebafc492785c353cff2d8c87e3b80870cb95f96d70b4b6b90366', '09_ROI_시간민감도_환자평균.csv': '0a3d517a5b1c29f60a21413788799308603b98b27dde3ef6a260760d15989f72', '16_ROI_좌우반구검증.csv': '9f6dbfe28a955a527583d45eab30c149b93c37508061be8d2bf412e3855877f6', '99_최종검증요약.json': 'fa86bb83d2b010e9e0391df1cf3f1bf40d44bc75d1d439b26ec9aca33b28e2f0'}, '17A': {'03_MCA_근거및후보.json': 'c31cc731ce07270d35c41f08aa63124035702135683776a62f153f6e67cab836', '06_Atlas_QC_재검증.csv': 'e019f5f1323f97073e310263d6d867368b45190227b479b8f8c3d7cffbcd800f', '07_변환기록_후보목록.csv': '362878cb8509cc5ddaaae9f583fa42205df2e10df7957dcdec76f40b6dd348e2', '08_수동QC_검토표.csv': '191bcc97f3c16a8c9d9fa766a5825a993a497ba78a57e71b7c8e4a5c1b9902d0', '09_후보라벨_좌우검증.csv': '40a72b09468e1f804a2c187c96595471bf166b8e49f4bd1b3a970fbee37fb20b', '12_정합코드_근거발췌.csv': 'f01a374e9c81e3db89b3a42940c4d6a5447684986a1296e42bf13f196eed6295', '99_최종검증요약.json': 'bc421209cf48a019ae34e1b801e487c4ea7c98ab5f70a015dcddde7a443495c7', '10_자료접근기록.csv': 'c5aa043aeded1d705417b9ce1bd11a10f03a0d1cfb17d365bd64034436be058e'}}
TIMES=[60,90,120,180,240,300,360,420]
REGIONS=['BRAIN','CTP_OBSERVED','CTP_UNKNOWN']
MODELS=['FROZEN_V31','IMAGE_HEAD','TIME_HEAD']
NAMED=['BASAL_GANGLIA','PARIETAL','TEMPORAL','OCCIPITAL']
TH=.15
FORBIDDEN=('lesion-msk','lesion_mask','dwi','ses-02','ses-0002','followup','follow-up','final_lesion','ground_truth','groundtruth')
PROTECTED={}; ACCESS=[]; WARN=[]; QC=[]; START=time.perf_counter()
LIMITS={'research_only':True,'clinical_use_allowed':False,'low_segmentation_accuracy':True,'calibrated_probability_verified':False,'causal_effect_verified':False,'optimal_treatment_time_allowed':False,'anatomical_registration_verified':False,'source_atlas_transform_lineage_verified':False,'mca_mapping_resolved':False,'empty_lvo_empirically_validated':False,'prior_independent_access_history_fully_audited':False,'overfitting_excluded':False,'time_semantics':'imaging to last angiography/recanalization proxy; observed association only','risk_score_semantics':'un-calibrated model score, not actual infarction probability','volume_semantics':'volume of voxels with model score >= fixed threshold, not actual infarct volume','roi_semantics':'exploratory atlas overlays; anatomical registration not independently verified; overlapping atlas families must not be summed','mca_semantics':'numeric vascular atlas labels 14 (left candidate), 4 (right candidate); MCA hypothesis only'}

def require(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def safe(p):
    p=Path(p).resolve(); require(p.is_relative_to(DATA.resolve()) and not any(x in str(p).lower() for x in FORBIDDEN),'disallowed source '+str(p));return p
def protect(p,want=None,role='SOURCE',subject=None):
    p=safe(p);require(p.is_file(),'missing '+str(p));key=str(p)
    if key not in PROTECTED:
        PROTECTED[key]=sha(p);ACCESS.append(dict(subject=subject,role=role,path=key,sha256=PROTECTED[key],expected_sha256=want,prior_hash_verified=want is not None))
    require(want is None or PROTECTED[key]==want,'SHA mismatch '+key)
    return p
def jread(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def source(k,n):return protect(RUN[k]/n,HASHES.get(k,{}).get(n),role=k+':'+n)
def j(k,n):return jread(source(k,n))
def c(k,n):return pd.read_csv(source(k,n),encoding='utf-8-sig')
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    if isinstance(x,Path):return str(x)
    return x
def writej(n,x): (OUT/n).write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def writec(n,x):pd.DataFrame(x).to_csv(OUT/n,index=False,encoding='utf-8-sig')
def rows(d):return clean(d.to_dict('records'))
def keys(d,cols,expected):
    require(not d.duplicated(cols).any() and set(d[cols].itertuples(index=False,name=None))==set(expected),'missing/duplicate keys '+str(cols))
def all_false(d,col):require(col in d and d[col].notna().all() and d[col].eq(False).all(),'unsafe status '+col)
def same(a,b,desc):
    require(np.allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),atol=1e-9,rtol=1e-8,equal_nan=True),desc)
def header(p,shape,aff,want,role,s):
    p=protect(p,want,role,s);im=nib.load(str(p));require(tuple(im.shape)==tuple(shape) and np.allclose(im.affine,aff,atol=1e-4,rtol=0),'grid mismatch '+str(p))
    require(np.isfinite(im.affine).all() and abs(np.linalg.det(im.affine[:3,:3]))>1e-10,'invalid affine '+str(p))
    return dict(path=str(p),sha256=PROTECTED[str(p)],prior_hash_verified=want is not None,shape=list(im.shape),dtype=str(im.get_data_dtype()),space='NCCT_NATIVE')

def cohort_summary(df,cols,metrics):
    out=[]
    for mode,d in [('ALL_18',df),('NONEMPTY_LVO_SENSITIVITY',df[~df.empty_lvo])]:
        for kk,g in d.groupby(cols,sort=True):
            r=dict(zip(cols,kk if isinstance(kk,tuple) else (kk,)));r.update(cohort=mode,n_subjects=int(g.subject.nunique()))
            for m in metrics:r[m+'_patient_mean']=float(g[m].mean()) if g[m].notna().any() else None
            out.append(r)
    return pd.DataFrame(out)

def numeric_candidates(d):
    out=[]
    for side,k in [('L',14),('R',4)]:
        a=d[(d.atlas=='ARTERIAL')&(d.roi==f'LABEL_{k:03d}')&(d.side=='UNASSIGNED')].copy()
        a['candidate_label']=k;a['candidate_side']=side;a['roi']='ARTERIAL_NUMERIC_CANDIDATE';a['side']='UNVERIFIED';a['mapping_status']='MCA_HYPOTHESIS_ONLY';out.append(a)
    return pd.concat(out,ignore_index=True)

def compare_candidate(raw,reported,curve,ids):
    k=['subject','candidate_label','candidate_side','region']+(['time_min'] if curve else [])
    expected=[(s,label,side,r,t) if curve else (s,label,side,r) for s in ids for side,label in [('L',14),('R',4)] for r in REGIONS for t in (TIMES if curve else [None])]
    a=numeric_candidates(raw);keys(a,k,expected);keys(reported,k,expected)
    aa=a.set_index(k).sort_index();bb=reported.set_index(k).sort_index()
    metrics=['roi_voxels','roi_volume_mL']+(['mean_model_score','above_threshold_volume_mL','above_threshold_fraction','coverage_fraction'] if curve else ['mean_delta_60_to_180','mean_delta_60_to_420','mean_derivative_per_hour_at_120','mean_logit_slope_per_min'])
    for m in metrics:same(aa[m],bb[m],'candidate statistic changed '+m)
    require(bb.mapping_status.eq('MCA_HYPOTHESIS_ONLY').all(),'unsafe MCA naming');all_false(reported,'anatomical_registration_verified')
    return reported

def compare_aggregate(raw,reported,k,metrics,count_col):
    out=[]
    for mode,d in [('ALL_18',raw),('NONEMPTY_LVO_SENSITIVITY',raw[~raw.empty_lvo])]:
        for kk,g in d.groupby(k,sort=True):
            r=dict(zip(k,kk if isinstance(kk,tuple) else (kk,)));r['cohort']=mode;r['subjects_available']=g.subject.nunique();r[count_col]=g.loc[g.roi_voxels>0,'subject'].nunique()
            for m in metrics:
                a=g.loc[g.roi_voxels>0,m].dropna();r[m+'_patient_mean']=a.mean() if len(a) else np.nan;r[m+'_n']=len(a)
            out.append(r)
    a=pd.DataFrame(out);kk=k+['cohort'];keys(reported,kk,a[kk].itertuples(index=False,name=None));a=a.set_index(kk).sort_index();b=reported.set_index(kk).sort_index()
    for m in ['subjects_available',count_col]+[m+x for m in metrics for x in ['_patient_mean','_n']]:same(a[m],b[m],'ROI aggregate mismatch '+m)
    all_false(reported,'anatomical_registration_verified')

def plots(metrics,global_curve,roi_sens):
    p=OUT/'figures';p.mkdir()
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,m in zip(axs,['dice','official_lesion_f1','auroc']):
        for i,sp in enumerate(['OUTER','HOLDOUT']):
            d=metrics[metrics.split==sp].set_index('model').loc[MODELS];ax.bar(np.arange(3)+(i-.5)*.36,d[m],width=.36,label=sp)
        ax.set_xticks(range(3),['Frozen','Image','Time']);ax.set_title(m);ax.set_ylim(0,1);ax.grid(axis='y',alpha=.2)
    axs[0].legend();fig.suptitle('Frozen independent evaluation | research only | low lesion overlap');fig.tight_layout();fig.savefig(p/'01_independent_metrics.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for mode in ['ALL_18','NONEMPTY_LVO_SENSITIVITY']:
        d=global_curve[(global_curve.cohort==mode)&(global_curve.region=='BRAIN')].sort_values('time_min');axs[0].plot(d.time_min,d.mean_model_score_patient_mean,'o-',label=mode);axs[1].plot(d.time_min,d.above_fixed_threshold_volume_mL_patient_mean,'o-',label=mode)
    for ax,title in zip(axs,['Mean uncalibrated model score','Volume above fixed threshold (mL)']):ax.set_title(title);ax.set_xlabel('Imaging-to-recanalization proxy (min)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Exploratory fixed-model scenarios | not treatment effects');fig.tight_layout();fig.savefig(p/'02_global_time_curves.png',dpi=150);plt.close(fig)
    d=roi_sens[(roi_sens.cohort=='ALL_18')&(roi_sens.region=='BRAIN')].copy();d['label']=d.roi+' '+d.side;d=d.sort_values('label');fig,ax=plt.subplots(figsize=(8,5));ax.barh(d.label,d.mean_derivative_per_hour_at_120_patient_mean);ax.set_xlabel('Model score change per hour at 120 min');ax.set_title('Exploratory anatomical ROI | alignment not verified');fig.tight_layout();fig.savefig(p/'03_roi_sensitivity_provisional.png',dpi=150);plt.close(fig)

def main():
    OUT.mkdir(exist_ok=False);print('[OUTPUT]',OUT,flush=True);summary=dict(technical_pass=False,integration_completed=False,ready_for_exploratory_ui_only=False,decision='ERROR_STOPPED',**{k:LIMITS[k] for k in ['clinical_use_allowed','anatomical_registration_verified','mca_mapping_resolved','source_atlas_transform_lineage_verified','causal_effect_verified','calibrated_probability_verified']});stage='SOURCE'
    try:
        for k,files in HASHES.items():
            for n,h in files.items():source(k,n)
        outer=j('15','23_최종검증요약.json');hold=j('15B','23_최종검증요약.json');plan=j('15B','00_고정평가계획.json');p16=j('16','00_고정시간분석계획.json');s16=j('16','99_최종검증요약.json');s17=j('17','99_최종검증요약.json');s17a=j('17A','99_최종검증요약.json')
        require(outer['group_status']['OUTER']['status']=='COMPLETE' and outer['group_status']['OUTER']['expected']==15 and outer['outer_labels_accessed']==15,'Outer group incomplete');require(hold['technical_pass'] is True and hold['group_status']['HOLDOUT']['status']=='COMPLETE' and hold['holdout_labels_accessed']==18 and hold['outer_labels_accessed']==0,'Holdout incomplete')
        require(s16['technical_pass'] is True and s16['parity_passed']==54 and s16['total_nifti']==306 and s16['scenario_maps']==144,'STEP16 incomplete');require(s17['analysis_completed'] is True and s17['roi_curve_rows']==118368 and s17['roi_sensitivity_rows']==14796,'STEP17 incomplete');require(s17a['audit_completed'] is True and s17a['ready_for_exploratory_ui_only'] is True and s17a['candidate_side_pass']==18,'STEP17A incomplete')
        for st in [s16,s17,s17a]:
            for f in ['model_retrained','thresholds_tuned','holdout_reevaluated','outer_reevaluated']:require(st[f] is False,'changed upstream '+f)
            for f in ['holdout_labels_accessed','outer_labels_accessed']:require(st[f]==0,'unexpected label access '+f)
        for f in ['anatomical_registration_verified','mca_mapping_resolved','source_atlas_transform_lineage_verified']:require(s17a[f] is False,'audit status changed; review manually')
        ids=sorted(plan['holdout_ids']);splits=[set(plan[k]) for k in ['train_ids','inner_ids','outer_ids','holdout_ids']];require([len(x) for x in splits]==[46,10,15,18] and len(set.union(*splits))==89,'split mismatch');require(len(ids)==18 and all(set(st['completed_subjects'])==set(ids) for st in [s16,s17]),'subjects mismatch');require(p16['scenario_times_min']==TIMES and p16['threshold']==TH and p16['heads']==plan['heads'] and hold['thresholds']==outer['thresholds']==plan['thresholds'],'frozen settings mismatch')
        require(p16['empty_lvo_subjects']==['sub-stroke0100'],'empty LVO mismatch');require(p16['time_range_min'][0]<=min(TIMES)<max(TIMES)<=p16['time_range_min'][1],'scenario time support mismatch')
        for lock in ['OUTER','HOLDOUT']:
            path=BASE/f'27_103_15_{lock}_LABEL_ACCESS_LOCK.json';protect(path,p16['protected_files'][str(path)],'LOCK_METADATA_ONLY')
        print('[PASS] upstream summaries, frozen settings and split locks',flush=True)
        stage='TABLES';metrics=pd.DataFrame(outer['independent_metrics']+hold['independent_metrics']);keys(metrics,['split','model'],[(sp,m) for sp in ['OUTER','HOLDOUT'] for m in MODELS]);hc=c('15B','12_독립평가_모델비교.csv');keys(hc,['split','model'],[('HOLDOUT',m) for m in MODELS]);same(metrics[metrics.split=='HOLDOUT'].set_index('model').sort_index()[hc.columns.difference(['split','model'])],hc.set_index('model').sort_index()[hc.columns.difference(['split','model'])],'holdout metrics mismatch')
        ci=c('15B','08_모델별_신뢰구간.csv');paired=c('15B','09_동일환자_차이신뢰구간.csv');require(ci.n.eq(18).all() and paired.n.eq(18).all(),'CI count mismatch');require((ci.ci_low<=ci.ci_high).all() and (paired.ci_low<=paired.ci_high).all(),'CI bounds invalid')
        g=c('16','03_시간별_공간위험요약.csv');gs=c('16','04_시간민감도_요약.csv');keys(g,['subject','region','time_min'],[(s,r,t) for s in ids for r in REGIONS for t in TIMES]);keys(gs,['subject','region'],[(s,r) for s in ids for r in REGIONS]);require(g.threshold.eq(TH).all() and g.mean_model_score.between(0,1).all(),'global score invalid');same(g.above_fixed_threshold_voxels.clip(lower=0),g.above_fixed_threshold_voxels,'negative count');require((g.above_fixed_threshold_voxels<=g.region_voxels).all(),'global count invalid')
        meta=j('16','06_UI_환자별_메타데이터.json');md={x['subject']:x for x in meta};require(len(meta)==len(md)==18 and set(md)==set(ids),'metadata mismatch')
        manifest=c('16','05_공간지도_SHA256.csv');map_names=['brain_mask','ctp_observed_mask','ctp_unknown_mask','logit_at_train_mean','logit_slope_per_min','risk_at_observed_time','delta_score_180_minus_060','delta_score_420_minus_060','score_derivative_per_hour_at_120']+[f'risk_t{t:03d}min' for t in TIMES];keys(manifest,['subject','name'],[(s,n) for s in ids for n in map_names]);require(manifest.path.is_unique,'map path duplicate')
        defs=j('17','01_ROI_정의및출처.json');mca=j('17A','03_MCA_근거및후보.json');require(mca['mapping_resolved'] is False and mca['candidate_ids']=={'L':14,'R':4},'MCA changed');require(len(defs['roi_definitions'])==8,'ROI definition mismatch');aq=c('17A','06_Atlas_QC_재검증.csv');keys(aq,['subject','atlas'],[(s,f) for s in ids for f in ['ARTERIAL','BRAINNETOME']]);require(aq.grid_pass.eq(True).all() and aq.coverage_parity.eq(True).all(),'atlas technical QC failure');all_false(aq,'anatomy_verified');all_false(aq,'lineage_verified')
        review=c('17A','08_수동QC_검토표.csv');keys(review,['subject'],[(s,) for s in ids]);require(review[['arterial_anatomy','brainnetome_anatomy','transform_lineage']].eq('PENDING').all().all(),'manual review changed; inspect before integration')
        side=c('17A','09_후보라벨_좌우검증.csv');keys(side,['subject'],[(s,) for s in ids]);require(side.relative_side_pass.eq(True).all(),'candidate side failed');all_false(side,'mapping_verified')
        # Raw ROI statistics were hashed at STEP17A. Reuse, never recompute from lesion/target or refit.
        audit_manifest=j('17A','11_보호파일_SHA256.json');require(len(audit_manifest)==389,'audit manifest mismatch')
        for name in ['05_환자별_ROI_시간곡선.csv','06_환자별_ROI_시간민감도.csv','04_환자별_ROI_정의및커버리지.csv']:
            p=RUN['17']/name;protect(p,audit_manifest[str(p)],'STEP17A_PINNED_ROI')
        rawc=c('17','05_환자별_ROI_시간곡선.csv');raws=c('17','06_환자별_ROI_시간민감도.csv');require(len(rawc)==118368 and len(raws)==14796,'ROI raw count');all_false(rawc,'anatomical_registration_verified');all_false(raws,'anatomical_registration_verified')
        namedc=rawc[(rawc.atlas=='BRAINNETOME')&rawc.roi.isin(NAMED)].copy();nameds=raws[(raws.atlas=='BRAINNETOME')&raws.roi.isin(NAMED)].copy();basekeys=['subject','roi','side','region'];keys(namedc,basekeys+['time_min'],[(s,r,ss,d,t) for s in ids for r in NAMED for ss in ['L','R'] for d in REGIONS for t in TIMES]);keys(nameds,basekeys,[(s,r,ss,d) for s in ids for r in NAMED for ss in ['L','R'] for d in REGIONS])
        candc=compare_candidate(rawc,c('17A','04_후보라벨_환자별_시간곡선.csv'),True,ids);cands=compare_candidate(raws,c('17A','04_후보라벨_환자별_시간민감도.csv'),False,ids)
        rc=c('17','08_ROI_시간곡선_환자평균.csv');rs=c('17','09_ROI_시간민감도_환자평균.csv');cc=c('17A','05_후보라벨_환자평균_시간곡선.csv');cs=c('17A','05_후보라벨_환자평균_시간민감도.csv')
        cm=['mean_model_score','above_threshold_volume_mL','above_threshold_fraction','coverage_fraction'];sm=['mean_delta_60_to_180','mean_delta_60_to_420','mean_derivative_per_hour_at_120','mean_logit_slope_per_min']
        for raw,reported,k,m,n in [(namedc,rc,['atlas','roi','side','region','time_min'],cm,'subjects_with_nonempty_roi'),(nameds,rs,['atlas','roi','side','region'],sm,'subjects_with_nonempty_roi'),(candc,cc,['candidate_label','candidate_side','region','time_min'],cm,'subjects_nonempty'),(cands,cs,['candidate_label','candidate_side','region'],sm,'subjects_nonempty')]:compare_aggregate(raw,reported,k,m,n)
        del rawc,raws;gc.collect();print('[PASS] global and ROI tables, numeric candidate reuse and cohort aggregation',flush=True)
        stage='UI_MANIFEST';(OUT/'patients').mkdir();patient_index=[];atlas17=j('17','14_보호파일_SHA256.json');require(len(atlas17)==374,'STEP17 manifest mismatch');display_missing=[]
        for i,s in enumerate(ids,1):
            print(f'[UI ASSETS {i}/18] {s}',flush=True);m=md[s];shape=m['shape'];aff=np.asarray(m['affine']);require(m['fixed_threshold']==TH and m['scenario_times_min']==TIMES and m['empty_lvo']==(s=='sub-stroke0100'),'patient settings mismatch')
            vv=abs(np.linalg.det(aff[:3,:3]))/1000;require(abs(vv-m['voxel_volume_mL'])<1e-9,'voxel volume mismatch');require(m['brain_voxels']==m['observed_voxels']+m['unknown_voxels'],'mask count mismatch')
            mm={}
            for r in manifest[manifest.subject==s].to_dict('records'):
                path=RUN['16']/'maps'/s/(r['name']+'.nii.gz');require(Path(r['path']).resolve()==path.resolve(),'map path changed');entry=header(path,shape,aff,r['sha256'],r['name'],s);entry.update(unit=r['unit'],description=r['description']);mm[r['name']]=entry
            raw=DATA/'train'/'raw_data'/s/'ses-01';der=DATA/'train'/'derivatives'/s/'ses-01';images={}
            pp={'NCCT':raw/f'{s}_ses-01_ncct.nii.gz','CTA':der/f'{s}_ses-01_space-ncct_cta.nii.gz','LVO':der/f'{s}_ses-01_space-ncct_lvo-msk.nii.gz'};pp.update({k:der/'perfusion-maps'/f'{s}_ses-01_space-ncct_{k.lower()}.nii.gz' for k in ['CBF','CBV','MTT','Tmax']})
            for role,path in pp.items():
                want=p16['protected_files'].get(str(path)) or plan['sha256'].get(str(path))
                if role!='CTA':require(want is not None,'missing prior input hash '+role)
                if role=='CTA':
                    try:images[role]=header(path,shape,aff,want,role,s);images[role]['display_only']=True;images[role]['note']='Display-only CTA; newly fingerprinted if no frozen SHA; not used in this integration.'
                    except Exception as e:
                        if want is not None:raise
                        display_missing.append(dict(subject=s,role=role,reason=str(e)));images[role]=None
                else:images[role]=header(path,shape,aff,want,role,s)
            # CTP map validity masks from STEP16 plan (not assumed equal across modalities).
            for k in ['CBF','CBV','MTT','Tmax']:
                matches=[(p,h) for p,h in p16['protected_files'].items() if Path(p).parent.name==s and Path(p).name==k+'_valid_PRIMARY.nii.gz'];require(len(matches)==1,'validity path mismatch '+k);p,h=matches[0];images[k+'_VALID']=header(p,shape,aff,h,k+'_VALID',s)
            atlases={}
            for a in aq[aq.subject==s].to_dict('records'):
                path=Path(a['path']);want=atlas17.get(str(path));require(want is not None,'atlas prior hash missing');entry=header(path,shape,aff,want,a['atlas'],s);entry.update(anatomy_verified=False,lineage_verified=False,inside_fraction=a['inside_fraction'],brain_coverage=a['brain_coverage']);atlases[a['atlas']]=entry
            rev=review[review.subject==s].iloc[0];qcpath=protect(rev.qc_image,rev.qc_sha256,'ATLAS_QC_IMAGE',s)
            for r,n in [('BRAIN',m['brain_voxels']),('CTP_OBSERVED',m['observed_voxels']),('CTP_UNKNOWN',m['unknown_voxels'])]:
                dd=g[(g.subject==s)&(g.region==r)];require(dd.region_voxels.eq(n).all(),'region count mismatch');same(dd.region_volume_mL,n*vv,'region volume mismatch');same(dd.above_fixed_threshold_volume_mL,dd.above_fixed_threshold_voxels*vv,'threshold volume mismatch')
            warnings=['RESEARCH_ONLY_LOW_SEGMENTATION_ACCURACY','NOT_CALIBRATED_NOT_CAUSAL','ATLAS_ANATOMY_AND_LINEAGE_UNVERIFIED','MCA_NUMERIC_CANDIDATES_ONLY','CTP_UNKNOWN_IS_NOT_NORMAL']
            if m['empty_lvo']:warnings.append('EMPTY_LVO_OUT_OF_TRAINING_SUPPORT_HIDE_SCENARIOS_BY_DEFAULT')
            if images['CTA'] is None:warnings.append('CTA_DISPLAY_UNAVAILABLE')
            patient=dict(metadata=m,images=images,maps=mm,atlases=atlases,atlas_qc_image=dict(path=str(qcpath),sha256=rev.qc_sha256,manual_review='PENDING'),warnings=warnings,scenario_default_enabled=not m['empty_lvo'],global_curves=rows(g[g.subject==s]),global_sensitivity=rows(gs[gs.subject==s]),named_roi_curves=rows(namedc[namedc.subject==s]),named_roi_sensitivity=rows(nameds[nameds.subject==s]),candidate_roi_curves=rows(candc[candc.subject==s]),candidate_roi_sensitivity=rows(cands[cands.subject==s]))
            rel=f'patients/{s}.json';writej(rel,patient);patient_index.append(dict(subject=s,metadata_path=rel,sha256=sha(OUT/rel),recorded_time_min=m['recorded_time_min'],empty_lvo=m['empty_lvo'],scenario_default_enabled=not m['empty_lvo'],cta_available=images['CTA'] is not None));QC.append(dict(subject=s,maps_verified=len(mm),atlas_grids_verified=len(atlases),acute_display_assets=sum(x is not None for x in images.values()),cta_available=images['CTA'] is not None,manual_anatomy_verified=False))
        stage='EXPORT';globalcurve=cohort_summary(g,['region','time_min'],['mean_model_score','above_fixed_threshold_volume_mL']);globalsens=cohort_summary(gs,['region'],['mean_delta_60_to_420','mean_derivative_per_hour_at_120']);writec('01_독립평가_통합.csv',metrics);writec('02_Holdout_신뢰구간.csv',ci);writec('03_Holdout_동일환자차이.csv',paired);writec('04_시간곡선_환자평균.csv',globalcurve);writec('05_시간민감도_환자평균.csv',globalsens);writec('06_ROI_시간곡선.csv',rc);writec('07_ROI_시간민감도.csv',rs);writec('08_혈관후보_시간곡선.csv',cc);writec('09_혈관후보_시간민감도.csv',cs);writec('10_환자별_UI_QC.csv',QC);writej('11_한계및표시정책.json',LIMITS);writej('12_CTA_표시제한.json',display_missing);plots(metrics,globalcurve,rs)
        schema=dict(schema_version='BrainNova-research-ui-v1',STEP=STEP,VERSION=VERSION,scope='EXPLORATORY_RESEARCH_ONLY',source_runs={k:str(v) for k,v in RUN.items()},fixed_model='TIME_HEAD',threshold=TH,scenario_times_min=TIMES,train_time_range_min=p16['time_range_min'],holdout_recorded_time_range_min=[min(x['recorded_time_min'] for x in meta),max(x['recorded_time_min'] for x in meta)],train_time_mean_min=p16['time_mean_min'],interpolation_formula='sigmoid(logit_at_train_mean + logit_slope_per_min * (time_min - train_time_mean_min)); apply brain_mask; outside brain hidden',default_slider_mode='FIXED_8_SCENARIOS',continuous_slider_allowed_within_60_to_420=True,continuous_roi_curves_require_live_mask_aggregation=True,observed_time_view='risk_at_observed_time',patients=patient_index,patient_selection_order='subject ID; not selected by evaluation performance',roi_definitions=defs['roi_definitions'],arterial_candidates=mca,limits=LIMITS,cohort_data=dict(metrics='01_독립평가_통합.csv',holdout_ci='02_Holdout_신뢰구간.csv',paired_holdout_ci='03_Holdout_동일환자차이.csv',time_curves='04_시간곡선_환자평균.csv',time_sensitivity='05_시간민감도_환자평균.csv',roi_curves='06_ROI_시간곡선.csv',roi_sensitivity='07_ROI_시간민감도.csv',arterial_candidate_curves='08_혈관후보_시간곡선.csv',arterial_candidate_sensitivity='09_혈관후보_시간민감도.csv'),cohort_sizes={'TRAIN':46,'INNER':10,'OUTER':15,'HOLDOUT':18},figures=['figures/01_independent_metrics.png','figures/02_global_time_curves.png','figures/03_roi_sensitivity_provisional.png'],visualization_policy={'score_range':[0,1],'fixed_threshold':TH,'brain_mask_required':True,'show_unknown_mask':True,'show_unverified_atlas_warning':True,'show_empty_lvo_warning':True,'no_target_images':True,'no_patientwise_test_performance_in_ui':True,'no_clinical_recommendation':True,'do_not_interpolate_roi_aggregate_as_exact':True})
        writej('00_UI_manifest.json',schema)
        # Read back all JSON and verify every relative manifest reference exists and is within output.
        back=jread(OUT/'00_UI_manifest.json');require(len(back['patients'])==18 and all(back['limits'][k] is False for k in ['clinical_use_allowed','mca_mapping_resolved','anatomical_registration_verified']),'UI policy readback failed')
        for p in back['patients']:
            path=OUT/p['metadata_path'];require(sha(path)==p['sha256'],'patient JSON hash mismatch');v=jread(path);require(v['metadata']['subject']==p['subject'] and len(v['maps'])==17 and len(v['global_curves'])==24 and len(v['named_roi_curves'])==192 and len(v['candidate_roi_curves'])==48,'patient JSON coverage mismatch')
        for p in list(back['cohort_data'].values())+back['figures']:require((OUT/p).is_file(),'UI resource missing '+p)
        stage='FINAL_HASH';print('[PASS] UI manifest and patient JSON readback',flush=True)
        for path,h in PROTECTED.items():require(sha(path)==h,'source modified during integration '+path)
        writej('13_보호파일_SHA256.json',PROTECTED);writec('14_자료접근기록.csv',ACCESS)
        output_hash={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()};writej('15_UI_산출물_SHA256.json',output_hash)
        summary.update(technical_pass=True,integration_completed=True,ready_for_exploratory_ui_only=True,decision='PASS_INTEGRATION_READY_FOR_RESEARCH_UI_WITH_UNVERIFIED_ATLAS_WARNINGS',patients=18,map_assets=306,atlas_assets=36,cta_available=18-len(display_missing),cta_unavailable=len(display_missing),patient_jsons=18,cohort_metrics_rows=len(metrics),named_roi_curve_rows=len(namedc),candidate_curve_rows=len(candc),protected_files=len(PROTECTED),output_hashes=len(output_hash),ui_manifest=str(OUT/'00_UI_manifest.json'))
    except Exception as e:
        summary.update(error_stage=stage,error_message=str(e),traceback=traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        summary.update(STEP=STEP,VERSION=VERSION,output=str(OUT),holdout_labels_accessed=0,outer_labels_accessed=0,model_retrained=False,thresholds_tuned=False,holdout_reevaluated=False,outer_reevaluated=False,model_inference_repeated=False,runtime_minutes=(time.perf_counter()-START)/60);writej('99_최종검증요약.json',summary);print('[TECHNICAL_PASS]',summary['technical_pass'],flush=True);print('[SUMMARY]',OUT/'99_최종검증요약.json',flush=True)
    return 0 if summary['technical_pass'] else 1
if __name__=='__main__':raise SystemExit(main())
