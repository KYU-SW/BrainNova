
STEP='27-103-17A'
VERSION='27-103-17A-atlas-lineage-mca-evidence-audit-v1'
print(STEP,flush=True)
print(VERSION,flush=True)
from pathlib import Path
from datetime import datetime
import os,sys,json,hashlib,time,traceback,re
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
DATA=Path(r'D:\Brain(Dataset)\Brain')
WORK=Path(r'C:\Users\konyang\Documents\ChatGPT\3-2 융합설계 (Brain)')
BASE=DATA/'ISLES24_outputs_v7'/'atlas_batch'/'20261105_231601'
SRC=BASE/'27_103_17_roi_time_analysis_20261206_090302_791097'
MAPSRC=BASE/'27_103_16_spatial_time_maps_20261206_083322_973509'
OUT=BASE/f'27_103_17A_atlas_evidence_{datetime.now():%Y%m%d_%H%M%S_%f}'
HASHES={'99_최종검증요약.json': 'fa86bb83d2b010e9e0391df1cf3f1bf40d44bc75d1d439b26ec9aca33b28e2f0', '01_ROI_정의및출처.json': 'c0b4c6d4e739fa423d9f16a9d6ed3d9158ebc30c0611753bb25fd7d6f234db9b', '02_MCA_라벨후보.json': '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945', '03_Atlas_격자및커버리지_QC.csv': '49af2ea71493f58aaf2f1335a1326eda7c01ab94c29848a8981578fd2f98c621', '13_미해결및검토필요사항.json': '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945', '15_원본Atlas_라벨좌표.csv': '5d0b84a9af93694e3fda1c517e4b6f3c792ff3a3f1d8bdf6e2fd723677f95ca4', '16_ROI_좌우반구검증.csv': '9f6dbfe28a955a527583d45eab30c149b93c37508061be8d2bf412e3855877f6', '08_ROI_시간곡선_환자평균.csv': 'f1fa7e86dcd9ebafc492785c353cff2d8c87e3b80870cb95f96d70b4b6b90366', '09_ROI_시간민감도_환자평균.csv': '0a3d517a5b1c29f60a21413788799308603b98b27dde3ef6a260760d15989f72'}
FORBIDDEN=('lesion-msk','lesion_mask','dwi','ses-02','ses-0002','followup','follow-up','final_lesion','ground_truth','groundtruth')
TIMES=[60,90,120,180,240,300,360,420]
REGIONS=['BRAIN','CTP_OBSERVED','CTP_UNKNOWN']
CANDIDATES={'L':14,'R':4} # hypothesis ONLY; do not name as MCA until independent evidence
BNA={'TEMPORAL':(69,124),'PARIETAL':(125,162),'OCCIPITAL':(189,210),'BASAL_GANGLIA':(219,230)}
PROTECTED={}; ACCESS=[]; INVENTORY=[]; EVIDENCE=[]; QC=[]; REVIEW=[]; PAIR=[]; START=time.perf_counter()

def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def safe(p):
    p=Path(p).resolve(); require(not any(t in str(p).lower() for t in FORBIDDEN),'forbidden path '+str(p));return p
def protect(p,want=None):
    p=safe(p);require(p.is_file(),'missing '+str(p));h=sha(p);require(want is None or h==want,'SHA mismatch '+str(p));require(PROTECTED.get(str(p),h)==h,'changed '+str(p));PROTECTED[str(p)]=h;return h
def readj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def writej(name,x): (OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def writec(name,x):pd.DataFrame(x).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def load(p,role,s,ref=None):
    p=safe(p);h=protect(p,PROTECTED.get(str(p)));im=nib.load(str(p));require(len(im.shape)==3 and np.isfinite(im.affine).all(),'invalid image');
    if ref is not None:require(im.shape==ref.shape and np.allclose(im.affine,ref.affine,atol=1e-4,rtol=0),'grid mismatch '+str(p))
    ACCESS.append(dict(subject=s,role=role,path=str(p),sha256=h));return im

def pick_numeric(df,ids,curve):
    keys=['subject','region']+(['time_min'] if curve else [])
    expected={(s,r,t) for s in ids for r in REGIONS for t in TIMES} if curve else {(s,r) for s in ids for r in REGIONS}
    out=[]
    for side,k in CANDIDATES.items():
        a=df[(df.atlas=='ARTERIAL')&(df.roi==f'LABEL_{k:03d}')&(df.side=='UNASSIGNED')].copy()
        require(not a.duplicated(keys).any() and set(a[keys].itertuples(index=False,name=None))==expected,'candidate row coverage mismatch')
        require((a.roi_voxels>=0).all(),'negative count');a['candidate_label']=k;a['candidate_side']=side;a['roi']='ARTERIAL_NUMERIC_CANDIDATE';a['side']='UNVERIFIED';a['mapping_status']='MCA_HYPOTHESIS_ONLY';a['anatomical_registration_verified']=False
        out.append(a)
    return pd.concat(out,ignore_index=True)

def aggregate(df,curve):
    cols=['candidate_label','candidate_side','region']+(['time_min'] if curve else [])
    metrics=['mean_model_score','above_threshold_volume_mL','above_threshold_fraction','coverage_fraction'] if curve else ['mean_delta_60_to_180','mean_delta_60_to_420','mean_derivative_per_hour_at_120','mean_logit_slope_per_min']
    rows=[]
    for mode,d in [('ALL_18',df),('NONEMPTY_LVO_SENSITIVITY',df[~df.empty_lvo])]:
        for key,g in d.groupby(cols):
            row=dict(zip(cols,key));row.update(cohort=mode,subjects_available=g.subject.nunique(),subjects_nonempty=g.loc[g.roi_voxels>0,'subject'].nunique(),mapping_status='MCA_HYPOTHESIS_ONLY',anatomical_registration_verified=False)
            for m in metrics:
                a=g.loc[g.roi_voxels>0,m].dropna();row[m+'_patient_mean']=a.mean() if len(a) else np.nan;row[m+'_n']=len(a)
            rows.append(row)
    return pd.DataFrame(rows)

def centroid(a,k,aff):
    q=np.where(a==k);require(len(q[0])>0,'missing candidate');return (aff[:3,:3]@np.array([v.mean() for v in q])+aff[:3,3]).tolist()

def source_plot(a,im):
    # Canonical RAS display: exact data axis permutation/flip, no resampling.
    ca=np.asarray(nib.as_closest_canonical(im).dataobj);ks=sorted(set(np.unique(ca))- {0});fig,axs=plt.subplots(3,5,figsize=(16,9));
    for ax,z in zip(axs[0],np.linspace(45,135,5).astype(int)):
        ax.imshow(ca[:,:,z].T,origin='lower',cmap='tab20',vmin=0,vmax=20,interpolation='nearest');ax.set_title(f'RAS axial z={z}');ax.axis('off')
    for ax,k in zip(axs[1:].flat,[2,4,6,8,10,12,14,16,18,19]):
        q=np.where(ca==k);z=int(np.median(q[2]));ax.imshow((ca[:,:,z]>0).T,origin='lower',cmap='gray',alpha=.35);ax.imshow(np.ma.masked_where(ca[:,:,z]!=k,ca[:,:,z]).T,origin='lower',cmap=ListedColormap(['#e04c32']),vmin=k,vmax=k+1);ax.set_title(f'Label {k} | z={z}');ax.axis('off')
    fig.suptitle('Original Schirmer atlas | numeric labels only | screen left = anatomical left (RAS)');fig.tight_layout();fig.savefig(OUT/'01_원본혈관Atlas_라벨검토.png',dpi=140);plt.close(fig)
    # Include each label (including 20) separately with three planes through its centroid.
    fig,axs=plt.subplots(len(ks),3,figsize=(10,2.5*len(ks)),squeeze=False)
    for i,k in enumerate(ks):
        coords=np.where(ca==k);center=[int(np.median(v)) for v in coords]
        for axis in range(3):
            ax=axs[i,axis];sl=np.take(ca,center[axis],axis=axis).T;ax.imshow(sl>0,cmap='gray',origin='lower',alpha=.35);ax.imshow(np.ma.masked_where(sl!=k,sl),origin='lower',cmap=ListedColormap(['#e04c32']),vmin=k,vmax=k+1);ax.set_title(f'ID {k} | RAS axis {axis}');ax.axis('off')
    fig.tight_layout();fig.savefig(OUT/'02_원본Atlas_전체라벨_3평면.png',dpi=115);plt.close(fig)

def overlay(s,ref,brain,art,bna):
    # Canonical orientation for display only, retain obliquity and actual spacing.
    orient=nib.orientations.ornt_transform(nib.orientations.io_orientation(ref.affine),nib.orientations.axcodes2ornt(('R','A','S')))
    ct,br,ar,bn=[nib.orientations.apply_orientation(x,orient) for x in (np.asarray(ref.dataobj,dtype=np.float32),brain,art,bna)]
    groups=np.zeros(bn.shape,np.uint8)
    for i,(lo,hi) in enumerate(BNA.values(),1):groups[(bn>=lo)&(bn<=hi)]=i
    candidates=np.zeros(ar.shape,np.uint8);candidates[ar==14]=1;candidates[ar==4]=2
    fig,axs=plt.subplots(3,5,figsize=(16,10));q=np.where(br)
    can=nib.as_closest_canonical(ref);sp=nib.affines.voxel_sizes(can.affine)
    for axis in range(3):
        for j,k in enumerate(np.quantile(q[axis],[.15,.32,.5,.68,.85]).astype(int)):
            ax=axs[axis,j];rem=[i for i in range(3) if i!=axis];aspect=sp[rem[1]]/sp[rem[0]];sl=lambda x:np.take(x,k,axis=axis).T
            ax.imshow(sl(ct),origin='lower',cmap='gray',vmin=0,vmax=80,aspect=aspect)
            b=sl(groups);a=sl(candidates);ax.imshow(np.ma.masked_where(b==0,b),cmap=ListedColormap(['#51c5a7','#e4b43a','#ae72e0','#55a8ed']),vmin=1,vmax=4,alpha=.25,origin='lower',aspect=aspect,interpolation='nearest')
            for kk,col in [(1,'#ff4f61'),(2,'#45e5ff')]:
                m=a==kk
                if m.any() and not m.all():ax.contour(m,levels=[.5],colors=[col],linewidths=.7,origin='lower')
            ax.set_title(f'RAS voxel axis {axis}, index {k}');ax.axis('off')
    fig.suptitle(s+' | candidate ID14 red / ID4 cyan; BNA temporal green, parietal yellow, occipital purple, basal blue\nExploratory overlay; manual anatomy review required');fig.tight_layout();p=OUT/'QC'/f'{s}_atlas_review.png';fig.savefig(p,dpi=105);plt.close(fig);return p

def inventory(s):
    # Inventory only: no guessing which transform is correct or opening target files.
    root=BASE/s
    for p in sorted(root.rglob('*')):
        if not p.is_file() or any(t in str(p).lower() for t in FORBIDDEN):continue
        n=p.name.lower(); is_transform=bool(re.search(r'affine|transform|warp|regist|matrix|mni|atlas',n))
        if not is_transform:continue
        if n.endswith(('.mat','.tfm','.h5','.txt','.json','.csv','.log','.nii','.nii.gz','.npy','.npz')):
            INVENTORY.append(dict(subject=s,path=str(p),bytes=p.stat().st_size,kind='TRANSFORM_OR_ATLAS_CANDIDATE',lineage_status='UNVERIFIED_FILENAME_ONLY'))

def code_inventory():
    # Only filename/size of project code; no execution, no data or target file reads.
    for root in [WORK,BASE]:
        if not root.is_dir():continue
        for d,dirs,files in os.walk(root):
            dirs[:]=[x for x in dirs if not x.startswith(('.', '__')) and x.lower() not in ('node_modules','site-packages','train','test','predictions','maps','qc','patient_cache') and not x.startswith('sub-stroke')]
            for n in files:
                if not n.lower().endswith(('.py','.ipynb','.md','.log','.json','.txt','.csv')):continue
                if not re.search(r'atlas|regist|affine|transform|정합|아틀라스|27_0?[1-9]_',n,re.I):continue
                p=Path(d)/n
                if any(t in str(p).lower() for t in FORBIDDEN):continue
                INVENTORY.append(dict(subject='GLOBAL',path=str(p),bytes=p.stat().st_size,kind='SOURCE_CODE_OR_LOG_CANDIDATE',lineage_status='UNVERIFIED_FILENAME_ONLY'))
                if p.suffix.lower() not in ('.py','.ipynb','.log','.md','.txt') or p.stat().st_size>3_000_000:continue
                try:
                    raw=p.read_text(encoding='utf-8-sig',errors='replace')
                    if p.suffix.lower()=='.ipynb':raw='\n'.join(''.join(c.get('source',[])) for c in json.loads(raw).get('cells',[]) if c.get('cell_type')=='code')
                    if not re.search(r'arterial_affine_space-ncct|brainnetome_affine_space-ncct|mni_vascular_territories|BNA-maxprob-thr25',raw,re.I):continue
                    lines=raw.splitlines();hits=[i for i,l in enumerate(lines) if re.search(r'apply_transforms|reg_resample|reg_aladin|nearestneighbor|nearest.neighbor|ants.registration|arterial_affine_space-ncct|brainnetome_affine_space-ncct|mni_vascular_territories|BNA-maxprob-thr25',l,re.I)]
                    if hits:
                        h=sha(p)
                        for i in hits[:80]:EVIDENCE.append(dict(path=str(p),sha256=h,line=i+1,excerpt='\n'.join(lines[max(0,i-1):i+2])[:800],status='REVIEW_REQUIRED_NOT_PROOF'))
                except (OSError,ValueError,TypeError):pass

def main():
    OUT.mkdir(exist_ok=False);(OUT/'QC').mkdir();print('[OUTPUT]',OUT,flush=True)
    summary=dict(technical_pass=False,audit_completed=False,mca_mapping_resolved=False,anatomical_registration_verified=False,source_atlas_transform_lineage_verified=False,decision='ERROR_STOPPED')
    try:
        for n,h in HASHES.items():protect(SRC/n,h)
        old=readj(SRC/'99_최종검증요약.json');ids=old['completed_subjects'];require(old['analysis_completed'] is True and old['technical_pass'] is False and len(ids)==len(set(ids))==18,'STEP17 state mismatch')
        require(old['roi_curve_rows']==118368 and old['roi_sensitivity_rows']==14796,'unexpected rows')
        for n in ['14_보호파일_SHA256.json','05_환자별_ROI_시간곡선.csv','06_환자별_ROI_시간민감도.csv','04_환자별_ROI_정의및커버리지.csv','12_QC_이미지목록.csv','11_STEP16_재현검증.csv']:protect(SRC/n)
        frozen=readj(SRC/'14_보호파일_SHA256.json');require(len(frozen)==374,'protected manifest count mismatch')
        for p,h in frozen.items():protect(p,h)
        print('[PASS] STEP17 uploaded file hashes and 374 protected inputs',flush=True)
        defs=readj(SRC/'01_ROI_정의및출처.json');src=defs['source_atlases']['ARTERIAL'];p=Path(src['path']);require(src['sha256']=='780e3f5194c8ade355cc965c90076b872cb24a43226991da3210927aba7e7a1f','atlas source SHA mismatch');require(hashlib.md5(p.read_bytes()).hexdigest()=='b9a4edb2a2063fc4c846e94f580bc713','published MD5 mismatch')
        orig=load(p,'ORIGINAL_ARTERIAL','ATLAS_SOURCE');a=np.asarray(orig.dataobj);require(set(np.unique(a))==set(src['label_ids']),'atlas label mismatch');source_plot(a,orig)
        c={s:centroid(a,k,orig.affine) for s,k in CANDIDATES.items()};require(c['L'][0]<0<c['R'][0],'source candidate side mismatch')
        writej('03_MCA_근거및후보.json',dict(source_sha256=src['sha256'],official_md5='b9a4edb2a2063fc4c846e94f580bc713',official_url='https://zenodo.org/records/3379848',article='https://doi.org/10.3389/fneur.2019.00208',figure='Figure 1',mapping_resolved=False,candidate_ids=CANDIDATES,centroid_ras_mm=c,evidence='Spatial hypothesis only; published source identity not numeric semantic mapping',required='Exact atlas LUT or documented independent expert comparison with original figure; retain candidate naming until reviewed'))
        curves=pd.read_csv(SRC/'05_환자별_ROI_시간곡선.csv');sens=pd.read_csv(SRC/'06_환자별_ROI_시간민감도.csv');require(len(curves)==118368 and len(sens)==14796,'raw result counts mismatch')
        for df,flag in [(curves,True),(sens,False)]:
            keys=['subject','atlas','roi','side','region']+(['time_min'] if flag else []);require(not df.duplicated(keys).any() and set(df.subject)==set(ids),'raw ROI keys mismatch')
        for df,flag,name in [(curves,True,'시간곡선'),(sens,False,'시간민감도')]:
            sub=pick_numeric(df,ids,flag);writec('04_후보라벨_환자별_'+name+'.csv',sub);writec('05_후보라벨_환자평균_'+name+'.csv',aggregate(sub,flag))
        print('[PASS] reused numeric label statistics; no model/map recomputation',flush=True)
        qold=pd.read_csv(SRC/'03_Atlas_격자및커버리지_QC.csv');require(len(qold)==36 and not qold.duplicated(['subject','atlas']).any(),'QC table mismatch')
        for i,s in enumerate(ids,1):
            print(f'[ATLAS QC {i}/18] {s}',flush=True)
            ref=load(DATA/'train'/'raw_data'/s/'ses-01'/f'{s}_ses-01_ncct.nii.gz','NCCT',s);br=np.asarray(load(MAPSRC/'maps'/s/'brain_mask.nii.gz','BRAIN',s,ref).dataobj)!=0
            aa=[]
            for fam,fn in [('ARTERIAL','arterial_affine_space-ncct.nii.gz'),('BRAINNETOME','brainnetome_affine_space-ncct.nii.gz')]:
                p=BASE/s/fn;require(str(p.resolve()) in PROTECTED,'atlas not protected in STEP17');im=load(p,fam,s,ref);arr=np.asarray(im.dataobj);require(np.isfinite(arr).all() and (arr==np.rint(arr)).all(),'invalid labels');arr=arr.astype(np.int16);aa.append(arr)
                row=qold[(qold.subject==s)&(qold.atlas==fam)].iloc[0];total=int((arr>0).sum());inside=int(((arr>0)&br).sum());require(total==int(row.atlas_voxels) and inside==int(row.inside_brain_voxels),'coverage changed')
                QC.append(dict(subject=s,atlas=fam,path=str(p),grid_pass=True,coverage_parity=True,inside_fraction=inside/total,brain_coverage=inside/int(br.sum()),lineage_verified=False,anatomy_verified=False))
            art,bna=aa;xx={ss:centroid(np.where(br,art,0),k,ref.affine)[0] for ss,k in CANDIDATES.items()};PAIR.append(dict(subject=s,left_candidate_id=14,right_candidate_id=4,left_centroid_x=xx['L'],right_centroid_x=xx['R'],relative_side_pass=xx['L']<xx['R'],mapping_verified=False))
            img=overlay(s,ref,br,art,bna);inventory(s);REVIEW.append(dict(subject=s,qc_image=str(img),qc_sha256=sha(img),reviewer='',review_date='',arterial_anatomy='PENDING',brainnetome_anatomy='PENDING',transform_lineage='PENDING',notes='Check midline, cortical boundaries, basal ganglia, superior/inferior coverage and left/right; no target lesion review'))
        code_inventory();require(len(QC)==36 and len(REVIEW)==18,'incomplete audit')
        # Rehash all input files after use; the original STEP17 and STEP16 outputs stay immutable.
        for p,h in PROTECTED.items():require(sha(p)==h,'protected input changed '+p)
        summary.update(audit_completed=True,decision='AUDIT_COMPLETE_MANUAL_MCA_AND_REGISTRATION_REVIEW_REQUIRED',candidate_side_pass=sum(r['relative_side_pass'] for r in PAIR),candidate_statistics_reused=True,manual_qc_required=True,ready_for_exploratory_ui_only=True)
    except Exception as e:
        summary.update(error_message=str(e),traceback=traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        for n,rows in [('06_Atlas_QC_재검증.csv',QC),('07_변환기록_후보목록.csv',INVENTORY),('08_수동QC_검토표.csv',REVIEW),('09_후보라벨_좌우검증.csv',PAIR),('10_자료접근기록.csv',ACCESS),('12_정합코드_근거발췌.csv',EVIDENCE)]:writec(n,rows)
        writej('11_보호파일_SHA256.json',PROTECTED)
        summary.update(STEP=STEP,VERSION=VERSION,output=str(OUT),subjects_qc=len(REVIEW),atlas_qc_rows=len(QC),transform_candidates=len(INVENTORY),transform_code_evidence_rows=len(EVIDENCE),protected_files=len(PROTECTED),holdout_labels_accessed=0,outer_labels_accessed=0,model_retrained=False,thresholds_tuned=False,holdout_reevaluated=False,outer_reevaluated=False,causal_effect_verified=False,runtime_minutes=(time.perf_counter()-START)/60)
        writej('99_최종검증요약.json',summary);print('[AUDIT_COMPLETE]',summary['audit_completed'],flush=True);print('[TECHNICAL_PASS]',summary['technical_pass'],flush=True);print('[SUMMARY]',OUT/'99_최종검증요약.json',flush=True)
    return 2 if summary['audit_completed'] else 1
if __name__=='__main__':raise SystemExit(main())
