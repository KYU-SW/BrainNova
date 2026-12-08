
STEP='27-103-17'
VERSION='27-103-17-frozen-atlas-roi-time-analysis-v1'
print(STEP,flush=True)
print(VERSION,flush=True)
from pathlib import Path
from datetime import datetime
import hashlib,json,time,traceback,re,sys,itertools,os
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DATA=Path(r'D:\Brain(Dataset)\Brain')
WORK=Path(r'C:\Users\konyang\Documents\ChatGPT\3-2 융합설계 (Brain)')
BASE=DATA/'ISLES24_outputs_v7'/'atlas_batch'/'20261105_231601'
SRC=BASE/'27_103_16_spatial_time_maps_20261206_083322_973509'
OUT=BASE/f'27_103_17_roi_time_analysis_{datetime.now():%Y%m%d_%H%M%S_%f}'
TIMES=(60,90,120,180,240,300,360,420); TH=.15
# Published Brainnetome Table 1: odd=L, even=R; macro-anatomic parcellation (not whole lobar tissue).
BNA_GROUPS={'TEMPORAL':(69,124),'PARIETAL':(125,162),'OCCIPITAL':(189,210),'BASAL_GANGLIA':(219,230)}
# Optional explicit local atlas label mapping. ONLY fill with documented IDs for this exact atlas.
# Default: look for unambiguous explicit MCA left/right label metadata, otherwise report unnamed arterial labels.
MCA_LABELS=None  # e.g. {'L':[...], 'R':[...]} -- do not guess
MCA_MAPPING_SOURCE=None  # exact local documentation path required when manually supplying IDs
SOURCE_HASHES={
'99_최종검증요약.json':'901ce1f3185b34e87fcc8a115218751607c14d43a8c8a87561160a918ac57646',
'00_고정시간분석계획.json':'4c8691dd06ded8f872448e71d3a72122056b45fece9b9de87690419ac2ea739f',
'05_공간지도_SHA256.csv':'ef4aa64b7e5eb40ceb1cda5729b6735531dbdba8a7efc0a9cbc3f2503d010ddd',
'06_UI_환자별_메타데이터.json':'d0c15407a853fbd3a60acf48f2f223962155e35b79a47720f354b4076e2a258c',
'03_시간별_공간위험요약.csv':'941ba170769b853ff229786f20da04ccedfeea85c2655af6f627ff1c671852a3',
'04_시간민감도_요약.csv':'ad095f1353c06a35bcfa30d5839efd5f0732bc92a0813d67cedd52dbbf85e729',
'02_실측시간_재현검증.csv':'acbaa0162eaef0365554d6af240d460dd6b33f9ea142b14c50a53a7acd66f79f',
'07_자료접근기록.csv':'85d47f15dd9b3af17fdce00b14fd076c6ee12eac5cab07ef25158037f3015390'}
NAMES={'brain_mask','ctp_observed_mask','ctp_unknown_mask','logit_at_train_mean','logit_slope_per_min','risk_at_observed_time','delta_score_180_minus_060','delta_score_420_minus_060','score_derivative_per_hour_at_120'}|{f'risk_t{t:03d}min' for t in TIMES}
START=time.perf_counter(); STAGE='INIT'; SUBJECT=None
PROTECTED={}; ACCESS=[]; QC=[]; LABELS=[]; CURVES=[]; SENS=[]; OVERLAP=[]; COMPLETED=[]; MAPPING=[]; MISSING=[]; VIS=[]; PARITY=[]; MAP_CANDIDATES=[]; ATLAS_SOURCE_LABELS=[]; SIDE_QC=[]
FORBIDDEN=('lesion-msk','lesion_mask','dwi','ses-02','ses-0002','followup','follow-up','final_lesion','ground_truth','groundtruth')

def require(x,m):
    if not x: raise RuntimeError(m)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def protect(p,want=None):
    p=Path(p).resolve(); require(p.is_file(),f'missing {p}'); h=sha(p)
    require(want is None or h==want,f'SHA mismatch {p}'); require(str(p) not in PROTECTED or PROTECTED[str(p)]==h,f'changed {p}'); PROTECTED[str(p)]=h; return h
def jread(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def jwrite(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def csvwrite(name,rows):pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def clean_path(p):
    p=Path(p).resolve(); require(not any(x in str(p).lower() for x in FORBIDDEN),f'forbidden image path {p}');return p
def image(s,role,p,ref=None,expected=None):
    p=clean_path(p); require(s in p.parts or s=='ATLAS_SOURCE',f'wrong subject {p}');h=protect(p,expected); im=nib.load(str(p));require(len(im.shape)==3 and np.isfinite(im.affine).all() and abs(np.linalg.det(im.affine[:3,:3]))>1e-10,f'invalid grid {p}')
    if ref is not None:require(im.shape==ref.shape and np.allclose(im.affine,ref.affine,atol=1e-4,rtol=0),f'grid mismatch {p}')
    ACCESS.append(dict(subject=s,role=role,path=str(p),sha256=h,stage=STAGE));return im

def mask(im):
    a=np.asarray(im.dataobj);require(np.isfinite(a).all() and np.all((a==0)|(a==1)),'nonbinary domain');return a!=0

def labels(im,max_id):
    a=np.asarray(im.dataobj);require(np.isfinite(a).all() and np.all(a==np.rint(a)) and a.min()>=0 and a.max()<=max_id,'invalid atlas label values');return a.astype(np.int16,copy=False)

def score(im,brain,kind='risk'):
    a=np.asarray(im.dataobj,dtype=np.float32);require(np.isfinite(a).all() and not np.any(a[~brain]!=0),'invalid or outside-brain nonzero map')
    if kind=='risk':require(a.min()>=0 and a.max()<=1,'risk outside [0,1]')
    return a

def roots():
    opts=[DATA/'atlas',WORK/'atlas',DATA/'Atlas',WORK/'Atlas',DATA.parent/'atlas']
    return list(dict.fromkeys(p.resolve() for p in opts if p.is_dir()))

def exact_sources(name):
    found=set()
    for root in roots():
        for p in root.rglob(name):
            if p.is_file():found.add(p.resolve())
    return sorted(found)

def metadata_pairs(path):
    # Strict row-level label ID + explicit MCA side. No guessed label index offset or volume-based naming.
    def side(name):
        name=str(name).lower().replace('_',' ').replace('-',' ')
        if not re.search(r'\bmca\b|middle cerebral artery',name):return None
        l=bool(re.search(r'\b(left|lh|l)\b|좌측|왼쪽',name)); r=bool(re.search(r'\b(right|rh|r)\b|우측|오른쪽',name))
        return 'L' if l and not r else 'R' if r and not l else None
    def norm(c):return re.sub(r'[^a-z0-9가-힣]','',str(c).lower())
    def row(id_,name):
        ss=side(name)
        try: k=float(id_); k=int(k) if k.is_integer() else -1
        except (ValueError,TypeError,AttributeError):return None
        return (ss,k) if ss and 1<=k<=20 else None
    pairs=[]
    if path.suffix.lower() in ('.csv','.tsv','.xlsx'):
        frames=list(pd.read_excel(path,sheet_name=None).values()) if path.suffix.lower()=='.xlsx' else [pd.read_csv(path,sep='\t' if path.suffix.lower()=='.tsv' else ',',encoding='utf-8-sig')]
        for df in frames:
            ids=[c for c in df.columns if norm(c) in ('label','labelid','labelvalue','roiid','id','value','atlaslabel','라벨','라벨값','라벨번호')]; ns=[c for c in df.columns if norm(c) in ('name','labelname','roiname','territory','region','description','영역명','이름','라벨명')]
            if len(ids)==1 and len(ns)==1 and ids[0]!=ns[0]:
                for a,b in zip(df[ids[0]],df[ns[0]]):
                    x=row(a,b)
                    if x:pairs.append(x)
    elif path.suffix.lower() in ('.txt','.lut'):
        for line in path.read_text(encoding='utf-8-sig',errors='replace').splitlines():
            m=re.match(r'^\s*(\d+)\s*[,;:\t ]+\s*(.+)$',line)
            if m:
                x=row(m.group(1),m.group(2))
                if x:pairs.append(x)
    # XML 'index' is often zero based; do not interpret automatically.
    out={ss:sorted(set(k for s,k in pairs if s==ss)) for ss in ('L','R')}
    return out if all(out.values()) and not set(out['L'])&set(out['R']) else None

def mapping():
    sources={}; bna=exact_sources('BNA-maxprob-thr25-1mm.nii.gz'); art=exact_sources('mni_vascular_territories.nii.gz')
    for name,paths,max_id in [('BRAINNETOME',bna,246),('ARTERIAL',art,20)]:
        if len(paths)==1:
            p=paths[0]; im=image('ATLAS_SOURCE',name,p); a=labels(im,max_id); unique=np.unique(a).tolist()
            for k in unique:
                if not k:continue
                coords=np.where(a==k); center=np.array([float(np.mean(q)) for q in coords]); xyz=im.affine[:3,:3]@center+im.affine[:3,3];ATLAS_SOURCE_LABELS.append(dict(atlas=name,label=k,voxels=len(coords[0]),centroid_ras_x_mm=float(xyz[0]),centroid_ras_y_mm=float(xyz[1]),centroid_ras_z_mm=float(xyz[2]),semantic_name_not_inferred=True))
            del a
            item=dict(path=str(p),sha256=PROTECTED[str(p)],label_ids=unique,shape=list(im.shape),affine=im.affine.tolist())
            if name=='BRAINNETOME':item['expected_ids_match']=unique==list(range(247))
            else:
                h=hashlib.md5(p.read_bytes()).hexdigest();item['published_md5_match']=h=='b9a4edb2a2063fc4c846e94f580bc713';item['md5']=h
            sources[name]=item
        else:sources[name]=dict(status='MISSING_OR_AMBIGUOUS',candidates=list(map(str,paths)))
    mca=None; evidence=[]
    if MCA_LABELS is not None:
        require(MCA_MAPPING_SOURCE is not None,'manual MCA mapping requires source path'); p=clean_path(MCA_MAPPING_SOURCE);protect(p);mca={ss:sorted(set(map(int,MCA_LABELS[ss]))) for ss in ('L','R')};require(all(mca.values()) and not set(mca['L'])&set(mca['R']) and all(1<=k<=20 for k in mca['L']+mca['R']),'invalid manual mapping');evidence=[str(p)]
    elif len(art)==1:
        # Only scan metadata beside the actual arterial atlas; do not search clinical/target folders.
        candidates=[]
        for p in art[0].parent.rglob('*'):
            if not p.is_file() or p.suffix.lower() not in ('.csv','.tsv','.xlsx','.txt','.lut','.xml','.json') or p.stat().st_size>2_000_000:continue
            if any(x in str(p).lower() for x in FORBIDDEN):continue
            record=dict(path=str(p),status='CANDIDATE_ONLY')
            try:
                protect(p); result=metadata_pairs(p);record['sha256']=PROTECTED[str(p)];record['explicit_mca_pairs']=result
                if result:candidates.append((result,str(p)));record['status']='EXPLICIT_PAIRS'
            except Exception as e:record['error']=str(e)
            MAP_CANDIDATES.append(record)
        keys={json.dumps(x,sort_keys=True) for x,p in candidates}
        if len(keys)==1:mca=candidates[0][0];evidence=[p for x,p in candidates]
    if mca is not None and 'label_ids' in sources['ARTERIAL']:
        require(set(mca['L']+mca['R']).issubset(set(sources['ARTERIAL']['label_ids'])),'MCA labels absent in original atlas')
        # No source document proof of transform lineage: all named ROI values remain exploratory.
    bna_ok=sources['BRAINNETOME'].get('expected_ids_match') is True
    art_ok=sources['ARTERIAL'].get('published_md5_match') is True
    for roi,(lo,hi) in BNA_GROUPS.items():
        for ss,par in [('L',1),('R',0)]:MAPPING.append(dict(atlas='BRAINNETOME',roi=roi,side=ss,label_ids=[k for k in range(lo,hi+1) if k%2==par],source='Fan et al. 2016 Table 1; https://pmc.ncbi.nlm.nih.gov/articles/PMC4961028/',mapping_status='REFERENCE_DEFINITION_LOCAL_LABELSET_MATCH' if bna_ok else 'REFERENCE_DEFINITION_LOCAL_SOURCE_UNVERIFIED'))
    if mca is not None:
        for ss in ('L','R'):MAPPING.append(dict(atlas='ARTERIAL',roi='MCA',side=ss,label_ids=mca[ss],source=evidence,mapping_status='EXPLICIT_LOCAL_METADATA' if art_ok else 'EXPLICIT_METADATA_SOURCE_IDENTITY_UNVERIFIED'))
    jwrite(OUT/'01_ROI_정의및출처.json',dict(roi_definitions=MAPPING,source_atlases=sources,mca_mapping_status='EXPLICIT' if mca is not None else 'UNRESOLVED_NO_LABEL_GUESS',mca_mapping_evidence=evidence,anatomical_registration_verified=False,notes='Brainnetome parcels only; overlap across atlas families, do not add; source atlas labelset is not transform provenance.'))
    jwrite(OUT/'02_MCA_라벨후보.json',MAP_CANDIDATES)
    return sources,mca,bna_ok,art_ok

def qc_overlay(s,ct,brain,arrays):
    p=OUT/'QC';p.mkdir(exist_ok=True); fig,axes=plt.subplots(3,3,figsize=(12,10),squeeze=False)
    ij=np.where(brain); centers=[int(np.median(x)) for x in ij]; del ij
    for col,(axis,k) in enumerate(enumerate(centers)):
        def sl(x):return np.take(x,k,axis=axis).T
        for row,(kind,a) in enumerate([('brain',brain),('BRAINNETOME',arrays.get('BRAINNETOME')),('ARTERIAL',arrays.get('ARTERIAL'))]):
            ax=axes[row,col];ax.imshow(sl(ct),cmap='gray',vmin=0,vmax=80,origin='lower');ax.set_title(f'{kind} axis {axis} index {k}');ax.axis('off')
            if a is not None:
                q=sl(a); ax.imshow(np.ma.masked_where(q==0,q),cmap='turbo',alpha=.30,origin='lower',interpolation='nearest')
    fig.suptitle(s+' | grid QC only; manual anatomy review required');fig.tight_layout();dest=p/f'{s}_atlas_qc.png';fig.savefig(dest,dpi=105);plt.close(fig);VIS.append(dict(subject=s,path=str(dest),sha256=sha(dest),status='MANUAL_REVIEW_REQUIRED'))

def stats_on(a,m):
    vals=a[m]; return (float(vals.mean(dtype=np.float64)),float(vals.sum(dtype=np.float64)),int((vals>=TH).sum())) if vals.size else (None,0.,0)

def process(s,rows,meta,plan,source_info,baseline,base_sens):
    maps={r['name']:r for r in rows}; refpath=DATA/'train'/'raw_data'/s/'ses-01'/f'{s}_ses-01_ncct.nii.gz';ref=image(s,'NCCT',refpath,expected=plan['protected_files'][str(refpath)])
    require(tuple(meta['shape'])==ref.shape and np.allclose(meta['affine'],ref.affine,atol=1e-4,rtol=0),'metadata grid mismatch')
    v=abs(float(np.linalg.det(ref.affine[:3,:3])))/1000;require(np.isclose(v,meta['voxel_volume_mL'],rtol=1e-6),'voxel volume mismatch')
    def load(name):
        r=maps[name];return image(s,name,r['path'],ref,expected=r['sha256'])
    brain=mask(load('brain_mask'));obs=mask(load('ctp_observed_mask'));unk=mask(load('ctp_unknown_mask'));require(brain.any() and np.array_equal(obs|unk,brain) and not np.any(obs&unk),'invalid coverage partition');require([int(x.sum()) for x in (brain,obs,unk)]==[meta[k] for k in ('brain_voxels','observed_voxels','unknown_voxels')],'coverage counts mismatch')
    # use exact known patient-space atlas files; no resampling or new registration.
    arrays={}; maxids={'ARTERIAL':20,'BRAINNETOME':246}
    for fam,fn in [('ARTERIAL','arterial_affine_space-ncct.nii.gz'),('BRAINNETOME','brainnetome_affine_space-ncct.nii.gz')]:
        p=BASE/s/fn
        try:
            im=image(s,fam,p,ref);a=labels(im,maxids[fam]);total=int((a>0).sum());inside=int(((a>0)&brain).sum());require(total>0 and inside>0,'empty atlas or no brain overlap');arrays[fam]=a
            QC.append(dict(subject=s,atlas=fam,path=str(p),status='GRID_LABEL_PASS_MANUAL_ANATOMY_REVIEW',atlas_voxels=total,inside_brain_voxels=inside,atlas_inside_brain_fraction=inside/total,brain_atlas_coverage_fraction=inside/int(brain.sum()),labels_present=';'.join(map(str,np.unique(a[brain]))),empty_lvo=meta['empty_lvo'],anatomical_registration_verified=False))
        except Exception as e:
            MISSING.append(dict(subject=s,atlas=fam,reason=str(e),path=str(p)));QC.append(dict(subject=s,atlas=fam,path=str(p),status='BLOCKED',reason=str(e),anatomical_registration_verified=False))
    # index masks only inside brain to keep memory manageable; labels can overlap across families.
    bidx=np.flatnonzero(brain); ob=obs.ravel()[bidx]; un=unk.ravel()[bidx]; n=len(bidx)
    atlas_vec={f:a.ravel()[bidx] for f,a in arrays.items()}; groups=[]
    for fam,a in atlas_vec.items():
        for k in range(1,maxids[fam]+1):groups.append((fam,f'LABEL_{k:03d}','UNASSIGNED',np.array([k]),'ATLAS_LABEL_ONLY'))
    for m in MAPPING:
        if m['atlas'] in atlas_vec:groups.append((m['atlas'],m['roi'],m['side'],np.array(m['label_ids']),m['mapping_status']))
    # Cross-family overlaps for named ROIs are explicit; do not sum across families.
    named=[]
    for fam,roi,side,ids,status in groups:
        if roi.startswith('LABEL_'):continue
        z=np.isin(atlas_vec[fam],ids);named.append((fam,roi,side,z));raw=int(np.isin(arrays[fam],ids).sum()); inside=int(z.sum());
        LABELS.append(dict(subject=s,atlas=fam,roi=roi,side=side,label_ids=';'.join(map(str,ids)),mapping_status=status,raw_atlas_voxels=raw,roi_voxels=inside,roi_volume_mL=inside*v,roi_inside_brain_fraction=inside/raw if raw else None,observed_fraction=float(ob[z].mean()) if inside else None,empty_lvo=meta['empty_lvo'],anatomical_registration_verified=False))
    # Relative physical RAS x centroid sanity; not a substitute for registration QC.
    for fam,roi in sorted({(f,r) for f,r,ss,m in named}):
        pair={ss:m for f,r,ss,m in named if f==fam and r==roi}; xx={}
        for ss in ('L','R'):
            if ss in pair and pair[ss].any():
                idx=np.unravel_index(bidx[pair[ss]],ref.shape); center=np.array([float(np.mean(q)) for q in idx]);xx[ss]=float(ref.affine[0,:3]@center+ref.affine[0,3])
        status='PASS_RELATIVE_RAS_X' if len(xx)==2 and xx['L']<xx['R'] else 'REVIEW_LEFT_RIGHT_OR_EMPTY'
        SIDE_QC.append(dict(subject=s,atlas=fam,roi=roi,left_centroid_ras_x_mm=xx.get('L'),right_centroid_ras_x_mm=xx.get('R'),status=status,anatomical_registration_verified=False))
    for (fa,ra,sa,ma),(fb,rb,sb,mb) in itertools.combinations(named,2):
        inter=int((ma&mb).sum());OVERLAP.append(dict(subject=s,atlas_a=fa,roi_a=ra,side_a=sa,atlas_b=fb,roi_b=rb,side_b=sb,overlap_voxels=inter,overlap_mL=inter*v))
        if fa==fb:require(inter==0,'within-atlas macro ROI overlap')
    # Efficient bincount per label for each domain; named groups use sums over labels.
    def accum(a,z,maxid):
        k=a[z]; cnt=np.bincount(k,minlength=maxid+1);return cnt
    domains={'BRAIN':np.ones(n,dtype=bool),'CTP_OBSERVED':ob,'CTP_UNKNOWN':un}
    counts={(f,d):accum(a,z,maxids[f]) for f,a in atlas_vec.items() for d,z in domains.items()}
    # Whole-brain score summary parity with step16 before ROI statistics.
    def compare(t,d,vals):
        r=baseline[(s,t,d)]; z=domains[d]; a=vals[z]; cnt=len(a); hits=int((a>=TH).sum()); require(cnt==r['region_voxels'] and hits==r['above_fixed_threshold_voxels'],'step16 counts mismatch');mean=float(a.mean(dtype=np.float64)) if cnt else None;err=abs(mean-r['mean_model_score']) if cnt else 0.;require(err<1e-7,'step16 mean mismatch');PARITY.append(dict(subject=s,time_min=t,region=d,mean_abs_error=err,count_match=True,threshold_count_match=True))
    for t in TIMES:
        vals=score(load(f'risk_t{t:03d}min'),brain).ravel()[bidx];
        for d,z in domains.items():compare(t,d,vals)
        for f,a in atlas_vec.items():
            for d,z in domains.items():
                k=a[z]; x=vals[z]; c=counts[(f,d)]; sums=np.bincount(k,weights=x,minlength=maxids[f]+1); hits=np.bincount(k,weights=(x>=TH).astype(np.uint8),minlength=maxids[f]+1)
                for fam,roi,side,ids,status in groups:
                    if fam!=f:continue
                    nn=int(c[ids].sum()); total=int(counts[(f,'BRAIN')][ids].sum()); su=float(sums[ids].sum());hh=int(hits[ids].sum());CURVES.append(dict(subject=s,atlas=f,roi=roi,side=side,region=d,time_min=t,roi_voxels=nn,roi_volume_mL=nn*v,full_roi_voxels=total,coverage_fraction=nn/total if total else None,mean_model_score=su/nn if nn else None,score_weighted_volume_mL=su*v,above_threshold_voxels=hh,above_threshold_volume_mL=hh*v,above_threshold_fraction=hh/nn if nn else None,threshold=TH,empty_lvo=meta['empty_lvo'],mapping_status=status,anatomical_registration_verified=False))
        del vals
    deltas={key:score(load(key),brain,'signed').ravel()[bidx] for key in ('delta_score_180_minus_060','delta_score_420_minus_060','score_derivative_per_hour_at_120','logit_slope_per_min')}
    for d,z in domains.items():
        r=base_sens[(s,d)]; a=deltas['delta_score_420_minus_060'][z]; b=deltas['score_derivative_per_hour_at_120'][z]; sl=deltas['logit_slope_per_min'][z];require(len(a)==r['region_voxels'] and (not len(a) or (abs(a.mean(dtype=np.float64)-r['mean_delta_60_to_420'])<1e-7 and abs(b.mean(dtype=np.float64)-r['mean_derivative_per_hour_at_120'])<1e-7)),'sensitivity parity mismatch');require(int((sl>0).sum())==r['positive_slope_voxels'] and int((sl<0).sum())==r['negative_slope_voxels'],'slope parity mismatch')
    for f,a in atlas_vec.items():
        for d,z in domains.items():
            k=a[z]; c=counts[(f,d)]; sums={key:np.bincount(k,weights=x[z],minlength=maxids[f]+1) for key,x in deltas.items()};sl=deltas['logit_slope_per_min'][z];pos=np.bincount(k,weights=(sl>0),minlength=maxids[f]+1);neg=np.bincount(k,weights=(sl<0),minlength=maxids[f]+1)
            for fam,roi,side,ids,status in groups:
                if fam!=f:continue
                nn=int(c[ids].sum()); SENS.append(dict(subject=s,atlas=f,roi=roi,side=side,region=d,roi_voxels=nn,roi_volume_mL=nn*v,mean_delta_60_to_180=float(sums['delta_score_180_minus_060'][ids].sum()/nn) if nn else None,mean_delta_60_to_420=float(sums['delta_score_420_minus_060'][ids].sum()/nn) if nn else None,mean_derivative_per_hour_at_120=float(sums['score_derivative_per_hour_at_120'][ids].sum()/nn) if nn else None,mean_logit_slope_per_min=float(sums['logit_slope_per_min'][ids].sum()/nn) if nn else None,positive_slope_voxels=int(pos[ids].sum()),negative_slope_voxels=int(neg[ids].sum()),zero_slope_voxels=nn-int(pos[ids].sum())-int(neg[ids].sum()),empty_lvo=meta['empty_lvo'],mapping_status=status,anatomical_registration_verified=False))
    # Hash remaining three source maps without reading medical values (all 17/patient protected).
    for name in ('logit_at_train_mean','risk_at_observed_time'):
        r=maps[name];image(s,name,r['path'],ref,expected=r['sha256'])
    ct=np.asarray(ref.dataobj,dtype=np.float32);qc_overlay(s,ct,brain,arrays);COMPLETED.append(s)

def aggregate(rows,metrics,keys):
    if not rows:return []
    df=pd.DataFrame(rows);df=df[~df.roi.str.startswith('LABEL_')].copy(); out=[]
    for mode,sub in [('ALL_18',df),('NONEMPTY_LVO_SENSITIVITY',df[~df.empty_lvo])]:
        for kk,g in sub.groupby(keys,sort=True):
            row=dict(zip(keys,kk if isinstance(kk,tuple) else (kk,)));row.update(cohort=mode,subjects_available=int(g.subject.nunique()),subjects_with_nonempty_roi=int(g.loc[g.roi_voxels>0,'subject'].nunique()),anatomical_registration_verified=False)
            for m in metrics:
                x=pd.to_numeric(g.loc[g.roi_voxels>0,m],errors='coerce').dropna();row[m+'_patient_mean']=float(x.mean()) if len(x) else None;row[m+'_patient_median']=float(x.median()) if len(x) else None;row[m+'_n']=len(x)
            out.append(row)
    return out

def persist():
    for name,rows in [('03_Atlas_격자및커버리지_QC.csv',QC),('04_환자별_ROI_정의및커버리지.csv',LABELS),('05_환자별_ROI_시간곡선.csv',CURVES),('06_환자별_ROI_시간민감도.csv',SENS),('07_ROI_중복영역.csv',OVERLAP),('08_ROI_시간곡선_환자평균.csv',aggregate(CURVES,['mean_model_score','above_threshold_volume_mL','above_threshold_fraction','coverage_fraction'],['atlas','roi','side','region','time_min'])),('09_ROI_시간민감도_환자평균.csv',aggregate(SENS,['mean_delta_60_to_180','mean_delta_60_to_420','mean_derivative_per_hour_at_120','mean_logit_slope_per_min'],['atlas','roi','side','region'])),('10_자료접근기록.csv',ACCESS),('11_STEP16_재현검증.csv',PARITY),('12_QC_이미지목록.csv',VIS),('15_원본Atlas_라벨좌표.csv',ATLAS_SOURCE_LABELS),('16_ROI_좌우반구검증.csv',SIDE_QC)]:csvwrite(name,rows)
    jwrite(OUT/'13_미해결및검토필요사항.json',MISSING);jwrite(OUT/'14_보호파일_SHA256.json',PROTECTED)

def synthetic():
    a=np.array([0,1,1,2,2,2]);x=np.array([0,.1,.2,.3,.4,.1]);z=np.array([1,1,0,1,0,1],bool);k=a[z];c=np.bincount(k,minlength=3);s=np.bincount(k,weights=x[z],minlength=3);h=np.bincount(k,weights=x[z]>=TH,minlength=3);require(c[2]==2 and np.isclose(s[2],.4) and h[2]==1,'synthetic ROI failed');print('[PASS] synthetic ROI aggregation',flush=True)

def main():
    global STAGE,SUBJECT
    OUT.mkdir(exist_ok=False);print('[OUTPUT]',OUT,flush=True);summary=dict(technical_pass=False,decision='ERROR_STOPPED',anatomical_registration_verified=False)
    try:
        STAGE='FROZEN_SOURCE';
        for name,h in SOURCE_HASHES.items():protect(SRC/name,h)
        old=jread(SRC/'99_최종검증요약.json');plan=jread(SRC/'00_고정시간분석계획.json');ids=old['completed_subjects'];require(old['technical_pass'] is True and old['parity_passed']==54 and old['total_nifti']==306 and len(set(ids))==18 and ids==plan['holdout_ids'] and tuple(plan['scenario_times_min'])==TIMES and plan['threshold']==TH,'source protocol mismatch')
        for k in ('holdout_labels_accessed','outer_labels_accessed'):require(old[k]==0,'unexpected label access')
        for k in ('model_retrained','thresholds_tuned','holdout_reevaluated','outer_reevaluated'):require(old[k] is False,'unexpected source changes')
        # Explicitly protect locks and checkpoint by recorded SHA; do not load weights.
        for p,h in plan['protected_files'].items():
            if Path(p).name in ('best_model.pt','27_103_15_HOLDOUT_LABEL_ACCESS_LOCK.json','27_103_15_OUTER_LABEL_ACCESS_LOCK.json','03_경량모델_가중치.json'):protect(p,h)
        mf=pd.read_csv(SRC/'05_공간지도_SHA256.csv');require(len(mf)==306 and not mf.duplicated(['subject','name']).any() and mf.path.is_unique and set(mf.subject)==set(ids),'manifest mismatch')
        for s in ids:
            x=mf[mf.subject==s];require(set(x.name)==NAMES,'missing maps');
            for r in x.to_dict('records'):require(Path(r['path']).resolve()==(SRC/'maps'/s/(r['name']+'.nii.gz')).resolve(),'unexpected map path')
        meta={r['subject']:r for r in jread(SRC/'06_UI_환자별_메타데이터.json')};require(set(meta)==set(ids),'UI metadata mismatch')
        b=pd.read_csv(SRC/'03_시간별_공간위험요약.csv'); bs=pd.read_csv(SRC/'04_시간민감도_요약.csv');require(len(b)==432 and not b.duplicated(['subject','time_min','region']).any() and len(bs)==54 and not bs.duplicated(['subject','region']).any(),'summary row mismatch')
        baseline={(r['subject'],r['time_min'],r['region']):r for r in b.to_dict('records')};base_sens={(r['subject'],r['region']):r for r in bs.to_dict('records')};print('[PASS] frozen STEP16 source files and manifest',flush=True);synthetic()
        STAGE='ATLAS_DEFINITION'; sources,mca,bna_ok,art_ok=mapping();print('[ATLAS MAPPING]', 'MCA explicit' if mca else 'MCA unresolved: arterial numeric label analysis only',flush=True)
        STAGE='ROI_ANALYSIS'
        for i,s in enumerate(ids,1):
            SUBJECT=s;print(f'[ROI {i}/18] {s}',flush=True);process(s,mf[mf.subject==s].to_dict('records'),meta[s],plan,sources,baseline,base_sens);print('[COMPLETE]',s,flush=True)
        STAGE='FINAL_INTEGRITY';SUBJECT=None
        require(len(COMPLETED)==18 and len(PARITY)==432,'incomplete parity');require(len([p for p in PROTECTED if str(SRC/'maps') in p])==306,'map hash count mismatch')
        for p,h in PROTECTED.items():require(sha(p)==h,'protected file modified '+p)
        # A partial result is deliberately not a complete 5-ROI PASS. Keep all results.
        missing_named=[dict(subject=s,atlas=m['atlas'],roi=m['roi'],side=m['side']) for s in ids for m in MAPPING if not any(r['subject']==s and r['atlas']==m['atlas'] and r['roi']==m['roi'] and r['side']==m['side'] and r['roi_voxels']>0 for r in LABELS)]
        complete=not MISSING and not missing_named and mca is not None and bna_ok and art_ok and len(SIDE_QC)==90 and all(r['status']=='PASS_RELATIVE_RAS_X' for r in SIDE_QC)
        summary.update(technical_pass=bool(complete),analysis_completed=True,decision='PASS_EXPLORATORY_ROI_READY_FOR_MANUAL_QC' if complete else 'PARTIAL_ROI_RESULTS_REVIEW_ATLAS_OR_MCA_MAPPING',mca_mapping_resolved=mca is not None,bna_source_labelset_verified=bna_ok,arterial_source_md5_verified=art_ok,missing_named_rois=missing_named,manual_anatomical_qc_required=True,source_atlas_transform_lineage_verified=False)
    except Exception as e:
        summary.update(technical_pass=False,decision='ERROR_STOPPED_WITHOUT_LABEL_ACCESS',failure_stage=STAGE,failure_subject=SUBJECT,error_message=str(e),traceback=traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        try:persist()
        except Exception as e:summary.update(technical_pass=False,decision='ERROR_PERSISTING_OUTPUTS',persist_error=str(e));print(traceback.format_exc(),flush=True)
        summary.update(STEP=STEP,VERSION=VERSION,output=str(OUT),expected_subjects=18,completed_subjects=COMPLETED,roi_curve_rows=len(CURVES),roi_sensitivity_rows=len(SENS),atlas_qc_rows=len(QC),step16_parity_rows=len(PARITY),protected_files=len(PROTECTED),holdout_labels_accessed=0,outer_labels_accessed=0,model_retrained=False,thresholds_tuned=False,holdout_reevaluated=False,outer_reevaluated=False,causal_effect_verified=False,calibrated_probability_verified=False,runtime_minutes=(time.perf_counter()-START)/60)
        jwrite(OUT/'99_최종검증요약.json',summary);print('[TECHNICAL_PASS]',summary['technical_pass'],flush=True);print('[SUMMARY]',OUT/'99_최종검증요약.json',flush=True)
    return 0 if summary['technical_pass'] else 2
if __name__=='__main__':raise SystemExit(main())
