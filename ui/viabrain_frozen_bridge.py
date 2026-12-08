"""Read-only STEP18 bridge for the existing VIABRAIN workstation.
No training, inference, registration, target access, or GUI side effects.
"""
from pathlib import Path
from collections import OrderedDict
import hashlib, json
import numpy as np

TIMES=(60,90,120,180,240,300,360,420)
THRESHOLD=0.15
IMAGE_ROLES={'NCCT','CTA','LVO','CBF','CBV','MTT','Tmax','CBF_VALID','CBV_VALID','MTT_VALID','Tmax_VALID'}
MAP_ROLES={'brain_mask','ctp_observed_mask','ctp_unknown_mask','logit_at_train_mean','logit_slope_per_min','risk_at_observed_time','delta_score_180_minus_060','delta_score_420_minus_060','score_derivative_per_hour_at_120'}|{f'risk_t{t:03d}min' for t in TIMES}
ATLAS_ROLES={'ARTERIAL','BRAINNETOME'}
MANIFEST_SHA='f98e820a45a6bfde97c3d4057062faa2f0729e180ee25dbb2ba76a5326b6241c'
SUMMARY_SHA='d1a5dd48800c6223ce274ce29836b624c2c9904f248191376c0c520a87b745dc'
DEFAULT_SOURCE=Path(r'D:\Brain(Dataset)\Brain\ISLES24_outputs_v7\atlas_batch\20261105_231601\27_103_18_ui_integration_20261206_093811_798372')
DEFAULT_DATA=Path(r'D:\Brain(Dataset)\Brain')

def require(condition,message):
    if not bool(condition): raise RuntimeError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def inside(p,root):
    try: p.resolve().relative_to(root.resolve()); return True
    except ValueError: return False

def threshold_masks(brain,baseline,current):
    require(brain.shape==baseline.shape==current.shape,'Mask/score shape mismatch')
    b=np.asarray(brain,dtype=bool)
    for x in (baseline,current):
        require(np.isfinite(x[b]).all() and ((x[b]>=0)&(x[b]<=1)).all(),'Score outside [0,1] or nonfinite')
    initial=b&(baseline>=THRESHOLD)
    present=b&(current>=THRESHOLD)
    # No artificial growth; keep only actual current threshold crossings.
    retained=initial&present
    added=present&~initial
    lost=initial&~present
    return {'baseline':initial,'current':present,'retained':retained,'added':added,'lost':lost}

def voxel_to_world(indices,affine):
    a=np.asarray(affine,dtype=np.float64); v=np.asarray(indices,dtype=np.float64)
    require(a.shape==(4,4) and v.ndim==2 and v.shape[1]==3,'Invalid affine or voxel coordinates')
    return v@a[:3,:3].T+a[:3,3]

class FrozenResearchStore:
    def __init__(self,source=DEFAULT_SOURCE,data_root=DEFAULT_DATA,cache_limit=3):
        self.source=Path(source).resolve(); self.data_root=Path(data_root).resolve()
        self.cache_limit=max(0,int(cache_limit)); self._cache=OrderedDict(); self._checked={}
        require(sha(self.source/'00_UI_manifest.json')==MANIFEST_SHA,'STEP18 manifest hash mismatch')
        require(sha(self.source/'99_최종검증요약.json')==SUMMARY_SHA,'STEP18 summary hash mismatch')
        self.manifest=read_json(self.source/'00_UI_manifest.json'); self.summary=read_json(self.source/'99_최종검증요약.json')
        m=self.manifest; s=self.summary
        require(s['technical_pass'] is True and s['ready_for_exploratory_ui_only'] is True,'STEP18 not ready')
        require(m['schema_version']=='BrainNova-research-ui-v1' and m['fixed_model']=='TIME_HEAD' and m['threshold']==THRESHOLD and tuple(m['scenario_times_min'])==TIMES,'Frozen settings mismatch')
        for k in ('clinical_use_allowed','mca_mapping_resolved','anatomical_registration_verified','causal_effect_verified','calibrated_probability_verified'):
            require(m['limits'][k] is False and s[k] is False,'Missing safety limitation: '+k)
        self.patients={p['subject']:p for p in m['patients']}; require(len(m['patients'])==len(self.patients)==18,'Expected 18 unique subjects')
        self.metadata={}
        for sid,row in self.patients.items():
            p=(self.source/row['metadata_path']).resolve(); require(inside(p,self.source/'patients') and p.name==sid+'.json','Invalid metadata path')
            require(sha(p)==row['sha256'],'Patient JSON hash mismatch: '+sid)
            obj=read_json(p); meta=obj['metadata']
            require(meta['subject']==sid and tuple(meta['scenario_times_min'])==TIMES and meta['fixed_threshold']==THRESHOLD,'Patient settings mismatch: '+sid)
            require(meta['empty_lvo']==row['empty_lvo'] and meta['recorded_time_min']==row['recorded_time_min'] and obj['scenario_default_enabled']==row['scenario_default_enabled']==(not row['empty_lvo']),'Patient policy mismatch: '+sid)
            require(meta['brain_voxels']==meta['observed_voxels']+meta['unknown_voxels'],'Coverage partition mismatch: '+sid)
            require(set(obj['images'])==IMAGE_ROLES and set(obj['maps'])==MAP_ROLES and set(obj['atlases'])==ATLAS_ROLES,'Asset roles mismatch: '+sid)
            require(len(obj['global_curves'])==24 and len(obj['named_roi_curves'])==192 and len(obj['candidate_roi_curves'])==48,'Curve rows mismatch: '+sid)
            self.metadata[sid]=obj
        require([sid for sid,p in self.patients.items() if p['empty_lvo']]==['sub-stroke0100'],'Empty-LVO policy mismatch')

    def asset(self,sid,group,role):
        require(group in ('images','maps','atlases'),'Invalid group')
        obj=self.metadata[sid]; desc=obj[group][role]; path=Path(desc['path']).resolve()
        low=str(path).lower().replace('\\','/')
        require(inside(path,self.data_root) and sid in path.parts and path.name.endswith(('.nii','.nii.gz')),'Asset outside allowed subject/data root')
        require(not any(x in low for x in ('/ses-02/','/ses-2/','/ses-0002/','lesion-msk','infarct','_dwi','_adc')),'Forbidden follow-up/target path')
        require(desc['space']=='NCCT_NATIVE' and tuple(desc['shape'])==tuple(obj['metadata']['shape']),'Asset metadata grid mismatch')
        return path,desc

    def verify_asset(self,sid,group,role,force=False):
        import nibabel as nib
        p,d=self.asset(sid,group,role); st=p.stat(); stamp=(st.st_size,st.st_mtime_ns,d['sha256'])
        if force or self._checked.get(p)!=stamp:
            require(sha(p)==d['sha256'],'Asset SHA mismatch: '+str(p))
        img=nib.load(str(p)); meta=self.metadata[sid]['metadata']
        require(tuple(img.shape)==tuple(meta['shape']) and np.allclose(img.affine,np.asarray(meta['affine']),atol=1e-4,rtol=0),'Physical grid mismatch: '+str(p))
        require(abs(abs(np.linalg.det(img.affine[:3,:3]))/1000-meta['voxel_volume_mL'])<1e-8,'Voxel volume mismatch: '+str(p))
        self._checked[p]=stamp
        return img

    def array(self,sid,group,role):
        p,d=self.asset(sid,group,role); img=self.verify_asset(sid,group,role)
        k=(sid,group,role,self._checked[p]);
        if k in self._cache:
            self._cache.move_to_end(k);return self._cache[k]
        x=np.asarray(img.dataobj)
        if role in ('brain_mask','ctp_observed_mask','ctp_unknown_mask','LVO') or role.endswith('_VALID'):
            require(np.isin(x,[0,1]).all(),'Nonbinary input: '+role);x=x.astype(bool,copy=False)
        elif group=='maps' or group=='images': x=x.astype(np.float32,copy=False)
        x.setflags(write=False)
        if self.cache_limit:
            self._cache[k]=x
            while len(self._cache)>self.cache_limit:self._cache.popitem(last=False)
        return x

    def clear_cache(self): self._cache.clear()

    def frame(self,sid,time_min,domain='BRAIN'):
        obj=self.metadata[sid]; meta=obj['metadata']
        require(obj['scenario_default_enabled'] is True,'Empty LVO: risk scenario display blocked; image review only')
        require(domain in ('BRAIN','CTP_OBSERVED','CTP_UNKNOWN'),'Invalid domain')
        require(time_min=='recorded' or (not isinstance(time_min,bool) and time_min in TIMES),'Only frozen eight times or recorded time permitted')
        brain=self.array(sid,'maps','brain_mask'); observed=self.array(sid,'maps','ctp_observed_mask');unknown=self.array(sid,'maps','ctp_unknown_mask')
        require(not np.any(observed&unknown) and np.array_equal(brain,observed|unknown),'Observed/unknown masks do not partition brain')
        require((int(brain.sum()),int(observed.sum()),int(unknown.sum()))==(meta['brain_voxels'],meta['observed_voxels'],meta['unknown_voxels']),'Mask counts mismatch')
        active={'BRAIN':brain,'CTP_OBSERVED':observed,'CTP_UNKNOWN':unknown}[domain]
        base=self.array(sid,'maps','risk_t060min'); role='risk_at_observed_time' if time_min=='recorded' else f'risk_t{int(time_min):03d}min'
        current=base if role=='risk_t060min' else self.array(sid,'maps',role)
        masks=threshold_masks(active,base,current); voxel=float(meta['voxel_volume_mL']);counts={k:int(v.sum()) for k,v in masks.items()}
        t=float(meta['recorded_time_min']) if time_min=='recorded' else int(time_min)
        if time_min!='recorded':
            rows=[r for r in obj['global_curves'] if r['region']==domain and r['time_min']==t];require(len(rows)==1,'Frozen time row missing')
            require(counts['current']==rows[0]['above_fixed_threshold_voxels'],'Threshold count parity mismatch')
            require(abs(counts['current']*voxel-rows[0]['above_fixed_threshold_volume_mL'])<1e-6,'Threshold volume parity mismatch')
        return {'subject':sid,'time_min':t,'time_mode':'RECORDED' if time_min=='recorded' else 'FIXED_SCENARIO','domain':domain,'brain':brain,'observed':observed,'unknown':unknown,'score':current,'masks':masks,'counts':counts,'volumes_mL':{k:v*voxel for k,v in counts.items()},'affine':np.asarray(meta['affine'],dtype=np.float64),'warnings':list(obj['warnings']),'outside_holdout_observed_time_range':not(self.manifest['holdout_recorded_time_range_min'][0]<=t<=self.manifest['holdout_recorded_time_range_min'][1])}

    def curves(self,sid,domain='CTP_OBSERVED'):
        require(domain in ('BRAIN','CTP_OBSERVED','CTP_UNKNOWN'),'Invalid domain')
        obj=self.metadata[sid]
        require(obj['scenario_default_enabled'] is True,'Empty LVO: curves blocked')
        return {k:[dict(r) for r in obj[k] if r['region']==domain] for k in ('global_curves','global_sensitivity','named_roi_curves','named_roi_sensitivity','candidate_roi_curves','candidate_roi_sensitivity')}
