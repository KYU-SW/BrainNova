
# -*- coding: utf-8 -*-
STEP = '27-103-15A'
VERSION = '27-103-15A-holdout18-upstream-reconstruction-v5'
print(STEP, flush=True)
print(VERSION, flush=True)

from pathlib import Path
from datetime import datetime
import os, re, json, hashlib, traceback, shutil, gc, time
import numpy as np
import pandas as pd
import nibabel as nib

T0 = time.perf_counter()
DATA = Path(r'D:\Brain(Dataset)\Brain')
BASE = DATA / 'ISLES24_outputs_v7' / 'atlas_batch' / '20261105_231601'
SPLIT = BASE / '27_25_exploratory_baseline_20261115_042915_671523' / '27_25_patient_split.csv'
FOLDS = BASE / '27_25_exploratory_baseline_20261115_042915_671523' / '27_25_development_folds.csv'
ORIGINAL90C = BASE / '27_90C_hdctbet_perfusion_reconstruction_20261201_211329_306776'
ORIGINAL_PERF = ORIGINAL90C / 'perfusion_candidates'
SOURCE90B = BASE / '27_90B_1_brain_domain_reconstruction_full_20261201_154050_295369'
SOURCE89B = BASE / '27_89B_4D_CTP_coverage_audit_20261129_212440_978559'
OPTIONAL_MANIFEST = BASE / '27_103_15A_holdout_upstream_manifest.csv'
OUT = BASE / ('27_103_15A_v5_holdout_perfusion_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
MAPS = ('CBF','CBV','MTT','Tmax')
ROLES = ('HDCTBET','GEOMETRY','DYNAMIC','INTERSECTION')
LEVEL = 0.15
SPECIAL_VALUE = 65504.0
MIN_REFERENCE_VOXELS = 1000
DIRECTION = {'CBF':'LOW','CBV':'LOW','MTT':'HIGH','Tmax':'HIGH'}
EXPECTED_FILES = ('brain_domain_hdctbet','ctp_geometry_within_brain','ctp_dynamic_within_brain',
                  'ctp_intersection_within_brain','perfusion_unknown','outside_observation_candidate',
                  'invalid_inside_observation','CBF_valid_PRIMARY','CBV_valid_PRIMARY',
                  'MTT_valid_PRIMARY','Tmax_valid_PRIMARY','CBF_relative_abnormal_PRIMARY',
                  'CBV_relative_abnormal_PRIMARY','MTT_relative_abnormal_PRIMARY',
                  'Tmax_relative_abnormal_PRIMARY','valid_map_count_PRIMARY',
                  'abnormal_map_count_PRIMARY','relative_abnormality_score_PRIMARY')
FORBIDDEN = ('ses-02','ses-2/','ses-2\\','ses-0002','lesion','infarct','dwi','adc')


def require(ok, msg):
    if not bool(ok): raise RuntimeError(str(msg))

def normalize_subject(v):
    s=str(v).strip(); m=re.fullmatch(r'(?:sub-)?stroke(\d+)',s)
    return 'sub-stroke'+m.group(1).zfill(4) if m else s

def norm_csv(p):
    d=pd.read_csv(p,encoding='utf-8-sig'); d.columns=[str(c).strip().lstrip('\ufeff') for c in d.columns]
    return d

def sha256(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def json_safe(x):
    if isinstance(x,dict):return {str(k):json_safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,set)):return [json_safe(v) for v in x]
    if isinstance(x,Path):return str(x)
    if isinstance(x,np.generic):return json_safe(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def write_json(data,path):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(json_safe(data),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)

def write_csv(rows,path):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False,encoding='utf-8-sig'); os.replace(tmp,path)

def is_child(p,root):
    try: Path(p).resolve().relative_to(Path(root).resolve()); return True
    except ValueError:return False


def enforce_image_path(s,role,p):
    p=Path(p).resolve(); q=str(p).lower()
    require(p.is_file(),f'{s} {role} missing image: {p}')
    require(p.name.lower().endswith(('.nii.gz','.nii')),f'not NIfTI: {p}')
    require(s in p.parts,f'wrong subject in path: {p}')
    require(not any(t in q for t in FORBIDDEN),f'forbidden phase/label image: {p}')
    if role=='HDCTBET':
        require(is_child(p,BASE),f'HDCTBET must originate from checked BASE: {p}')
    if role in ('GEOMETRY','DYNAMIC','INTERSECTION'):
        require(is_child(p,BASE),f'coverage masks must originate from checked BASE: {p}')
    if role=='NCCT':
        require(p==(DATA/'train'/'raw_data'/s/'ses-01'/f'{s}_ses-01_ncct.nii.gz').resolve(),f'NCCT path mismatch: {p}')
    if role in MAPS:
        require(p==(DATA/'train'/'derivatives'/s/'ses-01'/'perfusion-maps'/f'{s}_ses-01_space-ncct_{role.lower()}.nii.gz').resolve(),f'perfusion path mismatch: {p}')
    return p


def load_nii(s,role,p,reference=None,binary=False):
    p=enforce_image_path(s,role,p)
    before=sha256(p)
    im=nib.load(str(p))
    require(len(im.shape)==3 and np.isfinite(im.affine).all(),f'{s} {role}: invalid NIfTI header')
    require(im.header.get_xyzt_units()[0]=='mm',f'{s} {role}: non-mm voxel units')
    if reference is not None:
        require(im.shape==reference.shape and np.allclose(im.affine,reference.affine,atol=1e-4,rtol=0),f'{s} {role}: NCCT grid mismatch')
    arr=im.get_fdata(dtype=np.float32,caching='unchanged')
    if binary:
        require(np.isfinite(arr).all() and np.isin(arr,[0,1]).all(),f'{s} {role}: mask not binary')
        arr=arr>0
    require(before==sha256(p),f'{s} {role}: input modified during read')
    return im,arr,before


def score_from_counts(valid_count,abnormal_count):
    # Exact 27-90C policy: missing denominator stays NaN; never treat unknown as zero.
    require(valid_count.shape==abnormal_count.shape and not (abnormal_count>valid_count).any(),'invalid map counts')
    score=np.full(valid_count.shape,np.nan,dtype=np.float32)
    np.divide(abnormal_count,valid_count,out=score,where=valid_count>0)
    require(not np.isfinite(score[valid_count==0]).any(),'Unknown score not NaN')
    require(np.isfinite(score[valid_count>0]).all(),'evaluable score not finite')
    require(((score[valid_count>0]>=0)&(score[valid_count>0]<=1)).all(),'score range')
    return score


def relative_abnormality(arr,valid,k,fraction=LEVEL):
    abnormal=np.zeros(arr.shape,dtype=bool)
    if int(valid.sum())<MIN_REFERENCE_VOXELS: return abnormal,None,'INSUFFICIENT_REFERENCE'
    values=arr[valid]; lo,hi=np.percentile(values,[1,99])
    if not np.isfinite([lo,hi]).all():return abnormal,None,'INVALID_REFERENCE'
    if hi<=lo:return abnormal,None,'CONSTANT_REFERENCE'
    q=fraction*100 if DIRECTION[k]=='LOW' else (1-fraction)*100
    threshold=float(np.percentile(values,q))
    if DIRECTION[k]=='LOW':abnormal=valid & (arr<threshold)
    else: abnormal=valid & (arr>threshold)
    require(not (abnormal&~valid).any(),'abnormal region outside valid')
    return abnormal,threshold,'EVALUABLE'


def make_candidates(brain,geometry,dynamic,recorded_intersection,perfusion):
    require(np.array_equal(geometry & dynamic,recorded_intersection),'27-90C intersection parity mismatch')
    require(bool(brain.any()),'empty brain mask')
    domain=brain & recorded_intersection
    require(bool(domain.any()),'empty intersection in brain')
    vc=np.zeros(brain.shape,np.uint8); ac=np.zeros(brain.shape,np.uint8)
    masks={}; stats=[]
    for k in MAPS:
        arr=perfusion[k]
        valid=domain & np.isfinite(arr) & (arr!=SPECIAL_VALUE) & (arr!=-SPECIAL_VALUE)
        ab,threshold,status=relative_abnormality(arr,valid,k)
        effective=valid if status=='EVALUABLE' else np.zeros(brain.shape,dtype=bool)
        vc+=effective.astype(np.uint8); ac+=ab.astype(np.uint8)
        masks[k+'_valid_PRIMARY']=effective
        masks[k+'_relative_abnormal_PRIMARY']=ab
        stats.append(dict(map=k,valid_voxels=int(effective.sum()),abnormal_voxels=int(ab.sum()),threshold=threshold,status=status))
    score=score_from_counts(vc,ac)
    evaluable=vc>0
    unknown=brain&~evaluable
    outside=brain&~domain
    invalid_inside=domain&~evaluable
    require(np.array_equal(unknown,outside|invalid_inside),'Unknown identity mismatch')
    require(not np.isfinite(score[unknown]).any(),'finite values in unknown region')
    masks.update({'brain_domain_hdctbet':brain,'ctp_geometry_within_brain':brain&geometry,
                  'ctp_dynamic_within_brain':brain&dynamic,'ctp_intersection_within_brain':domain,
                  'perfusion_unknown':unknown,'outside_observation_candidate':outside,
                  'invalid_inside_observation':invalid_inside,'valid_map_count_PRIMARY':vc,
                  'abnormal_map_count_PRIMARY':ac,'relative_abnormality_score_PRIMARY':score})
    require(set(masks)==set(EXPECTED_FILES),'reconstruction output schema mismatch')
    return masks,stats


def save_verified(out_folder,name,arr,ref):
    p=out_folder/(name+'.nii.gz')
    require(not p.exists(),'refuse overwrite: '+str(p))
    dtype=np.float32 if name=='relative_abnormality_score_PRIMARY' else np.uint8
    a=np.asarray(arr,dtype=dtype)
    header=ref.header.copy(); header.set_data_dtype(dtype); header.set_slope_inter(1.0,0.0)
    im=nib.Nifti1Image(a,ref.affine,header=header)
    im.set_qform(ref.affine,code=1); im.set_sform(ref.affine,code=1)
    nib.save(im,str(p)); got=nib.load(str(p))
    require(got.shape==ref.shape and np.allclose(got.affine,ref.affine,atol=1e-4,rtol=0),'saved geometry mismatch')
    require(np.array_equal(a,np.asarray(got.dataobj),equal_nan=True),'saved value mismatch')
    return p,sha256(p)


def synthetic_test():
    a=np.array([np.nan,np.inf,-np.inf,65504,-65504,-10,0,10],np.float32)
    dom=np.ones(a.shape,bool)
    v=dom&np.isfinite(a)&(a!=65504)&(a!=-65504)
    require(int(v.sum())==3,'validity policy differs from 90C')
    vc=np.array([0,1,2,4,0],np.uint8);ac=np.array([0,0,1,4,0],np.uint8)
    require(np.array_equal(score_from_counts(vc,ac),np.array([np.nan,0,.5,1,np.nan],np.float32),equal_nan=True),'score synthetic mismatch')
    t=np.ones((20,20,20),np.float32); valid=np.ones(t.shape,bool)
    x,thr,status=relative_abnormality(t,valid,'CBF')
    require(status=='CONSTANT_REFERENCE' and not x.any(),'constant map safety mismatch')
    return True


def original_train_parity():
    # Train-46-only image parity. NO OUTER / HOLDOUT predictions or labels are loaded.
    s='sub-stroke0001'; src=ORIGINAL_PERF/s
    require(src.is_dir(),'Original 27-90C train parity source missing: '+str(src))
    ncct=DATA/'train'/'raw_data'/s/'ses-01'/f'{s}_ses-01_ncct.nii.gz'
    ref,_,_=load_nii(s,'NCCT',ncct)
    brain=read_90c_binary(s,src,'brain_domain_hdctbet',ref)
    geom=read_90c_binary(s,src,'ctp_geometry_within_brain',ref)
    dynamic=read_90c_binary(s,src,'ctp_dynamic_within_brain',ref)
    inter=read_90c_binary(s,src,'ctp_intersection_within_brain',ref)
    perf={}
    for k in MAPS:
        p=DATA/'train'/'derivatives'/s/'ses-01'/'perfusion-maps'/f'{s}_ses-01_space-ncct_{k.lower()}.nii.gz'
        _,perf[k],_=load_nii(s,k,p,ref)
    expected,stats=make_candidates(brain,geom,dynamic,inter,perf)
    for name in EXPECTED_FILES:
        p=src/(name+'.nii.gz'); require(p.is_file(),f'27-90C reference missing: {p}')
        got=np.asarray(nib.load(str(p)).dataobj)
        require(np.array_equal(np.asarray(expected[name]),got,equal_nan=True),f'27-90C original parity FAILED: {name}')
    return dict(subject=s,matched_files=len(EXPECTED_FILES),matched=True,map_stats=stats)


def read_90c_binary(s,src,name,ref):
    p=src/(name+'.nii.gz')
    require(p.is_file(),'90C parity input missing '+str(p))
    im=nib.load(str(p));require(im.shape==ref.shape and np.allclose(im.affine,ref.affine,atol=1e-4,rtol=0),'90C parity grid mismatch')
    a=np.asarray(im.dataobj)
    require(np.isin(a,[0,1]).all(),'90C parity mask not binary')
    return a.astype(bool)


def collect_upstream(holdout):
    # Read only explicit 27-90B / 27-89B provenance manifests. 27-90C developed 71 only.
    table={s:{role:[] for role in ROLES} for s in holdout}
    manifests=[]
    def add(s,role,p,manifest,expected_sha=None):
        if s in table and role in ROLES and isinstance(p,str) and p.strip():
            # Automatic records must point inside the folder that emitted the manifest.
            # Manual records are SHA256-approved separately; never silently repurpose a path.
            if Path(manifest)!=OPTIONAL_MANIFEST:
                require(is_child(Path(p),Path(manifest).parent),f'{s} {role}: upstream provenance folder mismatch {p}')
            table[s][role].append(dict(path=p,manifest=str(manifest),expected_sha=str(expected_sha).strip().lower() if expected_sha is not None and pd.notna(expected_sha) else None))
    for folder in sorted(BASE.glob('27_90B*')):
        p=folder/'10_신규마스크_저장경로.csv'
        if not p.is_file():continue
        d=norm_csv(p); require({'환자','신규마스크경로'}.issubset(d),'90B manifest schema changed')
        for _,r in d.iterrows():add(normalize_subject(r['환자']),'HDCTBET',str(r['신규마스크경로']),p,r.get('신규마스크SHA256'))
        manifests.append(dict(path=str(p),sha256=sha256(p)))
    for folder in sorted(BASE.glob('27_89B*')):
        p=folder/'09_후보마스크_저장경로.csv'
        if not p.is_file():continue
        d=norm_csv(p);require({'환자','후보마스크','경로'}.issubset(d),'89B manifest schema changed')
        roles={'geometry_candidate':'GEOMETRY','dynamic_candidate':'DYNAMIC','geometry_dynamic_intersection':'INTERSECTION'}
        for _,r in d.iterrows():
            role=roles.get(str(r['후보마스크']))
            if role:add(normalize_subject(r['환자']),role,str(r['경로']),p)
        manifests.append(dict(path=str(p),sha256=sha256(p)))
    if OPTIONAL_MANIFEST.is_file():
        d=norm_csv(OPTIONAL_MANIFEST)
        require({'subject','role','path','sha256'}.issubset(d),'manual manifest must have subject,role,path,sha256')
        for _,r in d.iterrows():
            s=normalize_subject(r['subject']);role=str(r['role']).strip()
            require(s in holdout and role in ROLES,f'manual manifest forbidden subject/role: {s} {role}')
            require(re.fullmatch('[0-9a-fA-F]{64}',str(r['sha256']).strip()) is not None,'manual manifest SHA256 must be explicit')
            add(s,role,str(r['path']),OPTIONAL_MANIFEST,r['sha256'])
        manifests.append(dict(path=str(OPTIONAL_MANIFEST),sha256=sha256(OPTIONAL_MANIFEST)))
    return table,manifests


def resolve_inputs(holdout,table):
    missing=[]; rejected=[]; manifest={}; records=[]
    for s in sorted(holdout):
        m={}
        raw=DATA/'train'/'raw_data'/s/'ses-01'/f'{s}_ses-01_ncct.nii.gz'
        images={'NCCT':raw}
        for k in MAPS:
            images[k]=DATA/'train'/'derivatives'/s/'ses-01'/'perfusion-maps'/f'{s}_ses-01_space-ncct_{k.lower()}.nii.gz'
        for role,p in images.items():
            if not p.is_file():missing.append(dict(subject=s,role=role,reason='RAW_IMAGE_MISSING',path=str(p)))
            else:m[role]=dict(path=str(p),manifest='ACUTE_ORIGINAL_NIFTI',expected_sha=None)
        for role in ROLES:
            found={str(Path(x['path']).resolve()):x for x in table[s][role]}
            if not found:
                missing.append(dict(subject=s,role=role,reason='UPSTREAM_MANIFEST_ENTRY_MISSING',path=None))
            elif len(found)>1:
                rejected.append(dict(subject=s,role=role,reason='AMBIGUOUS_UPSTREAM_SOURCE',candidates=list(found)))
            else:
                item=next(iter(found.values()));p=Path(item['path'])
                if not p.is_file():missing.append(dict(subject=s,role=role,reason='UPSTREAM_FILE_MISSING',path=str(p)))
                else:m[role]=item
        manifest[s]=m
        for role,desc in m.items():records.append(dict(subject=s,role=role,**desc))
    return manifest,missing,rejected,records


def process_one(s,sources):
    # All inputs have been confirmed present for the entire holdout before any writes.
    paths={role:enforce_image_path(s,role,desc['path']) for role,desc in sources.items()}
    ref,ct,ctsha=load_nii(s,'NCCT',paths['NCCT'])
    require(np.isfinite(ct).all(),f'{s}: NCCT nonfinite')
    mask_data={};hashes={'NCCT':ctsha}
    for role in ROLES:
        _,mask,hashval=load_nii(s,role,paths[role],ref,binary=True)
        want=sources[role].get('expected_sha')
        if want:require(hashval==want,f'{s} {role}: source SHA mismatch')
        mask_data[role]=mask;hashes[role]=hashval
    perf={}
    for k in MAPS:
        _,arr,h=load_nii(s,k,paths[k],ref)
        perf[k]=arr;hashes[k]=h
    masks,stats=make_candidates(mask_data['HDCTBET'],mask_data['GEOMETRY'],
                               mask_data['DYNAMIC'],mask_data['INTERSECTION'],perf)
    root=OUT/'perfusion_candidates'
    stage=root/('.partial_'+s); dest=root/s
    require(not stage.exists() and not dest.exists(),'refuse to overwrite existing reconstruction')
    stage.mkdir(parents=True,exist_ok=False)
    items=[]
    try:
        for name in EXPECTED_FILES:
            p,h=save_verified(stage,name,masks[name],ref)
            items.append(dict(subject=s,name=name,path=str(dest/(name+'.nii.gz')),sha256=h))
        os.rename(stage,dest)
    except Exception:
        if stage.exists():shutil.rmtree(stage)
        raise
    voxel_ml=abs(float(np.linalg.det(ref.affine[:3,:3])))/1000.0
    return dict(subject=s,brain_voxels=int(mask_data['HDCTBET'].sum()),
                domain_voxels=int(masks['ctp_intersection_within_brain'].sum()),
                unknown_voxels=int(masks['perfusion_unknown'].sum()),
                voxel_volume_mL=voxel_ml,source_sha256=hashes,map_stats=stats),items



import subprocess, tempfile, gzip
from contextlib import contextmanager
from math import prod
from scipy import ndimage
AFFINE_ATOL=1e-4
변화량기준=[0.0,0.1,1.0,5.0,10.0]
작업폴더=Path(r"C:\Users\konyang\Documents\ChatGPT\3-2 융합설계 (Brain)")
신규파이썬=작업폴더/'.venv_brain_27_90B_hdctbet'/'Scripts'/'python.exe'
가중치폴더=신규파이썬.parent.parent/'weights'
모델환경={'CUDA_VISIBLE_DEVICES':'-1','TORCH_FORCE_WEIGHTS_ONLY_LOAD':'0','TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD':'1','MPLBACKEND':'Agg'}
저장폴더=OUT
입력폴더=OUT/'hdctbet_input'
모델출력폴더=OUT/'hdctbet_raw'
로그폴더=OUT/'hdctbet_logs'
마스크폴더=OUT/'upstream_hdctbet'
임시폴더=OUT/'temporary'

호환실행코드='\nfrom pathlib import Path\nimport inspect\nimport os\nimport sys\n\nimport torch\nfrom HD_CTBET import paths\n\ncache = Path(sys.argv[1])\npaths.folder_with_parameter_files = str(cache)\n\nfrom HD_CTBET import data_loading, run\n\nsource = inspect.getsource(data_loading.save_segmentation_nifti)\nold = "np.array(seg_old_size) != "\nif source.count(old) != 1:\n    raise RuntimeError("고정 HD-CTBET의 NIfTI 저장 코드가 예상과 다릅니다.")\nsource = source.replace(old, "np.array(seg_old_size.shape) != ", 1)\nexec(compile(source, data_loading.__file__, "exec"), vars(data_loading))\nrun.save_segmentation_nifti = data_loading.save_segmentation_nifti\n\ndef 순차전처리(trainer, inputs, outputs, num_processes):\n    for files, destination in zip(inputs, outputs):\n        data, _, properties = trainer.preprocess_patient(files)\n        yield destination, (data, properties)\n\nrun.preprocess_multithreaded = 순차전처리\nif torch.cuda.is_available():\n    raise RuntimeError("파일럿 CPU 설정을 확인하세요.")\n\nif sys.argv[2] == "--check":\n    import medpy.metric\n    from importlib.metadata import distribution\n\n    info = distribution("HD_CTBET").read_text("direct_url.json")\n    if not info or sys.argv[3] not in info:\n        raise RuntimeError("고정한 HD-CTBET 커밋을 확인할 수 없습니다.")\n    print("HD-CTBET, nnU-Net, PyTorch CPU 불러오기 확인")\nelse:\n    torch.set_num_threads(min(8, os.cpu_count() or 1))\n    입력경로, 출력경로 = [os.path.abspath(p) for p in sys.argv[2:4]]\n    # SimpleITK의 Windows 입출력에는 결과 폴더 기준 상대 경로를 전달합니다.\n    공통폴더 = os.path.commonpath([입력경로, 출력경로])\n    os.chdir(공통폴더)\n    run.run_hd_ctbet(\n        [os.path.relpath(입력경로)], [os.path.relpath(출력경로)],\n        mode="fast", device="cpu", postprocess=False,\n        do_tta=False, keep_mask=True, mixed_precision=False,\n    )\n'
모델명령=[신규파이썬,"-X","utf8","-u","-c",호환실행코드,가중치폴더]
def 유한숫자(값):

    값 = float(값)

    return 값 if np.isfinite(값) else None

def Affine검증(영상):

    affine = 영상.affine

    if not np.isfinite(affine).all():

        raise ValueError("Affine 비유한값 존재")

    if abs(np.linalg.det(affine[:3, :3])) < 1e-8:

        raise ValueError("Affine 역행렬 계산 불가")

def 동일격자(영상1, 영상2):

    return (
        영상1.shape[:3] == 영상2.shape[:3]
        and np.allclose(
            영상1.affine,
            영상2.affine,
            atol=AFFINE_ATOL,
            rtol=0
        )
    )

@contextmanager
def 임시NIfTI영상(경로):

    # nii.gz 파일을 시간 프레임마다 반복 압축 해제하지 않도록
    # 환자별 임시 nii 파일을 생성한 후 메모리 매핑을 사용합니다.
    # 원본 파일은 수정하지 않습니다.

    경로 = Path(경로)

    if not 경로.name.lower().endswith(".nii.gz"):

        영상 = nib.load(
            str(경로),
            mmap="r",
            keep_file_open=False
        )

        yield 영상
        return

    with tempfile.TemporaryDirectory(
        dir=임시폴더
    ) as temp:

        임시경로 = Path(temp) / 경로.name[:-3]

        # 실제 비압축 복셀 배열 크기와 파일 오프셋을 헤더에서 구합니다.
        헤더영상 = nib.load(str(경로), keep_file_open=False)
        배열바이트 = prod(헤더영상.shape) * 헤더영상.get_data_dtype().itemsize
        시작바이트 = int(getattr(헤더영상.dataobj, "offset", 0))
        필요용량 = 배열바이트 + 시작바이트 + 64 * 1024**2

        여유용량 = shutil.disk_usage(
            임시폴더
        ).free

        if 여유용량 < 필요용량:

            raise RuntimeError(
                f"임시 압축 해제용 디스크 공간 부족 | "
                f"필요 {필요용량 / 1024**3:.2f} GiB, 여유 {여유용량 / 1024**3:.2f} GiB"
            )

        with gzip.open(경로, "rb") as src:

            with 임시경로.open("wb") as dst:

                shutil.copyfileobj(
                    src,
                    dst,
                    length=16 * 1024 * 1024
                )

        영상 = nib.load(
            str(임시경로),
            mmap="r",
            keep_file_open=False
        )

        try:

            yield 영상

        finally:

            영상.uncache()
            del 영상

def CTP헤더검사(환자, 역할, 영상):

    if len(영상.shape) != 4:

        raise ValueError(
            f"4D CTP 영상이 아닙니다: {영상.shape}"
        )

    if 영상.shape[3] < 2:

        raise ValueError("시간 프레임 2개 미만")

    Affine검증(영상)

    qform, qcode = 영상.get_qform(coded=True)
    sform, scode = 영상.get_sform(coded=True)

    q_s일치 = None

    if qcode > 0 and scode > 0:

        q_s일치 = bool(
            np.allclose(
                qform,
                sform,
                atol=1e-3,
                rtol=0
            )
        )

    zooms = 영상.header.get_zooms()

    return {
        "환자": 환자,
        "영상역할": 역할,
        "shape": str(영상.shape),
        "시간프레임수": int(영상.shape[3]),
        "저장자료형": str(
            영상.get_data_dtype()
        ),
        "orientation": "".join(
            nib.aff2axcodes(영상.affine)
        ),
        "공간단위": 영상.header.get_xyzt_units()[0],
        "시간단위": 영상.header.get_xyzt_units()[1],
        "공간spacing": str(
            [float(x) for x in zooms[:3]]
        ),
        "시간spacing_헤더값": 유한숫자(zooms[3]),
        "qform_code": int(qcode),
        "sform_code": int(scode),
        "qform_sform_일치": q_s일치,
        "affine": json.dumps(
            영상.affine.tolist()
        ),
    }

def 시간축신호분석(환자, 역할, 영상):

    shape = 영상.shape[:3]

    프레임수 = 영상.shape[3]

    # 4D 배열 전체를 불러오지 않습니다.
    # 3D 누적 배열만 유지합니다.

    유한프레임수 = np.zeros(
        shape,
        dtype=np.uint32
    )

    비영프레임수 = np.zeros(
        shape,
        dtype=np.uint32
    )

    최소값 = np.full(
        shape,
        np.inf,
        dtype=np.float32
    )

    최대값 = np.full(
        shape,
        -np.inf,
        dtype=np.float32
    )

    프레임통계 = []

    for t in range(프레임수):

        프레임 = np.asarray(
            영상.dataobj[..., t],
            dtype=np.float32
        )

        유한 = np.isfinite(프레임)

        비영 = 유한 & (프레임 != 0)

        유한프레임수 += 유한

        비영프레임수 += 비영

        np.minimum(
            최소값,
            프레임,
            out=최소값,
            where=유한
        )

        np.maximum(
            최대값,
            프레임,
            out=최대값,
            where=유한
        )

        값 = 프레임[유한]

        프레임통계.append({
            "환자": 환자,
            "영상역할": 역할,
            "프레임번호": t,
            "전체voxel수": int(프레임.size),
            "유한voxel수": int(유한.sum()),
            "비영voxel수": int(비영.sum()),
            "NaN수": int(
                np.isnan(프레임).sum()
            ),
            "Inf수": int(
                np.isinf(프레임).sum()
            ),
            "최소": (
                float(값.min())
                if 값.size else None
            ),
            "최대": (
                float(값.max())
                if 값.size else None
            ),
            "평균": (
                float(np.mean(
                    값,
                    dtype=np.float64
                ))
                if 값.size else None
            ),
        })

        del 프레임, 유한, 비영, 값

        if (
            (t + 1) % 10 == 0
            or t + 1 == 프레임수
        ):

            print(
                f"    {역할}: "
                f"{t + 1}/{프레임수} frames",
                flush=True
            )

    전체유한 = 유한프레임수 == 프레임수

    일부유한 = 유한프레임수 > 0

    전체0 = 전체유한 & (
        비영프레임수 == 0
    )

    비영존재 = 비영프레임수 > 0

    변화량 = np.full(
        shape,
        np.nan,
        dtype=np.float32
    )

    with np.errstate(
        invalid="ignore",
        over="ignore"
    ):

        np.subtract(
            최대값,
            최소값,
            out=변화량,
            where=일부유한
        )

    변화량유한 = np.isfinite(변화량)

    일정값 = (
        전체유한 &
        변화량유한 &
        (변화량 == 0)
    )

    변화신호 = (
        전체유한 &
        변화량유한 &
        (변화량 > 0)
    )

    통계 = {
        "환자": 환자,
        "영상역할": 역할,
        "시간프레임수": int(프레임수),
        "전체voxel수": int(전체유한.size),
        "전체유한voxel수": int(
            전체유한.sum()
        ),
        "일부유한voxel수": int(
            일부유한.sum()
        ),
        "전체0voxel수": int(
            전체0.sum()
        ),
        "비영존재voxel수": int(
            비영존재.sum()
        ),
        "일정값voxel수": int(
            일정값.sum()
        ),
        "시간변화voxel수": int(
            변화신호.sum()
        ),
    }

    for 기준 in 변화량기준:

        마스크 = (
            전체유한 &
            변화량유한 &
            (변화량 > 기준)
        )

        통계[
            f"변화량_{기준:g}_초과voxel수"
        ] = int(마스크.sum())

    결과 = {
        "전체유한": 전체유한,
        "전체0": 전체0,
        "비영존재": 비영존재,
        "일정값": 일정값,
        "시간변화": 변화신호,
        "시간변화량": 변화량,
    }

    return 결과, 통계, 프레임통계

def 헤더기반촬영격자투영(
    원본shape,
    원본affine,
    정합shape,
    정합affine
):

    # 원본 영상과 정합 영상이 같은 물리적 좌표계를 사용한다는
    # 가정 하에서 원본 영상 격자의 공간적 범위를 투영합니다.
    #
    # 실제 NiftyReg 정합 변환 기록이 없기 때문에
    # 이 마스크는 확정된 촬영 범위가 아닌 기하학적 후보입니다.

    변환 = (
        np.linalg.inv(원본affine)
        @ 정합affine
    )

    원본격자 = np.ones(
        원본shape,
        dtype=np.uint8
    )

    투영 = ndimage.affine_transform(
        원본격자,
        matrix=변환[:3, :3],
        offset=변환[:3, 3],
        output_shape=정합shape,
        order=0,
        mode="grid-constant",
        cval=0,
        prefilter=False,
        output=np.uint8
    )

    return 투영 > 0, 변환

def 촬영범위후보생성(
    헤더투영,
    정합신호
):

    전체유한 = 정합신호["전체유한"]

    비영존재 = 정합신호["비영존재"]

    변화량 = 정합신호["시간변화량"]

    유한변화량 = np.isfinite(변화량)

    후보 = {
        # 헤더 기반 공간적 촬영 격자 후보
        "geometry_candidate": 헤더투영,

        # 전체 프레임이 유한하며 0이 아닌 값이 존재
        "nonzero_candidate": (
            전체유한 & 비영존재
        ),

        # 시간축에서 수치적 변화가 존재
        "dynamic_candidate": (
            전체유한 &
            유한변화량 &
            (변화량 > 0)
        ),
    }

    for 기준 in 변화량기준[1:]:

        후보[f"dynamic_gt_{기준:g}"] = (
            전체유한 &
            유한변화량 &
            (변화량 > 기준)
        )

    # 서로 독립적인 두 가지 후보의 교집합
    # 실제 촬영 범위 또는 정상 조직의 정의가 아닙니다.

    후보["geometry_dynamic_intersection"] = (
        헤더투영 &
        후보["dynamic_candidate"]
    )

    후보["geometry_nonzero_intersection"] = (
        헤더투영 &
        후보["nonzero_candidate"]
    )

    return 후보
def CSV저장(자료, 파일명):

    DF = (
        자료
        if isinstance(자료, pd.DataFrame)
        else pd.DataFrame(자료)
    )

    DF.to_csv(
        저장폴더 / 파일명,
        index=False,
        encoding="utf-8-sig"
    )

def 실행명령(args, 로그파일, 추가환경=None):

    args = [
        str(x)
        for x in args
    ]

    표시명령 = args.copy()
    if "-c" in 표시명령:
        표시명령[표시명령.index("-c") + 1] = "<HD-CTBET 검증·실행 코드>"
    print("\n실행 명령:", subprocess.list2cmdline(표시명령), flush=True)

    환경 = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONNOUSERSITE": "1",
    }
    if 추가환경:
        환경.update(추가환경)

    with Path(로그파일).open(
        "w",
        encoding="utf-8"
    ) as log:

        with subprocess.Popen(
            args,

            stdout=subprocess.PIPE,

            stderr=subprocess.STDOUT,

            encoding="utf-8",

            errors="replace",

            env=환경,
        ) as proc:

            try:

                for line in proc.stdout:

                    print(
                        line,
                        end="",
                        flush=True
                    )

                    log.write(line)
                    log.flush()

            except KeyboardInterrupt:

                proc.terminate()
                proc.wait()
                raise

            return proc.wait()

def 이진마스크검증(
    arr,
    이름
):

    if not np.isfinite(arr).all():

        raise RuntimeError(
            f"{이름}: 비유한값 포함"
        )

    if not np.all(
        (arr == 0) | (arr == 1)
    ):

        raise RuntimeError(
            f"{이름}: 이진 마스크 아님"
        )

    mask = arr > 0

    if not mask.any():

        raise RuntimeError(
            f"{이름}: 빈 마스크"
        )

    return mask

def 모델입력준비(
    환자,
    CT,
    CT영상
):

    if CT영상.header.get_xyzt_units()[0] != "mm":

        raise RuntimeError(
            "NCCT 공간단위 확인 실패"
        )

    if not np.isfinite(CT).all():

        raise RuntimeError(
            "NCCT 비유한값 발견. "
            "자동 치환하지 않습니다."
        )

    # 외부 모델에는 NCCT만 전달합니다.
    #
    # 기존 Atlas, DWI, ADC, 최종 병변,
    # 관류지도는 입력으로 전달하지 않습니다.

    환자입력폴더 = (
        입력폴더 / 환자
    )

    환자입력폴더.mkdir()

    경로 = (
        환자입력폴더 /
        f"{환자}_ncct.nii.gz"
    )

    img = nib.Nifti1Image(
        CT.astype(
            np.float32,
            copy=False
        ),

        CT영상.affine
    )

    img.set_data_dtype(
        np.float32
    )

    img.header.set_xyzt_units(
        "mm"
    )

    img.set_sform(
        CT영상.affine,
        code=1
    )

    # 실제 affine의 shear를 손실 없이
    # 보존하기 위해 sform을 기준으로 관리

    img.set_qform(
        None,
        code=0
    )

    img.header.set_slope_inter(
        1.0,
        0.0
    )

    nib.save(
        img,
        str(경로)
    )

    재읽기 = nib.load(
        str(경로)
    )

    if (
        재읽기.shape != CT영상.shape

        or not np.allclose(
            재읽기.affine,
            CT영상.affine,
            atol=AFFINE_ATOL,
            rtol=0
        )
    ):

        raise RuntimeError(
            "모델 입력 영상 격자 불일치"
        )

    arr = 재읽기.get_fdata(
        dtype=np.float32,
        caching="unchanged"
    )

    if not np.array_equal(
        arr,
        CT
    ):

        raise RuntimeError(
            "모델 입력 NCCT 신호 변경 발견"
        )

    del arr

    return 경로

def HD_CTBET추론(
    환자,
    입력경로,
    CT영상
):

    환자출력폴더 = (
        모델출력폴더 / 환자
    )

    환자출력폴더.mkdir()

    추론로그 = 로그폴더 / f"{환자}_inference.log"
    결과영상경로 = 환자출력폴더 / f"{환자}_ncct.nii.gz"
    returncode = 실행명령(
        모델명령 + [입력경로, 결과영상경로],
        추론로그,
        모델환경,
    )

    if returncode != 0:

        raise RuntimeError(
            f"HD-CTBET 추론 실패 (exit={returncode}). {추론로그}\n{추론로그.read_text(encoding='utf-8', errors='replace')[-8000:]}"
        )

    # 원본 도구가 마스크와 추출 CT를 함께 저장하므로 마스크만 검사합니다.
    생성파일 = sorted(환자출력폴더.glob("*_mask.nii.gz"))

    if not 생성파일:

        raise RuntimeError(
            "모델 출력 NIfTI 없음"
        )

    이진후보 = []

    출력검사 = []

    for p in 생성파일:

        img = nib.load(
            str(p),
            mmap=True
        )

        격자일치 = bool(
            img.shape == CT영상.shape

            and np.allclose(
                img.affine,
                CT영상.affine,
                atol=AFFINE_ATOL,
                rtol=0
            )
        )

        row = {
            "환자": 환자,
            "출력파일": str(p),
            "shape": str(img.shape),
            "CT격자일치": 격자일치,
            "이진마스크": False,
            "공간단위": (
                img.header.get_xyzt_units()[0]
            ),
        }

        if not 격자일치:

            출력검사.append(row)
            continue

        arr = img.get_fdata(
            dtype=np.float32,
            caching="unchanged"
        )

        binary = bool(
            np.isfinite(arr).all()

            and np.all(
                (arr == 0) | (arr == 1)
            )

            and np.any(arr == 1)
        )

        row["이진마스크"] = binary

        출력검사.append(row)

        if binary:

            이진후보.append(p)

        del arr

    CSV저장(
        출력검사,

        f"{환자}_모델출력검사.csv"
    )

    # 이름만 보고 마스크를 선택하지 않습니다.
    # 여러 개가 발견되면 임의 선택 없이 중단합니다.

    if len(이진후보) != 1:

        raise RuntimeError(
            f"이진 마스크 후보 {len(이진후보)}개. "
            "출력 형식 확인 필요"
        )

    선택경로 = 이진후보[0]

    img = nib.load(
        str(선택경로)
    )

    arr = img.get_fdata(
        dtype=np.float32,
        caching="unchanged"
    )

    mask = 이진마스크검증(
        arr,
        "HD-CTBET"
    )

    del arr

    return mask, 선택경로

def 마스크저장(
    mask,
    CT영상,
    환자
):

    환자폴더 = (
        마스크폴더 / 환자
    )

    환자폴더.mkdir()

    경로 = 환자폴더 / (
        "hdctbet_brain_domain_candidate.nii.gz"
    )

    img = nib.Nifti1Image(
        mask.astype(np.uint8),
        CT영상.affine
    )

    img.set_data_dtype(
        np.uint8
    )

    img.header.set_xyzt_units(
        "mm"
    )

    img.set_sform(
        CT영상.affine,
        code=1
    )

    img.set_qform(
        None,
        code=0
    )

    nib.save(
        img,
        str(경로)
    )

    saved = nib.load(
        str(경로)
    )

    if (
        saved.shape != CT영상.shape

        or not np.allclose(
            saved.affine,
            CT영상.affine,
            atol=AFFINE_ATOL,
            rtol=0
        )
    ):

        raise RuntimeError(
            "저장 마스크 격자 불일치"
        )

    saved_mask = (
        np.asarray(saved.dataobj) > 0
    )

    if not np.array_equal(
        mask,
        saved_mask
    ):

        raise RuntimeError(
            "저장 마스크 재현성 오류"
        )

    return 경로

def acute_paths(s):
    raw=DATA/'train'/'raw_data'/s/'ses-01'; der=DATA/'train'/'derivatives'/s/'ses-01'
    paths={'NCCT':raw/f'{s}_ses-01_ncct.nii.gz','RAW_CTP':raw/f'{s}_ses-01_ctp.nii.gz','ALIGNED_CTP':der/f'{s}_ses-01_space-ncct_ctp.nii.gz'}
    paths.update({k:der/'perfusion-maps'/f'{s}_ses-01_space-ncct_{k.lower()}.nii.gz' for k in MAPS})
    for role,path in paths.items():
        require(path.is_file() and s in path.resolve().parts and not any(t in str(path.resolve()).lower() for t in FORBIDDEN),f'{s}: invalid acute input {role}: {path}')
    return paths

CURRENT_STAGE='INITIALIZATION'
CURRENT_SUBJECT=None

def stage(name, subject=None):
    global CURRENT_STAGE,CURRENT_SUBJECT
    CURRENT_STAGE=name
    CURRENT_SUBJECT=subject
    print('[STAGE]',name,subject or '',flush=True)

def upstream(s,paths):
    stage('ACUTE_SOURCE_HASH_AND_NCCT',s)
    hashes={k:sha256(v) for k,v in paths.items()}
    ref,ct,_=load_nii(s,'NCCT',paths['NCCT']); Affine검증(ref)
    stage('RAW_CTP_HEADER',s)
    with 임시NIfTI영상(paths['RAW_CTP']) as raw:
        CTP헤더검사(s,'원본',raw); shape=raw.shape[:3]; affine=raw.affine.copy(); frames=raw.shape[3]
    stage('ALIGNED_CTP_DYNAMIC',s)
    with 임시NIfTI영상(paths['ALIGNED_CTP']) as aligned:
        CTP헤더검사(s,'정합',aligned)
        require(aligned.shape[3]==frames and 동일격자(ref,aligned),'CTP grid/frame mismatch')
        signal,_,_=시간축신호분석(s,'정합',aligned)
    stage('CTP_GEOMETRY_INTERSECTION',s)
    geom,_=헤더기반촬영격자투영(shape,affine,ref.shape,ref.affine)
    c=촬영범위후보생성(geom,signal)
    del signal
    stage('HDCTBET_FROZEN_CPU_INFERENCE',s)
    brain,_=HD_CTBET추론(s,모델입력준비(s,ct,ref),ref)
    stage('UPSTREAM_MASK_SAVE_VERIFY',s)
    bp=마스크저장(brain,ref,s)
    folder=OUT/'upstream_coverage'/s; folder.mkdir(parents=True,exist_ok=False)
    result={'HDCTBET':bp}
    for role,name in [('GEOMETRY','geometry_candidate'),('DYNAMIC','dynamic_candidate'),('INTERSECTION','geometry_dynamic_intersection')]:
        result[role],_=save_verified(folder,name,c[name],ref)
    require(all(sha256(paths[k])==v for k,v in hashes.items()),'acute source modified')
    return result,hashes

def check_model():
    require(신규파이썬.is_file(),'original HD-CTBET environment missing')
    weights={'CT_0.model':'edefb9023b0e9f4eafb603351cddef1a','CT_0.model.pkl':'6605647fd1f2550de47a47c0587d7884'}
    for n,h in weights.items():
        with (가중치폴더/n).open('rb') as f: require(hashlib.file_digest(f,'md5').hexdigest()==h,'HD-CTBET weight mismatch')
    compat_log=로그폴더/'compatibility.log'
    rc=실행명령(모델명령+['--check','78da973bb23a1264eec00183fb9c455dd219a677'],compat_log,모델환경)
    if rc != 0:
        tail=compat_log.read_text(encoding='utf-8',errors='replace')[-8000:] if compat_log.is_file() else 'log missing'
        raise RuntimeError(f'HD-CTBET compatibility failure (exit={rc}, MPLBACKEND=Agg, log={compat_log}): {tail}')
    return {n:sha256(가중치폴더/n) for n in weights}

def upstream_parity(generated):
    s='sub-stroke0001'; ref=nib.load(str(acute_paths(s)['NCCT']))
    hd=norm_csv(SOURCE90B/'10_신규마스크_저장경로.csv'); cv=norm_csv(SOURCE89B/'09_후보마스크_저장경로.csv')
    h=hd.loc[hd['환자']==s]; require(len(h)==1,'reference brain missing')
    old={'HDCTBET':Path(h.iloc[0]['신규마스크경로'])}
    require(sha256(old['HDCTBET'])==h.iloc[0]['신규마스크SHA256'],'original brain hash mismatch')
    for role,name in [('GEOMETRY','geometry_candidate'),('DYNAMIC','dynamic_candidate'),('INTERSECTION','geometry_dynamic_intersection')]:
        r=cv.loc[(cv['환자']==s)&(cv['후보마스크']==name)]; require(len(r)==1,'reference coverage missing');old[role]=Path(r.iloc[0]['경로'])
    for role in ROLES:
        _,x,_=load_nii(s,role,generated[role],ref,binary=True); _,y,_=load_nii(s,role,old[role],ref,binary=True)
        require(np.array_equal(x,y),f'upstream TRAIN parity mismatch {role}')
    return True

def run():
    OUT.mkdir(parents=True,exist_ok=False)
    summary=dict(STEP=STEP,VERSION=VERSION,technical_pass=False,decision='START',holdout_expected=18,holdout_processed=0,holdout_labels_accessed=0,outer_labels_accessed=0,outer_reevaluated=False,model_retrained=False,thresholds_tuned=False,original_files_modified=False,new_perfusion_root=str(OUT/'perfusion_candidates'),output=str(OUT))
    try:
        stage('FIXED_SPLIT_HASH_CHECK')
        require(sha256(SPLIT)=='b6eeb93ebf150e0a91748a1939a9e36445c9dd6d836a80d29a0182896e58e740','split hash mismatch')
        require(sha256(FOLDS)=='5b233a52a03503abadb256968627843ee3e72ba94a7b40014052a6510e24f553','fold hash mismatch')
        sp=norm_csv(SPLIT); fo=norm_csv(FOLDS); dev=set(sp.loc[sp.split=='개발자료','subject']); holdout=set(sp.loc[sp.split=='보관평가자료','subject']); s='sub-stroke0001'
        require(len(sp)==89 and sp.subject.is_unique and len(dev)==71 and len(holdout)==18 and not dev&holdout and s in dev and int(fo.loc[fo.subject==s,'validation_fold'].iloc[0])!=1,'split mismatch')
        summary['holdout_subjects']=sorted(holdout)
        paths={}
        for k in sorted(holdout|{s}):
            stage('ACUTE_INPUT_PREFLIGHT',k)
            paths[k]=acute_paths(k)
        for folder in (입력폴더,모델출력폴더,로그폴더,마스크폴더,임시폴더):folder.mkdir()
        stage('HDCTBET_ENVIRONMENT_AND_WEIGHTS')
        weights=check_model(); summary['hdctbet_weights_sha256']=weights
        stage('SYNTHETIC_SAFETY')
        summary['synthetic_safety_pass']=synthetic_test()
        # Exercise context-manager protocol without accessing an image.
        probe=임시NIfTI영상(Path('__never_opened__.nii'))
        require(hasattr(probe,'__enter__') and hasattr(probe,'__exit__'),'CTP context manager protocol missing')
        del probe
        summary['ctp_context_manager_protocol_pass']=True
        stage('ORIGINAL_90C_TRAIN_PARITY',s)
        summary['original_27_90C_parity']=original_train_parity()
        train,_=upstream(s,paths[s]); stage('UPSTREAM_TRAIN_PARITY',s)
        summary['upstream_train_parity']=upstream_parity(train)
        print('[UPSTREAM TRAIN PARITY] 4/4 MATCH; [90C TRAIN PARITY] 18/18 MATCH',flush=True)
        (OUT/'perfusion_candidates').mkdir()
        upstream_rows=[]; rows=[]; patients=[]
        for i,k in enumerate(sorted(holdout),1):
            print('[HOLDOUT PREPROCESS]',i,'/18',k,flush=True)
            generated,hashes=upstream(k,paths[k]); sources={role:dict(path=str(v),expected_sha=sha256(v)) for role,v in generated.items()}
            upstream_rows.extend(dict(subject=k,role=role,**desc) for role,desc in sources.items())
            sources.update({role:dict(path=str(paths[k][role]),expected_sha=hashes[role]) for role in ('NCCT',*MAPS)})
            stage('FROZEN_90C_HOLDOUT_RECONSTRUCTION',k)
            patient,items=process_one(k,sources); patients.append(patient); rows.extend(items)
            summary['holdout_processed']=i; write_csv(upstream_rows,OUT/'01_upstream_manifest.csv');write_csv(rows,OUT/'04_저장NIfTI_SHA256.csv');write_json(patients,OUT/'05_Holdout_관류입력_QC.json');gc.collect()
        stage('FINAL_OUTPUT_AND_WEIGHT_CHECK')
        require(len(upstream_rows)==72 and len(rows)==324,'output count mismatch')
        require(all(sha256(가중치폴더/n)==h for n,h in weights.items()),'weights changed')
        summary.update(technical_pass=True,decision='PASS_PREPROCESS_ONLY_READY_FOR_SEPARATE_HOLDOUT_EVAL',created_upstream=72,created_nifti=324)
    except Exception as exc:
        summary.update(decision='ERROR_STOPPED_WITHOUT_EVALUATION',failure_stage=CURRENT_STAGE,failure_subject=CURRENT_SUBJECT,error_type=type(exc).__name__,error_message=str(exc),error=traceback.format_exc())
        print('[ROOT ERROR]',CURRENT_STAGE,CURRENT_SUBJECT,type(exc).__name__,str(exc),flush=True)
        print(summary['error'],flush=True)
    finally:
        summary['runtime_minutes']=(time.perf_counter()-T0)/60;write_json(summary,OUT/'99_최종검증요약.json');print('[SUMMARY]',OUT/'99_최종검증요약.json',flush=True);print('[TECHNICAL_PASS]',summary['technical_pass'],flush=True);print('[DECISION]',summary['decision'],flush=True)
    return summary

if __name__=='__main__':
    if not run()['technical_pass']:raise SystemExit(2)
