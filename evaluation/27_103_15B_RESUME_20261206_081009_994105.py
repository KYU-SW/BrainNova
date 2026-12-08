# -*- coding: utf-8 -*-
from pathlib import Path
import hashlib, json, ast, sys, traceback, os
from datetime import datetime
STEP_B='27-103-15B'
VERSION_B='27-103-15B-frozen-holdout18-resume-v2'
BASE_B=Path(r'D:\Brain(Dataset)\Brain\ISLES24_outputs_v7\atlas_batch\20261105_231601')
SOURCE_NAME='27_103_15_20261206_053903_681741.py'
EXPECTED_SOURCE_TEXT_SHA='62a096f5c24a0dae714b7be7a6d0071d491c3808867e59ac7a5a5761d707e108'
PREPROCESS_B=BASE_B/'27_103_15A_v5_holdout_perfusion_20261206_063946_945124'
OUTER_B=BASE_B/'27_103_15_independent_eval_20261206_053909_997280'
OUT_B=BASE_B/f'27_103_15B_resume_{datetime.now():%Y%m%d_%H%M%S_%f}'
FROZEN_RECORDS={
 '99_최종검증요약.json':'ac3d3c2ece5375e1ca00fb056bd0cf86e34b379d5b40dfa7163eadb2fe9a04e3',
 '01_upstream_manifest.csv':'59f9c005a63cf660d60f19f49265545b3d441cfdcd4b7e04cae08b9d6e79965c',
 '04_저장NIfTI_SHA256.csv':'896b68b17cf2baa2f36600427312bb84fb5ebb9817fcdf6eb53ebdb51110b4ee',
 '05_Holdout_관류입력_QC.json':'d14cc82efe126ddbe805f88f2c9098d5e67ffc9502b8358a4abccf2b1c17d432',
}
EXPECTED_HOLDOUT={'sub-stroke'+x for x in ('0017','0019','0020','0028','0043','0071','0073','0082','0092','0093','0096','0099','0100','0110','0115','0118','0119','0188')}
EXPECTED_ROLES={'HDCTBET','GEOMETRY','DYNAMIC','INTERSECTION'}
EXPECTED_MAPS={'brain_domain_hdctbet','ctp_geometry_within_brain','ctp_dynamic_within_brain','ctp_intersection_within_brain','perfusion_unknown','outside_observation_candidate','invalid_inside_observation','valid_map_count_PRIMARY','abnormal_map_count_PRIMARY','relative_abnormality_score_PRIMARY'}|{m+s for m in ('CBF','CBV','MTT','Tmax') for s in ('_valid_PRIMARY','_relative_abnormal_PRIMARY')}


OLD_B=BASE_B/'27_103_15B_holdout_eval_20261206_074333_658799'
AUDIT_B=BASE_B/'27_103_15B_LVO_CHECK_20261206_080446_360161'
CONFIG12_B=BASE_B/'27_103_12_independent_dual_scale_20261205_223807_951857'/'02_신규모델_설정.json'
DONE_B=set(sorted(EXPECTED_HOLDOUT)[:12])
EMPTY_B={'sub-stroke0100'}
PRED_FILES_B={'FROZEN_V31.npy','IMAGE_HEAD.npy','TIME_HEAD.npy','brain.npy','observed.npy','metadata.json'}
AUDIT_HASHES_B={'99_LVO_검증요약.json': '3986dba3f1306d733341aca6a620037b58286169c15f29579f8822f3a8bdcf2f', '01_LVO_입력검사.json': 'e21c838105d8ea4eea4474f5114c9569facdb895d8ada04e01decf80a49a37c9', '02_기존12명_예측SHA256.json': '5a2f83d5e1fa87e69fe63ebd45eccbb2a9947b69c390df699599c24e23d4d58f', '03_Train_빈LVO_채널검증.json': '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945', '04_원본전처리코드_근거.json': 'b5435e54447ab11b6dde4814c5eb5ce94074a253ffa9f9906bdd14211cf427ce'}
OLD_HASHES_B={'23_최종검증요약.json': 'b1776712cb96187ae16629a6367906f26c83533f635e17b5411e2215b60e8468', '11_자료접근기록.csv': 'c6e311056af84d362ab24303b0f07210ac2f0fea389764511645a6a91d9c711c', '10_오류및검토필요사항.json': '130e1109f0abc9e5cffa766916806c507d2497dd274fa75b3549d5a43de2a559'}

def b_require(ok,msg):
    if not ok: raise RuntimeError(msg)

def b_sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def b_json(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def b_save(obj,p):
    p=Path(p); t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(t,p)

def verify_preprocess_and_outer():
    import csv, math, re
    verified={}
    def check(path,expected=None):
        path=Path(path).resolve();b_require(path.is_file(),f'필수 파일 없음: {path}')
        actual=b_sha(path);b_require(expected is None or actual==expected,f'SHA256 불일치: {path}');verified[str(path)]=actual
    for name,h in FROZEN_RECORDS.items():check(PREPROCESS_B/name,h)
    s=b_json(PREPROCESS_B/'99_최종검증요약.json')
    b_require(s['technical_pass'] is True and s['VERSION']=='27-103-15A-holdout18-upstream-reconstruction-v5' and s['decision']=='PASS_PREPROCESS_ONLY_READY_FOR_SEPARATE_HOLDOUT_EVAL','15A 결과 미통과')
    b_require(set(s['holdout_subjects'])==EXPECTED_HOLDOUT and s['holdout_processed']==s['holdout_expected']==18 and s['created_upstream']==72 and s['created_nifti']==324,'15A 환자/산출물 불일치')
    b_require(s['upstream_train_parity'] is True and s['original_27_90C_parity']['matched'] is True and s['original_27_90C_parity']['matched_files']==18,'15A parity 미통과')
    b_require(s['holdout_labels_accessed']==s['outer_labels_accessed']==0 and all(s[k] is False for k in ('outer_reevaluated','model_retrained','thresholds_tuned','original_files_modified')),'15A 독립성 위반')
    b_require(Path(s['new_perfusion_root']).resolve()==(PREPROCESS_B/'perfusion_candidates').resolve(),'15A root mismatch')
    old=OUTER_B/'23_최종검증요약.json';check(old);o=b_json(old)
    b_require(o['STEP']=='27-103-15' and o['group_status']['OUTER']['status']=='COMPLETE' and o['outer_labels_accessed']==15 and o['holdout_labels_accessed']==0 and o['group_status']['HOLDOUT']['status']=='BLOCKED_MISSING_INPUT' and set(o['group_status']['HOLDOUT']['unavailable'])==EXPECTED_HOLDOUT,'기존 Outer 평가 상태 불일치')
    b_require(o['thresholds']=={'FROZEN_V31':.3,'IMAGE_HEAD':.15,'TIME_HEAD':.15} and o['primary']=='TIME_HEAD' and o['model_retrained'] is False and o['thresholds_tuned'] is False,'기존 평가 설정 불일치')
    oldlock=BASE_B/'27_103_15_OUTER_LABEL_ACCESS_LOCK.json';check(oldlock)
    b_require(Path(b_json(oldlock)['run']).resolve()==OUTER_B.resolve(),'Outer lock provenance mismatch')
    b_require(not (BASE_B/'27_103_15_HOLDOUT_LABEL_ACCESS_LOCK.json').exists(),'기존 Holdout 정답 접근 잠금 존재: 재실행 금지')
    def rows(name):
        with (PREPROCESS_B/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    up=rows('01_upstream_manifest.csv');maps=rows('04_저장NIfTI_SHA256.csv'); qc=b_json(PREPROCESS_B/'05_Holdout_관류입력_QC.json'); q={x['subject']:x for x in qc}
    b_require(len(qc)==len(q)==18 and set(q)==EXPECTED_HOLDOUT,'QC 환자 불일치')
    b_require(len(up)==72 and {(r['subject'],r['role']) for r in up}=={(s,k) for s in EXPECTED_HOLDOUT for k in EXPECTED_ROLES},'선행 manifest 중복/누락')
    b_require(len(maps)==324 and {(r['subject'],r['name']) for r in maps}=={(s,k) for s in EXPECTED_HOLDOUT for k in EXPECTED_MAPS},'관류 manifest 중복/누락')
    seen=set()
    for r in up:
        sub,role=r['subject'],r['role'];name={'HDCTBET':'hdctbet_brain_domain_candidate','GEOMETRY':'geometry_candidate','DYNAMIC':'dynamic_candidate','INTERSECTION':'geometry_dynamic_intersection'}[role]
        want=PREPROCESS_B/('upstream_hdctbet' if role=='HDCTBET' else 'upstream_coverage')/sub/(name+'.nii.gz');path=Path(r['path']).resolve()
        b_require(path==want.resolve() and path not in seen and r['expected_sha']==q[sub]['source_sha256'][role],'선행 경로/해시 불일치');seen.add(path);check(path,r['expected_sha'])
    print('[PASS] 72 upstream masks SHA256',flush=True)
    for r in maps:
        sub,name=r['subject'],r['name'];path=Path(r['path']).resolve();want=PREPROCESS_B/'perfusion_candidates'/sub/(name+'.nii.gz')
        b_require(path==want.resolve() and path not in seen,'관류 파일 경로 중복/불일치');seen.add(path);check(path,r['sha256'])
    print('[PASS] 324 perfusion NIfTI SHA256',flush=True)
    data=BASE_B.parents[2]
    for sub in sorted(EXPECTED_HOLDOUT):
        a=q[sub];brain,domain,unknown=(a[k] for k in ('brain_voxels','domain_voxels','unknown_voxels'))
        b_require(brain>0 and domain>0 and unknown==brain-domain and math.isfinite(a['voxel_volume_mL']) and a['voxel_volume_mL']>0,'QC domain mismatch: '+sub)
        b_require(len(a['map_stats'])==4 and {m['map'] for m in a['map_stats']}=={'CBF','CBV','MTT','Tmax'},'QC map mismatch: '+sub)
        for m in a['map_stats']:b_require(m['status']=='EVALUABLE' and 0<=m['abnormal_voxels']<=m['valid_voxels']<=domain and m['valid_voxels']>=1000 and math.isfinite(m['threshold']),'QC invalid '+sub)
        for role in ('NCCT','CBF','CBV','MTT','Tmax'):
            path=(data/'train'/'raw_data'/sub/'ses-01'/f'{sub}_ses-01_ncct.nii.gz') if role=='NCCT' else (data/'train'/'derivatives'/sub/'ses-01'/'perfusion-maps'/f'{sub}_ses-01_space-ncct_{role.lower()}.nii.gz')
            check(path,a['source_sha256'][role])
    print('[PASS] 90 original acute NIfTI SHA256',flush=True)
    return verified

def source_text():
    direct=BASE_B/'27_103_15_실행코드'/SOURCE_NAME
    candidates=[direct] if direct.is_file() else sorted(BASE_B.rglob(SOURCE_NAME))
    b_require(len(candidates)==1,f'원본 27-103-15 실행코드 1개 필요: {candidates}')
    path=candidates[0];txt=path.read_text(encoding='utf-8-sig').strip()
    digest=hashlib.sha256(txt.encode('utf-8')).hexdigest()
    b_require(digest==EXPECTED_SOURCE_TEXT_SHA,f'원본 평가코드 검증 실패: {path} / normalized SHA256={digest}; 실행하지 않음')
    return path,txt

def patch_original(txt):
    # Each exact replacement must occur once. The frozen model, metrics, clinical parser,
    # feature preprocessing, inference, threshold and bootstrap functions are not rewritten.
    def replace(old,new):
        nonlocal txt
        b_require(txt.count(old)==1,f'원본 코드 구조 불일치: {old[:100]}');txt=txt.replace(old,new,1)
    replace("STEP='27-103-15'","STEP='27-103-15B'")
    replace("VERSION='27-103-15-fixed-head-independent-eval-v1'","VERSION='27-103-15B-frozen-holdout18-independent-eval-v1'")
    # Core launcher prints the only STEP / VERSION lines.
    replace('print(STEP,flush=True)\nprint(VERSION,flush=True)','# STEP / VERSION printed by launcher')
    replace("OUT=BASE/f'27_103_15_independent_eval_{datetime.now():%Y%m%d_%H%M%S_%f}'","OUT=OUT_B")
    replace("GROUPS_TO_EVALUATE=('OUTER','HOLDOUT')","GROUPS_TO_EVALUATE=('HOLDOUT',)")
    replace('ALLOWED=TRAIN|OUTER|HOLDOUT','ALLOWED=TRAIN|HOLDOUT')
    replace('pr=PERF_ROOT/s','pr=(PREPROCESS_B/\'perfusion_candidates\' if s in HOLDOUT else PERF_ROOT)/s')
    replace('OUT.mkdir(parents=False,exist_ok=False)','OUT.mkdir(parents=False,exist_ok=True)')
    replace("stage='FREEZE'\n", "stage='FREEZE'\n    PROTECTED.update(VERIFIED_B)\n")
    replace("stage='EVALUATION_INPUT_PREFLIGHT'\n", "stage='EVALUATION_INPUT_PREFLIGHT'\n    require(HOLDOUT==EXPECTED_HOLDOUT and not (BASE/'27_103_15_HOLDOUT_LABEL_ACCESS_LOCK.json').exists(),'Holdout scope / lock mismatch')\n")
    replace("lock=BASE/f'27_103_15_{group}_LABEL_ACCESS_LOCK.json'\n    # Exclusive", "require(group=='HOLDOUT' and PREDICTED==HOLDOUT,'label lock scope mismatch')\n    lock=BASE/f'27_103_15_{group}_LABEL_ACCESS_LOCK.json'\n    # Exclusive")
    replace("    import shutil\n    # Estimate", "    require(group=='HOLDOUT' and set(ids)==HOLDOUT,'Outer evaluation forbidden')\n    import shutil\n    # Estimate")
    replace("    save_json(sorted(PREDICTED),OUT/'04_정답접근전_예측완료.json'); lock=atomic_lock(group)","    require(PREDICTED==HOLDOUT and len(PREDICTED)==18,'전체 예측 저장 전 정답 접근 금지')\n    prediction_hashes={}\n    for s in sorted(HOLDOUT):\n        d=OUT/'predictions'/group/s\n        for name in [*THS,'brain','observed']:\n            p=d/f'{name}.npy'; x=np.load(p,mmap_mode='r'); require(tuple(x.shape)==tuple(CACHE_META[s]['original_shape']),'saved prediction grid mismatch'); require(np.isfinite(x).all(),'saved prediction nonfinite'); del x\n            prediction_hashes[str(p)]=sha256_file(p)\n        p=d/'metadata.json'; prediction_hashes[str(p)]=sha256_file(p)\n    require(len(prediction_hashes)==108,'prediction file count mismatch')\n    for p,h in PROTECTED.items(): require(sha256_file(p)==h,'protected input changed before label access: '+p)\n    save_json(prediction_hashes,OUT/'04_정답접근전_예측_SHA256.json')\n    save_json(sorted(PREDICTED),OUT/'04_정답접근전_예측완료.json'); lock=atomic_lock(group)")
    replace("    p=target_path(s); audit(s,'FINAL_LESION',p,'POST_INFERENCE_EVALUATION');", "    require(s in HOLDOUT and PREDICTED==HOLDOUT and (BASE/'27_103_15_HOLDOUT_LABEL_ACCESS_LOCK.json').is_file(),'정답 접근 금지'); p=target_path(s); audit(s,'FINAL_LESION',p,'POST_INFERENCE_EVALUATION');")
    # Fail closed if any original evaluation preflight fails. No automatic re-evaluation after lock.
    replace("summary.update(technical_pass=all(GROUP_STATUS.get(g,{}).get('status')=='COMPLETE' for g in GROUPS_TO_EVALUATE)","require(not any(r['subject'] in OUTER for r in ACCESS_LOG),'Outer access forbidden')\n    require(not RESULTS or len(RESULTS)==54,'incomplete Holdout results')\n    summary.update(technical_pass=all(GROUP_STATUS.get(g,{}).get('status')=='COMPLETE' for g in GROUPS_TO_EVALUATE)")
    ast.parse(txt);compile(txt,'<frozen_holdout_eval>','exec');return txt


def verify_resume(v1_text,verified):
    import csv, re
    def check(p,h=None):
        p=Path(p).resolve(); b_require(p.is_file(),f'missing resume evidence {p}')
        actual=b_sha(p); b_require(h is None or actual==h,f'resume SHA256 mismatch {p}')
        verified[str(p)]=actual
    for fn,h in AUDIT_HASHES_B.items(): check(AUDIT_B/fn,h)
    for fn,h in OLD_HASHES_B.items(): check(OLD_B/fn,h)
    audit=b_json(AUDIT_B/'99_LVO_검증요약.json'); old=b_json(OLD_B/'23_최종검증요약.json')
    b_require(audit['technical_pass'] is True and audit['holdout_empty']==sorted(EMPTY_B) and audit['train_empty']==[] and audit['preserved_prediction_files']==72 and audit['holdout_labels_accessed']==audit['outer_labels_accessed']==audit['predictions_generated']==0,'LVO audit mismatch')
    b_require(old['technical_pass'] is False and old['holdout_labels_accessed']==old['outer_labels_accessed']==0 and old['group_status']['HOLDOUT']['status']=='INCOMPLETE' and old['model_retrained'] is False and old['thresholds_tuned'] is False,'previous evaluation state mismatch')
    b_require(not (BASE_B/'27_103_15_HOLDOUT_LABEL_ACCESS_LOCK.json').exists(),'Holdout lock exists; no resume')
    with (OLD_B/'11_자료접근기록.csv').open(encoding='utf-8-sig',newline='') as f: access=list(csv.DictReader(f))
    b_require(access and all(r['split'] in ('TRAIN_PARITY','HOLDOUT') and r['stage'] in ('ACUTE_INPUT_BUILD','CLINICAL_CHECK') and r['role'] not in ('FINAL_LESION','target.npy','global_target.npy') for r in access),'prior label access or unknown stage')
    errs=b_json(OLD_B/'10_오류및검토필요사항.json'); b_require(len(errs)==1 and errs[0]['error']=='LVO mask empty: frozen feature availability not verified','unexpected prior failure')
    ep=OLD_B/'15B_frozen_evaluator.py'; check(ep)
    b_require(ep.read_text(encoding='utf-8-sig').strip()==v1_text.strip(),'prior evaluator differs from verified frozen source')
    old_integrity=OLD_B/'00_15B_입력무결성검증.json';check(old_integrity)
    old_protected=b_json(old_integrity)['protected_files']
    for path,h in old_protected.items():
        key=str(Path(path).resolve()); b_require(key in verified and verified[key]==h,'prior protected input differs: '+key)
    # Existing frozen model specification, not a value chosen from evaluation outcomes.
    check(CONFIG12_B); cfg=b_json(CONFIG12_B)
    def values(obj,key):
        if isinstance(obj,dict):
            return ([obj[key]] if key in obj else [])+[v for x in obj.values() for v in values(x,key)]
        if isinstance(obj,list): return [v for x in obj for v in values(x,key)]
        return []
    sent=values(cfg,'lvo_missing_sentinel'); clip=values(cfg,'lvo_distance_clip_mm')
    b_require(sent and all(type(x) in (int,float) and x==-1.0 for x in sent) and clip and all(type(x) in (int,float) and x==150.0 for x in clip),'STEP12 frozen sentinel/clip not verified; stop before prediction')
    b_require('if not lvo.any(): return np.full(lvo.shape,-1,np.float32)' in v1_text,'original sentinel implementation missing')
    print('[PASS] STEP12 configured empty-LVO sentinel=-1.0, clip=150 mm; no Train empty-LVO examples',flush=True)
    pred=OLD_B/'predictions'/'HOLDOUT'; hashes=b_json(AUDIT_B/'02_기존12명_예측SHA256.json')
    b_require(len(hashes)==72 and {Path(x).resolve() for x in hashes}=={(pred/s/f).resolve() for s in DONE_B for f in PRED_FILES_B},'old prediction manifest mismatch')
    b_require({x.name for x in pred.iterdir() if x.is_dir()}==DONE_B,'old prediction folders mismatch')
    for path,h in hashes.items(): check(path,h)
    check(OLD_B/'03_임상시간검증.csv');check(OLD_B/'00_고정평가계획.json');check(OLD_B/'02_전처리재현설정.json')
    lvo=b_json(AUDIT_B/'01_LVO_입력검사.json'); data=BASE_B.parents[2]
    b_require(len(lvo)==64 and len({r['subject'] for r in lvo})==64 and {r['subject'] for r in lvo if r['split']=='HOLDOUT'}==EXPECTED_HOLDOUT and {r['subject'] for r in lvo if r['empty']}==EMPTY_B,'LVO audit coverage mismatch')
    for r in lvo:
        s=r['subject']; want=data/'train'/'derivatives'/s/'ses-01'/f'{s}_ses-01_space-ncct_lvo-msk.nii.gz'
        b_require(Path(r['path']).resolve()==want.resolve(),'LVO path mismatch');check(want,r['sha256'])
    b_save(dict(config=str(CONFIG12_B),config_sha256=verified[str(CONFIG12_B.resolve())],lvo_missing_sentinel=-1.0,lvo_distance_clip_mm=150.0,empty_subjects=sorted(EMPTY_B),train_empty=0,policy='PREEXISTING_STEP12_CONFIG_AND_STEP15_FUNCTION_NOT_EMPIRICALLY_VALIDATED_ON_EMPTY_TRAIN',preserved_files=72,prior_labels_accessed=0,prior_evaluator=str(ep),prior_evaluator_sha256=verified[str(ep.resolve())]),OUT_B/'00_LVO_복구정책.json')
    print('[PASS] 72 original prediction files SHA256; 64 audited LVO masks unchanged',flush=True)
    return hashes

def patch_resume(txt):
    def replace(old,new):
        nonlocal txt
        b_require(txt.count(old)==1,f'resume source anchor mismatch: {old[:120]}');txt=txt.replace(old,new,1)
    replace("VERSION='27-103-15B-frozen-holdout18-independent-eval-v1'","VERSION='27-103-15B-frozen-holdout18-resume-v2'")
    replace("    require(lvo.any(),'LVO mask empty: frozen feature availability not verified')", "    if not lvo.any():\n        require(not parity and s in EMPTY_B and s in HOLDOUT,'unexpected empty LVO')\n        print('[EMPTY LVO] frozen STEP12 sentinel -1.0; out-of-training-support',s,flush=True)")
    # Confirm original frozen function is used unchanged. No recomputation of preserved 12.
    replace("        files=build_inputs(s,paths[s]); prob,_=infer_full_volume(s);", "        if s in DONE_B:\n            reuse_prediction(s,paths[s],group)\n            print(f'[REUSE {group} {i}/{len(ids)}] {s}',flush=True)\n            continue\n        files=build_inputs(s,paths[s]); prob,_=infer_full_volume(s);")
    replace("    # Before first label read, persist proof of frozen prediction files and create lock.", "    # Before first label read, persist proof of frozen prediction files and create lock.\n    require(REUSED_B==DONE_B and PREDICTED-DONE_B==HOLDOUT-DONE_B,'resume scope mismatch')\n    for p,h in RESUME_HASHES_B.items(): require(sha256_file(p)==h,'original prediction changed before label access')\n    save_json(dict(reused_subjects=sorted(REUSED_B),newly_predicted_subjects=sorted(PREDICTED-DONE_B),empty_lvo_subjects=sorted(EMPTY_B),lvo_missing_sentinel=-1.0,train_empty_lvo=0,empty_lvo_empirically_validated=False),OUT/'04_복구_예측출처.json')")
    replace("    require(not RESULTS or len(RESULTS)==54,'incomplete Holdout results')", "    require(GROUP_STATUS.get('HOLDOUT',{}).get('status')!='COMPLETE' or len(RESULTS)==54,'incomplete Holdout results')")
    # Extend original evaluation report with provenance, not different scoring.
    replace("summary.update(STEP=STEP,VERSION=VERSION,primary=PRIMARY,thresholds=THS,", "summary.update(reused_prediction_subjects=sorted(REUSED_B),newly_predicted_subjects=sorted(PREDICTED-DONE_B),empty_lvo_subjects=sorted(EMPTY_B),lvo_missing_sentinel=-1.0,empty_lvo_train_cases=0,empty_lvo_empirically_validated=False,STEP=STEP,VERSION=VERSION,primary=PRIMARY,thresholds=THS,")
    replace("OUT.mkdir(parents=False,exist_ok=True)", RESUME_HELPER_B+"\nOUT.mkdir(parents=False,exist_ok=True)")
    ast.parse(txt);compile(txt,'<frozen_holdout_resume>','exec');return txt

RESUME_HELPER_B = """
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
"""

def main():
    print(STEP_B,flush=True);print(VERSION_B,flush=True)
    OUT_B.mkdir(parents=False,exist_ok=False)
    print('[OUTPUT]',OUT_B,flush=True)
    try:
        src,txt=source_text(); v1_text=patch_original(txt); patched=patch_resume(v1_text)
        verified=verify_preprocess_and_outer(); verified[str(src.resolve())]=b_sha(src)
        resume_hashes=verify_resume(v1_text,verified)
        # Check exact source bytes before and after reading, preserve the original script.
        b_require(hashlib.sha256(src.read_text(encoding='utf-8-sig').strip().encode()).hexdigest()==EXPECTED_SOURCE_TEXT_SHA,'source changed during preflight')
        b_save({'source':str(src),'source_sha256':verified[str(src.resolve())],'source_normalized_sha256':EXPECTED_SOURCE_TEXT_SHA,'protected_files':verified,'holdout':sorted(EXPECTED_HOLDOUT),'outer_reevaluation':False},OUT_B/'00_15B_입력무결성검증.json')
        # Copy the patched evaluator into the NEW result folder only for reproducibility.
        ep=OUT_B/'15B_resume_frozen_evaluator.py';ep.write_text(patched,encoding='utf-8')
        ns={'__name__':'__main__','__file__':str(ep),'OUT_B':OUT_B,'PREPROCESS_B':PREPROCESS_B,'VERIFIED_B':verified,'EXPECTED_HOLDOUT':EXPECTED_HOLDOUT,'OLD_B':OLD_B,'DONE_B':DONE_B,'EMPTY_B':EMPTY_B,'PRED_FILES_B':PRED_FILES_B,'RESUME_HASHES_B':resume_hashes}
        exec(compile(patched,str(ep),'exec'),ns)
        report=b_json(OUT_B/'23_최종검증요약.json')
        b_require(report.get('technical_pass') is True and report.get('holdout_labels_accessed')==18 and report.get('outer_labels_accessed')==0 and report.get('group_status',{}).get('HOLDOUT',{}).get('status')=='COMPLETE' and report.get('model_retrained') is False and report.get('thresholds_tuned') is False and set(report.get('reused_prediction_subjects',[]))==DONE_B and set(report.get('newly_predicted_subjects',[]))==EXPECTED_HOLDOUT-DONE_B,'최종 평가 미통과')
        print('[TECHNICAL_PASS] True',flush=True);print('[SUMMARY]',OUT_B/'23_최종검증요약.json',flush=True)
        return 0
    except Exception as e:
        tb=traceback.format_exc();print(tb,flush=True)
        lock=BASE_B/'27_103_15_HOLDOUT_LABEL_ACCESS_LOCK.json'
        b_save({'STEP':STEP_B,'VERSION':VERSION_B,'technical_pass':False,'error':str(e),'traceback':tb,'holdout_label_lock_exists':lock.exists(),'output':str(OUT_B)},OUT_B/'99_15B_실행상태.json')
        print('[TECHNICAL_PASS] False',flush=True);print('[SUMMARY]',OUT_B/'99_15B_실행상태.json',flush=True)
        if lock.exists():print('[STOP] Holdout 정답 접근 잠금 유지. 자동 재실행 금지.',flush=True)
        return 2

if __name__=='__main__':raise SystemExit(main())
