"""Server-only preparation/execution/export of the current ten display frames."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

OLD = Path('/workspace/dorm45_viewer_propainter_20261028_8Dolzl')
THREAD = '01a12584-248d-7bb2-a3ca-22194928b120'


def read(p): return json.loads(Path(p).read_text())
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');temp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def output(root):
    pointer=root/'active_photographer.txt'
    return root/(pointer.read_text().strip() if pointer.exists() else 'photographer')


def prepare(root):
    import cv2
    import numpy as np
    sys.path.insert(0,str(root/'original_models'))
    import pipeline as original
    sys.path.insert(0,str(OLD))
    from capture_adapter import crop_maps
    source=root/'release/demo'
    manifest=read(source/'manifest.json')
    old=read(OLD/'publication02/public/manifest.json')
    old_views={v['id']:v for c in old['captures'] if c['id']=='dorm5' for v in c['views']}
    old_plan=read(OLD/'render02/plan.json')
    cfg=read(OLD/'render02/effective_config.json')
    out=output(root);out.mkdir(exist_ok=False)
    cfg['output_dir']=str(out)
    targets=[];clips=[];cards=[]
    video=Path('/workspace/dorm4_dorm5_v5_20261025/source/dorm5.MP4')
    source_sha=old_plan['source_videos']['dorm5']['sha256']
    if sha(video)!=source_sha:raise ValueError('Original source video changed')
    capture=cv2.VideoCapture(str(video))
    frame_count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT));fps=capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    for rank,view in enumerate(manifest['captures'][0]['views'],1):
        raw=source/view['image'][len('/pipeline-assets/'):]
        target=dict(id='dorm5--'+view['id'],view_id=view['id'],rank=rank,
                    frame=view['source_frame']['source_frame_index'],native_video_frame=view['source_frame']['source_frame_index'],
                    clip='completed-display-only',original=str(raw),original_sha256=sha(raw))
        prior=old_views.get(view['id'])
        if prior and prior.get('source_frame',{}).get('source_frame_index')==target['frame']:
            if target['original_sha256'] != prior['image_provenance']['original_sha256']:
                raise ValueError('Old cleaned display is not bound to this exact original')
            target['reused_display']=str(OLD/'publication02/public'/prior['image'][len('/pipeline-assets/'):])
            target['provenance']=prior['image_provenance']
            targets.append(target)
            continue
        template=min([c for c in old_plan['clips'] if c['id'].startswith('dorm5')],
                     key=lambda c:abs(c['source_frame_index']-target['frame']))
        projection=copy.deepcopy(template['projection'])
        projection['pitch_down_deg']=90.0
        projection['rotation']=original.rotation(projection).tolist()
        step=cfg['context']['sample_step']
        before=round(cfg['context']['seconds_before']*fps/step)*step
        after=round(cfg['context']['seconds_after']*fps/step)*step
        indices=[i for i in range(target['frame']-before,target['frame']+after+1,step) if 0<=i<frame_count]
        if target['frame'] not in indices:raise ValueError('Exact selected frame omitted')
        clip=dict(id=target['id'],directory=str(out/'clips'/target['id']),reused=False,
                  source_video=str(video),source_sha256=source_sha,source_frame_index=target['frame'],
                  video_indices=indices,frame_count=len(indices),projection=projection,
                  prompt=copy.deepcopy(template['prompt']))
        clips.append(clip);target['clip']=clip['id'];targets.append(target)
    save(out/'effective_config.json',cfg)
    plan=dict(schema_version=2,pipeline='camera_frame_propainter_erp',source_video=str(video),
              source_sha256=source_sha,targets=targets,clips=clips)
    save(out/'plan.json',plan)
    original.prepare_new_clips(plan)
    for clip in clips:
        target=next(t for t in targets if t.get('clip')==clip['id'])
        raw=cv2.imread(target['original'])
        mx,my=crop_maps(clip['projection'],raw.shape[1],raw.shape[0])
        expected=cv2.remap(raw,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        center=cv2.imread(str(Path(clip['directory'])/'frames'/f'{clip["video_indices"].index(target["frame"]):05d}.png'))
        if not np.array_equal(center,expected):
            raise ValueError('Exact source/model center mismatch: '+clip['id'])
        first=cv2.imread(str(Path(clip['directory'])/'frames/00000.png'))
        for x in range(0,512,64):
            cv2.line(first,(x,0),(x,511),(120,120,120),1)
            cv2.putText(first,str(x),(x+2,14),cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1)
        for y in range(0,512,64):
            cv2.line(first,(0,y),(511,y),(120,120,120),1)
            cv2.putText(first,str(y),(2,y+14),cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1)
        p=clip['prompt'];x0,y0,x1,y1=p['box'];cv2.rectangle(first,(x0,y0),(x1,y1),(0,0,255),2)
        for x,y in p['points']:cv2.circle(first,(x,y),4,(255,0,255),-1)
        strip=np.zeros((32,512,3),'u1');cv2.putText(strip,'FIRST frame '+str(clip['video_indices'][0])+' -> selected '+str(target['frame']),
                        (8,23),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1)
        cards.append(np.vstack([strip,first]))
    blank=np.zeros_like(cards[0]);cards += [blank]*(6-len(cards))
    montage=np.vstack([np.hstack(cards[:3]),np.hstack(cards[3:6])])
    cv2.imwrite(str(out/'first-review.jpg'),montage,[cv2.IMWRITE_JPEG_QUALITY,92])
    save(out/'prepare.json',dict(state='ready_for_FIRST_prompt_review',targets=len(targets),
         exact_completed_displays_reused=sum('reused_display'in t for t in targets),new_clips=len(clips),
         original_model_center_pixels_exact=True,video_sha256=source_sha))
    print(json.dumps(read(out/'prepare.json')),flush=True)


def memory():
    values={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:','SwapFree:'))}
    return values


def tree_rss(root_pid):
    lines=subprocess.check_output(['ps','-eo','pid=,ppid=,rss='],text=True).splitlines()
    rows=[list(map(int,line.split())) for line in lines]
    owned={root_pid}
    for _ in range(12):
        expanded=owned|{pid for pid,ppid,rss in rows if ppid in owned}
        if expanded==owned:break
        owned=expanded
    return sum(rss*1024 for pid,ppid,rss in rows if pid in owned)


def guarded(root,name,command,env,deadline):
    initial=memory();start=time.monotonic()
    # A small display clip is bounded separately from full reconstruction:
    # one original model phase at a time, <=2GiB process-tree RSS and >=4GiB headroom.
    if initial['MemAvailable']<5*1024**3:
        raise RuntimeError('Display job waiting: available RAM below5GiB')
    record=dict(stage=name,command=command,deadline_s=deadline,state='running',
                initial_memory=initial,host_headroom_floor_bytes=4*1024**3,
                own_rss_limit_bytes=2*1024**3,peak_own_rss=0)
    with (root/(name+'.log')).open('x') as log:
        child=subprocess.Popen(command,stdout=log,stderr=log,env=env,start_new_session=True)
        record['pid']=child.pid;save(root/'model-state.json',record)
        reason=None;swap_samples=0
        try:
            while child.poll() is None:
                usage=memory();rss=tree_rss(child.pid)
                record['peak_own_rss']=max(record['peak_own_rss'],rss)
                if rss>record['own_rss_limit_bytes']:reason='own resident memory limit'
                if usage['MemAvailable']<record['host_headroom_floor_bytes']:reason='host headroom floor'
                swap_samples=swap_samples+1 if usage['SwapFree']<initial['SwapFree']-64*1024**2 else 0
                if swap_samples>=3:reason='swap growth'
                if time.monotonic()-start>deadline:reason='finite deadline'
                if reason:raise RuntimeError('Display safety stop: '+reason)
                time.sleep(.5)
            if child.returncode:raise RuntimeError('Original model phase failed: '+name)
            record.update(state='complete',returncode=child.returncode,seconds=time.monotonic()-start)
        except BaseException as error:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            record.update(state='stopped',reason=str(error),returncode=child.returncode,seconds=time.monotonic()-start)
            raise
        finally:save(root/(name+'-receipt.json'),record);save(root/'model-state.json',record)


def models(root):
    out=output(root)
    review=read(out/'prompt-review.json')
    plan=read(out/'plan.json')
    if not review['all_FIRST_frames_reviewed'] or set(review['prompts'])!={c['id'] for c in plan['clips']}:
        raise ValueError('Missing actual FIRST source prompt review')
    for clip in plan['clips']:clip['prompt']=review['prompts'][clip['id']]
    save(out/'plan.json',plan)
    sys.path.insert(0,str(root/'release/code'))
    from spacewatch_pipeline.gpu import lease
    with lease(timeout=120,thread_id=THREAD) as gpu:
        save(out/'gpu-lease.json',gpu)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu['uuid'])
        runner=str(root/'original_models/run_env.sh')
        complete=[]
        for clip in plan['clips']:
            report=Path(clip['directory'])/'tracking_report.json'
            if not report.exists():break
            value=read(report)
            if value.get('status')!='complete' or value['prompt']!=clip['prompt'] or len(value['rows'])!=clip['frame_count']:
                break
            if value['checkpoint_sha256']!=sha(read(out/'effective_config.json')['sam']['checkpoint']):break
            complete.append(dict(path=str(report),sha256=sha(report),seconds=value['elapsed_seconds']))
        if len(complete)==len(plan['clips']):
            save(out/'sam-recovery.json',dict(complete_tracking_reports=complete,
                same_source_frames_prompts_checkpoint=True,source_model_recomputed=False,
                reason='Original SAM completed all five clips; display wrapper then lacked subprocess.STDOUT. Only subsequent ProPainter phases are resumed.'))
        else:
            guarded(out,'sam',['bash',runner,str(root/'sam_phase.py'),str(root)],env,600)
        for index,clip in enumerate(plan['clips']):
            guarded(out,'propainter-'+str(index),['bash',runner,
                str(root/'original_models/propainter_stage.py'),str(out),clip['id']],env,600)
    save(out/'models.json',dict(state='complete',new_clips=len(plan['clips']),
         original_sam_and_propainter_functions_unchanged=True,phases_isolated_for_ram=True))


def export(root):
    import cv2
    import numpy as np
    sys.path.insert(0,str(OLD))
    from capture_adapter import mask_rays
    out=output(root);plan=read(out/'plan.json');cfg=read(out/'effective_config.json')
    rows=[];cards=[]
    for target in plan['targets']:
        original=cv2.imread(target['original']);h,w=original.shape[:2]
        if sha(target['original'])!=target['original_sha256']:raise ValueError('Original display input mutated')
        if 'reused_display' in target:
            completed=cv2.imread(target['reused_display'])
            mask=cv2.imread(str(OLD/'render02/masks'/(target['id']+'.png')),0)>0
            if not np.array_equal(original[~mask],completed[~mask]):raise ValueError('Old mask-only output contract failed')
            record=dict(target,reused=True,output=target['reused_display'],
                        output_sha256=sha(target['reused_display']),outside_mask_equal=True)
        else:
            clip=next(c for c in plan['clips'] if c['id']==target['clip'])
            folder=Path(clip['directory']);i=clip['video_indices'].index(target['frame'])
            restored=cv2.imread(str(folder/'propainter_results/frames/frames'/f'{i:04d}.png'))
            small_mask=cv2.imread(str(folder/'masks'/f'{i:05d}.png'),0)
            if restored is None or small_mask is None:raise ValueError('Incomplete original model outputs')
            if small_mask[0].any() or small_mask[-1].any() or small_mask[:,0].any() or small_mask[:,-1].any():
                raise ValueError('Photographer mask touches crop edge')
            camera=mask_rays((h,w))@np.asarray(clip['projection']['rotation'])
            z=camera[...,2];t=np.tan(np.radians(clip['projection']['horizontal_and_vertical_fov_deg']/2))
            xy=camera[...,:2]/np.maximum(z[...,None],1e-8)
            mx=((xy[...,0]/t+1)*256-.5).astype('f4');my=((xy[...,1]/t+1)*256-.5).astype('f4')
            mask=(cv2.remap(small_mask,mx,my,cv2.INTER_NEAREST)>0)&(z>0)&(abs(xy[...,0])<=t)&(abs(xy[...,1])<=t)
            sampled=cv2.remap(restored,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            alpha=np.clip(cv2.distanceTransform(mask.astype('u1'),cv2.DIST_L2,3)/cfg['erp_feather_pixels'],0,1)
            completed=np.rint(original*(1-alpha[...,None])+sampled*alpha[...,None]).clip(0,255).astype('u1')
            if not np.array_equal(original[~mask],completed[~mask]):raise ValueError('Outside photographer mask modified')
            path=out/'images'/(target['view_id']+'.png');path.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(path),completed)
            record=dict(target,reused=False,output=str(path),output_sha256=sha(path),outside_mask_equal=True)
            del camera,xy,mx,my,sampled,alpha
        record.update(original_size=[w,h],edited_fraction=float(mask.mean()))
        mask_path=out/'native-masks'/(target['view_id']+'.png');mask_path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(mask_path),mask.astype('u1')*255);record['mask']=str(mask_path)
        rows.append(record)
        # Native picture inspection remains server-only. Fixed lower ERP strips
        # are review aids, not an algorithmic region or a new removal mask.
        before=cv2.resize(original,(768,384));after=cv2.resize(completed,(768,384))
        cards.append(np.hstack([before,after]))
    montage=np.vstack(cards)
    cv2.imwrite(str(out/'review-all.jpg'),montage,[cv2.IMWRITE_JPEG_QUALITY,92])
    save(out/'export.json',dict(state='ready_for_visual_review',rows=rows,source_rgb_unchanged=True,
          same_ten_views=True,display_only=True,original_model_method='SAM2.1+ProPainter'))
    print('Exported10 display images for review',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','models','export']);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    if args.stage in {'prepare','export'}:
        import cv2
        cv2.setNumThreads(4)
    globals()[args.stage](args.root.resolve())
