"""Display-only transfer of existing After evidence onto its selected ERP.

No detector decision changes. Registered camera rotations remove rotational
offset; reciprocal image correspondence accounts for the remaining translation.
An annotation is not placed when the current image does not support the transfer.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import numpy as np

UPRIGHT = np.array([[1.,0,0,0],[0,0,1.,0],[0,-1.,0,0],[0,0,0,1.]])


def semantic_sources(manifest,input_manifest,capture_config):
    """Bind only already-produced labels of the exact selected native frame."""
    inputs=json.loads(Path(input_manifest).read_text());result={}
    after=inputs['after'];config=next(c for c in capture_config if c['id']==after['id'])
    source_manifest=Path(config['source_run'])/'input/manifest.json'
    frames=json.loads(source_manifest.read_text())['frames']
    lookup={frame['source_frame_index']:i for i,frame in enumerate(frames)}
    for capture in manifest['captures']:
        if capture['id']!=after['id']:continue
        for view in capture['views']:
            native=view['source_frame']['source_frame_index']
            if native not in lookup:continue
            path=Path(input_manifest).parent/'after/segmentation'/f'{lookup[native]:05d}.npz'
            if not path.is_file():continue
            result[view['id']]=dict(path=str(path),labels=after['segmentation_labels'],
                source_frame_index=native,source_manifest=str(source_manifest),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return result


def semantic_annotation(source,label,view,pose,point=None):
    import cv2
    if label not in source['labels']:return None
    path=Path(source['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=source['sha256']:
        raise ValueError('Selected-frame semantic input changed')
    if source['source_frame_index']!=view['source_frame']['source_frame_index']:
        raise ValueError('Semantic display source is not the selected physical frame')
    with np.load(path,allow_pickle=False) as values:
        mask=(values['class_id']==source['labels'].index(label)+1)&~values['person'].astype(bool)
    count,components,stats,centers=cv2.connectedComponentsWithStats(mask.astype('u1'),8)
    options=[]
    expected=None
    if point is not None:
        expected=(np.asarray(point)-pose[:3,3])@pose[:3,:3]
        expected/=max(np.linalg.norm(expected),1e-9)
    h,w=mask.shape
    for i in range(1,count):
        x,y,bw,bh,area=stats[i]
        if area<32:continue
        cx,cy=centers[i];lon=((cx+.5)/w-.5)*2*np.pi;lat=((cy+.5)/h-.5)*np.pi
        direction=np.array([np.cos(lat)*np.sin(lon),np.sin(lat),np.cos(lat)*np.cos(lon)])
        score=float(direction@expected) if expected is not None else float(area/mask.size)
        t=np.linspace(0,1,24)
        pixels=np.concatenate([np.c_[x+t*bw,t*0+y],np.c_[t*0+x+bw,y+t*bh],
                               np.c_[x+bw-t*bw,t*0+y+bh],np.c_[t*0+x,y+bh-t*bh]])
        angles=np.c_[((pixels[:,0]+.5)/w-.5)*360,-((pixels[:,1]+.5)/h-.5)*180]
        options.append((score,angles,area))
    if not options:return None
    score,angles,area=max(options,key=lambda item:item[0])
    if expected is not None and score<np.cos(np.radians(45)):return None
    return dict(angular_samples=angles.tolist(),display_origin='exact_selected_source_semantic_component',
        correspondence=dict(status='supported',method='exact_frame_label_and_existing_event_direction',
                            labeled_pixels=int(area),source_frame_index=source['source_frame_index'],
                            semantic_sha256=source['sha256']))


def rotation(matrix):
    value = np.asarray(matrix, float)[:3,:3]
    u, _, vt = np.linalg.svd(value)
    result = u @ vt
    if np.linalg.det(result) < 0:
        raise ValueError('Reflected camera rotation')
    return result


def selected_pose(view, anchor, registration):
    region = int(anchor['region'][1:])
    common = (np.asarray(registration['region_matrices'][1][region]) @
              np.asarray(registration['common_from_world'][1]) @ UPRIGHT @
              np.asarray(view['pose']))
    common[:3,:3] = rotation(common)
    if not np.allclose(common[:3,3], anchor['common_position'], atol=1e-5):
        raise ValueError('Selected camera/common-frame disagreement')
    return common


def erp_maps(shape, K, face_rotation, camera_rotation):
    height, width = shape
    y, x = np.mgrid[:height,:width]
    rays = np.stack([x,y,np.ones_like(x)], -1) @ np.linalg.inv(K).T
    local = rays @ face_rotation.T @ camera_rotation
    local /= np.maximum(np.linalg.norm(local,axis=-1,keepdims=True),1e-12)
    return local


def angular_outline(bounds, K, face_rotation, camera_rotation):
    x0,y0,x1,y1 = bounds
    t = np.linspace(0,1,24)
    pixels = np.concatenate([np.c_[x0+t*(x1-x0),t*0+y0],
        np.c_[t*0+x1,y0+t*(y1-y0)],np.c_[x1-t*(x1-x0),t*0+y1],
        np.c_[t*0+x0,y1-t*(y1-y0)]])
    rays = np.c_[pixels,np.ones(len(pixels))] @ np.linalg.inv(K).T @ face_rotation.T @ camera_rotation
    return np.degrees(np.c_[np.arctan2(rays[:,0],rays[:,2]),
        -np.arctan2(rays[:,1],np.hypot(rays[:,0],rays[:,2]))]).round(6).tolist()


def transfer_bbox(source, target, bbox, size=384):
    import cv2
    h,w = source.shape[:2]
    if target.shape[:2] != (h,w):
        raise ValueError('Correspondence views must have equal dimensions')
    src = cv2.resize(cv2.cvtColor(source,cv2.COLOR_BGR2GRAY),(size,size))
    dst = cv2.resize(cv2.cvtColor(target,cv2.COLOR_BGR2GRAY),(size,size))
    feature_box,feature_quality=feature_transfer(src,dst,
        np.asarray(bbox)*np.array([size/w,size/h,size/w,size/h]))
    if feature_box is not None:
        return (np.asarray(feature_box)*np.array([w/size,h/size,w/size,h/size])).tolist(),feature_quality
    algorithm = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward = algorithm.calc(src,dst,None)
    backward = algorithm.calc(dst,src,None)
    x0,y0,x1,y1 = np.asarray(bbox)*np.array([size/w,size/h,size/w,size/h])
    xx,yy = np.meshgrid(np.linspace(x0,x1-1,16),np.linspace(y0,y1-1,16))
    points = np.c_[xx.ravel(),yy.ravel()].astype('f4')
    def sample(array, positions):
        return cv2.remap(array,positions[:,0,None],positions[:,1,None],
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(len(positions),-1)
    displacement = sample(forward,points)
    current = points+displacement
    error = np.linalg.norm(displacement+sample(backward,current),axis=1)
    brightness = abs(sample(src,points)[:,0].astype(float)-sample(dst,current)[:,0].astype(float))
    valid = ((current>=1).all(1)&(current<size-1).all(1)&(error<=2.5)&(brightness<=55))
    fraction = float(valid.mean())
    if valid.sum()<24 or fraction<.30:
        return None,dict(status='unsupported_current_image',consistent_fraction=fraction)
    shift = np.median(displacement[valid],axis=0)
    # Preserve the source rectangle's extent; robust flow moves the actual object.
    # A failed/no-correspondence source cannot create a box in an unrelated view.
    result = np.asarray([x0,y0,x1,y1])+np.tile(shift,2)
    result[[0,2]] *= w/size; result[[1,3]] *= h/size
    result[[0,2]] = np.clip(result[[0,2]],0,w-1)
    result[[1,3]] = np.clip(result[[1,3]],0,h-1)
    if result[2]-result[0]<4 or result[3]-result[1]<4:
        return None,dict(status='outside_current_view',consistent_fraction=fraction)
    return result.tolist(),dict(status='supported',consistent_fraction=fraction,
        median_cycle_error_px=float(np.median(error[valid])),flow_grid=size,
        shift_pixels=(shift*np.array([w/size,h/size])).tolist())


def feature_transfer(source,target,bbox):
    """Large parallax: mutual local features followed by a robust object-local fit."""
    import cv2
    sift=cv2.SIFT_create(nfeatures=2000,contrastThreshold=.015)
    a,da=sift.detectAndCompute(source,None);b,db=sift.detectAndCompute(target,None)
    if da is None or db is None or len(a)<6 or len(b)<6:return None,None
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    forward=[m for pair in matcher.knnMatch(da,db,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance]
    reverse={m.queryIdx:m.trainIdx for pair in matcher.knnMatch(db,da,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance}
    x0,y0,x1,y1=bbox
    matches=[m for m in forward if reverse.get(m.trainIdx)==m.queryIdx
             and x0<=a[m.queryIdx].pt[0]<=x1 and y0<=a[m.queryIdx].pt[1]<=y1]
    if len(matches)<6:return None,None
    p=np.float32([a[m.queryIdx].pt for m in matches]);q=np.float32([b[m.trainIdx].pt for m in matches])
    affine,inliers=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=3.,
                                            maxIters=3000,confidence=.995)
    if affine is None:return None,None
    mask=inliers.ravel()>0;fraction=float(mask.mean())
    spread=np.ptp(p[mask],axis=0) if mask.any() else np.zeros(2)
    scale=float(np.linalg.norm(affine[0,:2]));angle=float(np.degrees(np.arctan2(affine[1,0],affine[0,0])))
    if mask.sum()<5 or fraction<.5 or min(spread)<10 or not .5<scale<2 or abs(angle)>25:
        return None,None
    corners=np.float32([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
    moved=corners@affine[:,:2].T+affine[:,2]
    bounds=[moved[:,0].min(),moved[:,1].min(),moved[:,0].max(),moved[:,1].max()]
    bounds=np.clip(bounds,0,source.shape[0]-1)
    if (bounds[2]-bounds[0])*(bounds[3]-bounds[1])>.6*source.size:return None,None
    error=np.linalg.norm(p@affine[:,:2].T+affine[:,2]-q,axis=1)
    return bounds.tolist(),dict(status='supported',method='mutual_SIFT_object_local_RANSAC',
        consistent_fraction=fraction,inlier_matches=int(mask.sum()),mutual_matches=len(matches),
        median_cycle_error_px=float(np.median(error[mask])),feature_spread_px=spread.tolist(),
        scale=scale,rotation_deg=angle)


class PhotoTransfer:
    def __init__(self, bundle, detection_root, registration, audit=None,debug=None,semantics=None):
        self.bundle, self.root = Path(bundle), Path(detection_root)
        self.registration, self.audit = registration, audit if audit is not None else []
        self.images = {}
        self.debug=Path(debug) if debug else None
        self.semantics=semantics or {}

    def __call__(self, photo, source_view, selected, anchor):
        import cv2
        source = cv2.imread(str(self.root/photo['image']))
        path = self.bundle/selected['image'][len('/pipeline-assets/'):]
        if str(path) not in self.images:
            self.images[str(path)] = cv2.imread(str(path))
        original = self.images[str(path)]
        if source is None or original is None:
            raise ValueError('Missing actual original source/selected RGB for viewer correspondence')
        pose = selected_pose(selected,anchor,self.registration)
        semantic=self.semantics.get(selected['id'])
        if semantic and photo.get('target_label'):
            result=semantic_annotation(semantic,photo['target_label'],selected,pose,photo.get('target_point'))
            if result is not None:
                self.audit.append(dict(source=source_view['id'],selected=selected['id'],**result['correspondence']))
                return result
        with np.load(self.root/'views'/(source_view['id']+'.npz'),allow_pickle=False) as values:
            region = int(anchor['region'][1:])
            face = values['region_poses'][region] if 'region_poses' in values else values['pose']
        face_rotation = rotation(face)
        h,w = source.shape[:2]
        ih,iw = source_view['inference_size'][1],source_view['inference_size'][0]
        K = np.asarray(source_view['K'],float).copy()
        K[0] *= w/iw; K[1] *= h/ih
        K[0,2] += .5*w/iw-.5; K[1,2] += .5*h/ih-.5
        directions = erp_maps((h,w),K,face_rotation,pose[:3,:3])
        mx=((np.arctan2(directions[...,0],directions[...,2])/(2*np.pi)+.5)*original.shape[1]-.5).astype('f4')
        my=np.clip((np.arcsin(np.clip(directions[...,1],-1,1))/np.pi+.5)*original.shape[0]-.5,0,original.shape[0]-1).astype('f4')
        target = cv2.remap(original,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        bbox, quality = transfer_bbox(source,target,photo['bbox'])
        if self.debug:
            self.debug.mkdir(exist_ok=True,parents=True)
            before,after=source.copy(),target.copy()
            x0,y0,x1,y1=map(lambda x:int(round(x)),photo['bbox'])
            cv2.rectangle(before,(x0,y0),(x1,y1),(0,0,255),3)
            if bbox is not None:
                a,b,c,d=map(lambda x:int(round(x)),bbox);cv2.rectangle(after,(a,b),(c,d),(0,0,255),3)
            cv2.imwrite(str(self.debug/(source_view['id']+'-'+selected['id']+'.jpg')),np.hstack([before,after]))
        self.audit.append(dict(source=source_view['id'],selected=selected['id'],**quality))
        if bbox is None:
            return None
        return dict(angular_samples=angular_outline(bbox,K,face_rotation,pose[:3,:3]),
                    display_origin='registered_rotation_and_reciprocal_same_epoch_image_correspondence',
                    correspondence=quality,selected_crop_bbox=bbox)


class SubprocessPhotoTransfer:
    """Keep OpenCV in its installed quality runtime, outside the geometry runtime."""
    def __init__(self,bundle,root,registration,output,python,audit,semantics=None):
        self.bundle,self.root,self.registration=Path(bundle),Path(root),registration
        self.output,self.python,self.audit=Path(output),python,audit
        self.output.mkdir(exist_ok=True)
        self.semantics=semantics or {}

    def __call__(self,photo,metadata,selected,anchor):
        minimal={k:photo[k] for k in ['image','width','height','bbox','frame_id','target_label','target_point'] if k in photo}
        task=dict(bundle=str(self.bundle),root=str(self.root),registration=self.registration,
                  photo=minimal,metadata=metadata,selected=selected,anchor=anchor,semantics=self.semantics)
        identity=hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest()
        request=self.output/(identity+'.json');response=self.output/(identity+'.result.json')
        request.write_text(json.dumps(task))
        env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
        subprocess.run([self.python,'-m','spacewatch_pipeline.viewer_annotations',
                        str(request),str(response)],env=env,check=True,timeout=60)
        result=json.loads(response.read_text())
        self.audit.extend(result['audit'])
        return result['annotation']


if __name__=='__main__':
    import cv2
    cv2.setNumThreads(4)
    request=json.loads(Path(sys.argv[1]).read_text());audit=[]
    transfer=PhotoTransfer(request['bundle'],request['root'],request['registration'],audit,semantics=request.get('semantics'))
    value=transfer(request['photo'],request['metadata'],request['selected'],request['anchor'])
    Path(sys.argv[2]).write_text(json.dumps(dict(annotation=value,audit=audit)))
