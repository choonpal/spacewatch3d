"""Publish source-bound, reviewed photographer-only display inpainting.

Original images remain available. Detection RGB, geometry and selection are never
edited. A new selection cannot silently reuse a different frame's restored image.
"""
import copy
import os
from pathlib import Path
import shutil
import numpy as np
from PIL import Image
from .io import read,sha


def apply_display(manifest,bundle,exports,review):
    bundle=Path(bundle)
    result=read(exports);approval=read(review)
    if approval.get('all_outputs_reviewed') is not True:
        raise ValueError('Photographer display outputs require actual visual review')
    targets={row['view_id']:row for row in result['rows']}
    if set(approval.get('view_ids',[]))!=set(targets):
        raise ValueError('Display review and generated frame set differ')
    views={v['id']:v for c in manifest['captures'] for v in c['views']}
    if not set(targets)<=set(views):
        raise ValueError('Inpainting refers to a stale selected viewpoint')
    frozen={key:copy.deepcopy(manifest.get(key)) for key in ['changes','keypoint_changes']}
    assets=set(manifest['assets']);records=[]
    def place(source,relative):
        path=bundle/relative;path.parent.mkdir(exist_ok=True,parents=True)
        if path.exists():
            if sha(path)!=sha(source):raise ValueError('Different display output already exists')
        else:
            try:os.link(source,path)
            except OSError:shutil.copy2(source,path)
        assets.add(relative)
        return '/pipeline-assets/'+relative
    for name,row in targets.items():
        view=views[name]
        raw=bundle/view['image'][len('/pipeline-assets/'):]
        if view['source_frame']['source_frame_index']!=row['frame'] or sha(raw)!=row['original_sha256']:
            raise ValueError('Restored image is not the selected source frame: '+name)
        if sha(row['output'])!=row['output_sha256'] or row['outside_mask_equal'] is not True:
            raise ValueError('Unverified inpainted output: '+name)
        before=np.asarray(Image.open(raw).convert('RGB'))
        after=np.asarray(Image.open(row['output']).convert('RGB'))
        mask=np.asarray(Image.open(row['mask']).convert('L'))>0
        if before.shape!=after.shape or mask.shape!=before.shape[:2]:
            raise ValueError('Native panorama resolution changed')
        if not np.array_equal(before[~mask],after[~mask]):
            raise ValueError('Pixels outside the photographer mask changed')
        view['original_image']=view['image']
        view['image']=place(row['output'],'display-images/'+name+'.png')
        thumb=bundle/'display-images'/(name+'.thumbnail.jpg')
        image=Image.fromarray(after);image.thumbnail((480,240))
        image.save(thumb,quality=90)
        assets.add(thumb.relative_to(bundle).as_posix())
        view['thumbnail']='/pipeline-assets/'+thumb.relative_to(bundle).as_posix()
        view['image_provenance']=dict(method='SAM2.1+ProPainter',display_only=True,
            source_frame_index=row['frame'],original_sha256=row['original_sha256'],
            output_sha256=row['output_sha256'],outside_mask_byte_equal=True,
            original_resolution=[before.shape[1],before.shape[0]],reused_exact_result=row['reused'],
            synthetic_mask_only=True,ordinary_people_not_targeted=True)
        records.append(dict(view_id=name,**view['image_provenance']))
    manifest['assets']=sorted(assets)
    manifest['viewer_person_removal']=dict(method='SAM2.1+ProPainter',display_only=True,
        ordinary_people_not_targeted=True,targets=len(records),native_resolution_preserved=True,
        original_evidence_unchanged=True,review_sha256=sha(review),
        quality='Synthesized background inside photographer mask; some blur may remain. Not original observation.')
    manifest['image_origin']='original_capture_with_photographer_mask_only_display_inpainting'
    if any(manifest.get(key)!=value for key,value in frozen.items()):
        raise ValueError('Photographer display modified change decisions')
    return records
