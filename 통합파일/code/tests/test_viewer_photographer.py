import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from spacewatch_pipeline.viewer_photographer import apply_display


class PhotographerDisplayContract(unittest.TestCase):
    def make_case(self, root, outside=False, wrong_frame=False, approved=True):
        raw=np.full((16,32,3),100,'u1');clean=raw.copy()
        mask=np.zeros((16,32),'u1');mask[12:,5:12]=255
        clean[mask>0]=140
        if outside:clean[0,0]=0
        for name,image in [('raw.png',raw),('clean.png',clean),('mask.png',mask)]:
            Image.fromarray(image).save(root/name)
        sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        manifest=dict(captures=[dict(views=[dict(id='selected',image='/pipeline-assets/raw.png',
            source_frame=dict(source_frame_index=42))])],assets=['raw.png'],
            changes=dict(candidates=5),keypoint_changes=dict(displayed_erp_boxes=2))
        row=dict(view_id='selected',frame=43 if wrong_frame else 42,
            original_sha256=sha(root/'raw.png'),output=str(root/'clean.png'),
            output_sha256=sha(root/'clean.png'),mask=str(root/'mask.png'),
            outside_mask_equal=True,reused=False)
        exports=root/'export.json';exports.write_text(json.dumps(dict(rows=[row])))
        review=root/'review.json';review.write_text(json.dumps(dict(
            all_outputs_reviewed=approved,view_ids=['selected'])))
        return manifest,exports,review

    def test_display_only_raw_and_decisions_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);manifest,exports,review=self.make_case(root)
            raw=(root/'raw.png').read_bytes()
            records=apply_display(manifest,root,exports,review)
            view=manifest['captures'][0]['views'][0]
            self.assertEqual(view['original_image'],'/pipeline-assets/raw.png')
            self.assertEqual(view['image'],'/pipeline-assets/display-images/selected.png')
            self.assertEqual((root/'raw.png').read_bytes(),raw)
            self.assertEqual(manifest['changes'],dict(candidates=5))
            self.assertEqual(manifest['keypoint_changes'],dict(displayed_erp_boxes=2))
            self.assertTrue(records[0]['ordinary_people_not_targeted'])

    def test_reject_pixels_outside_photographer_mask(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);case=self.make_case(root,outside=True)
            with self.assertRaisesRegex(ValueError,'outside'):
                apply_display(case[0],root,case[1],case[2])

    def test_reject_wrong_physical_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);case=self.make_case(root,wrong_frame=True)
            with self.assertRaisesRegex(ValueError,'selected source frame'):
                apply_display(case[0],root,case[1],case[2])

    def test_review_is_required(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);case=self.make_case(root,approved=False)
            with self.assertRaisesRegex(ValueError,'visual review'):
                apply_display(case[0],root,case[1],case[2])


if __name__=='__main__':unittest.main()
