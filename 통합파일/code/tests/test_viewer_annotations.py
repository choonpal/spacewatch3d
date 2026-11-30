import unittest
import hashlib
from pathlib import Path
import tempfile
import numpy as np
from spacewatch_pipeline.viewer_annotations import angular_outline,rotation,transfer_bbox,semantic_annotation


class AnnotationContract(unittest.TestCase):
    def test_forward_camera_angles(self):
        K=np.array([[100,0,100],[0,100,100],[0,0,1.]])
        angles=np.asarray(angular_outline([90,90,110,110],K,np.eye(3),np.eye(3)))
        self.assertLess(abs(angles.mean(0)).max(),.1)
        self.assertLess(abs(angles).max(),6)

    def test_rotation_normalises_scale(self):
        self.assertTrue(np.allclose(rotation(np.eye(4)*2),np.eye(3)))

    def test_translation_is_measured_not_blind_bbox_reuse(self):
        import cv2
        random=np.random.RandomState(42)
        source=(random.rand(384,384,3)*255).astype('u1')
        source=cv2.GaussianBlur(source,(5,5),0)
        target=cv2.warpAffine(source,np.float32([[1,0,9],[0,1,-5]]),(384,384))
        bbox,info=transfer_bbox(source,target,[100,100,200,200])
        self.assertIsNotNone(bbox)
        self.assertTrue(np.allclose(bbox,[109,95,209,195],atol=2),bbox)
        self.assertEqual(info['status'],'supported')

    def test_incompatible_image_not_given_a_box(self):
        source=np.full((384,384,3),255,'u1')
        target=np.zeros_like(source)
        bbox,info=transfer_bbox(source,target,[100,100,200,200])
        self.assertIsNone(bbox)
        self.assertEqual(info['status'],'unsupported_current_image')

    def test_selected_person_label_is_not_the_photographer_mask(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'labels.npz'
            classes=np.zeros((64,128),'u1');classes[28:40,60:70]=1;classes[52:64,30:70]=1
            photographer=np.zeros_like(classes);photographer[52:64,30:70]=1
            np.savez(path,class_id=classes,person=photographer)
            source=dict(path=str(path),labels=['person'],source_frame_index=42,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            view=dict(source_frame=dict(source_frame_index=42))
            result=semantic_annotation(source,'person',view,np.eye(4),[0,0,1])
            self.assertEqual(result['correspondence']['labeled_pixels'],120)
            self.assertLess(abs(np.asarray(result['angular_samples'])[:,1]).max(),25)
            view['source_frame']['source_frame_index']=43
            with self.assertRaisesRegex(ValueError,'physical frame'):
                semantic_annotation(source,'person',view,np.eye(4),[0,0,1])


if __name__=='__main__': unittest.main()
