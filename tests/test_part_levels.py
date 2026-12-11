"""Ensure absent-part conventions do not masquerade as GT-present performance."""
import unittest

from tools.analysis.analyze_parts import summarize_parts


def row(identity, gt, pred, inter, union, iou):
    return {'object_id':identity,'category':'Airplane','part':0,'gt_points':gt,
            'pred_points':pred,'intersection':inter,'union':union,'iou':iou}


class PartLevelTests(unittest.TestCase):
    def test_present_and_all_object_means_can_move_in_opposite_directions(self):
        xyz=[row('a',2,2,1,3,1/3),row('b',0,0,0,0,1)]
        normals=[row('a',2,2,2,2,1),row('b',0,1,0,1,0)]
        table,paired=summarize_parts(xyz,normals)
        r=table[0]
        self.assertEqual(r['gt_present_objects'],1)
        self.assertEqual(r['gt_absent_objects'],1)
        self.assertAlmostEqual(r['xyz_mean_iou_present'],1/3)
        self.assertAlmostEqual(r['normal_mean_iou_present'],1)
        self.assertGreater(r['delta_mean_iou_present_pp'],0)
        self.assertLess(r['delta_mean_iou_all_pp'],0)
        self.assertEqual(r['normal_false_present'],1)
        self.assertEqual(len(paired),2)

    def test_unobserved_parts_stay_missing_and_gt_mismatch_is_rejected(self):
        table,_=summarize_parts([row('a',0,0,0,0,1)],[row('a',0,0,0,0,1)])
        self.assertIsNone(table[0]['xyz_mean_iou_present'])
        self.assertIsNone(table[0]['delta_mean_iou_present_pp'])
        self.assertIsNone(table[0]['xyz_pooled_iou'])
        with self.assertRaisesRegex(ValueError,'GT point counts'):
            summarize_parts([row('a',0,0,0,0,1)],[row('a',1,0,0,1,0)])

    def test_duplicates_are_rejected(self):
        x=row('a',2,2,2,2,1)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            summarize_parts([x,x],[x,x])


if __name__=='__main__':
    unittest.main()
