"""Kết hợp mask: bù tán/gốc bị thiếu, bỏ vật nổi bật không phải cây."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.tree_fusion import fuse

SKY, TREE, GRASS, ANIMAL = 2, 4, 9, 126


class FusionTests(unittest.TestCase):
    def setUp(self):
        # Tán, thân, bụi cây xa thân và một con vật trên nền trời/cỏ, ảnh 160x160.
        labels = np.full((160, 160), SKY)
        labels[120:] = GRASS
        labels[20:80, 40:120] = TREE
        labels[80:130, 75:85] = TREE
        labels[110:125, 140:155] = ANIMAL
        self.labels = labels
        self.probabilities = np.eye(150, dtype=np.float32)[labels].transpose(2, 0, 1)
        self.rgb = np.zeros((160, 160, 3), np.uint8)
        self.rgb[labels == SKY] = (150, 200, 250)
        self.rgb[labels == TREE] = (30, 90, 30)

    def result(self, alpha, second=None):
        """second: mask của lượt hai; None nghĩa là không được gọi lượt hai."""
        def segment(scene):
            self.assertIsNotNone(second, "Không cần chạy BiRefNet lần hai.")
            self.scene = scene
            return second.astype(np.float32)
        return fuse(alpha.astype(np.float32), self.probabilities, self.rgb, segment)

    def test_adds_missing_trunk_and_removes_animal(self):
        alpha = self.labels == ANIMAL
        alpha[20:80, 40:120] = True
        result = self.result(alpha)
        self.assertGreater(result[82:126, 78:82].min(), .9)
        self.assertGreater(result[25:75, 45:115].min(), .9)
        self.assertEqual(result[108:127, 138:157].max(), 0)

    def test_adds_missing_canopy(self):
        alpha = np.zeros((160, 160))
        alpha[60:130, 75:85] = 1
        self.rgb[60:130, 75:85] = (120, 110, 100)  # Chỉ lấy được thân gỗ.
        self.assertGreater(self.result(alpha)[25:75, 45:115].min(), .9)

    def test_wrong_salient_object_uses_tree(self):
        result = self.result(self.labels == ANIMAL, self.labels == ANIMAL)  # Cả hai lượt đều sai.
        self.assertGreater(result[25:125, 78:82].min(), .9)
        self.assertEqual(result[108:127, 138:157].max(), 0)

    def test_second_look_hides_other_objects(self):
        self.rgb[self.labels == ANIMAL] = (200, 0, 0)
        tree = self.labels == TREE
        result = self.result(self.labels == ANIMAL, tree)
        self.assertTrue((self.scene[112:123, 142:153] == 235).all())
        self.assertGreater(result[tree].min(), .9)
        self.assertEqual(result[108:127, 138:157].max(), 0)

    def test_sharp_edge_keeps_neighbour_tree_out(self):
        alpha = self.labels == TREE
        self.probabilities[:, 10:80, 120:155] = 0
        self.probabilities[TREE, 10:80, 120:155] = 1
        self.rgb[10:80, 120:155] = (30, 90, 30)
        self.rgb[alpha] = (40, 120, 40)
        self.assertLess(self.result(alpha)[15:75, 128:150].max(), .1)

    def test_without_tree_keeps_original_mask(self):
        self.probabilities[TREE] = 0
        alpha = (self.labels == ANIMAL).astype(np.float32)
        np.testing.assert_array_equal(self.result(alpha), alpha)

    def test_large_image_keeps_size(self):
        self.rgb = np.kron(self.rgb, np.ones((8, 10, 1), np.uint8))
        result = self.result(np.zeros((1280, 1600)), np.zeros((1024, 819)).T[:819, :1024])
        self.assertEqual(result.shape, (1280, 1600))
        self.assertGreater(result[640, 800], .9)


if __name__ == '__main__':
    unittest.main()
