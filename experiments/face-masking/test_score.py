import unittest

from PIL import Image

import score


class Scoring(unittest.TestCase):
    def test_points(self):
        red, green = (0, 0, 10, 10), (20, 0, 30, 10)
        def run(*boxes):
            return score.evaluate([red], [green], boxes, (40, 10))['score']
        self.assertEqual(run(), 0)
        self.assertEqual(run(red), 100)
        self.assertEqual(run((0, 0, 5, 10)), 50)
        self.assertEqual(run(red, green, green), 110)
        self.assertEqual(run(red, red), 95)
        self.assertEqual(run(red, (10, 0, 20, 10)), 99)
        self.assertEqual(run(red, (10, 0, 40, 10)), 100)
        self.assertEqual(run(red, (20, 0, 25, 10)), 105)
        self.assertAlmostEqual(run((0, 0, 30, 10)), 100 / 3)

    def test_preview(self):
        image = Image.new('RGB', (50, 30))
        image.paste((255, 38, 0), (0, 1, 18, 21))
        image.paste((0, 249, 0), (33, 4, 50, 22))
        image.putpixel((24, 23), (255, 38, 0))
        self.assertEqual(score.targets(image), ([(0, 1, 18, 21)], [(33, 4, 50, 22)]))


if __name__ == '__main__':
    unittest.main()
