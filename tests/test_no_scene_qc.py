"""The Annotate tab on an experiment without flyhostel/validation/scene_qc.csv (Prepare scenes not run yet): boxes,
scenes and uncertain frames answer instead of 500 (`_cached_scenes` unpacked None, TypeError, until v1.20.0).
python -m unittest tests.test_no_scene_qc"""
import os
import unittest

from idtrackerai_validator_server import box_annotations as ba
from tests import test_accept_easy

EXPERIMENT = test_accept_easy.EXPERIMENT


class NoSceneQcTest(unittest.TestCase):

    setUp = test_accept_easy.AcceptEasyTest.setUp
    tearDown = test_accept_easy.AcceptEasyTest.tearDown

    def _remove(self):
        os.remove(os.path.join(self.basedir, "flyhostel", "validation", "scene_qc.csv"))
        ba._scene_cache.clear()

    def test_boxes_without_scene_qc(self):
        self._remove()
        for query in ("", "?continuity=1", "?continuity=2", "?continuity=2&split=1", "?proposal=continuity2"):
            response = self.client.get(f"/api/annotate/frame/35{query}")
            self.assertEqual(response.status_code, 200, (query, response.get_data(as_text=True)[:300]))
            self.assertTrue(response.get_json()["boxes"], query)
        response = self.client.get(f"/api/annotate/boxes?frames=35,36,37&experiment={EXPERIMENT}&continuity=2")
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True)[:300])
        self.assertIn("35", {str(k) for k in response.get_json()["frames"]})

    def test_scenes_and_uncertain_without_scene_qc(self):
        self._remove()
        for easy in ("rules", "learned"):
            response = self.client.get(f"/api/annotate/scenes?easy={easy}&continuity=2")
            self.assertEqual(response.status_code, 200, response.get_data(as_text=True)[:300])
            self.assertEqual(response.get_json()["scenes"], [])
        response = self.client.get("/api/annotate/uncertain?start=30&length=10&continuity=2&split=1")
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True)[:300])

    def test_scene_qc_appearing_later_is_read(self):
        path = os.path.join(self.basedir, "flyhostel", "validation", "scene_qc.csv")
        with open(path) as handle:
            text = handle.read()
        self._remove()
        self.assertEqual(ba._cached_scenes(self.basedir, EXPERIMENT, 2), [])
        with open(path, "w") as handle:
            handle.write(text)
        self.assertEqual([s["start"] for s in ba._cached_scenes(self.basedir, EXPERIMENT, 2)], [30])


if __name__ == "__main__":
    unittest.main()
