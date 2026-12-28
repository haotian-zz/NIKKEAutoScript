import os
import sys
import tempfile
import types
import unittest
from unittest import mock

from module.device.win import launch_evidence


class LaunchEvidenceTest(unittest.TestCase):
    def grab(self, error=None):
        image = mock.Mock()
        image.save.side_effect = lambda path: open(path, 'wb').close()
        grabber = mock.Mock(side_effect=error, return_value=image)
        pil = types.ModuleType('PIL')
        pil.ImageGrab = types.SimpleNamespace(grab=grabber)
        return mock.patch.dict(sys.modules, {'PIL': pil})

    def test_logs_windows_and_saves_screenshot(self):
        rows = [('nikke_launcher.exe', '更新', 'TWINCONTROL', (0, 0, 400, 300))]
        with (
            tempfile.TemporaryDirectory() as root,
            self.grab(),
            mock.patch.object(launch_evidence, 'visible_windows', return_value=rows),
            mock.patch.object(launch_evidence, 'logger') as logger,
        ):
            path = launch_evidence.save_launch_evidence(root)
            self.assertTrue(os.path.isfile(path))
        self.assertIn('更新', logger.info.call_args_list[0].args[0])

    def test_failures_never_reach_the_retry_loop(self):
        with (
            tempfile.TemporaryDirectory() as root,
            self.grab(OSError('screen grab failed')),
            mock.patch.object(launch_evidence, 'visible_windows', side_effect=RuntimeError('denied')),
            mock.patch.object(launch_evidence, 'logger') as logger,
        ):
            self.assertIsNone(launch_evidence.save_launch_evidence(root))
        self.assertEqual(2, logger.warning.call_count)


if __name__ == '__main__':
    unittest.main()
