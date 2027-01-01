"""突击狂潮只领签到。验证中途页面不匹配、已领和未确认领取时不会再次点击。"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from module.solo_raid.raid_rush import check_attendance


class Pixels:
    def __init__(self, rgb):
        self.rgb = rgb

    def __getitem__(self, index):
        return self

    def mean(self, axis):
        return self.rgb


class RaidRushTest(unittest.TestCase):
    def play(self, texts, colors=()):
        task = SimpleNamespace(device=Mock())
        inputs = iter(texts)
        frames = iter(colors)

        def read(task, area):
            text = next(inputs, '')
            if text == '全部领取':
                task.device.image = Pixels(next(frames))
            return text

        result = check_attendance(task, read)
        return result, [call.args for call in task.device.click_xy.call_args_list]

    entry = ['RAIDRUSH'] + ['突击狂潮', '签到'] * 2
    panel = ['活动期间，根据累积登录天数，可获得相应奖励。', '全部领取']
    ready = (71, 124, 230)
    done = (94, 105, 118)

    def test_claim_once_then_verify(self):
        result, clicks = self.play(self.entry + self.panel + ['点击领取奖励'] + self.panel, [self.ready, self.done])
        self.assertEqual('claimed', result)
        self.assertEqual([(50, 435), (358, 873), (520, 1210), (362, 820)], clicks)

    def test_early_press_only_retries_the_verified_entry(self):
        entry_again = ['突击狂潮', '签到'] * 3
        result, clicks = self.play(self.entry + [''] * 8 + entry_again + self.panel, [self.done])
        self.assertEqual('done', result)
        self.assertEqual([(50, 435), (358, 873), (358, 873)], clicks)

    def test_already_claimed(self):
        self.assertEqual(('done', [(50, 435), (358, 873)]), self.play(self.entry + self.panel, [self.done]))

    def test_wrong_page_or_unrecognized_color(self):
        self.assertEqual((None, []), self.play(['SOLO RAID']))
        self.assertEqual(('unknown', [(50, 435)]), self.play(['RAIDRUSH', '商店']))
        for text in (['付费领取'], self.panel):
            result, clicks = self.play(self.entry + text, [(245, 187, 40)])
            self.assertEqual('unknown', result)
            self.assertEqual([(50, 435), (358, 873)], clicks)

    def test_no_blind_confirmation_or_repeated_claim(self):
        result, clicks = self.play(self.entry + self.panel + ['购买确认'], [self.ready])
        self.assertEqual('unknown', result)
        self.assertEqual([(50, 435), (358, 873), (520, 1210)], clicks)
