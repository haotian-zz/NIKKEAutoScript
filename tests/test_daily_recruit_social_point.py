"""友情点单抽：点数不够时要跳过，不能对着「资金不足」弹窗一直点。

实录 2026-11-27：一天跑了两次日常，第二次只剩 8 点（单抽要 10）。单抽消耗的「10」是红字 (111,29,29)，
素材记的是 (120,46,47)，色差 18 超过默认阈值 10 没认出来；点了单抽后弹「通知：资金不足」，
弹窗压暗页面后单抽按钮还能匹配上，连点了 5 分钟。
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / 'module/daily_recruit/daily_recruit.py').read_text(encoding='utf-8')
tree = ast.parse(source)
cls = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'DailyRecruit'][0]
methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)
           and node.name in ('social_point_recruit', 'close_notice_popup', 'handle_social_recruit_result')]
constants = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
             if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
             and node.targets[0].id.startswith('SOCIAL_')}


class NotEnoughSocialPoint(Exception):
    pass


class Stuck(Exception):
    pass


class FakeTimer:
    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        return self

    def reset(self):
        pass

    def reached(self):
        return True


namespace = dict(constants)
namespace.update({
    'Timer': FakeTimer, 'NotEnoughSocialPoint': NotEnoughSocialPoint,
    'time': SimpleNamespace(sleep=lambda *a: None), 'point2str': lambda x, y: f'({x}, {y})',
    'logger': SimpleNamespace(hr=lambda *a: None, info=lambda *a: None, warning=lambda *a: None),
    'SOCIAL_RECRUIT_CHECK': 'check', 'SOCIAL_POINT_NOT_ENOUGH': 'not_enough', 'SOCIAL_RECRUIT': 'recruit',
    'RECRUIT_SKIP': 'skip', 'RECRUIT_CONFIRM': 'confirm', 'RECRUIT_NIKKE_SSR': 'ssr', 'NOTICE_CONFIRM': 'notice',
})
exec(compile(ast.Module(body=methods, type_ignores=[]), 'daily_recruit', 'exec'), namespace)


class FakeRecruit:
    social_point_recruit = namespace['social_point_recruit']
    close_notice_popup = namespace['close_notice_popup']
    handle_social_recruit_result = namespace['handle_social_recruit_result']

    def __init__(self, points=10, click_does_nothing=False):
        # page：招募页；popup：资金不足弹窗；skip：抽卡动画；result：结果页
        self.state = 'page'
        self.points = points
        self.click_does_nothing = click_does_nothing
        self.recruit_clicks = 0
        self.notice_clicks = 0
        self.frames = 0
        self.config = SimpleNamespace(DailyRecruit_SocialPointRecruitCount=1,
                                      DailyRecruit_ScreenshotPath='', DailyRecruit_SSRNotifyPush=False)
        self.device = SimpleNamespace(screenshot=self.screenshot, click=self.click, click_xy=lambda *a: None,
                                      click_record_clear=lambda: None,
                                      image=None)

    def screenshot(self):
        self.frames += 1
        if self.frames > 200:
            raise Stuck(self.state)

    def click(self, button, *args, **kwargs):
        if button == 'notice' and self.state == 'popup':
            self.notice_clicks += 1
            self.state = 'page'

    def appear(self, button, offset=0, interval=0, threshold=None, static=True):
        if button == 'not_enough':
            # 只有 offset=0 时 appear 走颜色比对：红字色差 18，默认阈值 10 认不出
            red = self.state == 'page' and self.points < 10
            return red and (threshold or 10) >= 18
        return {
            'check': self.state == 'page',
            'notice': self.state == 'popup',
            'skip': self.state == 'skip',
            'confirm': self.state == 'result',
            # 弹窗压暗了页面，单抽按钮照样能匹配上
            'recruit': self.state in ('page', 'popup'),
        }.get(button, False)

    def appear_then_click(self, button, **kwargs):
        if not self.appear(button, **kwargs):
            return False
        if button == 'recruit':
            self.recruit_clicks += 1
            if self.click_does_nothing:
                return True
            if self.points < 10:
                self.state = 'popup'
            elif self.state == 'page':
                self.state = 'skip'
        elif button == 'skip':
            self.state = 'result'
        elif button == 'confirm':
            self.state = 'page'
        return True


class SocialPointRecruitTest(unittest.TestCase):
    def test_red_cost_is_not_enough_before_clicking(self):
        task = FakeRecruit(points=8)
        with self.assertRaises(NotEnoughSocialPoint):
            task.social_point_recruit()
        self.assertEqual(0, task.recruit_clicks)

    def test_not_enough_popup_is_closed_and_skipped(self):
        """红字没认出（比如再次变色）：点一次弹出资金不足，关掉弹窗后跳过。"""
        task = FakeRecruit(points=8)
        task.appear_orig = task.appear
        task.appear = lambda button, **kw: False if button == 'not_enough' else task.appear_orig(button, **kw)
        with self.assertRaises(NotEnoughSocialPoint):
            task.social_point_recruit()
        self.assertEqual(1, task.recruit_clicks)
        self.assertEqual(1, task.notice_clicks)
        self.assertEqual('page', task.state)

    def test_clicks_without_any_result_give_up(self):
        task = FakeRecruit(points=10, click_does_nothing=True)
        with self.assertRaises(NotEnoughSocialPoint):
            task.social_point_recruit()
        self.assertEqual(constants['SOCIAL_RECRUIT_MAX_PENDING_CLICKS'] + 1, task.recruit_clicks)

    def test_enough_points_recruits_once(self):
        task = FakeRecruit(points=10)
        self.assertTrue(task.social_point_recruit())
        self.assertEqual(1, task.recruit_clicks)
        self.assertEqual(0, task.notice_clicks)


class SocialPointColorTest(unittest.TestCase):
    """用真实素材的颜色比对：红字要认出来，白字（点数够）不能误判。"""

    def setUp(self):
        from module.daily_recruit.assets import SOCIAL_POINT_NOT_ENOUGH
        self.button = SOCIAL_POINT_NOT_ENOUGH
        self.threshold = constants['SOCIAL_POINT_NOT_ENOUGH_COLOR_THRESHOLD']

    def image_with(self, color):
        image = np.zeros((1280, 720, 3), dtype=np.uint8)
        x1, y1, x2, y2 = self.button.area
        image[y1:y2, x1:x2] = color
        return image

    def test_red_cost_seen_in_game(self):
        image = self.image_with((111, 29, 29))
        self.assertFalse(self.button.appear_on(image, threshold=10))
        self.assertTrue(self.button.appear_on(image, threshold=self.threshold))

    def test_white_cost_when_enough(self):
        self.assertFalse(self.button.appear_on(self.image_with((111, 111, 110)), threshold=self.threshold))

    def test_dimmed_by_popup_is_not_taken_as_red(self):
        self.assertFalse(self.button.appear_on(self.image_with((30, 8, 8)), threshold=self.threshold))


if __name__ == '__main__':
    unittest.main()
