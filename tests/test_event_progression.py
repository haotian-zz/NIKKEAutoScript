"""Exercise the real page orchestration without importing game assets or sending input."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


source = ast.parse((Path(__file__).resolve().parents[1] / 'module/event/story.py').read_text(encoding='utf-8'))
methods = [node for node in source.body if isinstance(node, ast.ClassDef)][0].body
body = [node for node in methods if isinstance(node, ast.FunctionDef) and node.name in
        ('story', 'story_modes', 'stage_assets', 'STORY_STAGE_11', 'STORY_STAGE_12', 'find_and_sweep_stage', 'event_tickets')]
namespace = {'logger': SimpleNamespace(hr=lambda *args: None, info=lambda *args: None),
             'report': lambda *args: None, 're': __import__('re'), 'EventSelectError': ValueError}
exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), 'event_orchestration', 'exec'), namespace)


class Runner:
    story = namespace['story']
    story_modes = namespace['story_modes']
    stage_assets = namespace['stage_assets']
    STORY_STAGE_11 = namespace['STORY_STAGE_11']
    STORY_STAGE_12 = namespace['STORY_STAGE_12']

    def __init__(self, kind=2, unlocked=None, releases=None, tickets=False):
        self.event = SimpleNamespace(type=kind)
        self.config = SimpleNamespace(StoryStage_AutoPush=True, StoryStage_Sweep=True)
        self.device = SimpleNamespace(screenshot=lambda: None)
        self.unlocked = set(unlocked or ['story_1_normal'])
        self.releases = releases or {}
        self.tickets = tickets
        self.actions = []

    def back_to_event(self):
        self.actions.append(('home', None))

    def open_story_page(self, page):
        self.actions.append(('try', page))
        return page in self.unlocked

    def find_and_push_stage(self, page):
        self.actions.append(('push', page))
        self.unlocked.update(self.releases.get(page, []))
        return 'tickets' if self.tickets else 'cleared'

    def page_cleared(self, page):
        return not self.tickets

    def find_and_sweep_stage(self, page):
        self.actions.append(('sweep', page))


class EventProgressionTests(unittest.TestCase):
    def test_entry_timeout_is_failure_instead_of_activity_closed(self):
        from module.exception import GameStuckError
        import sys
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'module/event/event.py').read_text(encoding='utf-8'))
        method = next(node for node in ast.walk(tree)
                      if isinstance(node, ast.FunctionDef) and node.name == 'ensure_into_event')
        namespace = dict(logger=Mock(), Timer=Mock(return_value=Mock()), GameStuckError=GameStuckError,
                         MAIN_CHECK='main', EventUnavailableError=LookupError)
        exec(compile(ast.Module(body=[method], type_ignores=[]), 'event_entry', 'exec'), namespace)
        script = SimpleNamespace(device=Mock(), event_assets=SimpleNamespace(EVENT_CHECK='event'),
                                 appear=Mock(return_value=False))
        save_image, outcome = Mock(), Mock()
        with patch.dict(sys.modules, {'module.base.watchdog': SimpleNamespace(save_wait_image=save_image)}), \
                patch('module.execution.context.report', outcome):
            with self.assertRaises(GameStuckError):
                namespace['ensure_into_event'](script)
        save_image.assert_called_once()
        self.assertEqual(outcome.call_args.args[0], 'failed')
        self.assertTrue(outcome.call_args.kwargs['retryable'])

    def run_entry(self, appear, clickable=()):
        """跑真实的 ensure_into_event；confirm_timer 在第 3 帧到时，其它计时器随时可点。"""
        from module.exception import GameStuckError
        import sys
        tree = ast.parse((Path(__file__).resolve().parents[1] / 'module/event/event.py').read_text(encoding='utf-8'))
        method = next(node for node in ast.walk(tree)
                      if isinstance(node, ast.FunctionDef) and node.name == 'ensure_into_event')
        frames = {'n': 0}

        def make_timer(limit, **kwargs):
            timer = Mock()
            timer.start.return_value = timer
            timer.started.return_value = False
            timer.reached.side_effect = (lambda: frames['n'] >= 3) if limit == 30 else (lambda: True)
            return timer

        class Unavailable(Exception):
            pass

        namespace = dict(logger=Mock(), Timer=make_timer, GameStuckError=GameStuckError,
                         EventUnavailableError=Unavailable, MAIN_CHECK='main', EVENT_SWITCH='switch', SKIP='skip')
        exec(compile(ast.Module(body=[method], type_ignores=[]), 'event_entry', 'exec'), namespace)
        clicks = []

        def appear_then_click(button, **kwargs):
            if button in clickable:
                clicks.append(button)
                return True
            return False

        def screenshot():
            frames['n'] += 1

        script = SimpleNamespace(device=SimpleNamespace(screenshot=screenshot, click_xy=Mock()),
                                 event_assets=SimpleNamespace(EVENT_CHECK='event', MAIN_GOTO_EVENT='entry'),
                                 appear=Mock(side_effect=lambda button, **kw: button in appear),
                                 appear_then_click=appear_then_click)
        save_image = Mock()
        with patch.dict(sys.modules, {'module.base.watchdog': SimpleNamespace(save_wait_image=save_image)}), \
                patch('module.execution.context.report', Mock()):
            try:
                namespace['ensure_into_event'](script)
            except Unavailable:
                return 'unavailable', clicks, save_image
            except GameStuckError:
                return 'stuck', clicks, save_image
        return 'entered', clicks, save_image

    def test_missing_entry_on_stable_main_page_skips_instead_of_restart(self):
        # 实录 2026-11-18：大厅横幅换成新活动，旧活动入口和切换按钮都认不出，30 秒一次没点
        outcome, clicks, save_image = self.run_entry(appear={'main'})
        self.assertEqual(outcome, 'unavailable')
        self.assertEqual(clicks, [])
        self.assertEqual(save_image.call_args.args[1], 'event_entry_missing')

    def test_entry_clicked_but_not_opened_is_still_stuck(self):
        outcome, clicks, _ = self.run_entry(appear={'main'}, clickable={'entry'})
        self.assertEqual(outcome, 'stuck')
        self.assertIn('entry', clicks)

    def test_normal_clear_unlocks_hard_before_spending_repeat_tickets(self):
        run = Runner(releases={'story_1_normal': ['story_1_hard']})
        run.story()
        self.assertEqual([item for item in run.actions if item[0] in ('push', 'sweep')],
                         [('push', 'story_1_normal'), ('push', 'story_1_hard'), ('sweep', 'story_1_hard')])

    def test_time_gate_keeps_sweep_on_normal(self):
        run = Runner()
        run.story()
        self.assertIn(('sweep', 'story_1_normal'), run.actions)
        self.assertEqual(run.actions.count(('try', 'story_1_hard')), 2)

    def test_split_story_does_not_probe_future_phases(self):
        pages = ['story_1_normal', 'story_2_normal', 'story_2_hard']
        for index, page in enumerate(pages):
            with self.subTest(page=page):
                run = Runner(kind=3, unlocked=pages)
                run.event.story_part, run.event.story_difficulty = page.title().rsplit('_', 1)
                run.story()
                self.assertEqual([p for action, p in run.actions if action == 'try'], [page])
                self.assertIn(('push', page), run.actions)
                self.assertIn(('sweep', page), run.actions)

    def test_large_event_walks_three_pages(self):
        run = Runner(kind=1, releases={'story_1_normal': ['story_2_normal'],
                                      'story_2_normal': ['story_2_hard']})
        run.story()
        self.assertEqual([value for action, value in run.actions if action == 'push'],
                         ['story_1_normal', 'story_2_normal', 'story_2_hard'])
        self.assertIn(('sweep', 'story_2_hard'), run.actions)

    def test_no_tickets_does_not_loop_or_switch_to_locked_page(self):
        run = Runner(tickets=True)
        run.story()
        self.assertFalse(any(action == 'sweep' for action, _ in run.actions))
        self.assertEqual(run.actions.count(('try', 'story_1_hard')), 1)

    def test_already_unlocked_hard_has_priority(self):
        run = Runner(unlocked=['story_1_normal', 'story_1_hard'])
        run.story()
        self.assertNotIn(('push', 'story_1_normal'), run.actions)

    def test_penultimate_is_derived_from_assets(self):
        for count in (10, 12):
            run = Runner()
            names = {f'STORY_1_NORMAL_STAGE_{i}{suffix}': (i, suffix)
                     for i in (count - 1, count) for suffix in ('', '_CLEAR')}
            run.event_assets = SimpleNamespace(**names)
            self.assertEqual(run.STORY_STAGE_11('story_1_normal')[0], count - 1)
            self.assertEqual(run.STORY_STAGE_12('story_1_normal_clear')[0], count)


class SweepRunner:
    find_and_sweep_stage = namespace['find_and_sweep_stage']

    def __init__(self, unreadable=False):
        self.state, self.tickets, self.batches = 'map', 25, 0
        self.targets, self.results = [], []
        self.unreadable = unreadable
        self.device = SimpleNamespace(image=None, screenshot=lambda: None, sleep=lambda _: None)
        self.config = SimpleNamespace(Optimization_OcrModelType='mobile')
        self.event_assets = SimpleNamespace(STORY_STAGE_CHECK='panel')
        self.ensure_sroll_to_bottom = lambda **kwargs: None
        self.open_team = lambda: None
        self.team_up = lambda **kwargs: None
        self.stage_assets = lambda _: [(9, 'stage9', 'clear9'), (10, 'stage10', 'clear10')]
        self.STORY_PART_CHECK = lambda _: 'map'
        self.appear_story_part = lambda story, offset=30: self.appear(self.STORY_PART_CHECK(story))
        namespace.update(WaitGuard=lambda *args, **kwargs: SimpleNamespace(check=lambda: None, progress=lambda: None),
                         Ocr=lambda *args, **kwargs: SimpleNamespace(ocr=lambda _: {'text': '1-9 EVENT'}),
                         report=lambda *args, **kwargs: self.results.append((args, kwargs)),
                         END_FIGHTING='result', CHALLENGE_QUICKLY_DISABLE='disabled', FIGHT_CLOSE='close',
                         FIGHT_QUICKLY='quick', FIGHT_QUICKLY_CHECK='quick-panel',
                         FIGHT_QUICKLY_MAX='max', FIGHT_QUICKLY_FIGHT='fight')

    def event_tickets(self, open_story=None):
        return None if self.unreadable and self.batches else self.tickets

    def appear(self, button, **kwargs):
        if button == 'clear9':
            return True
        if button == 'quick-panel':
            return self.state == 'quick'
        if button == 'disabled':
            return self.state == 'panel' and self.tickets == 0
        return button == self.state

    def appear_then_click(self, button, **kwargs):
        if button == 'stage9' and self.state == 'map':
            self.targets.append(button)
            self.state = 'panel'
        elif button == 'quick' and self.state == 'panel':
            self.state = 'quick'
        elif button == 'max' and self.state == 'quick':
            pass
        elif button == 'fight' and self.state == 'quick':
            self.tickets = max(0, self.tickets - 20)
            self.batches += 1
            self.state = 'result'
        elif button == 'result' and self.state == 'result':
            self.state = 'map'
        elif button == 'close' and self.state == 'panel':
            self.state = 'map'
        else:
            return False
        return True


class EventSweepTests(unittest.TestCase):
    def test_repeat_uses_penultimate_until_all_tickets_are_consumed(self):
        run = SweepRunner()
        run.find_and_sweep_stage('story_1_hard')
        self.assertEqual(run.targets, ['stage9', 'stage9'])
        self.assertEqual(run.tickets, 0)
        self.assertIn('免费票为零', run.results[-1][0][1])

    def test_unreadable_remaining_counter_is_not_reported_as_all_spent(self):
        run = SweepRunner(unreadable=True)
        run.find_and_sweep_stage('story_1_hard')
        self.assertEqual(run.results[-1][0][0], 'unknown')
        self.assertEqual(run.batches, 1)


class EventTicketTests(unittest.TestCase):
    def check_counter(self, texts, kind=1):
        script = SimpleNamespace(device=Mock(image=object()), event=SimpleNamespace(type=kind),
                                 config=SimpleNamespace(Optimization_OcrModelType='mobile'),
                                 back_to_event=Mock(), open_story_page=Mock(return_value=True))
        ocr = Mock(side_effect=[SimpleNamespace(ocr=Mock(return_value={'text': text})) for text in texts])
        with patch.dict(namespace, Ocr=ocr):
            value = namespace['event_tickets'](script, 'story_1_hard')
        return value, script

    def test_split_story_reads_bonus_row_on_map_only(self):
        tickets, script = self.check_counter(['0/5'], kind=3)
        self.assertEqual(tickets, 0)
        script.back_to_event.assert_not_called()
        tickets, script = self.check_counter([''] * 6 + ['0/5'], kind=3)
        self.assertEqual(tickets, 0)
        script.back_to_event.assert_called_once()

    def test_missing_map_counter_is_confirmed_on_event_home(self):
        tickets, script = self.check_counter([''] * 5 + ['0/5'])
        self.assertEqual(tickets, 0)
        script.back_to_event.assert_called_once()
        script.device.screenshot.assert_called_once()
        script.open_story_page.assert_not_called()

    def test_remaining_tickets_restore_story_page_for_sweeping(self):
        tickets, script = self.check_counter([''] * 5 + ['17/5'])
        self.assertEqual(tickets, 17)
        script.open_story_page.assert_called_once_with('story_1_hard')

    def test_unreadable_home_counter_stays_unknown(self):
        tickets, script = self.check_counter([''] * 10)
        self.assertIsNone(tickets)
        script.open_story_page.assert_called_once_with('story_1_hard')

    def test_stage_list_top_right_counter_is_read_in_place(self):
        # 实录 2026-12-05 A.C.P.U.: 「0/5」 right of the snowflake atop the stage list.
        tickets, script = self.check_counter(['', '', '0/5'])
        self.assertEqual(tickets, 0)
        script.back_to_event.assert_not_called()

    def test_snow_event_center_counter_is_read_in_place(self):
        # 实录 2026-12-10 雪景圣诞活动：「加成奖励妮姬 ❄ 0/5」在关卡列表上方中间，前三个区域读空。
        tickets, script = self.check_counter(['', '', '', '0/5'])
        self.assertEqual(tickets, 0)
        script.back_to_event.assert_not_called()

    def test_fifth_counter_is_read_before_leaving_the_map(self):
        tickets, script = self.check_counter([''] * 4 + ['0/5'])
        self.assertEqual(tickets, 0)
        script.back_to_event.assert_not_called()

    def test_missing_slash_requires_second_explicit_fraction_reading(self):
        tickets, script = self.check_counter(['05', '0/5'])
        self.assertEqual(tickets, 0)
        script.back_to_event.assert_not_called()

    def test_counter_fragments_cannot_be_joined_into_zero(self):
        tickets, script = self.check_counter(['0/', '5'] + [''] * 9)
        self.assertIsNone(tickets)


if __name__ == '__main__':
    unittest.main()
