"""派遣公告栏清空后不再显示收藏品入口。"""

import ast
import unittest
from pathlib import Path
from unittest.mock import Mock

from module.execution.context import step


class CommissionAvailabilityTest(unittest.TestCase):
    def run_board(self, available, enabled=True):
        """只执行派遣流程，模拟游戏公告栏，保留 step 原本的返回值约定。"""
        path = Path(__file__).parents[1] / 'module/outpost/commission.py'
        cls = next(node for node in ast.parse(path.read_text(encoding='utf8')).body
                   if isinstance(node, ast.ClassDef) and node.name == 'Commission')
        run = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
        calls = []
        script = Mock()
        script.config.CollectionItems_Enable = enabled
        script.config.CollectionItems_Priority = 'Privaty'
        script.receive.return_value = available
        script.select_favorite.side_effect = lambda: calls.append('select')
        script.dispatch.side_effect = lambda: calls.append('dispatch')
        namespace = dict(logger=Mock(), plan_steps=Mock(), page_commission=object(), step=step, report=Mock())
        exec(compile(ast.Module([run], type_ignores=[]), str(path), 'exec'), namespace)
        namespace['run'](script)
        script.config.task_delay.assert_called_once_with(schedule=True)
        self.assertEqual(script.config.CollectionItems_Priority, 'Privaty')
        return calls, namespace['report'].call_count

    def test_empty_board(self):
        """已派完时两个后续步骤都应跳过。"""
        self.assertEqual(self.run_board(False), ([], 2))

    def test_available_and_resumed(self):
        """有可派遣任务或复用已领取步骤时，先选收藏品再派出。"""
        for value in (True, None):
            self.assertEqual(self.run_board(value), (['select', 'dispatch'], 0))

    def test_disabled_preference(self):
        """未启用收藏品偏好时保留游戏原有选择。"""
        self.assertEqual(self.run_board(True, enabled=False), (['dispatch'], 0))
