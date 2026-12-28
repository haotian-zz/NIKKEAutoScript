"""启动器起来了却等不到窗口时留下证据：重试前会先杀掉启动器，事后再看什么都不剩。"""

import os
import time

import psutil

from module.logger import logger


def visible_windows():
    """列出当前会话里可见的顶层窗口：(进程名, 标题, 类名, 位置)。"""
    import win32gui
    import win32process

    rows = []

    def visit(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return True
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            rows.append(
                (
                    psutil.Process(pid).name(),
                    win32gui.GetWindowText(hwnd),
                    win32gui.GetClassName(hwnd),
                    win32gui.GetWindowRect(hwnd),
                )
            )
        except Exception as e:
            # 窗口可能刚好关掉；少记一个不影响其余的
            logger.debug(f'Window {hwnd} skipped: {e}')
        return True

    win32gui.EnumWindows(visit, None)
    return rows


def save_launch_evidence(root='./log/error'):
    """
    记下可见窗口，并存一张整屏截图到 log/error/<毫秒时间戳>/launcher.png。

    只用来排查，任何一步出错都只记日志，不能影响后面的重试。

    Returns:
        str | None: 截图路径，没截成返回 None
    """
    try:
        for name, title, cls, rect in visible_windows():
            logger.info(f'Visible window: {name} title=[{title}] class=[{cls}] rect={rect}')
    except Exception as e:
        logger.warning(f'Failed to list windows: {e}')
    try:
        from PIL import ImageGrab

        folder = os.path.join(root, str(int(time.time() * 1000)))
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, 'launcher.png')
        ImageGrab.grab(all_screens=True).save(path)
        logger.info(f'Launcher evidence saved: {path}')
        return path
    except Exception as e:
        logger.warning(f'Failed to save launcher screenshot: {e}')
        return None
