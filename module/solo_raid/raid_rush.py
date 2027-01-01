"""突击狂潮的独立签到。只处理大厅、签到、领取和返回，不进入挑战。"""

import re


def read_text(task, area):
    from module.ocr.ocr import Ocr

    result = Ocr(area, name='RAID_RUSH', model_type=task.config.Optimization_OcrModelType).ocr(task.device.image)
    return re.sub(r'\s+', '', result['text']).upper()


def claim_state(task, read=read_text):
    if '根据累积登录天数' not in read(task, (122, 310, 600, 354)):
        return None
    if read(task, (457, 1182, 594, 1238)) != '全部领取':
        return None
    # 按钮领取前后文字不变。检查文字左侧的底色，过渡帧或未知颜色不操作。
    rgb = task.device.image[1189:1227, 408:442, :3].mean(axis=(0, 1))
    red, green, blue = rgb
    if blue > 185 and blue - red > 95:
        return 'ready'
    if 60 < red < 150 and max(rgb) - min(rgb) < 42:
        return 'done'
    return None


def check_attendance(task, read=read_text):
    """由已识别的大厅进入。返回 None 表示没有找到入口，unknown 表示进入后无法确认。"""
    if read(task, (4, 452, 100, 486)) != 'RAIDRUSH':
        return None

    def wait_for(predicate, stable=1):
        streak = 0
        for _ in range(8):
            task.device.sleep(0.6)
            task.device.screenshot()
            value = predicate()
            streak = streak + 1 if value else 0
            if streak >= stable:
                return value
        return None

    def can_open():
        return (read(task, (0, 26, 108, 64)) == '突击狂潮'
                and read(task, (319, 907, 404, 944)) == '签到')

    task.device.click_xy(50, 435)
    # 实录：标题和签到文字刚出现时仍在播放转场，第一次点击可能没有生效。
    # 只在入口持续可见时重新打开，绝不重试「全部领取」。
    for _ in range(2):
        if not wait_for(can_open, stable=2):
            return 'unknown'
        task.device.click_xy(358, 873)
        state = wait_for(lambda: claim_state(task, read))
        if state:
            break
        if not can_open():
            return 'unknown'
    if state != 'ready':
        return state or 'unknown'
    task.device.click_xy(520, 1210)
    if not wait_for(lambda: read(task, (277, 797, 446, 850)) == '点击领取奖励'):
        return 'unknown'
    task.device.click_xy(362, 820)
    if wait_for(lambda: claim_state(task, read) == 'done'):
        return 'claimed'
    return 'unknown'
