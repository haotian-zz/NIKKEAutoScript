from module.base.timer import Timer
from module.coop.coop import CoopIsUnavailable
from module.event.assets import TEMPLATE_SHOP_GEM
from module.event.base import (
    DEFAULT_EVENT_TASK_ORDER,
    ChallengeNotFoundError,
    EventSelectError,
    EventUnavailableError,
)
from module.event.challenge import EventChallenge
from module.event.coop import EventCoop
from module.event.extend import EventExtend
from module.event.game import EventGame
from module.event.login import EventLogin
from module.event.reward import EventReward
from module.event.shop import EventShop
from module.event.story import EventStory
from module.exception import GameStuckError
from module.logger import logger
from module.ui.assets import EVENT_SWITCH, MAIN_CHECK, SKIP
from module.ui.page import page_main


class Event(
    EventExtend,
    EventLogin,
    EventChallenge,
    EventReward,
    EventStory,
    EventCoop,
    EventShop,
    EventGame,
):
    def ensure_into_event(self, skip_first_screenshot=True):
        logger.hr('OPEN EVENT STORY', 2)
        click_timer = Timer(0.3)
        confirm_timer = Timer(30, count=20).start()
        event_timer = Timer(3, count=5)
        skip_click_timer = Timer(5)
        entry_clicked = False

        while 1:
            if skip_first_screenshot:
                skip_first_screenshot = False
            else:
                self.device.screenshot()

            # 检查活动主页
            if self.appear(self.event_assets.EVENT_CHECK, offset=(30, 30)):
                if not event_timer.started():
                    event_timer.start()
                if event_timer.reached():
                    break
            else:
                event_timer.clear()

            if confirm_timer.reached():
                from module.base.watchdog import save_wait_image
                from module.execution.context import report
                # 实录 2026-11-18：MARIA-n 活动换期，大厅横幅变成新活动，配置的活动入口一次都没出现。
                # 原逻辑按卡死重启游戏，第 3 次失败会让整个调度退出，后面的单人突击、通行证等都不跑。
                # 到时还在大厅、入口一次都没点到时，重启也找不到入口，按活动不可用跳过。
                if not entry_clicked and self.appear(MAIN_CHECK, offset=10):
                    save_wait_image(self.device, 'event_entry_missing')
                    logger.warning('Configured event entry not found on main page, event may have ended')
                    raise EventUnavailableError
                save_wait_image(self.device, 'event_entry_timeout')
                report('failed', '活动入口未能打开', '30 秒内未进入活动，不能据此判定活动已结束', retryable=True)
                raise GameStuckError('Event entry did not open within 30 seconds')

            # 切换活动
            if (
                click_timer.reached()
                and self.appear(MAIN_CHECK, offset=10)
                and self.appear_then_click(EVENT_SWITCH, offset=10, interval=3)
            ):
                click_timer.reset()
                continue

            # 在主页点击故事图标
            if (
                click_timer.reached()
                and self.appear(MAIN_CHECK, offset=10)
                and self.appear_then_click(self.event_assets.MAIN_GOTO_EVENT, offset=(50, 50), interval=5)
            ):
                entry_clicked = True
                click_timer.reset()
                logger.info('Open event story')
                continue

            # 跳过剧情
            if click_timer.reached() and self.appear_then_click(SKIP, offset=(150, 10), interval=2):
                click_timer.reset()
                confirm_timer.reset()
                continue

            # 跳过加载和第一次进入时的continue
            if (
                skip_click_timer.reached()
                and not self.appear(self.event_assets.EVENT_CHECK, offset=(30, 30))
                and not self.appear(MAIN_CHECK, offset=10)
            ):
                self.device.click_xy(10, 10)
                skip_click_timer.reset()

    def run(self):
        from module.execution.context import plan_steps, report, step
        items = [('event.reward', '活动奖励'), ('event.extend', '活动额外内容')]
        if self.config.Event_LoginStamp:
            items.append(('event.login', '活动签到'))
        if self.config.Event_Challenge:
            items.append(('event.challenge', '活动挑战'))
        if self.config.StoryStage_HardTicket and self.config.EventInfo_StoryDifficulty == 'Hard':
            items.append(('event.tickets', '活动票购买'))
        if self.config.StoryStage_AutoPush or self.config.StoryStage_Sweep:
            items.append(('event.story', '活动推图 / 剩余票扫荡'))
        if self.config.Event_Game:
            items.append(('event.game', '活动小游戏'))
        if self.config.Event_Shop:
            items.append(('event.shop', '活动商店'))
        plan_steps(items)
        # self.team_up()
        # image = cv2.imread('1.png')
        # cv2.cvtColor(image, cv2.COLOR_BGR2RGB, dst=image)
        # self.device.image  = image
        # self.appear_text('8')

        # 是否需要重新执行
        # coop_reschedule = False

        try:
            self.ui_ensure(page_main)
            _ = self.event

            self.ensure_into_event()
            configured_order = list(dict.fromkeys(self.event.task_order))
            unknown_tasks = [task for task in configured_order if task not in DEFAULT_EVENT_TASK_ORDER]
            if unknown_tasks:
                logger.warning(f'Ignore unknown event tasks: {unknown_tasks}')
            task_order = [task for task in configured_order if task in DEFAULT_EVENT_TASK_ORDER]
            task_order.extend(task for task in DEFAULT_EVENT_TASK_ORDER if task not in task_order)
            logger.info(f'Event task order: {task_order}')

            for task in task_order:
                if task == 'login_stamp':
                    if self.config.Event_LoginStamp:
                        step('event.login', '活动签到', self.login_stamp, verified=True)
                elif task == 'challenge':
                    if self.config.Event_Challenge:
                        step('event.challenge', '活动挑战', self.challenge, verified=True)
                elif task == 'hard_ticket':
                    # 提前买票
                    if self.config.StoryStage_HardTicket and self.config.EventInfo_StoryDifficulty == 'Hard':
                        # fork 的 story.py 没有 select_only，手动阶段与时间表都通过 EventInfo_StoryPart/Difficulty 生效
                        step('event.tickets', '活动票购买', self.shop, TEMPLATE_SHOP_GEM)
                        self.back_to_event()
                elif task == 'story':
                    if self.config.StoryStage_AutoPush or self.config.StoryStage_Sweep:
                        step('event.story', '活动推图 / 剩余票扫荡', self.story)
                elif task == 'game':
                    if self.config.Event_Game:
                        step('event.game', '活动小游戏', self.game)
                elif task == 'reward':
                    step('event.reward', '活动奖励', self.reward, verified=True)
                elif task == 'event_extend':
                    step('event.extend', '活动额外内容', self.event_extend)
                elif task == 'shop':
                    if self.config.Event_Shop:
                        step('event.shop', '活动商店', self.shop)

        except EventSelectError:
            report('blocked', '活动关卡配置与当前进度不匹配', '请检查关卡和难度，完成必要的首次通关')
            logger.error('The event stage/difficulty select wrong')
        except EventUnavailableError:
            report('skipped', '当前配置的活动已结束或不可用')
            logger.error('The event is no longer available')
        except ChallengeNotFoundError:
            report('unknown', '活动挑战入口或关卡未识别', '请确认挑战开放情况与编队', retryable=True)
            logger.error('Challenge stage not found')
        except CoopIsUnavailable:
            report('unknown', '活动协同入口未确认', retryable=True)

        # 若协同未开启则调整延迟时间
        # if self.config.Event_Coop and coop_reschedule:
        #     self.config.Scheduler_ServerUpdate = '04:00, 16:00'
        self.config.task_delay(schedule=True)
