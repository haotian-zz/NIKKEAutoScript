import re
from functools import cached_property

import cv2

from module.execution.context import report
from module.base.decorator import del_cached_property
from module.base.timer import Timer
from module.base.utils import exec_file
from module.exception import GameStuckError
from module.handler.assets import CONFIRM_A
from module.logger import logger
from module.map.map_grids import SelectedGrids
from module.ocr.ocr import Digit
from module.rubbish_shop.assets import *
from module.shop.assets import BUY_ALL, END_LIST_CHECK, PURCHASE_CHECK
from module.shop.base import NotEnoughMoneyError, Product, PurchaseTimeTooLong, ShopBase
from module.ui.page import page_shop


class RubbishShop(ShopBase):
    @cached_property
    def assets(self) -> dict:
        return exec_file('./module/rubbish_shop/assets.py')

    @cached_property
    def rubbish_shop_core_priority(self) -> SelectedGrids:
        """获取垃圾商店商品的优先级列表"""
        if self.config.RubbishShop_priority is None or not len(self.config.RubbishShop_priority.strip(' ')):
            priority = self.config.RUBBISH_SHOP_CORE_PRIORITY
        else:
            priority = self.config.RubbishShop_priority
        priority = [name for name in re.sub(r'\s+', '', priority or '').split('>') if name]
        return SelectedGrids(
            [
                Product(i, self.config.RUBBISH_SHOP_CORE_PRODUCT[i], self.assets[i])
                for i in priority
                if i in self.config.RUBBISH_SHOP_CORE_PRODUCT and i in self.assets
            ]
        )

    @cached_property
    def rubbish_shop_bone_priority(self) -> SelectedGrids:
        """获取骨头货币的优先级列表"""
        if self.config.RubbishShop_bonePriority is None or not len(self.config.RubbishShop_bonePriority.strip(' ')):
            priority = self.config.RUBBISH_SHOP_BONE_PRIORITY
        else:
            priority = self.config.RubbishShop_bonePriority
        priority = [name for name in re.sub(r'\s+', '', priority or '').split('>') if name]
        return SelectedGrids(
            [
                Product(i, self.config.RUBBISH_SHOP_BONE_PRODUCT[i], self.assets[i])
                for i in priority
                if i in self.config.RUBBISH_SHOP_BONE_PRODUCT and i in self.assets
            ]
        )

    @cached_property
    def broken_core(self) -> int:
        """破碎核心数量"""
        model_type = self.config.Optimization_OcrModelType
        BROKEN_CORE = Digit(
            [BROKEN_CORE_NUM.area],
            name='BROKEN_CORE',
            model_type=model_type,
            lang='num',
        )
        return int(BROKEN_CORE.ocr(self.device.image)['text'])

    @cached_property
    def currency(self) -> int:
        """
        不再使用
        获取破碎核心的数量
        """
        confirm_timer = Timer(1, count=2).start()
        click_timer = Timer(0.3)
        skip_first_screenshot = True
        while 1:
            if skip_first_screenshot:
                skip_first_screenshot = False
            else:
                self.device.screenshot()

            # 点击屏幕以显示货币数量
            if click_timer.reached() and not self.appear(CONFIRM_A, offset=5, static=False):
                self.device.click_xy(600, 600)
                click_timer.reset()
                continue

            # 确认货币数量已显示
            if self.appear(CONFIRM_A, offset=5, static=False) and confirm_timer.reached():
                break

        result = self.broken_core
        logger.attr('Broken Core nums: ', result)
        skip_first_screenshot = True
        confirm_timer.reset()
        click_timer.reset()

        while 1:
            if skip_first_screenshot:
                skip_first_screenshot = False
            else:
                self.device.screenshot()

            # 点击屏幕以关闭货币显示
            if click_timer.reached() and self.appear(CONFIRM_A, offset=5, static=False):
                self.device.click_xy(100, 100)
                click_timer.reset()
                continue

            # 确认货币显示已关闭
            if not self.appear(CONFIRM_A, offset=5, static=False) and confirm_timer.reached():
                break

        return result

    @cached_property
    def total_cost(self) -> int:
        """
        不再使用
        计算当前优先级商品的总花费
        """
        cost = sum(
            [
                self.config.RUBBISH_SHOP_PRODUCT_COST.get(i)
                for i in self.config.RUBBISH_SHOP_PRODUCT_COST.keys()
                if i in list(map(lambda x: x.name, self.rubbish_shop_priority.grids))
            ]
        )
        logger.attr('Total Cost', cost)
        return cost

    def swipe_and_purchase(self, products: SelectedGrids):
        """每轮仅购买固定目标，同时记录其他待购商品是否存在。"""
        click_timer = Timer(0.6)
        logger.attr('PENDING PRODUCT LIST', [i.name for i in products])
        pending_products = list(products)

        while pending_products:
            product = pending_products[0]
            found_products = []
            self.ensure_sroll_to_top(x1=(505, 700), x2=(505, 1000), count=3, delay=1)
            logger.info(f'[Purchase Start] {product.name}')
            swipe_count = 0
            last_list = None

            while 1:
                self.device.screenshot()

                # 检查是否在购买确认页面
                if self.appear(PURCHASE_CHECK, offset=10, static=False):
                    img = self.device.image
                    self.handle_purchase(product.button, skip_first_screenshot=False)
                    self.device.image = img
                    logger.info(f'[Purchased] {product.name}')
                    click_timer.reset()
                    continue

                if self.appear(BUY_ALL, offset=10):
                    visible_products = [
                        pending_product
                        for pending_product in pending_products
                        if self.appear(pending_product.button, offset=10, threshold=0.85, static=False)
                    ]
                    for visible_product in visible_products:
                        if visible_product not in found_products:
                            found_products.append(visible_product)

                    # 其他商品只记录是否存在，本轮只购买固定目标。
                    if click_timer.reached() and product in visible_products:
                        self.device.click(product.button)
                        click_timer.reset()
                        continue

                # 结束当前商品的扫描，进入下一个商品
                # 实录 2026-11-02：列表底部背景变成 (234, 236, 238)，和 END_LIST_CHECK 色差 8 超过阈值，
                # 到底了也认不出，滚满 20 次报卡死，后面的商品都没买。滚一下列表纹丝不动也算到底。
                list_image = self.device.image[610:1180, 110:710]
                if self.appear(END_LIST_CHECK, threshold=5) or (
                    last_list is not None and cv2.absdiff(list_image, last_list).mean() < 1
                ):
                    logger.info(f'[Purchase done or not found] {product.name}')
                    pending_products = [
                        pending_product
                        for pending_product in pending_products
                        if pending_product is not product and pending_product in found_products
                    ]
                    logger.attr('PENDING PRODUCT LIST', [i.name for i in pending_products])
                    break
                last_list = list_image

                self.ensure_sroll((505, 1000), (505, 700), speed=5, count=1, delay=0.5, method='scroll')
                swipe_count += 1
                if swipe_count > 20:
                    logger.warning('Too many swipes, may game stuck here')
                    raise GameStuckError

        logger.info('[All Products Processed]')

    def run(self):
        from module.execution.context import plan_steps, step

        priorities = [
            ('rubbish_shop_core_priority', '废铁核心兑换'),
            ('rubbish_shop_bone_priority', '废铁骨头兑换'),
        ]
        plan_steps(priorities)
        self.ui_ensure(page_shop)
        self.ensure_into_shop(GOTO_RUBBISH_SHOP, RUBBISH_SHOP_CHECK)

        def purchase(priority_attr):
            try:
                priority = getattr(self, priority_attr)
                if not len(priority):
                    report('skipped', '未配置此类兑换商品')
                    return
                self.swipe_and_purchase(priority)
                report('success', '已处理配置的兑换商品')
            except NotEnoughMoneyError:
                report('skipped', '废铁商店货币不足，已跳过相应商品')
                self.ensure_back(RUBBISH_SHOP_CHECK)
            except PurchaseTimeTooLong:
                report('failed', '废铁商店购买超时', retryable=True)
            except Exception as exc:
                logger.exception(exc)
                report('failed', '废铁商店处理异常', type(exc).__name__, retryable=True)
            finally:
                del_cached_property(self, priority_attr)

        for key, label in priorities:
            step(key, label, purchase, key)
        self.config.task_delay(schedule=True)
