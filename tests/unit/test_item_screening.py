import asyncio
from unittest.mock import AsyncMock

import pytest

from src import scraper
from src.services.item_screening import ScreeningPolicy, ScreeningRun, extract_item_description


@pytest.fixture
def policy():
    return ScreeningPolicy(
        unrelated_title_phrases=["二手手机盲盒", "手机整机"],
        relevant_title_terms=["机械臂", "支架"],
        incomplete_phrases=[
            "只有托盘没有机械臂", "只卖托盘", "仅出售托盘", "不含笔记本托盘", "缺少安装螺丝",
        ],
        complete_bundle_phrases=["另送机械臂", "附赠托盘"],
        local_pickup_city="无锡",
        local_pickup_province="江苏",
        pickup_only_phrases=["仅自提", "仅限自提"],
        shipping_phrases=["可邮寄", "可以邮寄"],
        rejected_seller_credit=["卖家信用较差"],
    )


def test_policy_loads_beside_the_task_prompt(tmp_path, policy):
    criteria = tmp_path / "demo_criteria.txt"
    config = {"ai_prompt_criteria_file": criteria}
    assert ScreeningPolicy.for_task(config) is None
    criteria.with_suffix(".screening.json").write_text(policy.model_dump_json(), encoding="utf-8")
    assert ScreeningPolicy.for_task(config) == policy
    assert ScreeningPolicy.for_task({**config, "decision_mode": "keyword"}) is None


@pytest.mark.parametrize(
    ("item", "rejected"),
    [
        ({"商品标题": "二手手机盲盒", "当前售价": "¥100"}, True),
        ({"商品标题": "笔记本支架兼容手机整机", "当前售价": "¥100"}, False),
        ({"商品标题": "只有托盘没有机械臂", "当前售价": "¥100"}, True),
        ({"商品标题": "不只卖托盘，附赠托盘和机械臂"}, False),
        ({"商品标题": "仅出售托盘，另送机械臂"}, False),
        ({"商品标题": "普通支架", "当前售价": "¥120"}, True),
        ({"商品标题": "普通支架", "当前售价": "面议万"}, False),
    ],
)
def test_listing_rejects_only_explicit_disqualifiers(policy, item, rejected):
    assert bool(policy.check_listing(item, "50", "110")) == rejected


@pytest.mark.parametrize(
    ("area", "description", "rejected"),
    [
        ("广东", "仅限自提", True),
        ("广东", "不接受仅自提，可邮寄", False),
        ("广东", "仅自提，也可以邮寄", False),
        ("地区未知", "仅限自提", False),
        ("江苏", "仅限自提", False),
        ("江苏无锡市", "仅限自提", False),
        ("江苏南京市", "仅限自提", True),
        ("", "这件不含笔记本托盘", True),
        ("", "不确定是否缺少安装螺丝", False),
        ("", "可能缺少安装螺丝", False),
        ("", "托盘情况没写", False),
    ],
)
def test_detail_requires_explicit_evidence(policy, area, description, rejected):
    assert bool(policy.check_detail({"发货地区": area, "商品描述": description})) == rejected


def test_seller_uses_the_right_credit_grade_and_keeps_unknowns(policy):
    assert bool(policy.check_seller({"卖家信用等级": "卖家信用较差"}))
    assert policy.check_seller({"卖家信用等级": "暂无", "卖家芝麻信用": "信用一般"}) is None
    assert policy.check_seller({"卖家信用等级": "卖家信用优秀"}) is None


def test_item_description_is_extracted_from_detail():
    assert extract_item_description({"desc": "<p>含托盘</p> &amp; 附螺丝"}) == "含托盘  & 附螺丝"
    assert extract_item_description({"title": "只知道标题"}) == ""


def test_low_credit_stops_seller_history_after_existing_homepage_wait(monkeypatch, policy):
    class Response:
        url = "https://example.test/mtop.idle.web.user.page.head"

        async def json(self):
            return {}

    class Page:
        def on(self, name, listener):
            self.listener = listener

        async def goto(self, *args, **kwargs):
            await self.listener(Response())

        def remove_listener(self, *args):
            pass

        async def close(self):
            pass

    class Context:
        async def new_page(self):
            return Page()

    wait = AsyncMock()
    monkeypatch.setattr(scraper, "random_sleep", wait)
    monkeypatch.setattr(scraper, "parse_user_head_data", AsyncMock(return_value={
        "卖家信用等级": "卖家信用较差",
    }))
    screening = ScreeningRun(policy)

    profile = asyncio.run(scraper.scrape_user_profile(Context(), "seller-1", screening))

    assert profile == {"卖家信用等级": "卖家信用较差"}
    assert screening.seller_homepages == 1
    assert screening.seller_histories == 0
    wait.assert_awaited_once_with(2, 4)
