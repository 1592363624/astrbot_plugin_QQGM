"""Regression tests for anti-flood repeat and rate detection."""

import asyncio
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import anti_flood


def _load_moderation():
    """AstrBot 不在测试环境时用一个最小 shim 载入 moderation 模块。

    shim 逐个子模块补齐而不是"整体缺省才创建"：其它测试可能已经注册了
    部分 ``astrbot.*`` 模块，整体跳过会导致 ``astrbot.core`` 缺失。
    """
    def ensure(name, is_package=False):
        module = sys.modules.get(name)
        if module is None:
            module = types.ModuleType(name)
            sys.modules[name] = module
        if is_package and not hasattr(module, "__path__"):
            module.__path__ = []
        return module

    ensure("astrbot", is_package=True)
    api = ensure("astrbot.api")
    if not hasattr(api, "logger"):
        api.logger = types.SimpleNamespace(debug=lambda *a, **k: None,
                                           warning=lambda *a, **k: None,
                                           info=lambda *a, **k: None,
                                           exception=lambda *a, **k: None)
    ensure("astrbot.core", is_package=True)
    ensure("astrbot.core.platform", is_package=True)
    ensure("astrbot.core.platform.sources", is_package=True)
    ensure("astrbot.core.platform.sources.aiocqhttp", is_package=True)
    event_module = ensure(
        "astrbot.core.platform.sources.aiocqhttp.aiocqhttp_message_event"
    )
    if not hasattr(event_module, "AiocqhttpMessageEvent"):
        event_module.AiocqhttpMessageEvent = object

    path = Path(__file__).resolve().parents[1] / "moderation.py"
    spec = importlib.util.spec_from_file_location("group_guardian_moderation_flood", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


moderation = _load_moderation()


AntiFloodMixin = anti_flood.AntiFloodMixin


class _Harness(AntiFloodMixin):
    def __init__(self, **overrides):
        self.values = {
            "anti_flood_rate_per_second": 0,
            "anti_flood_rate_per_minute": 0,
            "anti_flood_rate_per_hour": 0,
            "anti_flood_night_enabled": False,
            "repeat_detect_enabled": True,
            "repeat_detect_window_seconds": 120,
            "repeat_detect_count": 3,
            "long_text_detect_enabled": False,
            "long_text_threshold": 0,
        }
        self.values.update(overrides)
        self._init_anti_flood()

    def _cfg(self, key, default=False, group_id=None):
        return self.values.get(key, default)

    def _cfg_int(self, key, default=0, group_id=None):
        return int(self.values.get(key, default))


class AntiFloodRepeatTests(unittest.TestCase):
    @staticmethod
    def _record(harness, *texts):
        with patch.object(anti_flood.time, "time", return_value=1000.0):
            for index, value in enumerate(texts, start=1):
                harness._record_message("100", "200", str(index), value)
            return harness._check_anti_flood("100", "200")

    def test_separate_images_do_not_trigger_repeat_detection(self):
        harness = _Harness(repeat_detect_count=5)

        detected, info = self._record(
            harness, "[图片]", "[图片]", "[图片]", "[图片]", "[图片]"
        )

        self.assertFalse(detected)
        self.assertIsNone(info)

    def test_multiple_media_placeholders_are_not_repeat_keys(self):
        placeholders = (
            "[图片][图片]",
            " [图片] \n [商城表情] [表情] ",
            "[语音][视频][文件]",
            "[合并转发消息] [空消息]",
        )
        for value in placeholders:
            with self.subTest(value=value):
                detected, info = self._record(_Harness(), value, value, value)
                self.assertFalse(detected)
                self.assertIsNone(info)

    def test_repeated_text_still_triggers_on_configured_count(self):
        detected, info = self._record(
            _Harness(), "same message", "same message", "same message"
        )

        self.assertTrue(detected)
        self.assertEqual(info["rate"], "重复消息")
        self.assertEqual(info["count"], 3)
        self.assertEqual(info["msg_ids"], ["3", "2", "1"])

    def test_text_with_image_remains_repeatable(self):
        detected, info = self._record(
            _Harness(), "same caption[图片]", "same caption[图片]", "same caption[图片]"
        )

        self.assertTrue(detected)
        self.assertEqual(info["rate"], "重复消息")

    def test_latest_media_does_not_fall_back_to_older_text(self):
        detected, info = self._record(
            _Harness(repeat_detect_count=2), "older text", "older text", "[图片]"
        )

        self.assertFalse(detected)
        self.assertIsNone(info)

    def test_images_still_count_toward_rate_limits(self):
        harness = _Harness(anti_flood_rate_per_second=2, repeat_detect_count=2)

        detected, info = self._record(harness, "[图片]", "[图片]", "[图片]")

        self.assertTrue(detected)
        self.assertEqual(info["rate"], "每秒")
        self.assertEqual(info["count"], 3)

    def test_night_window_supports_cross_midnight_boundaries(self):
        harness = _Harness(
            anti_flood_night_enabled=True,
            anti_flood_night_start_hour=23,
            anti_flood_night_end_hour=6,
        )

        def localtime(value):
            return SimpleNamespace(tm_hour=int(value))

        with patch.object(anti_flood.time, "localtime", side_effect=localtime):
            self.assertTrue(harness._is_anti_flood_night_time(now_ts=23))
            self.assertTrue(harness._is_anti_flood_night_time(now_ts=5))
            self.assertFalse(harness._is_anti_flood_night_time(now_ts=6))
            self.assertFalse(harness._is_anti_flood_night_time(now_ts=22))

    def test_night_window_same_start_and_end_is_all_day(self):
        harness = _Harness(
            anti_flood_night_enabled=True,
            anti_flood_night_start_hour=4,
            anti_flood_night_end_hour=4,
        )

        with patch.object(
            anti_flood.time,
            "localtime",
            return_value=SimpleNamespace(tm_hour=12),
        ):
            self.assertTrue(harness._is_anti_flood_night_time(now_ts=123))

    def test_night_limits_replace_all_three_rate_windows(self):
        harness = _Harness(
            anti_flood_rate_per_second=50,
            anti_flood_rate_per_minute=60,
            anti_flood_rate_per_hour=70,
            anti_flood_night_enabled=True,
            anti_flood_night_start_hour=0,
            anti_flood_night_end_hour=6,
            anti_flood_night_rate_per_second=1,
            anti_flood_night_rate_per_minute=2,
            anti_flood_night_rate_per_hour=3,
        )

        with patch.object(
            anti_flood.time,
            "localtime",
            return_value=SimpleNamespace(tm_hour=2),
        ):
            limits = harness._get_effective_rate_limits(now_ts=1000)

        self.assertEqual(
            {"per_second": 1, "per_minute": 2, "per_hour": 3, "night": True},
            limits,
        )

    def test_night_rate_limit_reports_night_label(self):
        harness = _Harness(
            anti_flood_rate_per_second=50,
            anti_flood_night_enabled=True,
            anti_flood_night_start_hour=0,
            anti_flood_night_end_hour=6,
            anti_flood_night_rate_per_second=1,
            repeat_detect_count=99,
        )
        with patch.object(anti_flood.time, "time", return_value=1000.0), patch.object(
            anti_flood.time,
            "localtime",
            return_value=SimpleNamespace(tm_hour=2),
        ):
            harness._record_message("100", "200", "1", "first")
            harness._record_message("100", "200", "2", "second")
            detected, info = harness._check_anti_flood("100", "200")

        self.assertTrue(detected)
        self.assertEqual("夜间每秒", info["rate"])
        self.assertEqual(1, info["limit"])

    def test_duplicate_delivery_does_not_create_an_extra_rate_event(self):
        harness = _Harness()

        with patch.object(anti_flood.time, "monotonic", return_value=1000.0):
            self.assertFalse(
                harness._anti_flood_event_is_duplicate("100", "200", "msg-1")
            )
            self.assertTrue(
                harness._anti_flood_event_is_duplicate("100", "200", "msg-1")
            )
            self.assertFalse(
                harness._anti_flood_event_is_duplicate("100", "200", "msg-2")
            )

    def test_event_identity_falls_back_to_raw_message_id(self):
        event = SimpleNamespace(
            message_obj=SimpleNamespace(message_id=""),
            raw_event={"message_id": 456},
        )

        harness = _Harness()
        self.assertEqual(
            harness._anti_flood_event_message_identity(event),
            ("456", "456"),
        )

    def test_event_identity_reads_deep_nested_raw_message_id(self):
        event = SimpleNamespace(
            message_obj=SimpleNamespace(message_id=""),
            raw_event={
                "data": {"event": {"raw_message": {"msg_id": 789}}},
            },
        )
        harness = _Harness()

        tracking_id, recall_id = harness._anti_flood_event_message_identity(event)

        self.assertEqual((tracking_id, recall_id), ("789", "789"))
        with patch.object(anti_flood.time, "monotonic", return_value=1000.0):
            self.assertFalse(
                harness._anti_flood_event_is_duplicate("100", "200", tracking_id)
            )
            self.assertTrue(
                harness._anti_flood_event_is_duplicate("100", "200", tracking_id)
            )

    def test_sequence_fallback_is_not_recallable_and_missing_id_is_still_counted(self):
        sequence_event = SimpleNamespace(
            message_obj=SimpleNamespace(message_id="", message_seq=12),
            raw_event={},
        )
        harness = _Harness(anti_flood_rate_per_second=2)

        self.assertEqual(
            harness._anti_flood_event_message_identity(sequence_event),
            ("seq:12", ""),
        )
        self.assertEqual(
            harness._anti_flood_recallable_message_id("seq:12"),
            "",
        )

        with patch.object(anti_flood.time, "time", return_value=1000.0):
            for index in range(3):
                harness._record_message("100", "200", "", f"message-{index}")

            detected, info = harness._check_anti_flood("100", "200")
        self.assertTrue(detected)
        self.assertEqual(info["count"], 3)

    def test_cooldown_expiry_discards_messages_seen_while_suppressed(self):
        harness = _Harness()
        with patch.object(anti_flood.time, "time", return_value=1000.0):
            harness._record_message("100", "200", "before", "before penalty")
            harness._mark_anti_flood_penalty("100", "200", 30)
        with patch.object(anti_flood.time, "time", return_value=1010.0):
            harness._record_message("100", "200", "during", "during cooldown")
        with patch.object(anti_flood.time, "time", return_value=1030.0):
            self.assertFalse(harness._anti_flood_in_cooldown("100", "200"))

        self.assertNotIn("100", harness._anti_flood_data)


class AntiFloodLongTextRecallTests(unittest.TestCase):
    """长文本由单条消息触发，必须跳过"撤回阈值"直接撤回该条消息。"""

    def test_long_text_trigger_is_always_recallable(self):
        harness = _Harness(long_text_detect_enabled=True, long_text_threshold=10)

        with patch.object(anti_flood.time, "time", return_value=1000.0):
            harness._record_message("100", "200", "41", "短消息")
            harness._record_message("100", "200", "42", "这是一条很长很长的违规广告内容")
            detected, info = harness._check_anti_flood("100", "200")

        self.assertTrue(detected)
        self.assertEqual(info["rate"], "长文本")
        self.assertEqual(info["unit"], "字")
        self.assertEqual(info["count"], 15)
        self.assertEqual(info["limit"], 10)
        # 只撤回触发违规的那一条，不牵连用户的其他消息
        self.assertEqual(info["msg_ids"], ["42"])
        # 用户总共只发了 2 条，远低于默认撤回阈值 20；always_recall 用于跳过该门槛
        self.assertEqual(info["total_msgs"], 2)
        self.assertTrue(info["always_recall"])

    def test_rate_trigger_keeps_recall_threshold_semantics(self):
        harness = _Harness(anti_flood_rate_per_second=2)

        with patch.object(anti_flood.time, "time", return_value=1000.0):
            for index in range(3):
                harness._record_message("100", "200", str(index), f"message-{index}")
            detected, info = harness._check_anti_flood("100", "200")

        self.assertTrue(detected)
        self.assertEqual(info["rate"], "每秒")
        # 速率触发仍受撤回阈值约束，不应无条件撤回
        self.assertFalse(info.get("always_recall"))


class _GuardEvent:
    def __init__(self, msg_id):
        self.message_obj = SimpleNamespace(message_id=msg_id, message=[])
        self.raw_event = {}
        self.stop_calls = 0

    def stop_event(self):
        self.stop_calls += 1

    @staticmethod
    def get_sender_name():
        return "祁"


class AntiFloodGuardRecallTests(unittest.TestCase):
    """入口层验证：长文本触发后即使条数低于阈值也要真的撤回。"""

    class _GuardHarness(anti_flood.AntiFloodMixin):
        def __init__(self, text):
            self.text = text
            self.recalled = []
            self._init_anti_flood()

        @staticmethod
        def _try_get_sender_id(_event):
            return "3969947470"

        @staticmethod
        async def _is_admin(_event):
            return False

        @staticmethod
        def _moderation_in_penalty_cooldown(_group_id, _user_id):
            return False

        def _format_message_content(self, _raw, include_forward_content=True):
            return self.text

        @staticmethod
        def _cfg(name, default=True, group_id=""):
            values = {
                "anti_flood_enabled": True,
                "anti_flood_recall_enabled": True,
                "appeal_enabled": False,
            }
            return values.get(name, default)

        @staticmethod
        def _cfg_int(name, default=0, group_id=""):
            values = {
                "anti_flood_mute_duration": 300,
                "anti_flood_recall_threshold": 20,
            }
            return values.get(name, default)

        @staticmethod
        async def _mute_member(_event, _duration):
            return True

        @staticmethod
        def _schedule_unban(*_args):
            return None

        @staticmethod
        def _log_moderation(*_args, **_kwargs):
            return None

        async def _recall_msg(self, _event, msg_id):
            self.recalled.append(msg_id)
            return True

    def test_long_text_recalls_even_below_recall_threshold(self):
        harness = self._GuardHarness("长" * 694)
        event = _GuardEvent("1574846411")

        blocked, notice = asyncio.run(
            moderation.ModerationMixin._anti_flood_guard(harness, event, "720937751")
        )

        self.assertTrue(blocked)
        # 用户只发了 1 条，远低于撤回阈值 20，仍然要撤回这条超长消息
        self.assertEqual(harness.recalled, ["1574846411"])
        self.assertIn("长文本 694 字/上限 500 字", notice)
        self.assertIn("已撤回 1 条消息", notice)
        self.assertEqual(event.stop_calls, 1)

    def test_rate_flood_below_threshold_is_not_recalled(self):
        harness = self._GuardHarness("短消息")
        event = _GuardEvent("88")

        # 让速率检测触发：1 秒上限设为 1，同一秒内发 2 条
        harness._cfg_int = lambda name, default=0, group_id="": {
            "anti_flood_rate_per_second": 1,
            "anti_flood_mute_duration": 300,
            "anti_flood_recall_threshold": 20,
        }.get(name, default)
        with patch.object(anti_flood.time, "time", return_value=1000.0):
            harness._record_message("720937751", "3969947470", "87", "短消息")
            blocked, notice = asyncio.run(
                moderation.ModerationMixin._anti_flood_guard(harness, event, "720937751")
            )

        self.assertTrue(blocked)
        # 速率触发但只有 2 条 < 阈值 20：只禁言不撤回
        self.assertEqual(harness.recalled, [])
        self.assertNotIn("已撤回", notice)


if __name__ == "__main__":
    unittest.main()
