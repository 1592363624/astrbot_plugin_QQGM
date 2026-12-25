"""标记误判后自动撤销处罚（禁言→解禁）回归测试。"""

import importlib.util
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "group_guardian_false_positive_revoke_tests"


def _install_astrbot_stubs():
    astrbot = sys.modules.setdefault("astrbot", types.ModuleType("astrbot"))
    api = sys.modules.setdefault("astrbot.api", types.ModuleType("astrbot.api"))
    if not hasattr(api, "logger"):
        api.logger = types.SimpleNamespace(
            debug=lambda *a, **k: None,
            info=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            exception=lambda *a, **k: None,
        )
    astrbot.api = api


def _load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_install_astrbot_stubs()
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package
automaton = types.ModuleType(f"{PACKAGE}.automaton")
automaton.KeywordAutomaton = object
sys.modules[automaton.__name__] = automaton

utilities = _load_module(f"{PACKAGE}.utils", "utils.py")
_load_module(f"{PACKAGE}.constants", "constants.py")
web = _load_module(f"{PACKAGE}.web", "web.py")
moderation_review = _load_module(
    f"{PACKAGE}.moderation_review", "moderation_review.py"
)
storage_module = _load_module(f"{PACKAGE}.storage", "storage.py")


class _PersistentConfig(dict):
    def save_config(self):
        return True


class _Request:
    def __init__(self, args=None, body=None):
        self.args = dict(args or {})
        self.body = body or {}

    async def get_json(self, **_kwargs):
        return self.body


class _RevokeStorage:
    def __init__(self):
        self.latest = None
        self.latest_calls = []
        self.deleted = []
        self.audits = []

    def latest_mute_log(self, group_id, user_id, exclude_id=0):
        self.latest_calls.append((str(group_id), str(user_id), int(exclude_id)))
        return self.latest

    def delete_scheduled_unban_by_target(self, group_id, user_id):
        self.deleted.append((str(group_id), str(user_id)))
        return True

    def add_review_audit(self, action, actor="dashboard", detail="", suggestion_id=0):
        self.audits.append({
            "action": action, "actor": actor, "detail": detail,
            "suggestion_id": suggestion_id,
        })
        return len(self.audits)

    def get_group_configs(self, group_id):
        return {}


class _RevokeHarness(
    moderation_review.ModerationReviewMixin,
    utilities.UtilitiesMixin,
):
    def __init__(self, storage, config=None, unban_ok=True):
        self._storage = storage
        self.config = _PersistentConfig(config or {})
        self._config_schema = {}
        self.unban_calls = []
        self.unban_ok = unban_ok
        self._init_moderation_review()

    async def _unban_member(self, group_id, user_id, event=None):
        self.unban_calls.append((str(group_id), str(user_id)))
        return self.unban_ok


class _WebHarness(
    web.WebMixin,
    moderation_review.ModerationReviewMixin,
    utilities.UtilitiesMixin,
):
    def __init__(self, storage, config=None, unban_ok=True):
        self._storage = storage
        self.config = _PersistentConfig(config or {})
        self._config_schema = {}
        self._moderation_logs = []
        self.unban_calls = []
        self.unban_ok = unban_ok
        self._init_moderation_review()

    async def _unban_member(self, group_id, user_id, event=None):
        self.unban_calls.append((str(group_id), str(user_id)))
        return self.unban_ok

    async def _run_llm_with_limits(self, factory, timeout):
        return await factory()


def _mute_log(**overrides):
    log = {
        "id": 5,
        "ts": int(time.time()) - 60,
        "group_id": "123",
        "user_id": "456",
        "user_name": "tester",
        "msg_text": "正常聊天",
        "action": "撤回+禁言",
        "reason": "触发规则: political",
        "image_urls": [],
        "mute_seconds": 1800,
    }
    log.update(overrides)
    return log


class FalsePositiveRevokeTests(unittest.IsolatedAsyncioTestCase):
    async def test_active_mute_is_revoked_and_schedule_cleared(self):
        storage = _RevokeStorage()
        harness = _RevokeHarness(storage)

        result = await harness._revoke_penalty_for_false_positive(_mute_log())

        self.assertTrue(result["attempted"])
        self.assertTrue(result["success"])
        self.assertEqual("unmute", result["action"])
        self.assertEqual([("123", "456")], harness.unban_calls)
        self.assertEqual([("123", "456")], storage.deleted)
        self.assertEqual([("123", "456", 5)], storage.latest_calls)
        self.assertEqual(["penalty_revoked"], [a["action"] for a in storage.audits])
        self.assertIn("日志#5", storage.audits[0]["detail"])

    async def test_disabled_switch_skips_revocation(self):
        storage = _RevokeStorage()
        harness = _RevokeHarness(
            storage, config={"moderation_review_revoke_penalty": False}
        )

        result = await harness._revoke_penalty_for_false_positive(_mute_log())

        self.assertFalse(result["attempted"])
        self.assertFalse(result["success"])
        self.assertIn("未开启", result["message"])
        self.assertEqual([], harness.unban_calls)
        self.assertEqual([], storage.audits)

    async def test_recall_only_and_kick_are_not_revoked(self):
        storage = _RevokeStorage()
        harness = _RevokeHarness(storage)

        recall_only = await harness._revoke_penalty_for_false_positive(
            _mute_log(action="撤回")
        )
        kick = await harness._revoke_penalty_for_false_positive(
            _mute_log(action="踢出")
        )
        mute_failed = await harness._revoke_penalty_for_false_positive(
            _mute_log(action="撤回（禁言失败）")
        )

        self.assertFalse(recall_only["attempted"])
        self.assertIn("没有可撤销的禁言处罚", recall_only["message"])
        self.assertFalse(kick["attempted"])
        self.assertIn("无法自动撤销", kick["message"])
        self.assertFalse(mute_failed["attempted"])
        self.assertIn("禁言未生效", mute_failed["message"])
        self.assertEqual([], harness.unban_calls)
        self.assertEqual([], storage.audits)

    async def test_expired_mute_is_not_unmuted(self):
        storage = _RevokeStorage()
        harness = _RevokeHarness(storage)
        now = int(time.time())

        expired = await harness._revoke_penalty_for_false_positive(
            _mute_log(ts=now - 3600, mute_seconds=1800)
        )
        # 旧日志未记录禁言时长：按默认 1800 秒估算，已过期同样不动
        legacy_expired = await harness._revoke_penalty_for_false_positive(
            _mute_log(ts=now - 3600, mute_seconds=0)
        )

        self.assertFalse(expired["attempted"])
        self.assertIn("已到期", expired["message"])
        self.assertFalse(legacy_expired["attempted"])
        self.assertIn("已到期", legacy_expired["message"])
        self.assertEqual([], harness.unban_calls)

    async def test_legacy_log_inside_default_window_is_unmuted(self):
        storage = _RevokeStorage()
        harness = _RevokeHarness(storage)

        result = await harness._revoke_penalty_for_false_positive(
            _mute_log(ts=int(time.time()) - 60, mute_seconds=0)
        )

        self.assertTrue(result["attempted"])
        self.assertTrue(result["success"])
        self.assertEqual([("123", "456")], harness.unban_calls)

    async def test_permanent_mute_is_always_active(self):
        storage = _RevokeStorage()
        harness = _RevokeHarness(storage)

        result = await harness._revoke_penalty_for_false_positive(
            _mute_log(ts=int(time.time()) - 30 * 86400, mute_seconds=-1)
        )

        self.assertTrue(result["attempted"])
        self.assertTrue(result["success"])
        self.assertEqual([("123", "456")], harness.unban_calls)

    async def test_newer_mute_penalty_blocks_revocation(self):
        storage = _RevokeStorage()
        storage.latest = _mute_log(id=9, ts=int(time.time()) - 10)
        harness = _RevokeHarness(storage)

        result = await harness._revoke_penalty_for_false_positive(_mute_log())

        self.assertFalse(result["attempted"])
        self.assertIn("新的禁言处罚", result["message"])
        self.assertEqual([], harness.unban_calls)
        self.assertEqual([], storage.deleted)
        self.assertEqual([], storage.audits)

    async def test_unban_failure_is_reported_and_audited(self):
        storage = _RevokeStorage()
        harness = _RevokeHarness(storage, unban_ok=False)

        result = await harness._revoke_penalty_for_false_positive(_mute_log())

        self.assertTrue(result["attempted"])
        self.assertFalse(result["success"])
        self.assertIn("解除禁言失败", result["message"])
        self.assertEqual([], storage.deleted)
        self.assertEqual(
            ["penalty_revoke_failed"], [a["action"] for a in storage.audits]
        )

    async def test_web_mark_false_positive_revokes_and_confirmed_does_not(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = storage_module.SQLiteStorage(Path(temp_dir), str(ROOT))
            with store._connect() as conn:
                storage_module.SQLiteStorage._create_tables(conn)
            store.add_log({
                "id": 71,
                "time": "2026-12-25 15:19:00",
                "ts": int(time.time()) - 30,
                "group_id": "123",
                "user_id": "456",
                "user_name": "tester",
                "msg_text": "正常聊天被误判",
                "msg_preview": "正常聊天被误判",
                "action": "撤回+禁言",
                "reason": "触发规则: political",
                "image_urls": [],
                "mute_seconds": 1800,
            })
            persisted = store.get_log(71)
            self.assertEqual(1800, persisted["mute_seconds"])

            harness = _WebHarness(store)
            web.jsonify = lambda payload: payload
            web.quart_request = _Request(body={
                "log_id": 71, "verdict": "false_positive",
            })

            result = await harness._web_review_mark_feedback()

            self.assertEqual("success", result["status"])
            self.assertTrue(result["revoked"]["attempted"])
            self.assertTrue(result["revoked"]["success"])
            self.assertEqual([("123", "456")], harness.unban_calls)
            self.assertEqual(
                "false_positive", store.list_moderation_feedback()[0]["verdict"]
            )
            self.assertEqual(
                ["penalty_revoked"], [a["action"] for a in store.list_review_audit()]
            )

            # 确认违规不应撤销任何处罚
            store.add_log({
                "id": 72,
                "time": "2026-12-25 15:20:00",
                "ts": int(time.time()) - 10,
                "group_id": "123",
                "user_id": "789",
                "user_name": "tester2",
                "msg_text": "广告",
                "msg_preview": "广告",
                "action": "撤回+禁言",
                "reason": "疑似广告",
                "image_urls": [],
                "mute_seconds": 1800,
            })
            web.quart_request = _Request(body={
                "log_id": 72, "verdict": "confirmed_violation",
            })

            confirm_result = await harness._web_review_mark_feedback()

            self.assertEqual("success", confirm_result["status"])
            self.assertEqual({}, confirm_result["revoked"])
            self.assertEqual([("123", "456")], harness.unban_calls)

    async def test_sqlite_latest_mute_log_returns_newer_penalty(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = storage_module.SQLiteStorage(Path(temp_dir), str(ROOT))
            with store._connect() as conn:
                storage_module.SQLiteStorage._create_tables(conn)
            base = {
                "time": "2026-12-25 15:00:00", "group_id": "123",
                "user_id": "456", "user_name": "tester",
                "msg_text": "x", "msg_preview": "x",
                "reason": "r", "image_urls": [],
            }
            store.add_log(dict(base, id=1, ts=100, action="撤回+禁言", mute_seconds=60))
            self.assertIsNone(store.latest_mute_log("123", "456", exclude_id=1))

            store.add_log(dict(base, id=2, ts=200, action="禁言", mute_seconds=60))
            newer = store.latest_mute_log("123", "456", exclude_id=1)
            self.assertEqual(2, newer["id"])

            # 仅撤回的日志不算禁言处罚
            store.add_log(dict(base, id=3, ts=300, action="撤回", mute_seconds=0))
            still = store.latest_mute_log("123", "456", exclude_id=1)
            self.assertEqual(2, still["id"])

            # 其他用户不受影响
            self.assertIsNone(store.latest_mute_log("123", "999", exclude_id=1))


if __name__ == "__main__":
    unittest.main()
