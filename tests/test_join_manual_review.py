"""入群转人工：群内待审核通知与引用回复审核回归测试（v2.8.12）。"""

import asyncio
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_membership_api_result as mtest  # noqa: E402  复用入群审核测试桩

membership = mtest.membership


class _ReplyEvent:
    """群消息事件桩：带引用段与纯文本。"""

    def __init__(self, client, reply_id, text, group_id=123):
        self.client = client
        self.message_str = text
        self.raw_event = {
            "post_type": "message",
            "message_type": "group",
            "group_id": group_id,
            "user_id": 10086,
        }
        self._reply_id = str(reply_id)

    def get_messages(self):
        if self._reply_id is None:
            return []
        return [{"type": "reply", "data": {"id": self._reply_id}}]


class _ReplyHarness(mtest._Harness):
    def __init__(self, admin=True):
        super().__init__()
        self.admin = admin

    def _try_get_sender_id(self, event):
        return "10086"

    async def _is_admin(self, event):
        return self.admin


def _send_result_client(message_id=10001):
    return mtest._Client({"status": "ok", "retcode": 0, "data": {"message_id": message_id}})


class JoinManualNotifyTests(unittest.IsolatedAsyncioTestCase):
    async def test_manual_sends_notice_and_registers_pending(self):
        harness = _ReplyHarness()
        client = _send_result_client(message_id=10001)
        event = mtest._Event(client)
        event.raw_event["comment"] = "问题：请填写进群原因\n答案：下整合包"

        handled = await harness._handle_group_request(event)

        self.assertTrue(handled)
        notices = [c for c in client.calls if c[0] == "send_group_msg"]
        self.assertEqual(len(notices), 1)
        text = notices[0][1]["message"]
        self.assertIn("[入群审核] 收到新的加群申请", text)
        self.assertIn("申请人: Q(456)", text)
        self.assertIn("问题: 请填写进群原因", text)
        self.assertIn("答案: 下整合包", text)
        self.assertIn("「通过」或「拒绝 [原因]」", text)
        info = harness._peek_pending_join_review("123", "10001")
        self.assertIsNotNone(info)
        self.assertEqual(info["flag"], "request-flag")
        self.assertEqual(info["user_id"], "456")
        self.assertIn("转人工", harness.logs[0][4])

    async def test_manual_notice_without_level_when_protocol_omits(self):
        harness = _ReplyHarness()
        client = _send_result_client()
        event = mtest._Event(client)
        event.raw_event["comment"] = "普通答案"

        await harness._handle_group_request(event)

        notice = next(c for c in client.calls if c[0] == "send_group_msg")
        self.assertNotIn("QQ等级", notice[1]["message"])

    async def test_quote_review_disabled_skips_pending_registration(self):
        harness = _ReplyHarness()
        harness.cfg_values["join_manual_quote_review"] = False
        client = _send_result_client()
        event = mtest._Event(client)
        event.raw_event["comment"] = "随便"

        handled = await harness._handle_group_request(event)

        self.assertTrue(handled)
        notice = next(c for c in client.calls if c[0] == "send_group_msg")
        self.assertIn("QQ客户端", notice[1]["message"])
        self.assertIsNone(harness._peek_pending_join_review("123", "10001"))

    async def test_notify_send_failure_counts_as_unhandled(self):
        harness = _ReplyHarness()
        client = mtest._Client({"status": "failed", "retcode": 1, "msg": "denied"})
        event = mtest._Event(client)
        event.raw_event["comment"] = "随便"

        handled = await harness._handle_group_request(event)

        self.assertFalse(handled)
        self.assertEqual(harness.logs, [])


class JoinQuoteReviewTests(unittest.IsolatedAsyncioTestCase):
    async def _prepare_pending(self, harness):
        client = _send_result_client(message_id=10001)
        event = mtest._Event(client)
        event.raw_event["comment"] = "问题：请填写进群原因\n答案：下整合包"
        self.assertTrue(await harness._handle_group_request(event))
        return client

    async def test_admin_quote_reply_approves(self):
        harness = _ReplyHarness(admin=True)
        await self._prepare_pending(harness)

        reply = _ReplyEvent(_send_result_client(), 10001, "通过")
        consumed = await harness._handle_join_review_reply(reply)

        self.assertTrue(consumed)
        approvals = [
            c for c in reply.client.calls if c[0] == "set_group_add_request"
        ]
        self.assertEqual(len(approvals), 1)
        self.assertTrue(approvals[0][1]["approve"])
        self.assertEqual(len(harness.notifications), 1)
        self.assertTrue(harness.notifications[0][3])  # approved
        self.assertIsNone(harness._peek_pending_join_review("123", "10001"))

    async def test_admin_quote_reply_rejects_with_reason(self):
        harness = _ReplyHarness(admin=True)
        await self._prepare_pending(harness)

        reply = _ReplyEvent(_send_result_client(), 10001, "拒绝 答案敷衍")
        consumed = await harness._handle_join_review_reply(reply)

        self.assertTrue(consumed)
        approvals = [
            c for c in reply.client.calls if c[0] == "set_group_add_request"
        ]
        self.assertEqual(len(approvals), 1)
        self.assertFalse(approvals[0][1]["approve"])
        self.assertEqual(approvals[0][1]["reason"], "答案敷衍")

    async def test_non_admin_reply_is_ignored(self):
        harness = _ReplyHarness(admin=False)
        await self._prepare_pending(harness)

        reply = _ReplyEvent(_send_result_client(), 10001, "通过")
        consumed = await harness._handle_join_review_reply(reply)

        self.assertFalse(consumed)
        self.assertEqual(reply.client.calls, [])
        self.assertIsNotNone(harness._peek_pending_join_review("123", "10001"))

    async def test_unrelated_reply_text_is_ignored(self):
        harness = _ReplyHarness(admin=True)
        await self._prepare_pending(harness)

        reply = _ReplyEvent(_send_result_client(), 10001, "这个怎么弄？")
        consumed = await harness._handle_join_review_reply(reply)

        self.assertFalse(consumed)
        self.assertEqual(reply.client.calls, [])
        self.assertIsNotNone(harness._peek_pending_join_review("123", "10001"))

    async def test_reply_without_quote_or_unknown_id_is_ignored(self):
        harness = _ReplyHarness(admin=True)
        await self._prepare_pending(harness)

        no_quote = _ReplyEvent(_send_result_client(), None, "通过")
        self.assertFalse(await harness._handle_join_review_reply(no_quote))
        unknown = _ReplyEvent(_send_result_client(), 99999, "通过")
        self.assertFalse(await harness._handle_join_review_reply(unknown))
        non_group = _ReplyEvent(_send_result_client(), 10001, "通过")
        non_group.raw_event["post_type"] = "message_sent"
        self.assertFalse(await harness._handle_join_review_reply(non_group))

    async def test_second_reply_after_processed_is_noop(self):
        harness = _ReplyHarness(admin=True)
        await self._prepare_pending(harness)

        first = _ReplyEvent(_send_result_client(), 10001, "通过")
        self.assertTrue(await harness._handle_join_review_reply(first))
        second = _ReplyEvent(_send_result_client(), 10001, "通过")
        self.assertFalse(await harness._handle_join_review_reply(second))
        total = [
            c for c in first.client.calls + second.client.calls
            if c[0] == "set_group_add_request"
        ]
        self.assertEqual(len(total), 1)

    async def test_process_failure_notifies_and_clears_entry(self):
        harness = _ReplyHarness(admin=True)
        await self._prepare_pending(harness)

        reply = _ReplyEvent(
            mtest._Client({"status": "failed", "retcode": 1, "msg": "expired"}),
            10001, "通过",
        )
        consumed = await harness._handle_join_review_reply(reply)

        self.assertTrue(consumed)
        self.assertEqual(harness.notifications, [])
        self.assertIsNone(harness._peek_pending_join_review("123", "10001"))
        # 失败时尝试发提示（同一失败 client 上 send_group_msg 也会失败，但应有调用记录）
        self.assertIn(
            "send_group_msg", [c[0] for c in reply.client.calls]
        )


class PendingStoreTests(unittest.TestCase):
    def test_ttl_expiry(self):
        harness = _ReplyHarness()
        harness._remember_pending_join_review(
            "123", "m1", {"flag": "f", "sub_type": "add", "user_id": "u", "comment": ""}
        )
        self.assertIsNotNone(harness._peek_pending_join_review("123", "m1"))
        entry = harness._pending_join_review_store()["123"]["m1"]
        entry["ts"] -= membership.MembershipMixin.JOIN_REVIEW_TTL_SECONDS + 1
        self.assertIsNone(harness._peek_pending_join_review("123", "m1"))
        self.assertIsNone(harness._pop_pending_join_review("123", "m1"))

    def test_pop_removes_empty_group_bucket(self):
        harness = _ReplyHarness()
        harness._remember_pending_join_review(
            "123", "m1", {"flag": "f", "sub_type": "add", "user_id": "u", "comment": ""}
        )
        info = harness._pop_pending_join_review("123", "m1")
        self.assertIsNotNone(info)
        self.assertEqual(harness._pending_join_review_store(), {})


if __name__ == "__main__":
    unittest.main()
