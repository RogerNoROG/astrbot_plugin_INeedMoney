"""Offline tests with an in-memory AstrBot host and HTTP responses."""
import importlib.util
import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch


class Star:
    def __init__(self, context, config):
        self.context = context


def decorator(*args):
    return lambda handler: handler


class Message:
    def message(self, text):
        return text


stubs = {
    "astrbot.api": SimpleNamespace(AstrBotConfig=dict, logger=logging.getLogger("test")),
    "astrbot.api.event": SimpleNamespace(AstrMessageEvent=object, MessageChain=Message,
                                          filter=SimpleNamespace(command=decorator)),
    "astrbot.api.star": SimpleNamespace(Context=object, Star=Star, register=decorator),
    "astrbot.core.utils.astrbot_path": SimpleNamespace(get_astrbot_plugin_data_path=lambda: "."),
}
with patch.dict(sys.modules, stubs):
    spec = importlib.util.spec_from_file_location("plugin", Path(__file__).parents[1] / "main.py")
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)


class BalanceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(patch.object(plugin, "ALERT_STATE_FILE", Path(directory.name) / "state.json"))
        self.host = SimpleNamespace(send_message=AsyncMock(return_value=True))
        self.config = dict(deepseek_enabled=True, low_balance_threshold=5, deepseek_api_key="unit",
                           derouter_api_key="unit", notification_sessions=["test:FriendMessage:1"])
        self.bot = plugin.INeedMoneyPlugin(self.host, self.config)
        http = self.enterContext(patch.object(plugin.aiohttp, "ClientSession"))
        self.session = http.return_value.__aenter__.return_value = MagicMock()
        self.response = MagicMock(status=200)
        self.response.text = AsyncMock()
        for method in ("get", "post", "request"):
            getattr(self.session, method).return_value.__aenter__.return_value = self.response

    async def test_normal_low_cooldown_and_recovery(self):
        for amount, count in [(9, 0), (2, 1), (1, 1), (5, 2), (6, 2)]:
            self.response.text.return_value = json.dumps({
                "balance_infos": [{"currency": "CNY", "total_balance": amount}]})
            await self.bot._check_and_notify()
            self.assertEqual(self.host.send_message.await_count, count)
            self.assertFalse(self.session.get.call_args.kwargs["allow_redirects"])
            if amount == 2:
                reloaded = plugin.INeedMoneyPlugin(self.host, self.config)
                self.assertFalse(reloaded._alert_is_due("deepseek"))
        low, recovery = self.host.send_message.await_args_list
        self.assertIn("2.00", low.args[1])
        self.assertIn("恢复", recovery.args[1])

    async def test_no_untrusted_provider_text_in_alerts(self):
        self.response.status = 402
        self.response.text.return_value = "private response"
        hit, detail = await self.bot._probe_budget("test")
        self.assertTrue(hit)
        self.assertNotIn("private", detail)
        self.assertFalse(self.session.post.call_args.kwargs["allow_redirects"])
        self.response.status = 200
        self.response.text.return_value = '{"error":"private response"}'
        with self.assertRaises(plugin.BalanceQueryError) as caught:
            await self.bot._query_derouter_balance()
        self.assertNotIn("private", str(caught.exception))
        self.assertFalse(self.session.get.call_args.kwargs["allow_redirects"])

    async def test_peer_and_redirect_policy(self):
        for url in ["http://remote.invalid", "https://user:pass@example.org", "file:///tmp/test"]:
            with self.assertRaises(plugin.BalanceQueryError):
                plugin._validate_endpoint(url)
        self.config["custom_balance_api_url"] = "http://127.0.0.1:5000/balance"
        self.response.status = 302
        with self.assertRaises(plugin.BalanceQueryError):
            await self.bot._query_custom_balance()
        self.assertFalse(self.session.request.call_args.kwargs["allow_redirects"])

    async def test_no_paid_probe_by_default(self):
        await self.bot._check_budget_probe("derouter")
        self.session.post.assert_not_called()

    async def test_no_group_delivery_after_leaving(self):
        client = SimpleNamespace(call_action=AsyncMock(return_value=[{"group_id": 2}]))
        self.host.get_platform_inst = lambda _: SimpleNamespace(get_client=lambda: client)
        self.assertFalse(await self.bot._notify_session("test:GroupMessage:1", "private"))
        self.host.send_message.assert_not_awaited()

    async def test_non_admin_cannot_read_or_subscribe(self):
        event = SimpleNamespace(is_admin=lambda: False, plain_result=str)
        for handler in (self.bot.query_balance, self.bot.test_alert_in_chat,
                        self.bot.test_recovery_in_chat, self.bot.show_session_id,
                        self.bot.add_notification_session, self.bot.monitor_status):
            result = [msg async for msg in handler(event)]
            self.assertIn("管理员", result[0])
        self.session.get.assert_not_called()
        self.assertEqual(self.config["notification_sessions"], ["test:FriendMessage:1"])
