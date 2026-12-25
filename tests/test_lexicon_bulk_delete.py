"""词库分类批量清空 / 删除分类 回归测试。"""

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "group_guardian_lexicon_bulk_delete_tests"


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
storage_module = _load_module(f"{PACKAGE}.storage", "storage.py")


class _Request:
    def __init__(self, args=None, body=None):
        self.args = dict(args or {})
        self.body = body or {}

    async def get_json(self, **_kwargs):
        return self.body


class _Harness(web.WebMixin, utilities.UtilitiesMixin):
    def __init__(self, storage):
        self._storage = storage
        self.rebuilt = []
        self.rebuild_ok = True

    def _apply_incremental_lexicon_rebuild(self, category):
        self.rebuilt.append(category)
        return self.rebuild_ok, ("" if self.rebuild_ok else "rebuild failed")


def _make_store(temp_dir):
    store = storage_module.SQLiteStorage(Path(temp_dir), str(ROOT))
    with store._connect() as conn:
        storage_module.SQLiteStorage._create_tables(conn)
        conn.execute(
            "INSERT INTO lexicon_categories(name, description) VALUES"
            " ('political', '政治敏感'), ('corruption', '贪污腐败'), ('ad', '广告')"
        )
        conn.executemany(
            "INSERT INTO lexicon_keywords(category, keyword) VALUES(?, ?)",
            [
                ("political", "关键词A"),
                ("political", "关键词B"),
                ("corruption", "关键词C"),
                ("ad", "关键词D"),
            ],
        )
        conn.commit()
    return store


class LexiconBulkDeleteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        web.jsonify = lambda payload: payload
        web.quart_request = _Request()

    async def test_storage_clears_keywords_of_selected_categories_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = _make_store(temp_dir)

            result = store.delete_lexicon_keywords_by_categories(
                ["political", "corruption", "political", " "]
            )

            self.assertEqual({"political": 2, "corruption": 1}, result)
            self.assertEqual(0, store.count_lexicon_keywords_filtered("political"))
            self.assertEqual(0, store.count_lexicon_keywords_filtered("corruption"))
            # 未选中的分类与分类本身都保留
            self.assertEqual(1, store.count_lexicon_keywords_filtered("ad"))
            names = [c["name"] for c in store.list_lexicon_categories()]
            self.assertEqual(["ad", "corruption", "political"], names)

    async def test_storage_deletes_categories_and_their_keywords(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = _make_store(temp_dir)

            result = store.delete_lexicon_categories(["political", "ad", "missing"])

            self.assertEqual(["political", "ad"], result["categories"])
            self.assertEqual(3, result["keyword_count"])
            names = [c["name"] for c in store.list_lexicon_categories()]
            self.assertEqual(["corruption"], names)
            self.assertEqual(0, store.count_lexicon_keywords_filtered("political"))
            self.assertEqual(1, store.count_lexicon_keywords_filtered("corruption"))

    async def test_web_clear_by_categories_rebuilds_each_category(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = _make_store(temp_dir)
            harness = _Harness(store)
            web.quart_request = _Request(body={
                "categories": ["political", "corruption"],
            })

            result = await harness._web_delete_lexicon_keywords_by_categories()

            self.assertEqual("success", result["status"])
            data = result["data"]
            self.assertEqual(3, data["deleted"])
            self.assertEqual({"political": 2, "corruption": 1}, data["deleted_by_category"])
            self.assertTrue(data["rebuilt"])
            self.assertEqual(["political", "corruption"], harness.rebuilt)
            self.assertIn("已清空 2 个分类共 3 条关键词", data["message"])

    async def test_web_clear_by_categories_validates_input_and_empty_result(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = _make_store(temp_dir)
            harness = _Harness(store)

            web.quart_request = _Request(body={"categories": []})
            missing = await harness._web_delete_lexicon_keywords_by_categories()
            self.assertEqual("error", missing["status"])
            self.assertEqual([], harness.rebuilt)

            web.quart_request = _Request(body={"categories": ["not_exists"]})
            empty = await harness._web_delete_lexicon_keywords_by_categories()
            self.assertEqual("error", empty["status"])
            self.assertIn("没有可删除", empty["message"])

    async def test_web_delete_categories_reports_and_rebuilds(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = _make_store(temp_dir)
            harness = _Harness(store)
            web.quart_request = _Request(body={"names": ["political", "corruption"]})

            result = await harness._web_delete_lexicon_categories()

            self.assertEqual("success", result["status"])
            data = result["data"]
            self.assertEqual(["political", "corruption"], data["deleted_categories"])
            self.assertEqual(3, data["deleted_keywords"])
            self.assertEqual(["political", "corruption"], harness.rebuilt)
            self.assertEqual(["ad"], [c["name"] for c in store.list_lexicon_categories()])

            web.quart_request = _Request(body={"names": []})
            missing = await harness._web_delete_lexicon_categories()
            self.assertEqual("error", missing["status"])

            web.quart_request = _Request(body={"names": ["not_exists"]})
            nothing = await harness._web_delete_lexicon_categories()
            self.assertEqual("error", nothing["status"])
            self.assertIn("未找到", nothing["message"])

    def test_category_name_normalizer_dedupes_and_trims(self):
        self.assertEqual(
            ["a", "b"], web.WebMixin._normalize_lexicon_category_names([" a ", "b", "a", "", None])
        )
        self.assertEqual(["x"], web.WebMixin._normalize_lexicon_category_names("x"))
        self.assertEqual([], web.WebMixin._normalize_lexicon_category_names({"x": 1}))
        self.assertEqual([], web.WebMixin._normalize_lexicon_category_names(None))


if __name__ == "__main__":
    unittest.main()
