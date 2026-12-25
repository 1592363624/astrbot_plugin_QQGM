"""内置词库/规则「只播种一次」回归测试。

覆盖：首次安装导入一次；用户手动清空后重启不再回灌；旧版本已有运行库升级后不重灌；
种子文件缺失时也不在后续启动反复尝试。
"""

import importlib.util
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "group_guardian_seed_once_tests"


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


def _load_storage():
    _install_astrbot_stubs()
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT)]
    sys.modules[PACKAGE] = package
    spec = importlib.util.spec_from_file_location(
        f"{PACKAGE}.storage", ROOT / "storage.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


storage_module = _load_storage()


def _make_seed_db(path: Path) -> None:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "CREATE TABLE lexicon_categories (name TEXT PRIMARY KEY, description TEXT)"
        )
        conn.execute(
            "CREATE TABLE lexicon_keywords ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, category TEXT NOT NULL, "
            "keyword TEXT NOT NULL, UNIQUE(category, keyword))"
        )
        conn.execute(
            "CREATE TABLE moderation_rules ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, category TEXT NOT NULL, "
            "pattern TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1, "
            "description TEXT, UNIQUE(category, pattern))"
        )
        conn.executemany(
            "INSERT INTO lexicon_categories(name, description) VALUES(?, ?)",
            [("political", "政治敏感"), ("porn", "色情")],
        )
        conn.executemany(
            "INSERT INTO lexicon_keywords(category, keyword) VALUES(?, ?)",
            [("political", "词A"), ("political", "词B"), ("porn", "词C")],
        )
        conn.executemany(
            "INSERT INTO moderation_rules(category, pattern, enabled, description) "
            "VALUES(?, ?, 1, '')",
            [("swear", "坏话1"), ("ad", "广告1")],
        )
        conn.commit()
    finally:
        conn.close()


def _delete_all_lexicon(store) -> None:
    with store._connect() as conn:
        conn.execute("DELETE FROM lexicon_keywords")
        conn.execute("DELETE FROM lexicon_categories")
        conn.commit()


def _delete_all_rules(store) -> None:
    with store._connect() as conn:
        conn.execute("DELETE FROM moderation_rules")
        conn.commit()


class SeedOnceTests(unittest.TestCase):
    def _store(self, temp_dir: str, plugin_dir: Path):
        return storage_module.SQLiteStorage(Path(temp_dir) / "data", str(plugin_dir))

    def test_fresh_install_imports_seed_lexicon_and_rules_once(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            plugin_dir = Path(temp_dir) / "plugin"
            plugin_dir.mkdir()
            _make_seed_db(plugin_dir / "lexicon.db")

            store = self._store(temp_dir, plugin_dir)
            store.initialize()

            self.assertEqual(3, store.count_lexicon_keywords())
            self.assertEqual(
                ["political", "porn"],
                [c["name"] for c in store.list_lexicon_categories()],
            )
            self.assertEqual(1, store.count_moderation_rules_filtered("ad", None, "广告1"))
            self.assertEqual(1, store.count_moderation_rules_filtered("swear", None, "坏话1"))
            self.assertEqual("1", store.get_meta(store._SEED_LEXICON_META_KEY, ""))
            self.assertEqual("1", store.get_meta(store._SEED_RULES_META_KEY, ""))

    def test_user_deleting_all_lexicon_and_rules_is_not_reseeded_on_restart(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            plugin_dir = Path(temp_dir) / "plugin"
            plugin_dir.mkdir()
            _make_seed_db(plugin_dir / "lexicon.db")
            store = self._store(temp_dir, plugin_dir)
            store.initialize()

            # 模拟用户通过 WebUI 清空全部分类（分类连同关键词）与全部正则规则
            store.delete_lexicon_categories(["political", "porn"])
            _delete_all_rules(store)
            self.assertEqual(0, store.count_lexicon_keywords())
            self.assertEqual(0, store.count_moderation_rules())

            # 重启：新实例重新 initialize，不得从种子库重新导入
            restarted = self._store(temp_dir, plugin_dir)
            restarted.initialize()

            self.assertEqual(0, restarted.count_lexicon_keywords())
            self.assertEqual([], restarted.list_lexicon_categories())
            self.assertEqual(0, restarted.count_moderation_rules())

    def test_user_deleting_only_keywords_keeps_categories_empty_on_restart(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            plugin_dir = Path(temp_dir) / "plugin"
            plugin_dir.mkdir()
            _make_seed_db(plugin_dir / "lexicon.db")
            store = self._store(temp_dir, plugin_dir)
            store.initialize()

            store.delete_lexicon_keywords_by_categories(["political", "porn"])
            self.assertEqual(0, store.count_lexicon_keywords())

            restarted = self._store(temp_dir, plugin_dir)
            restarted.initialize()

            self.assertEqual(0, restarted.count_lexicon_keywords())
            # 分类本身保留，只是关键词不再回灌
            self.assertEqual(
                ["political", "porn"],
                [c["name"] for c in restarted.list_lexicon_categories()],
            )

    def test_legacy_database_without_marker_is_not_reseeded(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            plugin_dir = Path(temp_dir) / "plugin"
            plugin_dir.mkdir()
            _make_seed_db(plugin_dir / "lexicon.db")
            store = self._store(temp_dir, plugin_dir)
            store.initialize()

            # 模拟旧版本运行库：没有播种标记，且用户已清空词库/规则
            with store._connect() as conn:
                conn.execute(
                    "DELETE FROM meta WHERE key IN (?, ?)",
                    (
                        store._SEED_LEXICON_META_KEY,
                        store._SEED_RULES_META_KEY,
                    ),
                )
                conn.commit()
            _delete_all_lexicon(store)
            _delete_all_rules(store)

            upgraded = self._store(temp_dir, plugin_dir)
            upgraded.initialize()

            self.assertEqual(0, upgraded.count_lexicon_keywords())
            self.assertEqual([], upgraded.list_lexicon_categories())
            self.assertEqual(0, upgraded.count_moderation_rules())
            # 旧库升级后补记标记，后续启动同样不再导入
            self.assertEqual("1", upgraded.get_meta(upgraded._SEED_LEXICON_META_KEY, ""))
            self.assertEqual("1", upgraded.get_meta(upgraded._SEED_RULES_META_KEY, ""))

    def test_missing_seed_file_marks_once_and_does_not_retry_later(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            plugin_dir = Path(temp_dir) / "plugin"
            plugin_dir.mkdir()

            store = self._store(temp_dir, plugin_dir)
            store.initialize()
            self.assertEqual(0, store.count_lexicon_keywords())
            self.assertEqual("1", store.get_meta(store._SEED_LEXICON_META_KEY, ""))
            self.assertEqual("1", store.get_meta(store._SEED_RULES_META_KEY, ""))

            # 之后才出现种子文件：不再补导入（仅在首次初始化时导入一次）
            _make_seed_db(plugin_dir / "lexicon.db")
            restarted = self._store(temp_dir, plugin_dir)
            restarted.initialize()
            self.assertEqual(0, restarted.count_lexicon_keywords())

    def test_repeated_initialize_does_not_duplicate_or_reseed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            plugin_dir = Path(temp_dir) / "plugin"
            plugin_dir.mkdir()
            _make_seed_db(plugin_dir / "lexicon.db")
            store = self._store(temp_dir, plugin_dir)
            store.initialize()
            rules_first = store.count_moderation_rules()

            store.initialize()

            self.assertEqual(3, store.count_lexicon_keywords())
            self.assertEqual(rules_first, store.count_moderation_rules())


if __name__ == "__main__":
    unittest.main()
