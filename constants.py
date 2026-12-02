# -*- coding: utf-8 -*-
"""插件全局常量。

插件名与版本号统一以 metadata.yaml 为唯一来源：
- 宿主按 metadata.yaml 的 name 推导插件目录名与插件注册名；
- Dashboard 插件列表读 metadata.yaml 的 version；
- 插件内 /stats 接口与 WebUI 侧栏显示的就是这里暴露的同一份常量。

改名或升版时只改 metadata.yaml 一处，避免插件名、路由前缀和版本号各说各话。
"""

import os

# 兜底值：仅在 metadata.yaml 读取失败时使用，正常情况一律以 metadata.yaml 为准。
PLUGIN_NAME = "astrbot_plugin_QQGM"
PLUGIN_VERSION = "v1.0.3"


def _load_metadata() -> dict:
    """读取插件根目录的 metadata.yaml；解析失败时返回空字典。"""
    try:
        import yaml

        meta_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "metadata.yaml"
        )
        with open(meta_path, "r", encoding="utf-8-sig") as f:
            data = yaml.safe_load(f) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


_metadata = _load_metadata()

# 插件唯一标识名，必须与 metadata.yaml 的 name 字段完全一致。
# WebUI 面板通过 /api/v1/plugins/extensions/<PLUGIN_NAME>/<endpoint> 回调本插件，
# 宿主按「插件名 + 路由」精确匹配 register_web_api 注册的路径；两者不一致时
# 所有接口都会返回「未找到该路由」。
PLUGIN_NAME = str(_metadata.get("name") or "").strip() or PLUGIN_NAME
PLUGIN_VERSION = str(_metadata.get("version") or "").strip() or PLUGIN_VERSION
