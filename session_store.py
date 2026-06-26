# -*- coding: utf-8 -*-
"""
会话存储模块（Session Store）
作者: 朱龙臻
学号: 2580201251033

职责:
    - 集中管理用户提问历史的存储与查询
    - 与业务逻辑解耦，方便后续替换为数据库/文件持久化方案
    - 对外提供统一接口，main.py 无需关心存储细节

接口说明:
    create_session()              -> str   创建新会话，返回 session_id
    append_question(sid, q)       -> list  追加提问，返回当前历史列表
    get_history(sid)              -> list  获取会话历史
    end_session(sid)              -> list  结束会话，返回完整历史并清除
    delete_session(sid)           -> bool  主动删除会话
    get_active_session_count()    -> int   当前活跃会话数（调试用）
"""

import uuid
from typing import Optional


class SessionStore:
    """会话存储抽象类，定义统一接口，便于替换底层实现。"""

    def create_session(self) -> str:
        raise NotImplementedError

    def append_question(self, sid: str, question: str) -> list[str]:
        raise NotImplementedError

    def get_history(self, sid: str) -> list[str]:
        raise NotImplementedError

    def end_session(self, sid: str) -> list[str]:
        raise NotImplementedError

    def delete_session(self, sid: str) -> bool:
        raise NotImplementedError


class MemorySessionStore(SessionStore):
    """内存字典实现。

    存储结构: {session_id: [question1, question2, ...]}
    适用场景: 单进程、开发测试、无需持久化。
    局限性: 服务重启后数据丢失；多 worker 不共享。
    """

    def __init__(self):
        self._sessions: dict[str, list[str]] = {}

    def create_session(self) -> str:
        sid = str(uuid.uuid4())
        self._sessions[sid] = []
        return sid

    def append_question(self, sid: str, question: str) -> list[str]:
        # 兼容: session 丢失时自动重建
        if sid not in self._sessions:
            self._sessions[sid] = []
        self._sessions[sid].append(question)
        return list(self._sessions[sid])

    def get_history(self, sid: str) -> list[str]:
        return list(self._sessions.get(sid, []))

    def end_session(self, sid: str) -> list[str]:
        """结束会话：返回完整历史并删除该会话。"""
        history = list(self._sessions.get(sid, []))
        self._sessions.pop(sid, None)
        return history

    def delete_session(self, sid: str) -> bool:
        existed = sid in self._sessions
        self._sessions.pop(sid, None)
        return existed

    def get_active_session_count(self) -> int:
        """调试用：查看当前活跃会话数。"""
        return len(self._sessions)


# ============================================================
# 全局单例：main.py 直接 import 使用
# 切换存储方案时，只需修改这一行实例化
# ============================================================
store: SessionStore = MemorySessionStore()
