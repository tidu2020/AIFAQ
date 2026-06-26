# -*- coding: utf-8 -*-
"""
小型人工智能基础问答系统 - FastAPI 后端
作者: 朱龙臻
学号: 2580201251033

启动方式:
    pip install -r requirements.txt
    uvicorn main:app --reload
访问:
    http://127.0.0.1:8000
"""

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from knowledge import match_answer, get_stats
import uuid
import os

app = FastAPI(title="AI 基础问答系统", version="1.0")

# 挂载静态目录（前端页面）
static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# ============================================================
# 会话管理：每个 session_id 对应一个提问历史列表
# ============================================================
sessions: dict[str, list[str]] = {}

# 退出指令（前端发送时统一为中文"退出"）
EXIT_COMMAND = "退出"


class AskRequest(BaseModel):
    """提问请求体。"""
    session_id: str
    question: str


class AskResponse(BaseModel):
    """提问响应体。"""
    answer: str
    history: list[str]
    ended: bool          # 是否已退出会话
    question_count: int  # 当前会话累计提问数


@app.get("/")
async def index():
    """返回前端页面。"""
    return FileResponse(os.path.join(static_dir, "index.html"))


@app.get("/api/session")
async def create_session():
    """创建新会话，返回 session_id。"""
    sid = str(uuid.uuid4())
    sessions[sid] = []
    return {"session_id": sid, "history": []}


@app.post("/api/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    """处理用户提问。

    逻辑:
      1. 若 session_id 不存在则新建历史列表
      2. 若 question == "退出": 返回完整历史并结束会话
      3. 否则将问题追加到历史列表，返回匹配答案
    """
    sid = req.session_id
    question = req.question.strip()

    # 兼容: session 丢失时自动重建
    if sid not in sessions:
        sessions[sid] = []

    # 退出指令: 返回完整历史并清除会话
    if question == EXIT_COMMAND:
        history = list(sessions.get(sid, []))
        sessions.pop(sid, None)
        return AskResponse(
            answer=f"会话已结束，您本次共提问 {len(history)} 次，感谢使用！",
            history=history,
            ended=True,
            question_count=len(history),
        )

    # 空输入处理
    if not question:
        return AskResponse(
            answer="输入为空，请重新输入。",
            history=list(sessions[sid]),
            ended=False,
            question_count=len(sessions[sid]),
        )

    # 记录用户提问
    sessions[sid].append(question)

    # 关键词匹配返回答案
    answer = match_answer(question)
    return AskResponse(
        answer=answer,
        history=list(sessions[sid]),
        ended=False,
        question_count=len(sessions[sid]),
    )


@app.get("/api/stats")
async def stats():
    """返回知识库统计信息。"""
    return get_stats()


@app.delete("/api/session/{sid}")
async def delete_session(sid: str):
    """主动清除指定会话。"""
    existed = sid in sessions
    sessions.pop(sid, None)
    return JSONResponse({"deleted": existed, "session_id": sid})
