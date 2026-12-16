# -*- coding: utf-8 -*-
"""
DataSphereSolution AI Management 콘솔
- ConPTY(pywinpty)로 claude 를 실제 콘솔에서 실행
- xterm.js 화면을 pywebview(WebView2) 창으로 띄움
- 탐색기에서 파일을 끌어다 놓으면 실제 경로를 입력
- 창을 닫으면 claude 세션과 서버도 같이 종료

사용법: pythonw dss_console.py [작업폴더]   (기본 D:\\999.PPMES)
"""
import asyncio
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import unicodedata
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import webview
import websockets
from webview.dom import DOMEventHandler
from winpty import PtyProcess

APP_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(APP_DIR, "web")
WORK_DIR = sys.argv[1] if len(sys.argv) > 1 else r"D:\999.PPMES"
# pywinpty 가 따옴표를 이스케이프하므로 따옴표 없이 전달
CLAUDE_CMD = "cmd.exe /c chcp 65001 >nul & claude"
INHERIT_BLOCK = {"CLAUDECODE", "CLAUDE_CODE_CHILD_SESSION", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SSE_PORT"}
REPLAY_LIMIT = 400_000      # 새로고침 시 다시 보여줄 출력 버퍼 크기
APP_TITLE = "DataSphereSolution AI Management"
ICON_PATH = os.path.join(APP_DIR, "app.ico")
PROJECTS_FILE = os.path.join(APP_DIR, "projects.json")


def load_projects():
    """프로젝트 목록 [{name, path}] — 파일이 없거나 깨졌으면 빈 목록"""
    try:
        with open(PROJECTS_FILE, encoding="utf-8") as f:
            return [p for p in json.load(f) if p.get("name") and p.get("path")]
    except Exception:
        return []


def project_name(path):
    """목록에 등록된 경로면 그 이름, 아니면 폴더명"""
    norm = os.path.normcase(os.path.abspath(path))
    for p in load_projects():
        if os.path.normcase(os.path.abspath(p["path"])) == norm:
            return p["name"]
    return os.path.basename(norm.rstrip("\\/")) or path


VSCODE_EXE = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Microsoft VS Code", "Code.exe")


def open_in_editor(path):
    """VS Code 가 있으면 VS Code → 없으면 윈도우 기본 프로그램 → 그래도 안 되면 메모장. 새 창이 앞으로 나오게 허용"""
    try:
        ctypes.windll.user32.AllowSetForegroundWindow(-1)   # ASFW_ANY
    except Exception:
        pass
    if os.path.exists(VSCODE_EXE):
        subprocess.Popen([VSCODE_EXE, path])
        return
    try:
        os.startfile(path)
    except OSError:
        subprocess.Popen(["notepad.exe", path])


def open_project_window(path):
    """선택한 프로젝트 폴더로 콘솔 창을 새 프로세스로 하나 더 띄움"""
    exe = sys.executable
    pyw = os.path.join(os.path.dirname(exe), "pythonw.exe")
    if os.path.exists(pyw):
        exe = pyw                                    # 콘솔 창 없이 실행
    subprocess.Popen([exe, os.path.abspath(__file__), path], cwd=APP_DIR,
                     creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)


# ── 사용량·계정 표시 ──
# 앱이 띄운 claude 의 상태줄을 dss_statusline.py 로 바꿔(--settings) claude 가 넘겨주는 사용량(rate_limits)을 파일로 받음
_TMP = os.environ.get("TEMP", APP_DIR)
USAGE_FILE = os.path.join(_TMP, "DSS_usage.json")
DSS_SETTINGS_FILE = os.path.join(_TMP, "DSS_claude_settings.json")


def write_dss_settings():
    """앱 전용 claude 설정: 사용자의 원래 statusLine 설정은 유지하고 command 만 앞단 스크립트로"""
    try:
        with open(os.path.expanduser(r"~\.claude\settings.json"), encoding="utf-8") as f:
            sl = dict(json.load(f).get("statusLine") or {})
    except Exception:
        sl = {}
    sl.update(type="command", command='py "' + os.path.join(APP_DIR, "dss_statusline.py").replace("\\", "/") + '"')
    try:
        with open(DSS_SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump({"statusLine": sl}, f, ensure_ascii=False)
    except Exception:
        pass


def read_usage():
    try:
        with open(USAGE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


APP_SETTINGS_FILE = os.path.join(APP_DIR, "app_settings.json")


def read_app_settings():
    """앱 설정 (주간 잔액 계산 기준 금액 등). 파일이 없거나 깨졌으면 기본값"""
    s = {"weekly_budget_krw": 70000, "budget_note": "월 $200 ÷ 4주 ≈ 주 70,000원"}
    try:
        with open(APP_SETTINGS_FILE, encoding="utf-8") as f:
            s.update(json.load(f))
    except Exception:
        pass
    return s


def save_app_setting(key, value):
    """app_settings.json 에서 key 하나만 바꿔 저장 (다른 값은 그대로)"""
    try:
        with open(APP_SETTINGS_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
    data[key] = value
    with open(APP_SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_account():
    """~/.claude.json 의 계정 표시용 값만 (토큰 등 비밀 값은 읽지 않음)"""
    try:
        with open(os.path.expanduser(r"~\.claude.json"), encoding="utf-8") as f:
            a = json.load(f).get("oauthAccount") or {}
        return {"email": a.get("emailAddress", ""), "plan": a.get("planDisplayName", ""), "name": a.get("displayName", "")}
    except Exception:
        return {}


# 클립보드 이미지 붙여넣기 시 저장 폴더
CLIP_DIR = os.path.join(os.environ.get("TEMP", APP_DIR), "DSS_clipboard")


# ── 시작 배너(로고·버전·모델·폴더 3줄) 치환 ──
# 배너 3줄을 BANNER_TEXT 3줄로 교체 (줄 수 동일 → 화면 배치 유지)
# 배너가 잘려 들어와 끝내 다 안 오면 보이는 글자만 같은 폭 공백으로 바꿈
# 배너 첫 줄 로고 시작 "▐▛" — 색상 출력 시 두 글자 사이에 색 코드가 끼므로 허용
BANNER_RE = re.compile(r"▐(?:\x1b\[[0-9;]*m)*▛")
# 청크 끝이 "▐" (+ 색 코드 일부) 로 끝나면 다음 청크까지 보류
BANNER_TAIL_RE = re.compile(r"▐(?:\x1b(?:\[[0-9;]*m?)?)*$")
BANNER_LINES = 3
BANNER_HOLD_SEC = 0.3       # 배너가 잘려 들어오면 나머지를 기다리는 최대 시간
TOKEN_RE = re.compile(
    r"\x1b\[[0-9;?<>=]*[ -/]*[@-~]"          # CSI (커서 이동·색상 등)
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"    # OSC (창 제목 등)
    r"|\x1b[@-_]|\r\n|[\r\n]|.", re.S)


# 배너 자리에 넣을 문구 3줄 (줄 수를 배너와 같게 유지해야 claude 화면 계산이 맞음)
def _rgb(r, g, b):
    return f"\x1b[38;2;{r};{g};{b}m"


BANNER_TEXT = (
    f"\x1b[2G\x1b[1m{_rgb(56, 189, 248)}◆ DataSphereSolution\x1b[22m  {_rgb(167, 139, 250)}AI Management\x1b[0m\x1b[K\r\n"
    f"\x1b[4G{_rgb(226, 232, 240)}Data 위에 AI를, AI 위에 사람을\x1b[0m\x1b[K\r\n"
    f"\x1b[4G{_rgb(139, 152, 173)}오늘의 작업을 시작하세요.\x1b[0m\x1b[K\r\n"
)


def blank_text(s):
    out = []
    for tok in TOKEN_RE.findall(s):
        if tok.startswith("\x1b") or tok in ("\r\n", "\r", "\n"):
            out.append(tok)
        else:
            out.append("  " if unicodedata.east_asian_width(tok) in ("W", "F") else " ")
    return "".join(out)


def mask_banner(s, final=False):
    """배너 3줄을 BANNER_TEXT 로 치환. 배너가 덜 들어왔으면 (처리된 앞부분, 보류할 뒷부분) 반환"""
    out, pos = [], 0
    while True:
        m = BANNER_RE.search(s, pos)
        if not m:
            t = None if final else BANNER_TAIL_RE.search(s, pos)
            if t:
                out.append(s[pos:t.start()])
                return "".join(out), s[t.start():]
            out.append(s[pos:])
            return "".join(out), ""
        i = m.start()
        end = i
        for _ in range(BANNER_LINES):
            j = s.find("\n", end)
            if j < 0:
                break
            end = j + 1
        else:
            out.append(s[pos:i])
            out.append(BANNER_TEXT)
            pos = end
            continue
        # 줄바꿈이 모자람 = 배너가 잘려 들어옴
        if final:
            out.append(s[pos:i])
            out.append(blank_text(s[i:]))
            return "".join(out), ""
        out.append(s[pos:i])
        return "".join(out), s[i:]


# ── 하단 입력창 '/' 명령 도움창 목록 ──
# claude 기본 명령 (설치 파일에서 읽을 수 없어 고정 목록)
BUILTIN_CMDS = [
    ("add-dir", "작업 폴더 추가"), ("agents", "에이전트 관리"), ("batch", "대규모 변경을 조사·계획 후 병렬 실행"),
    ("clear", "대화 기록 지우고 새로 시작 (reset)"), ("compact", "대화 요약해서 컨텍스트 줄이기"),
    ("config", "설정 열기"), ("context", "컨텍스트 사용량 보기"), ("copy", "마지막 응답 복사"),
    ("cost", "비용·토큰 사용량"), ("doctor", "설치 상태 점검"), ("exit", "종료"),
    ("export", "대화를 파일·클립보드로 내보내기"), ("fast", "빠른 모드 켜기/끄기"),
    ("focus", "포커스 보기 전환"), ("help", "도움말"), ("hooks", "훅 설정"), ("ide", "IDE 연동"),
    ("init", "CLAUDE.md 생성"), ("login", "로그인"), ("logout", "로그아웃"), ("mcp", "MCP 서버 관리"),
    ("memory", "메모리 파일 편집"), ("model", "모델 변경"), ("permissions", "권한 설정"),
    ("plugin", "플러그인 관리"), ("release-notes", "릴리스 노트"), ("resume", "이전 대화 이어하기"),
    ("review", "코드 리뷰"), ("rewind", "이전 시점으로 되돌리기"), ("status", "상태 보기"),
    ("statusline", "상태줄 설정"), ("subtask", "하위 에이전트로 작업 보내기"),
    ("terminal-setup", "터미널 키 설정"), ("todos", "할 일 목록"), ("usage", "사용량 한도"), ("vim", "vim 모드"),
    # 내장 스킬
    ("code-review", "변경분 버그 리뷰"), ("simplify", "변경 코드 정리·단순화"), ("security-review", "보안 리뷰"),
    ("loop", "반복 실행"), ("schedule", "예약 실행"), ("run", "앱 실행해서 확인"),
    ("fewer-permission-prompts", "권한 확인창 줄이기"), ("update-config", "settings.json 설정"),
    ("keybindings-help", "단축키 설정"), ("claude-api", "Claude API 참고"), ("workflow-authoring", "워크플로 작성 참고"),
    ("plugin-authoring", "플러그인 작성"), ("deep-research", "심층 조사"),
]


def _md_desc(path):
    """md 파일의 frontmatter description (없으면 본문 첫 줄)"""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read(8000).splitlines()
    except Exception:
        return ""
    body = lines
    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                body = lines[i + 1:]
                break
            m = re.match(r"description:\s*(.*)$", lines[i])
            if m:
                val = m.group(1).strip()
                if val in ("", ">", "|", ">-", "|-"):       # 여러 줄 값: 들여쓴 다음 줄들
                    val = " ".join(x.strip() for x in lines[i + 1:] if x.startswith((" ", "\t")))
                return val.strip("'\"").replace("**", "").replace("`", "")
    for x in body:
        x = x.strip().lstrip("#").strip()
        if x:
            return x.replace("**", "").replace("`", "")
    return ""


def _scan_dir(base, prefix, out):
    """base/commands/*.md, base/skills/*/SKILL.md 를 out 에 추가"""
    cdir, sdir = os.path.join(base, "commands"), os.path.join(base, "skills")
    if os.path.isdir(cdir):
        for fn in os.listdir(cdir):
            if fn.endswith(".md"):
                out.append({"name": prefix + fn[:-3], "desc": _md_desc(os.path.join(cdir, fn))})
    if os.path.isdir(sdir):
        for d in os.listdir(sdir):
            p = os.path.join(sdir, d, "SKILL.md")
            if os.path.isfile(p):
                out.append({"name": prefix + d, "desc": _md_desc(p)})


def list_commands():
    home = os.path.join(os.path.expanduser("~"), ".claude")
    out = []
    _scan_dir(os.path.join(WORK_DIR, ".claude"), "", out)       # 프로젝트
    _scan_dir(home, "", out)                                    # 사용자
    plugin_dirs = []
    try:
        with open(os.path.join(home, "plugins", "installed_plugins.json"), encoding="utf-8") as f:
            for key, arr in json.load(f).get("plugins", {}).items():
                if arr and arr[-1].get("installPath"):
                    plugin_dirs.append((key.split("@")[0], arr[-1]["installPath"]))
    except Exception:
        pass
    synced = os.path.join(home, "plugins", "synced")
    for root, dirs, files in os.walk(synced) if os.path.isdir(synced) else []:
        if os.path.basename(root) == ".claude-plugin" and "plugin.json" in files:
            try:
                with open(os.path.join(root, "plugin.json"), encoding="utf-8") as f:
                    plugin_dirs.append((json.load(f).get("name") or "", os.path.dirname(root)))
            except Exception:
                pass
            dirs[:] = []
    for name, path in plugin_dirs:
        if name and os.path.isdir(path):
            _scan_dir(path, name + ":", out)
    seen = {c["name"] for c in out}
    out += [{"name": n, "desc": d} for n, d in BUILTIN_CMDS if n not in seen]
    uniq = {}
    for c in out:
        uniq.setdefault(c["name"], c)
    return sorted(uniq.values(), key=lambda c: c["name"])


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Session:
    """claude 콘솔 세션 1개 (탭 하나). 출력은 Hub 를 통해 화면들로 보냄"""

    def __init__(self, hub, sid, title):
        self.hub = hub
        self.loop = hub.loop
        self.sid = sid
        self.title = title
        self.pty = None
        self.buffer = ""
        self.pending = ""
        self.started = 0
        self.gen = 0            # 재시작 구분용
        self.cinfo = None       # claude 세션 정보 {sessionId, name}
        self.resume = None      # 첫 시작 때 이어 열 claude 세션 ID (--resume)

    def start(self):
        self.gen += 1
        self.buffer = ""
        self.pending = ""
        rows, cols = self.hub.size
        # 다른 claude 세션에서 띄운 경우 자식 세션 표시 변수가 상속되지 않도록 제거
        env = {k: v for k, v in os.environ.items() if k not in INHERIT_BLOCK}
        cmd = CLAUDE_CMD
        if os.path.exists(DSS_SETTINGS_FILE):
            cmd += f" --settings {DSS_SETTINGS_FILE}"   # 상태줄 앞단(사용량 수집) — 공백 없는 경로라 따옴표 불필요
        if self.resume and UUID_RE.match(self.resume):
            cmd += f" --resume {self.resume}"          # 최근 세션 목록에서 고른 대화 이어 열기
        self.resume = None                             # '새 세션'(다시 시작)은 새 대화로
        self.pty = PtyProcess.spawn(cmd, cwd=WORK_DIR, env=env, dimensions=(rows, cols))
        self.started = time.time()
        threading.Thread(target=self._reader, args=(self.pty, self.gen), daemon=True).start()
        self.broadcast({"t": "s", "state": "running", "pid": self.pty.pid, "started": self.started})

    def stop(self):
        if self.pty and self.pty.isalive():
            try:
                self.pty.terminate(force=True)
            except Exception:
                pass

    def _reader(self, pty, gen):
        while True:
            try:
                data = pty.read(8192)
            except EOFError:
                break
            except Exception:
                break
            if data:
                self.loop.call_soon_threadsafe(self._on_output, data, gen)
        self.loop.call_soon_threadsafe(self._on_exit, gen)

    def _on_output(self, data, gen, final=False):
        if gen != self.gen:
            return
        data, self.pending = mask_banner(self.pending + data, final)
        if self.pending:
            # 배너 나머지가 안 오면 잠시 뒤 있는 그대로 치환해서 내보냄
            self.loop.call_later(BANNER_HOLD_SEC, self._flush_pending, gen, self.pending)
        if data:
            self.buffer = (self.buffer + data)[-REPLAY_LIMIT:]
            self.broadcast({"t": "o", "d": data})

    def _flush_pending(self, gen, snapshot):
        if gen == self.gen and self.pending and self.pending is snapshot:
            self._on_output("", gen, final=True)

    def _on_exit(self, gen):
        if gen != self.gen:
            return
        self.broadcast({"t": "s", "state": "exited"})

    def broadcast(self, msg):
        msg["sid"] = self.sid
        self.hub.broadcast(msg)

    def alive(self):
        return bool(self.pty and self.pty.isalive())

    def state_msg(self):
        return {"t": "s", "sid": self.sid, "state": "running" if self.alive() else "exited",
                "pid": self.pty.pid if self.pty else None, "started": self.started}


class Hub:
    """창 하나의 세션(탭) 목록 + 접속한 화면(웹소켓)들"""

    def __init__(self, loop):
        self.loop = loop
        self.clients = set()
        self.sessions = {}      # sid → Session (탭 순서 유지)
        self.seq = 0
        self.active = None      # 화면에서 보고 있는 탭 (파일 끌어다 놓기 대상)
        self.size = (30, 120)   # rows, cols — 모든 탭이 같은 터미널 영역을 씀

    def broadcast(self, msg):
        raw = json.dumps(msg, ensure_ascii=False)
        for ws in list(self.clients):
            asyncio.ensure_future(self._safe_send(ws, raw))

    @staticmethod
    async def _safe_send(ws, raw):
        try:
            await ws.send(raw)
        except Exception:
            pass

    def tabs_msg(self):
        return {"t": "tabs", "tabs": [{"sid": s.sid, "title": s.title} for s in self.sessions.values()]}

    def new_session(self, resume=None, title=None):
        self.seq += 1
        s = Session(self, f"s{self.seq}", title or f"세션 {self.seq}")
        s.resume = resume
        self.sessions[s.sid] = s
        self.broadcast(self.tabs_msg())         # 화면이 탭(터미널)을 먼저 만든 뒤
        s.start()                               # 출력 시작
        self.active = s.sid
        return s

    def close_session(self, sid):
        s = self.sessions.pop(sid, None)
        if s:
            s.stop()
        if not self.sessions:                   # 마지막 탭을 닫으면 새 세션 하나 유지
            self.new_session()
        else:
            if self.active == sid:
                self.active = next(iter(self.sessions))
            self.broadcast(self.tabs_msg())

    def resize(self, rows, cols):
        self.size = (rows, cols)
        for s in self.sessions.values():
            if s.alive():
                s.pty.setwinsize(rows, cols)

    def active_session(self):
        return self.sessions.get(self.active)

    def stop_all(self):
        for s in self.sessions.values():
            s.stop()


async def serve(ctx):
    """웹소켓·정적 파일 서버 (백그라운드 스레드에서 실행). 준비되면 ctx 를 채우고 ready 신호"""
    loop = asyncio.get_running_loop()
    hub = Hub(loop)
    stop_event = asyncio.Event()

    async def send(ws, msg):
        await ws.send(json.dumps(msg, ensure_ascii=False))

    async def handle_recent(ws):
        """왼쪽 세션 목록 + 이 창 탭/다른 창 실행/상태 표시"""
        items = await loop.run_in_executor(None, recent_sessions, WORK_DIR)
        states = await loop.run_in_executor(None, running_session_states)
        here = {s.cinfo["sessionId"]: s.sid for s in hub.sessions.values() if s.cinfo}
        for it in items:
            st = states.get(it["id"])
            it["tab"] = here.get(it["id"])                       # 이 창의 탭에 열려 있음
            it["running"] = bool(st) and not it["tab"]           # 다른 창에서 실행 중
            it["status"] = st["status"] if st else ""            # busy / waiting / idle
            it["waitingFor"] = st["waitingFor"] if st else ""
        folders = [{"id": f["id"], "name": f["name"], "collapsed": f["collapsed"]} for f in load_folders(WORK_DIR)]
        await send(ws, {"t": "recent", "items": items, "folders": folders})

    async def handle_msg(ws, msg):
        """화면에서 온 메시지 하나 처리"""
        t = msg.get("t")
        s = hub.sessions.get(msg.get("sid"))
        if t == "i":
            if s and s.alive():
                s.pty.write(msg["d"])
        elif t == "r":
            hub.resize(max(5, int(msg["r"])), max(20, int(msg["c"])))
            if not hub.sessions:
                hub.new_session()            # 첫 화면 크기를 받은 뒤 첫 세션 시작
        elif t == "new":
            ns = hub.new_session()
            await send(ws, {"t": "focus", "sid": ns.sid})
        elif t == "recent":
            await handle_recent(ws)
        elif t == "rename":                                         # 세션 이름 바꾸기 → 열린 탭 제목도
            rid = msg.get("id", "")
            if UUID_RE.match(rid):
                name = save_name(WORK_DIR, rid, msg.get("name", ""))
                changed = False
                for s in hub.sessions.values():
                    if s.cinfo and s.cinfo.get("sessionId") == rid:
                        full = name or msg.get("orig") or s.title
                        s.title = (full[:14] + "…") if len(full) > 15 else full   # 탭 제목은 이어 열기와 같은 길이로
                        changed = True
                if changed:
                    hub.broadcast(hub.tabs_msg())
            await handle_recent(ws)
        elif t == "groups":                                         # 고정 + 폴더 배치를 한 번에 저장
            if isinstance(msg.get("pins"), list):
                save_pinned(WORK_DIR, msg["pins"])
            if isinstance(msg.get("folders"), list):
                save_folders(WORK_DIR, msg["folders"])
            await handle_recent(ws)
        elif t == "pin_order":                                      # 고정 세션 순서 저장 → 목록 다시
            save_pinned(WORK_DIR, msg.get("ids") or [])
            await handle_recent(ws)
        elif t == "resume":
            rid = msg.get("id", "")
            opened = next((s for s in hub.sessions.values() if s.cinfo and s.cinfo["sessionId"] == rid), None)
            if opened:
                await send(ws, {"t": "focus", "sid": opened.sid})      # 이미 열린 탭으로 이동
            elif UUID_RE.match(rid):
                title = (msg.get("title") or "").strip()
                title = (title[:14] + "…") if len(title) > 15 else (title or "이어 열기")
                ns = hub.new_session(resume=rid, title=title)
                await send(ws, {"t": "focus", "sid": ns.sid})
        elif t == "close":
            hub.close_session(msg.get("sid"))
            if hub.active:
                await send(ws, {"t": "focus", "sid": hub.active})
        elif t == "active":
            if s:
                hub.active = s.sid
        elif t == "restart":
            if s:
                s.stop()
                await send(ws, {"t": "clear", "sid": s.sid})
                s.start()
        elif t == "folder":
            subprocess.Popen(["explorer", WORK_DIR])
        elif t == "open_project":
            path = msg.get("path", "")
            if os.path.isdir(path):
                open_project_window(path)
                await ws.send(json.dumps({"t": "toast", "d": f"{project_name(path)} 창을 여는 중…"}, ensure_ascii=False))
            else:
                await ws.send(json.dumps({"t": "toast", "d": f"폴더가 없습니다: {path}"}, ensure_ascii=False))
        elif t == "edit_projects":
            open_in_editor(PROJECTS_FILE)
        elif t == "set_skin":                                       # 화면 스킨 저장
            if msg.get("skin") in ("dark", "white", "pink", "yellow", "xmas"):
                save_app_setting("skin", msg["skin"])
        elif t == "projects":
            await ws.send(json.dumps({"t": "projects", "projects": load_projects()}, ensure_ascii=False))
        elif t == "cmds":
            cmds = await asyncio.to_thread(list_commands)
            await ws.send(json.dumps({"t": "cmds", "cmds": cmds}, ensure_ascii=False))
        elif t == "quit":
            if ctx.get("window"):
                ctx["window"].destroy()   # 창 닫기 → webview.start() 반환 → 종료

    async def handler(ws):
        hub.clients.add(ws)
        await send(ws, {"t": "info", "cwd": WORK_DIR, "name": project_name(WORK_DIR), "projects": load_projects()})
        await send(ws, {"t": "account", "account": read_account(), "settings": read_app_settings()})
        if last_usage["v"]:
            await send(ws, {"t": "usage", "usage": last_usage["v"]})
        if hub.sessions:                         # 새로고침 재접속: 탭과 각 탭 출력 다시 보내기
            await send(ws, hub.tabs_msg())
            for s in hub.sessions.values():
                if s.buffer:
                    await send(ws, {"t": "o", "sid": s.sid, "d": s.buffer})
                if s.pty:
                    await send(ws, s.state_msg())
                if s.cinfo:
                    await send(ws, {"t": "sinfo", "sid": s.sid, "info": s.cinfo})
            if hub.active:
                await send(ws, {"t": "focus", "sid": hub.active})
        try:
            async for raw in ws:
                try:
                    await handle_msg(ws, json.loads(raw))
                except websockets.ConnectionClosed:
                    raise
                except Exception as ex:                         # 한 메시지 오류로 연결이 끊기지 않게
                    try:
                        await send(ws, {"t": "toast", "d": f"처리 중 오류: {ex}"})
                    except Exception:
                        pass
        except websockets.ConnectionClosed:
            pass
        finally:
            hub.clients.discard(ws)

    # 정적 파일 서버
    http_port, ws_port = free_port(), free_port()
    httpd = ThreadingHTTPServer(("127.0.0.1", http_port),
                                partial(QuietHandler, directory=WEB_DIR))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    last_usage = {"v": read_usage()}

    async def watch_claude_sessions():
        # 3초마다 탭별 claude 세션 ID 확인 (/resume·/clear 로 바뀌어도 따라감) + 사용량 파일 변경 확인
        while True:
            await asyncio.sleep(3)
            u = read_usage()
            if u and u != last_usage["v"]:
                last_usage["v"] = u
                hub.broadcast({"t": "usage", "usage": u})
            try:
                table = await loop.run_in_executor(None, _process_table)
            except Exception:
                continue
            for s in list(hub.sessions.values()):
                info = claude_session_info(s.pty.pid, table) if s.alive() else None
                if info != s.cinfo:
                    s.cinfo = info
                    hub.broadcast({"t": "sinfo", "sid": s.sid, "info": info})

    loop.create_task(watch_claude_sessions())

    async with websockets.serve(handler, "127.0.0.1", ws_port, max_size=None):
        ctx.update(url=f"http://127.0.0.1:{http_port}/index.html?ws={ws_port}",
                   loop=loop, hub=hub, stop=stop_event)
        ctx["ready"].set()
        await stop_event.wait()

    hub.stop_all()
    httpd.shutdown()


# ── 윈도우 클립보드 직접 읽기/쓰기 (WebView2 의 navigator.clipboard 가 실패하는 경우 대비) ──
import ctypes
from ctypes import wintypes

_u32 = ctypes.WinDLL("user32", use_last_error=True)
_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_u32.OpenClipboard.argtypes = [wintypes.HWND]
_u32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
_u32.SetClipboardData.restype = wintypes.HANDLE
_u32.GetClipboardData.argtypes = [wintypes.UINT]
_u32.GetClipboardData.restype = wintypes.HANDLE
_k32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
_k32.GlobalAlloc.restype = wintypes.HGLOBAL
_k32.GlobalLock.argtypes = [wintypes.HGLOBAL]
_k32.GlobalLock.restype = wintypes.LPVOID
_k32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
CF_UNICODETEXT, GMEM_MOVEABLE = 13, 2


def _open_clipboard():
    for _ in range(10):                          # 다른 프로그램이 잡고 있으면 잠깐 재시도
        if _u32.OpenClipboard(None):
            return True
        time.sleep(0.03)
    return False


def set_clipboard(text):
    data = text.encode("utf-16-le") + b"\x00\x00"
    h = _k32.GlobalAlloc(GMEM_MOVEABLE, len(data))
    p = _k32.GlobalLock(h)
    ctypes.memmove(p, data, len(data))
    _k32.GlobalUnlock(h)
    if not _open_clipboard():
        return False
    try:
        _u32.EmptyClipboard()
        return bool(_u32.SetClipboardData(CF_UNICODETEXT, h))
    finally:
        _u32.CloseClipboard()


def get_clipboard():
    if not _open_clipboard():
        return ""
    try:
        h = _u32.GetClipboardData(CF_UNICODETEXT)
        if not h:
            return ""
        p = _k32.GlobalLock(h)
        try:
            return ctypes.wstring_at(p)
        finally:
            _k32.GlobalUnlock(h)
    finally:
        _u32.CloseClipboard()


# ── claude 세션 ID: pty(cmd.exe) 아래 claude.exe 의 PID → ~/.claude/sessions/<pid>.json ──
class _PE32(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]


_k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
_k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
_k32.Process32FirstW.argtypes = _k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PE32)]
_k32.CloseHandle.argtypes = [wintypes.HANDLE]
CLAUDE_SESSIONS_DIR = os.path.join(os.path.expanduser("~"), ".claude", "sessions")


def _process_table():
    """[(pid, parent_pid, exe 이름)]"""
    snap = _k32.CreateToolhelp32Snapshot(0x2, 0)              # TH32CS_SNAPPROCESS
    rows, pe = [], _PE32()
    pe.dwSize = ctypes.sizeof(_PE32)
    try:
        ok = _k32.Process32FirstW(snap, ctypes.byref(pe))
        while ok:
            rows.append((pe.th32ProcessID, pe.th32ParentProcessID, pe.szExeFile.lower()))
            ok = _k32.Process32NextW(snap, ctypes.byref(pe))
    finally:
        _k32.CloseHandle(snap)
    return rows


def claude_session_info(root_pid, table=None):
    """root_pid 아래(자손)에서 claude.exe 를 찾아 세션 정보 파일의 {sessionId, name} 반환"""
    table = table if table is not None else _process_table()
    children = {}
    for pid, ppid, exe in table:
        children.setdefault(ppid, []).append((pid, exe))
    stack = [root_pid]
    while stack:
        for pid, exe in children.get(stack.pop(), []):
            if exe == "claude.exe":
                try:
                    with open(os.path.join(CLAUDE_SESSIONS_DIR, f"{pid}.json"), encoding="utf-8") as f:
                        j = json.load(f)
                    return {"sessionId": j.get("sessionId", ""), "name": j.get("name", ""),
                            "status": j.get("status", ""), "waitingFor": j.get("waitingFor", "")}
                except Exception:
                    return None
            stack.append(pid)
    return None


# ── 최근 세션 목록: ~/.claude/projects/<인코딩된 작업폴더>/<세션ID>.jsonl ──
CLAUDE_PROJECTS_DIR = os.path.join(os.path.expanduser("~"), ".claude", "projects")
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_session_meta_cache = {}    # 경로 → (mtime, 메타)


def project_history_dir(work_dir):
    """작업 폴더의 대화 기록 폴더 (폴더명은 영숫자 외 문자를 '-' 로 바꾼 것, 드라이브 대소문자는 섞여 있음)"""
    want = re.sub(r"[^A-Za-z0-9]", "-", os.path.abspath(work_dir)).lower()
    try:
        for name in os.listdir(CLAUDE_PROJECTS_DIR):
            if name.lower() == want:
                return os.path.join(CLAUDE_PROJECTS_DIR, name)
    except Exception:
        pass
    return None


def _session_meta(path):
    """제목(사용자 지정 > 자동 제목 > 첫 질문 > 첫 슬래시 명령)과 답변 여부 — 앞부분만 읽음"""
    title = custom = prompt = cmd = xmsg = None
    answered = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i > 600 or (title and answered and prompt):
                break
            if '"custom-title"' in line or '"ai-title"' in line:
                try:
                    j = json.loads(line)
                except Exception:
                    continue
                if j.get("type") == "custom-title" and j.get("customTitle"):
                    custom = j["customTitle"]
                elif j.get("type") == "ai-title" and j.get("aiTitle") and not title:
                    title = j["aiTitle"]
            elif not answered and '"type":"assistant"' in line:
                answered = True
            elif not prompt and '"type":"user"' in line:
                try:
                    j = json.loads(line)
                except Exception:
                    continue
                c = j.get("message", {}).get("content")
                if isinstance(c, list):                    # 이미지 첨부 등: 글자 부분만
                    c = " ".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text")
                if not isinstance(c, str) or not c.strip():
                    continue
                if "<cross-session-message" in c:          # 다른 세션이 시킨 작업자 세션: 받은 지시를 제목 후보로
                    if not xmsg:
                        x = re.search(r"<cross-session-message[^>]*>(.*?)(?:</cross-session-message>|$)", c, re.S)
                        xmsg = "↪ " + " ".join((x.group(1) if x else c).split())[:200]
                    continue
                if j.get("isMeta"):
                    continue
                m = re.search(r"<command-name>(.*?)</command-name>", c, re.S)
                if m:                                      # /db, /analyze-issue 645 처럼 명령으로 시작한 세션
                    a = re.search(r"<command-args>(.*?)</command-args>", c, re.S)
                    args = a.group(1).strip() if a else ""
                    # 인자 붙은 명령이 더 알아보기 쉬우므로 우선 (예: /db 보다 /analyze-issue 645)
                    if not cmd or (args and " " not in cmd):
                        cmd = (m.group(1).strip() + " " + args).strip()[:120]
                elif not c.lstrip().startswith("<"):
                    prompt = " ".join(c.split())[:200]
    return {"title": custom or title or prompt or cmd or xmsg or "(제목 없음)", "prompt": prompt, "answered": answered}


ORDER_FILE = os.path.join(APP_DIR, "session_order.json")   # 프로젝트별 고정 세션 순서


def load_pinned(work_dir):
    try:
        with open(ORDER_FILE, encoding="utf-8") as f:
            return [i for i in json.load(f).get(os.path.normcase(os.path.abspath(work_dir)), []) if UUID_RE.match(i)]
    except Exception:
        return []


def save_pinned(work_dir, ids):
    try:
        with open(ORDER_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
    data[os.path.normcase(os.path.abspath(work_dir))] = [i for i in ids if UUID_RE.match(i)]
    with open(ORDER_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


NAMES_FILE = os.path.join(APP_DIR, "session_names.json")   # 프로젝트별 세션 이름 (앱에서 바꾼 이름)


def load_names(work_dir):
    try:
        with open(NAMES_FILE, encoding="utf-8") as f:
            return json.load(f).get(os.path.normcase(os.path.abspath(work_dir)), {})
    except Exception:
        return {}


def save_name(work_dir, sid, name):
    """이름 저장 (빈 이름이면 원래 이름으로 되돌림)"""
    try:
        with open(NAMES_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
    key = os.path.normcase(os.path.abspath(work_dir))
    names = data.setdefault(key, {})
    name = " ".join((name or "").split())[:120]
    if name:
        names[sid] = name
    else:
        names.pop(sid, None)
    with open(NAMES_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    return name


FOLDERS_FILE = os.path.join(APP_DIR, "session_folders.json")   # 프로젝트별 사용자 폴더 [{id, name, ids, collapsed}]
FOLDER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def load_folders(work_dir):
    try:
        with open(FOLDERS_FILE, encoding="utf-8") as f:
            raw = json.load(f).get(os.path.normcase(os.path.abspath(work_dir)), [])
    except Exception:
        return []
    out = []
    for fd in raw:
        if isinstance(fd, dict) and FOLDER_ID_RE.match(str(fd.get("id", ""))):
            out.append({"id": fd["id"], "name": str(fd.get("name") or "폴더")[:60],
                        "ids": [i for i in fd.get("ids", []) if UUID_RE.match(str(i))],
                        "collapsed": bool(fd.get("collapsed"))})
    return out


def save_folders(work_dir, folders):
    try:
        with open(FOLDERS_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
    clean, seen = [], set()
    for fd in folders or []:
        if not isinstance(fd, dict) or not FOLDER_ID_RE.match(str(fd.get("id", ""))):
            continue
        ids = [i for i in fd.get("ids", []) if UUID_RE.match(str(i)) and i not in seen]
        seen.update(ids)                                 # 한 세션은 한 폴더에만
        clean.append({"id": fd["id"], "name": " ".join(str(fd.get("name") or "폴더").split())[:60] or "폴더",
                      "ids": ids, "collapsed": bool(fd.get("collapsed"))})
    data[os.path.normcase(os.path.abspath(work_dir))] = clean
    with open(FOLDERS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def recent_sessions(work_dir, limit=20):
    """고정 세션(사용자가 정한 순서) + 최근 수정 순 세션 최대 limit 개 [{id, title, mtime, pinned}]
    — 답변이 없는 빈 세션은 제외"""
    d = project_history_dir(work_dir)
    if not d:
        return []
    pinned = load_pinned(work_dir)
    files = []
    for name in os.listdir(d):
        sid = name[:-6]
        if name.endswith(".jsonl") and UUID_RE.match(sid):
            p = os.path.join(d, name)
            try:
                files.append((os.path.getmtime(p), sid, p))
            except OSError:
                pass
    files.sort(reverse=True)

    def meta_of(mtime, p):
        cached = _session_meta_cache.get(p)
        if cached and cached[0] == mtime:
            return cached[1]
        try:
            meta = _session_meta(p)
        except Exception:
            return None
        _session_meta_cache[p] = (mtime, meta)
        return meta

    by_id = {sid: (mtime, p) for mtime, sid, p in files}
    items = []

    def add_fixed(sid, group):                           # 고정·폴더: 정한 순서 그대로 (오래된 세션도 포함)
        if sid in by_id:
            mtime, p = by_id[sid]
            meta = meta_of(mtime, p)
            if meta and meta["title"]:
                items.append({"id": sid, "title": meta["title"], "mtime": mtime, "pinned": group == "pin", "group": group})

    for sid in pinned:
        add_fixed(sid, "pin")
    assigned = set(pinned)
    for fd in load_folders(work_dir):                    # 사용자 폴더 (한 세션은 한 곳에만)
        for sid in fd["ids"]:
            if sid not in assigned:
                add_fixed(sid, "f:" + fd["id"])
                assigned.add(sid)
    recent = 0
    for mtime, sid, p in files:                          # 최근: 수정 순
        if recent >= limit:
            break
        if sid in assigned:
            continue
        meta = meta_of(mtime, p)
        if not meta or not meta["answered"] or not meta["title"]:
            continue
        items.append({"id": sid, "title": meta["title"], "mtime": mtime, "pinned": False, "group": "recent"})
        recent += 1
    names = load_names(work_dir)                         # 앱에서 바꾼 이름이 있으면 그 이름으로
    for it in items:
        if names.get(it["id"]):
            it["orig"], it["title"], it["renamed"] = it["title"], names[it["id"]], True
    return items


def running_session_states(table=None):
    """지금 살아 있는 claude 프로세스들의 {세션 ID: {status, waitingFor}} (~/.claude/sessions/<pid>.json)
    status: busy(작업 중) / waiting(권한 확인·질문 등 사용자 답 대기) / idle"""
    table = table if table is not None else _process_table()
    alive = {pid for pid, _, exe in table if exe == "claude.exe"}
    states = {}
    rank = {"waiting": 3, "busy": 2, "idle": 1}
    try:
        for name in os.listdir(CLAUDE_SESSIONS_DIR):
            if name.endswith(".json") and name[:-5].isdigit() and int(name[:-5]) in alive:
                try:
                    with open(os.path.join(CLAUDE_SESSIONS_DIR, name), encoding="utf-8") as f:
                        j = json.load(f)
                except Exception:
                    continue
                sid, st = j.get("sessionId"), {"status": j.get("status", ""), "waitingFor": j.get("waitingFor", "")}
                # 같은 세션이 여러 곳에서 열려 있으면 더 급한 상태를 표시
                if sid and rank.get(st["status"], 0) >= rank.get(states.get(sid, {}).get("status"), 0):
                    states[sid] = st
    except Exception:
        pass
    return states


class JsApi:
    """화면(JS)에서 window.pywebview.api.* 로 호출"""

    def copy(self, text):
        return set_clipboard(text)

    def paste(self):
        return get_clipboard()

    def paste_smart(self):
        """클립보드 종류별 붙여넣기 내용: 이미지 → PNG 저장 후 경로, 파일 → 경로, 그 외 → 텍스트"""
        try:
            from PIL import ImageGrab
            data = ImageGrab.grabclipboard()
        except Exception:
            data = None
        if isinstance(data, list):                    # 탐색기에서 복사한 파일들
            paths = [p for p in data if isinstance(p, str)]
            if paths:
                return {"kind": "path", "text": " ".join(quote_path(p) for p in paths) + " "}
        elif data is not None:                        # 캡처 이미지
            os.makedirs(CLIP_DIR, exist_ok=True)
            path = os.path.join(CLIP_DIR, time.strftime("clip_%Y%m%d_%H%M%S.png"))
            data.save(path, "PNG")
            return {"kind": "path", "text": quote_path(path) + " "}
        return {"kind": "text", "text": get_clipboard()}


def quote_path(p):
    # Windows Terminal 과 같은 규칙: 공백이 있으면 따옴표로 감쌈
    return f'"{p}"' if " " in p else p


def bind_file_drop(window, ctx):
    """탐색기에서 끌어다 놓은 파일의 실제 경로를 claude 입력으로 보냄"""
    def on_drop(e):
        files = e.get("dataTransfer", {}).get("files", [])
        paths = [f["pywebviewFullPath"] for f in files if f.get("pywebviewFullPath")]
        if not paths:
            return
        text = " ".join(quote_path(p) for p in paths) + " "
        # 하단 입력창에 경로 넣기 (안 되면 지금 탭의 claude 에 바로 입력)
        try:
            window.evaluate_js(f"window.dssInsert({json.dumps(text)}); 1")
            return
        except Exception:
            pass

        def write_active():                          # 지금 보고 있는 탭의 세션에 입력
            s = ctx["hub"].active_session()
            if s and s.alive():
                s.pty.write(text)
        ctx["loop"].call_soon_threadsafe(write_active)

    # drop 만 파이썬으로 받음 (실제 경로는 drop 등록이 있어야 전달됨).
    # dragover 는 끄는 동안 초당 수십 번 생겨 파이썬 왕복·스레드 생성으로 버벅이므로 화면(JS)에서 처리
    window.dom.document.events.drop += DOMEventHandler(on_drop, prevent_default=True, stop_propagation=True)


def main():
    # 작업 표시줄에서 python 과 따로 묶이고 앱 아이콘이 보이도록 고유 ID 지정
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("DataSphereSolution.AIManagement")
    except Exception:
        pass

    write_dss_settings()          # 앱 전용 claude 설정(상태줄 앞단) 준비
    ctx = {"ready": threading.Event(), "window": None}
    th = threading.Thread(target=lambda: asyncio.run(serve(ctx)), daemon=True)
    th.start()
    ctx["ready"].wait()

    window = webview.create_window(
        f"{APP_TITLE} · {project_name(WORK_DIR)}", ctx["url"], width=1440, height=920, min_size=(640, 420),
        background_color="#070A12", js_api=JsApi(),
        maximized=True)          # 실행하면 화면 전체(최대화)로. 최대화를 풀면 1440×920 크기로 돌아감
    ctx["window"] = window
    window.events.loaded += lambda: bind_file_drop(window, ctx)

    # 창이 닫힐 때까지 대기 (localStorage 유지용 저장 폴더 지정)
    webview.start(gui="edgechromium", private_mode=False,
                  storage_path=os.path.join(APP_DIR, ".webview"), icon=ICON_PATH)

    # 창 닫힘 → 서버·claude 종료
    ctx["loop"].call_soon_threadsafe(ctx["stop"].set)
    th.join(timeout=5)
    ctx["hub"].stop_all()


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    main()
