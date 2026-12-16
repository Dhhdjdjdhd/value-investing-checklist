# -*- coding: utf-8 -*-
"""
앱이 띄운 claude 의 상태줄(statusLine) 앞단.
- claude 가 넘겨주는 JSON 에서 사용량(rate_limits)만 %TEMP%\\DSS_usage.json 에 저장 → 앱 상단 표시용
- 사용자의 원래 상태줄 명령(~/.claude/settings.json 의 statusLine.command)을 같은 입력으로 실행해 그대로 출력
"""
import json, os, subprocess, sys, time

USAGE_FILE = os.path.join(os.environ.get("TEMP", os.path.dirname(__file__)), "DSS_usage.json")

raw = sys.stdin.buffer.read()

# 1) 사용량 저장 (실패해도 상태줄 표시는 계속)
try:
    data = json.loads(raw.decode("utf-8-sig", "replace"))       # 앞에 BOM 이 붙어 와도 처리
    rl = data.get("rate_limits")
    if rl:
        tmp = USAGE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"rate_limits": rl, "updated": time.time(), "session_id": data.get("session_id")}, f)
        os.replace(tmp, USAGE_FILE)
except Exception:
    pass

# 2) 원래 상태줄 명령 실행 (이 스크립트 자신이면 건너뜀)
try:
    with open(os.path.expanduser(r"~\.claude\settings.json"), encoding="utf-8") as f:
        cmd = (json.load(f).get("statusLine") or {}).get("command", "")
except Exception:
    cmd = ""
if cmd and "dss_statusline" not in cmd:
    try:
        r = subprocess.run(cmd, input=raw, capture_output=True, shell=True, timeout=10)
        sys.stdout.buffer.write(r.stdout)
    except Exception:
        pass
