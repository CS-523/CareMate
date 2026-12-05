#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B站手机扫码自动登录独立模块（与主服务解耦，支持单独命令行调试）。

功能：
  1. ``generate_qr_login()``：申请 B站网页端登录二维码并生成 PNG Base64 Data URL；
  2. ``poll_qr_login(qrcode_key)``：轮询扫码状态，确认后自动提取 ``SESSDATA``、
     ``bili_jct``、``DedeUserID`` 与完整 ``Cookie``，并查询当前登录用户名。

独立调试用法：
  python script/bili_qr_login.py
"""
from __future__ import annotations

import base64
import io
import time
import urllib.parse
from http.cookies import SimpleCookie
from typing import Any, Dict

import httpx
import qrcode

_PASSPORT_GENERATE_URL = "https://passport.bilibili.com/x/passport-login/web/qrcode/generate"
_PASSPORT_POLL_URL = "https://passport.bilibili.com/x/passport-login/web/qrcode/poll"
_NAV_URL = "https://api.bilibili.com/x/web-interface/nav"

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com/",
    "Origin": "https://www.bilibili.com",
}


def _make_qr_data_url(content: str) -> str:
    """将登录 URL 编码为 PNG Base64 Data URL，供前端 <img> 直接渲染。"""
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(content)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#1B2420", back_color="#FFFFFF")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_qr_login(timeout: float = 12.0) -> Dict[str, Any]:
    """向 B站申请扫码登录二维码。"""
    with httpx.Client(headers=_HEADERS, timeout=timeout, follow_redirects=True, trust_env=False) as client:
        resp = client.get(_PASSPORT_GENERATE_URL)
        resp.raise_for_status()
        payload = resp.json()

    if payload.get("code") != 0:
        raise RuntimeError(f"申请 B站二维码失败：{payload.get('message') or payload}")

    data = payload.get("data") or {}
    qr_url = str(data.get("url") or "").strip()
    qrcode_key = str(data.get("qrcode_key") or "").strip()
    if not qr_url or not qrcode_key:
        raise RuntimeError("B站二维码接口未返回有效的 url 或 qrcode_key")

    return {
        "qrcodeKey": qrcode_key,
        "url": qr_url,
        "qrImageDataUrl": _make_qr_data_url(qr_url),
    }


def _extract_cookies(resp: httpx.Response, redirect_url: str) -> Dict[str, str]:
    """从 Set-Cookie 响应头与回调 URL 参数中提取 B站登录 Cookie。"""
    jar: Dict[str, str] = {}

    for raw_header in resp.headers.get_list("set-cookie"):
        parsed = SimpleCookie()
        parsed.load(raw_header)
        for name, morsel in parsed.items():
            if morsel.value:
                jar[name] = morsel.value

    for name, value in resp.cookies.items():
        if value and name not in jar:
            jar[name] = value

    if redirect_url:
        query = urllib.parse.parse_qs(urllib.parse.urlparse(redirect_url).query)
        for key in ("DedeUserID", "DedeUserID__ckMd5", "SESSDATA", "bili_jct", "Expires"):
            vals = query.get(key)
            if vals and vals[0] and key not in jar:
                jar[key] = vals[0]

    return jar


def _fetch_uname(cookie_header: str, timeout: float = 10.0) -> str:
    if not cookie_header:
        return ""
    headers = {**_HEADERS, "Cookie": cookie_header}
    try:
        with httpx.Client(headers=headers, timeout=timeout, follow_redirects=True, trust_env=False) as client:
            resp = client.get(_NAV_URL)
            data = (resp.json().get("data") or {}) if resp.status_code == 200 else {}
            if data.get("isLogin"):
                return str(data.get("uname") or "")
    except Exception:
        pass
    return ""


def poll_qr_login(qrcode_key: str, timeout: float = 12.0) -> Dict[str, Any]:
    """轮询 B站扫码登录状态；登录成功后返回提取好的会话凭据。"""
    key = (qrcode_key or "").strip()
    if not key:
        raise ValueError("qrcode_key 不能为空")

    with httpx.Client(headers=_HEADERS, timeout=timeout, follow_redirects=True, trust_env=False) as client:
        resp = client.get(_PASSPORT_POLL_URL, params={"qrcode_key": key})
        resp.raise_for_status()
        payload = resp.json()

    if payload.get("code") != 0:
        raise RuntimeError(f"轮询 B站扫码状态失败：{payload.get('message') or payload}")

    data = payload.get("data") or {}
    code = int(data.get("code", -1))

    if code == 86101:
        return {"status": "pending", "code": code, "message": "等待手机 B站 App 扫码"}
    if code == 86090:
        return {"status": "scanned", "code": code, "message": "已扫码，请在手机端确认登录"}
    if code == 86038:
        return {"status": "expired", "code": code, "message": "二维码已过期，请点击刷新"}
    if code != 0:
        return {
            "status": "error",
            "code": code,
            "message": str(data.get("message") or f"未知状态码 {code}"),
        }

    jar = _extract_cookies(resp, str(data.get("url") or ""))
    raw_cookie = "; ".join(f"{k}={v}" for k, v in jar.items())
    uname = _fetch_uname(raw_cookie)

    return {
        "status": "confirmed",
        "code": 0,
        "message": f"扫码登录成功（{uname}）" if uname else "扫码登录成功，已自动提取凭据",
        "uname": uname,
        "credentials": {
            "accountLabel": uname or "B站扫码账号",
            "sessdata": jar.get("SESSDATA", ""),
            "biliJct": jar.get("bili_jct", ""),
            "dedeUserId": jar.get("DedeUserID", ""),
            "rawCookie": raw_cookie,
        },
    }


def main() -> int:
    info = generate_qr_login()
    print(f"qrcodeKey: {info['qrcodeKey']}")
    print(f"请用手机 B站 App 扫描下方二维码（或打开链接：{info['url']}）：\n")
    qr = qrcode.QRCode(border=1)
    qr.add_data(info["url"])
    qr.print_ascii(invert=True)

    while True:
        res = poll_qr_login(info["qrcodeKey"])
        print(f"[{res['status']}] {res['message']}")
        if res["status"] == "confirmed":
            creds = res["credentials"]
            print(
                f"账号: {creds['accountLabel']} | "
                f"DedeUserID: {creds['dedeUserId']} | "
                f"SESSDATA 长度: {len(creds['sessdata'])}"
            )
            return 0
        if res["status"] in ("expired", "error"):
            return 1
        time.sleep(2.0)


if __name__ == "__main__":
    raise SystemExit(main())
