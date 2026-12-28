"""Пульт руки для телефона: HTTP API над JogSession (robot/jog.py) і сторінка з кнопками
(jog_page.html). Обробники лише викликають методи JogSession, як operator_api над OperatorServer.

Запуск: scripts/jog_phone.py. Телефон у тій самій Wi-Fi, що й ноутбук, відкриває посилання з кодом.

Кожен запит, крім сторінки, несе код доступу (?k=...): без нього рукою керувати не можна.
Після robot.jog.max_wrong_codes різних невірних кодів з однієї адреси вона заблокована до
перезапуску (код із 6 цифр інакше можна перебрати). Рахуємо саме різні коди: стара вкладка, що
щосекунди опитує стан з одним старим кодом, не заблокує ні телефон, ні STOP.
Коли в застосунку оператора (#82) з'явиться спільний код доступу, пульт перейде на нього.

JogRefused -> 409 (рука не рухалася), JogFailed -> 500 (далі лише Resume).
"""

from __future__ import annotations

import logging
import secrets
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse

from rootbot.robot.jog import MOVES, JogFailed, JogRefused, JogSession, Target

log = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("jog_page.html")


def create_app(
    session: JogSession, max_wrong_codes: int, token: str | None = None
) -> tuple[FastAPI, str]:
    """Застосунок і код доступу (випадковий, якщо не задано)."""
    token = token or f"{secrets.randbelow(10**6):06d}"
    app = FastAPI(title="RootBot arm jog")
    wrong: dict[str, set[str]] = {}  # адреса -> різні невірні коди з неї

    @app.exception_handler(JogRefused)
    def refused(request: Request, e: JogRefused) -> JSONResponse:
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.exception_handler(JogFailed)
    def failed(request: Request, e: JogFailed) -> JSONResponse:
        return JSONResponse({"detail": str(e)}, status_code=500)

    def check(request: Request, k: str) -> None:
        host = request.client.host if request.client else "?"
        tried = wrong.setdefault(host, set())
        if len(tried) >= max_wrong_codes:
            raise HTTPException(429, "too many wrong codes: restart jog_phone.py")
        if not secrets.compare_digest(k, token):
            tried.add(k)
            if len(tried) >= max_wrong_codes:
                log.warning(f"jog: {host} blocked after {max_wrong_codes} wrong codes")
            raise HTTPException(403, "wrong code: open the link printed by jog_phone.py")

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return PAGE.read_text(encoding="utf-8")

    @app.get("/api/state")
    def state(request: Request, k: str = Query("")) -> dict:
        check(request, k)
        return session.state()

    @app.post("/api/move/{key}")
    def move(key: str, request: Request, k: str = Query("")) -> dict:
        check(request, k)
        if key not in MOVES:
            raise HTTPException(400, f"unknown move {key!r}")
        return session.run(session.move, key)

    @app.post("/api/step/{index}")
    def step(index: int, request: Request, k: str = Query("")) -> dict:
        check(request, k)
        session.set_step(index)
        return session.state()

    @app.post("/api/gripper/{value}")
    def gripper(value: float, request: Request, k: str = Query("")) -> dict:
        check(request, k)
        if not 0.0 <= value <= 1.0:
            raise HTTPException(400, "gripper value must be 0.0..1.0")
        return session.run(session.gripper_to, value)

    @app.post("/api/safe_height")
    def safe_height(request: Request, k: str = Query("")) -> dict:
        check(request, k)
        return session.safe_height()

    @app.post("/api/tool_down")
    def tool_down(request: Request, k: str = Query("")) -> dict:
        check(request, k)
        return session.run(lambda: session.move_to(session.tool_down_target()))

    @app.post("/api/save/{name}")
    def save(name: str, request: Request, k: str = Query("")) -> dict:
        check(request, k)
        name = name.strip()
        if not name:
            raise HTTPException(400, "empty point name")
        return session.run(session.save_point, name)

    @app.post("/api/targets")
    def set_targets(body: list[Target], request: Request, k: str = Query("")) -> dict:
        """Задати цілі (з ноутбука); рука не рухається, доки на телефоні не натиснуть."""
        check(request, k)
        return session.set_targets(body)

    @app.post("/api/go_target/{index}")
    def go_target(index: int, request: Request, k: str = Query("")) -> dict:
        check(request, k)
        return session.go_target(index)

    @app.post("/api/stop")
    def stop(request: Request, k: str = Query("")) -> dict:
        check(request, k)
        return session.stop()

    @app.post("/api/freedrive")
    def freedrive(request: Request, on: bool = Query(...), k: str = Query("")) -> dict:
        check(request, k)
        return session.set_freedrive(on)

    @app.post("/api/resume")
    def resume(request: Request, k: str = Query("")) -> dict:
        check(request, k)
        return session.resume()

    return app, token
