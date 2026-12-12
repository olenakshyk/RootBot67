"""Пульт руки для телефона: HTTP API над JogSession (robot/jog.py) і сторінка з кнопками
(jog_page.html). Обробники лише викликають методи JogSession, як operator_api над OperatorServer.

Запуск: scripts/jog_phone.py. Телефон у тій самій Wi-Fi, що й ноутбук, відкриває посилання з кодом.

Кожен запит, крім сторінки, несе код доступу (?k=...): без нього рукою керувати не можна.
Після MAX_WRONG_CODES невдалих спроб з однієї адреси вона заблокована до перезапуску (код із
6 цифр інакше можна перебрати). Коли в застосунку оператора (#82) з'явиться спільний код
доступу, пульт перейде на нього.

JogRefused -> 409 (рука не рухалася), JogFailed -> 500 (далі лише Resume).
"""

from __future__ import annotations

import logging
import secrets
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse

from rootbot.robot.jog import MOVES, STEPS, JogFailed, JogRefused, JogSession, Target

log = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("jog_page.html")
SAFE_CLEARANCE_MM = 50  # «Go there» і «Safe height» їдуть на висоті підлога + це
MAX_WRONG_CODES = 5  # стільки невдалих спроб коду з однієї адреси, далі вона заблокована


def create_app(session: JogSession, token: str | None = None) -> tuple[FastAPI, str]:
    """Застосунок і код доступу (випадковий, якщо не задано)."""
    token = token or f"{secrets.randbelow(10**6):06d}"
    app = FastAPI(title="RootBot arm jog")
    wrong: dict[str, int] = {}  # адреса -> невдалі спроби коду

    @app.exception_handler(JogRefused)
    def refused(request: Request, e: JogRefused) -> JSONResponse:
        return JSONResponse({"detail": str(e)}, status_code=409)

    @app.exception_handler(JogFailed)
    def failed(request: Request, e: JogFailed) -> JSONResponse:
        return JSONResponse({"detail": str(e)}, status_code=500)

    def check(request: Request, k: str) -> None:
        host = request.client.host if request.client else "?"
        if wrong.get(host, 0) >= MAX_WRONG_CODES:
            raise HTTPException(429, "too many wrong codes: restart jog_phone.py")
        if not secrets.compare_digest(k, token):
            wrong[host] = wrong.get(host, 0) + 1
            if wrong[host] == MAX_WRONG_CODES:
                log.warning(f"jog: {host} blocked after {MAX_WRONG_CODES} wrong codes")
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

    @app.post("/api/step/{key}")
    def step(key: str, request: Request, k: str = Query("")) -> dict:
        check(request, k)
        if key not in STEPS:
            raise HTTPException(400, f"unknown step {key!r}")
        session.set_step(key)
        return session.state()

    @app.post("/api/gripper/{value}")
    def gripper(value: float, request: Request, k: str = Query("")) -> dict:
        check(request, k)
        if not 0.0 <= value <= 1.0:
            raise HTTPException(400, "gripper value must be 0.0..1.0")
        return session.run(session.gripper_to, value)

    @app.post("/api/safe_height")
    def safe_height(request: Request, k: str = Query("")) -> dict:
        """Прямо вгору до безпечної висоти (підлога + SAFE_CLEARANCE_MM); x, y ті самі."""
        check(request, k)
        x, y = session.arm.tcp_pose()[:2]
        return session.run(session.go_above, x, y, SAFE_CLEARANCE_MM)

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
        return session.go_target(index, SAFE_CLEARANCE_MM)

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
