"""Знімок схеми HTTP API застосунку оператора в docs/api/openapi.json.

Запускати після будь-якої зміни API (шляхи, моделі в app/operator_api.py): тест
tests/app/test_operator_api.py::test_openapi_snapshot порівнює знімок із поточною схемою,
тож зміна API завжди видна в diff.

    python scripts/export_openapi.py
"""

import json

from rootbot.app.operator_api import create_app
from rootbot.app.operator_ui import OperatorServer
from rootbot.config import ROOT

OPENAPI_FILE = ROOT / "docs" / "api" / "openapi.json"


def openapi_text() -> str:
    """Схема API як текст файлу: стабільний порядок ключів, з переносом рядка в кінці."""
    schema = create_app(OperatorServer(die_max=3)).openapi()
    return json.dumps(schema, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def main() -> None:
    OPENAPI_FILE.parent.mkdir(parents=True, exist_ok=True)
    OPENAPI_FILE.write_text(openapi_text())
    print(f"written {OPENAPI_FILE}")


if __name__ == "__main__":
    main()
