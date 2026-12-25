#!/usr/bin/env python
"""
Thanos — віртуальна камера для Teams/Zoom/Meet.
Клацаєш пальцями — зникаєш з кадру, розсипаючись у пил, як у фільмі.

Запуск:  ярлик «Thanos», run.bat або python thanos.py --help
У Teams: Налаштування → Пристрої → Камера → "OBS Virtual Camera".
"""
from thanoscam.app import main

if __name__ == "__main__":
    main()
