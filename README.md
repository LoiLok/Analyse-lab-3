# Лабораторная работа 3. Классификация с помощью дерева решений

## Содержание

- tree.py — дерево решений с критериями information_gain, gain_ratio и gini.
- data.py — чтение данных UCI и создание CSV.
- adult.data, adult.test, adult.names — исходные файлы UCI.
- census_income.csv — объединённые данные с заголовком.
- experiments.py — обучение на всех данных, графики деревьев и оценка на разбиениях.
- results/ — изображения деревьев в PNG и SVG, график метрик, CSV и JSON с результатами.
- report.py, Отчёт 3.pdf — создание и готовая версия отчёта.
- test_tree.py — тесты алгоритма.

## Запуск

Python 3.10 или новее. Из папки работы:

    python -m pip install -r requirements.txt
    python tree.py --criterion gain_ratio --train-share 0.8
    python tree.py --criterion gini --train-share 1
    python -m unittest test_tree.py
    python experiments.py
    python report.py

Для report.py нужны шрифты Times New Roman из C:/Windows/Fonts.
Параметры дерева --max-depth и --min-leaf задают глубину и минимальный размер листа. При --train-share 1 тестовой выборки нет, поэтому метрики не вычисляются. Полные деревья сохраняет experiments.py.

По умолчанию используются объединённые adult.data и adult.test. Для собственных CSV с такими же столбцами укажите --data путь_к_файлу.csv. В experiments.py доли обучения 60%, 70%, 80%, 90%, стратификация и seed 42. Положительный класс — доход выше 50 000 долларов.

Источник данных: https://archive.ics.uci.edu/dataset/2/adult
