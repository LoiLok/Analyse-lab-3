"""PDF-отчёт по сохранённым результатам экспериментов."""
import json
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader

BASE = Path(__file__).resolve().parent
R = BASE / "results"
d = json.loads((R / "summary.json").read_text(encoding="utf8"))
for name, file in [("TimesRU","times.ttf"),("TimesRU-Bold","timesbd.ttf")]:
    pdfmetrics.registerFont(TTFont(name, "C:/Windows/Fonts/" + file))
pdfmetrics.registerFontFamily("TimesRU", normal="TimesRU", bold="TimesRU-Bold")
style = ParagraphStyle("body", fontName="TimesRU", fontSize=12, leading=16, spaceAfter=8)
head = ParagraphStyle("head", parent=style, fontName="TimesRU-Bold", fontSize=15, leading=19)
c = canvas.Canvas(str(BASE / "Отчёт 3.pdf"), pagesize=A4)
c.setTitle("Лабораторная работа 3. Классификация с помощью дерева решений")

def para(text, x, y, width, st=style):
    obj = Paragraph(text, st)
    _, h = obj.wrap(width, 1000)
    obj.drawOn(c, x, y-h)
    return y-h-9

def footer(page, width):
    c.setFont("TimesRU", 10)
    c.drawCentredString(width/2, 1.1*cm, str(page))

def image(path, x, top, maxw, maxh):
    im = ImageReader(str(path))
    w,h = im.getSize()
    scale = min(maxw/w, maxh/h)
    w,h = w*scale,h*scale
    c.drawImage(im, x+(maxw-w)/2, top-h, w,h)
    return top-h

w,h=A4
x=2.2*cm
width=w-2*x
y=h-2*cm
c.setFont("TimesRU-Bold",17)
c.drawCentredString(w/2,y,"Лабораторная работа 3")
y-=25
c.drawCentredString(w/2,y,"Классификация с помощью дерева решений")
y-=24
c.setFont("TimesRU",11)
c.drawCentredString(w/2,y,"Основы интеллектуального анализа данных")
y-=30
y=para("Формулировка задания",x,y,width,head)
y=para("Разработать программу классификации с деревом решений и выбором признака по Information gain, Gain ratio или Gini index. Построить деревья на всех данных Census Income. Изменять долю обучения от 60% до 90% с шагом 10%, вычислять accuracy, precision, recall и F1. Визуализировать деревья и показатели качества.",x,y,width)
y=para("Данные и исходные материалы",x,y,width,head)
y=para('Использован набор <link href="https://archive.ics.uci.edu/dataset/2/adult" color="#205680">Adult (Census Income), UCI</link>. Объединены исходные adult.data и adult.test: 48 842 записи, из них '+str(d["positives"])+' с доходом выше 50 000 долларов. Код и данные находятся в <link href="./" color="#205680">каталоге исходных материалов</link>. <link href="tree.py" color="#205680">Дерево</link>, <link href="data.py" color="#205680">подготовка данных</link>, <link href="experiments.py" color="#205680">эксперименты</link>, <link href="census_income.csv" color="#205680">CSV</link>.',x,y,width)
y=para("Метод",x,y,width,head)
y=para("Внутренний узел делит записи по одному признаку. Категориальные признаки преобразуются в бинарные индикаторы, числовые сохраняются. Пропуски категорий обозначены знаком ?. Information gain максимизирует уменьшение энтропии, Gain ratio делит этот выигрыш на энтропию разбиения. Gini index минимизирует взвешенную нечистоту дочерних узлов.",x,y,width)
y=para("Глубина ограничена четырьмя уровнями разбиения, минимальный лист содержит 100 записей. Класс 1 соответствует доходу выше 50 000 долларов, класс 0 — остальным. В листе выбирается большинство.",x,y,width)
y=para("Для оценки объединённые данные заново разделены со стратификацией по классу и фиксированным seed 42. Преобразование категорий обучается только на обучающей части. Деревья на рисунках 2–4 построены отдельно на всех записях.",x,y,width)
footer(1,w);c.showPage()
c.setPageSize(A4)
y=h-2*cm
y=para("Показатели качества",x,y,width,head)
y=para("Accuracy — доля верных ответов. Precision — доля действительно высоких доходов среди предсказанных положительных. Recall — доля найденных положительных среди всех положительных. F1 — гармоническое среднее precision и recall.",x,y,width)
y=image(R/"metrics.png",x,y,width,12.1*cm)-8
y=para("Рисунок 1. Метрики на тестовой части при разных долях обучения.",x,y,width)
y=para("Information gain и Gini дали близкие результаты. При доле обучения 80% у обоих accuracy равна 84,55%, F1 — 61,67%. У Gain ratio при той же доле precision выше (91,66%), но recall ниже (29,13%), F1 составляет 44,21%.",x,y,width)
y=para("Вывод",x,y,width,head)
y=para("В этих разбиениях Information gain и Gini лучше находят положительный класс по F1. Gain ratio чаще пропускает положительные записи. Результаты зависят от выбранной глубины и разбиения данных.",x,y,width)
footer(2,w);c.showPage()
for page,(key,label) in enumerate([("information_gain","Information gain"),("gain_ratio","Gain ratio"),("gini","Gini index")],3):
    w,h=landscape(A4);c.setPageSize((w,h))
    y=h-1.6*cm
    y=para("Рисунок "+str(page-1)+". Дерево решений — "+label,1.8*cm,y,w-3.6*cm,head)
    y=para("Обучение на всех 48 842 записях. n — число записей в узле. Для бинарных признаков значение 1 означает наличие категории.",1.8*cm,y,w-3.6*cm)
    image(R/("tree_"+key+".png"),1.4*cm,y,w-2.8*cm,y-2.2*cm)
    footer(page,w);c.showPage()
c.save()
