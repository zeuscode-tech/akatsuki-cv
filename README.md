# akatsuki-cv
Team computer vision project: Naruto-inspired hand gesture recognition and visual effects.

## Общий контракт признаков (v1)

Единственный экстрактор — `features(hands)` в `akatsuki.py`. Команды `collect` и `run` получают кадры через `frames()`: один раз зеркально отражают их по горизонтали (`cv2.flip(image, 1)`), переводят BGR в RGB и передают MediaPipe Hands (до двух рук). Обучение читает уже вычисленные признаки из массива `X` в `local_data/*.npz`, вместе с полями `label` и `person`.

Один кадр — 128 значений `float32`, два последовательных слота по 64. Руки сортируются по возрастанию координаты x запястья в отражённом кадре, независимо от handedness. Одна видимая рука всегда занимает первый слот. Пустой слот целиком заполнен нулями.

В занятом слоте первое значение равно 1. Далее идут тройки (x, y, z) для точек MediaPipe с 0 по 20. Для всех видимых рук используется одно начало O (среднее положение их запястий, точка 0) и один масштаб S (максимум по рукам из евклидовых 3D-расстояний от точки 0 до точки 9). Каждая точка P записывается как (P − O) / max(S, 0.00001). Так сохраняется взаимное положение двух рук. Идентификатор схемы в файле модели — `version=1`.

## Локальная проверка Пейна и Итачи (PowerShell)

Из корня репозитория выполните для каждого участника команды сбора со своим псевдонимом. Например, для p1:

```powershell
.\.venv\Scripts\python akatsuki.py collect pain --person p1
.\.venv\Scripts\python akatsuki.py collect itachi --person p1
.\.venv\Scripts\python akatsuki.py collect neutral --person p1
```

Для Пейна покажите раскрытую ладонь вперёд, для Итачи — печать тигра двумя руками. Пробел включает или приостанавливает запись, Q сохраняет собранные примеры и закрывает окно. Повторите сбор для отдельного участника p2. Затем выполните:

```powershell
.\.venv\Scripts\python akatsuki.py train pain --test-person p2
.\.venv\Scripts\python akatsuki.py train itachi --test-person p2
.\.venv\Scripts\python akatsuki.py run --characters pain itachi
```

Тренировка каждого бинарного Random Forest использует остальные записанные метки как отрицательные примеры и выводит метрики на отложенном участнике. Модели проекта сохраняются как `local_models/pain.pkl` и `local_models/itachi.pkl`. Данные и модели остаются локальными. Подробности командного сбора — в [TRAINING.md](TRAINING.md).
