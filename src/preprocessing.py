import numpy as np


def create_windows(sales, window_size):
    """Каждому окну соответствует цель на следующий день."""
    sales = np.asarray(sales)
    if not 1 <= window_size < len(sales):
        raise ValueError("Размер окна должен быть положительным и меньше длины ряда")

    X = []
    y = []
    for i in range(len(sales) - window_size):
        end = i + window_size
        X.append(sales[i:end])
        y.append(sales[end])
    return np.array(X), np.array(y)


def split_windows(sales_norm, window_size, train_end, val_end):
    """Разделяем окна по дню цели, сохраняя историю до начала каждой выборки."""
    if not 1 <= window_size < train_end < val_end < len(sales_norm):
        raise ValueError("Проверь размер окна и границы выборок")

    X, y = create_windows(sales_norm, window_size)
    # Цель первого окна находится в позиции window_size исходного ряда.
    a = train_end - window_size
    b = val_end - window_size
    return X[:a], y[:a], X[a:b], y[a:b], X[b:], y[b:]


def to_Tensor(*arrays):
    """Возвращает список тензоров float32 в порядке переданных массивов."""
    import torch

    tensors = []
    for x in arrays:
        tensors.append(torch.as_tensor(x, dtype=torch.float32))
    return tensors
