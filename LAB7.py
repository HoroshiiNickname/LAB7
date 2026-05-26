import numpy as np
from scipy.optimize import linprog
import time


costs = np.array([
    [450, 480, 520, 550],  # D1
    [500, 460, 490, 530],  # D2
    [560, 520, 470, 510]   # D3
])

# Мощность площадок (ед./год)
supply = np.array([100, 90, 80])

# Спрос заказчиков (ед./год)
demand = np.array([60, 70, 80, 50])


c = costs.flatten()  # [450, 480, 520, 550, 500, 460, 490, 530, 560, 520, 470, 510]

A_ub = []
for i in range(len(supply)):
    row = [0] * len(c)
    start_idx = i * len(demand)
    for j in range(len(demand)):
        row[start_idx + j] = 1
    A_ub.append(row)
A_ub = np.array(A_ub)
b_ub = supply

A_eq = []
for j in range(len(demand)):
    row = [0] * len(c)
    for i in range(len(supply)):
        row[i * len(demand) + j] = 1
    A_eq.append(row)
A_eq = np.array(A_eq)
b_eq = demand

# Границы переменных: все x >= 0
bounds = [(0, None)] * len(c)

# Решение задачи разными методами и замер времени ---
print("--- Решение задачи линейного программирования (Вариант 26) ---\n")

methods = ['highs', 'highs-ds', 'highs-ipm']  # Современные и надежные методы
results = {}

for method in methods:
    print(f"Метод: {method}")
    start_time = time.time()
    result = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method=method,
        options={'disp': False}
    )
    end_time = time.time()
    results[method] = {'result': result, 'time': end_time - start_time}
    print(f"  Статус: {result.success}")
    if result.success:
        print(f"  Оптимальные затраты: {result.fun:.2f} тыс. руб.")
    else:
        print(f"  Сообщение: {result.message}")
    print(f"  Время выполнения: {results[method]['time']:.6f} секунд\n")


best_result = results['highs']['result']
if best_result.success:
    print("\n--- Оптимальный план поставок (метод 'highs') ---")
    # Преобразуем решение обратно в матрицу 3x4 для удобства чтения
    x_solution = best_result.x.reshape(len(supply), len(demand))
    suppliers = ['D1', 'D2', 'D3']
    customers = ['Cl1', 'Cl2', 'Cl3', 'Cl4']

    total_cost = 0
    print("Поставки (ед./год):")
    for i, supplier in enumerate(suppliers):
        for j, customer in enumerate(customers):
            if x_solution[i, j] > 0:
                cost_part = x_solution[i, j] * costs[i, j]
                total_cost += cost_part
                print(f"  {supplier} -> {customer}: {x_solution[i, j]:.0f} ед. (затраты: {cost_part:.0f} тыс. руб.)")
        print(f"  Итого с {supplier}: {np.sum(x_solution[i, :]):.0f} ед. из {supply[i]}")

    print(f"\nОбщие минимальные затраты: {total_cost:.2f} тыс. руб.")

    print("\n--- Проверка баланса ---")
    print("Удовлетворение спроса:")
    for j, customer in enumerate(customers):
        received = np.sum(x_solution[:, j])
        print(f"  {customer}: получено {received:.0f} ед., требуется {demand[j]} ед.")

print("\n--- Сравнение времени выполнения разных методов ---")
for method, data in results.items():
    print(f"{method}: {data['time']:.6f} секунд")