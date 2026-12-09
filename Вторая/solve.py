import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# НАСТРОЙКИ
# ============================================================
TOLERANCE = 1e-10        # критерий останова: ||b - A x|| / ||b|| < TOLERANCE
MAX_ITERATIONS = 2000    # страховка от бесконечного цикла
OMEGA = 1.1              # параметр верхней релаксации (0 < omega < 2)

# ============================================================
# 1. ПОСТАНОВКА СЛАУ (вариант о). Здесь можно задать любую систему.
# ============================================================
def build_variant_o():
    n = 100
    a = 10.0
    b = 10.0
    A = np.zeros((n, n))
    f = np.zeros(n)
    for i in range(n):                 # i = 0..n-1 (в задаче строки 1..n)
        A[i, i] = a                    # главная диагональ
        if i >= 1:
            A[i, i - 1] = 1.0          # нижняя диагональ
        if i + 1 < n:
            A[i, i + 1] = 1.0          # верхняя диагональ
        if i + 2 < n:
            A[i, i + 2] = 1.0 / b      # вторая верхняя диагональ
        f[i] = i + 1                   # правая часть f_i = i
    return A, f

def read_system_from_file(filename):
    # Файл: n строк по (n+1) числу = матрица A + правая часть в последнем столбце
    table = np.loadtxt(filename)
    return table[:, :-1], table[:, -1]

# ============================================================
# 2. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================
def relative_residual(A, b, x):
    return np.linalg.norm(b - A @ x) / np.linalg.norm(b)

def is_symmetric(A):
    return np.allclose(A, A.T)

def solve_lower_triangular(L, b):      # решает L y = b (прямая подстановка)
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y

def solve_upper_triangular(U, b):      # решает U x = b (обратная подстановка)
    n = len(b)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x

# ============================================================
# 3. ПРЯМЫЕ МЕТОДЫ
# ============================================================
def gauss_with_pivoting(A, b):
    U = A.astype(float).copy()
    c = b.astype(float).copy()
    n = len(c)
    for k in range(n - 1):                       # прямой ход
        pivot = k + np.argmax(np.abs(U[k:, k]))  # строка с max |элемент| в столбце k
        if U[pivot, k] == 0.0:
            raise ValueError("Матрица вырождена")
        if pivot != k:                           # перестановка строк
            U[[k, pivot], :] = U[[pivot, k], :]
            c[[k, pivot]] = c[[pivot, k]]
        for i in range(k + 1, n):
            factor = U[i, k] / U[k, k]
            U[i, k:] -= factor * U[k, k:]
            c[i]   -= factor * c[k]
    return solve_upper_triangular(U, c)          # обратный ход

def lu_solve(A, b):
    n = A.shape[0]
    L = np.eye(n)                                # единицы на диагонали L
    U = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):                    # строка U
            U[i, j] = A[i, j] - L[i, :i] @ U[:i, j]
        if U[i, i] == 0.0:
            raise ValueError("LU без выбора главного элемента неприменим")
        for j in range(i + 1, n):                # столбец L
            L[j, i] = (A[j, i] - L[j, :i] @ U[:i, i]) / U[i, i]
    y = solve_lower_triangular(L, b)             # L y = b
    return solve_upper_triangular(U, y)          # U x = y

# ============================================================
# 4. ИТЕРАЦИОННЫЕ МЕТОДЫ (возвращают решение и историю невязки)
# ============================================================
def jacobi(A, b):
    n = len(b)
    x = np.zeros(n)
    history = [relative_residual(A, b, x)]
    for _ in range(MAX_ITERATIONS):
        x_new = np.zeros(n)
        for i in range(n):
            off_sum = A[i, :i] @ x[:i] + A[i, i + 1:] @ x[i + 1:]
            x_new[i] = (b[i] - off_sum) / A[i, i]
        x = x_new                                # все компоненты обновляются одновременно
        history.append(relative_residual(A, b, x))
        if history[-1] < TOLERANCE:
            break
    return x, history

def seidel(A, b):
    n = len(b)
    x = np.zeros(n)
    history = [relative_residual(A, b, x)]
    for _ in range(MAX_ITERATIONS):
        for i in range(n):
            off_sum = A[i, :i] @ x[:i] + A[i, i + 1:] @ x[i + 1:]
            x[i] = (b[i] - off_sum) / A[i, i]    # обновляем СРАЗУ (в отличие от Якоби)
        history.append(relative_residual(A, b, x))
        if history[-1] < TOLERANCE:
            break
    return x, history

def sor(A, b, omega):
    n = len(b)
    x = np.zeros(n)
    history = [relative_residual(A, b, x)]
    for _ in range(MAX_ITERATIONS):
        for i in range(n):
            off_sum = A[i, :i] @ x[:i] + A[i, i + 1:] @ x[i + 1:]
            x_seidel = (b[i] - off_sum) / A[i, i]
            x[i] = (1.0 - omega) * x[i] + omega * x_seidel   # смесь старого и нового
        history.append(relative_residual(A, b, x))
        if history[-1] < TOLERANCE:
            break
    return x, history

def gradient_descent(A, b):
    # классический метод требует симметричную положительно определённую матрицу
    if is_symmetric(A):
        B, c = A, b
    else:
        B, c = A.T @ A, A.T @ b                  # нормальная система (симм. + полож. опр.)
    n = len(b)
    x = np.zeros(n)
    history = [relative_residual(A, b, x)]
    for _ in range(MAX_ITERATIONS):
        r = c - B @ x
        Br = B @ r
        alpha = (r @ r) / (r @ Br)               # точный шаг вдоль антиградиента
        x = x + alpha * r
        history.append(relative_residual(A, b, x))
        if history[-1] < TOLERANCE:
            break
    return x, history

def minimal_residual(A, b):
    n = len(b)
    x = np.zeros(n)
    r = b - A @ x
    norm_b = np.linalg.norm(b)
    history = [np.linalg.norm(r) / norm_b]
    for _ in range(MAX_ITERATIONS):
        Ar = A @ r
        alpha = (Ar @ r) / (Ar @ Ar)             # минимизирует ||r - alpha*A r||
        x = x + alpha * r
        r = r - alpha * Ar
        history.append(np.linalg.norm(r) / norm_b)
        if history[-1] < TOLERANCE:
            break
    return x, history

def conjugate_gradients(A, b):
    if is_symmetric(A):
        B, c = A, b
    else:
        B, c = A.T @ A, A.T @ b                  # CGNR для несимметричной A
    n = len(b)
    x = np.zeros(n)
    r = c - B @ x
    p = r.copy()
    history = [relative_residual(A, b, x)]
    for _ in range(MAX_ITERATIONS):
        Bp = B @ p
        alpha = (r @ r) / (p @ Bp)
        x = x + alpha * p
        r_new = r - alpha * Bp
        beta = (r_new @ r_new) / (r @ r)
        p = r_new + beta * p
        r = r_new
        history.append(relative_residual(A, b, x))
        if history[-1] < TOLERANCE:
            break
    return x, history

def bicgstab(A, b):
    n = len(b)
    x = np.zeros(n)
    r = b - A @ x
    r_hat = r.copy()                             # "теневой" вектор = r0
    rho = alpha = omega = 1.0
    v = np.zeros(n)
    p = np.zeros(n)
    norm_b = np.linalg.norm(b)
    history = [np.linalg.norm(r) / norm_b]
    for _ in range(MAX_ITERATIONS):
        rho_new = r_hat @ r
        if rho_new == 0.0:
            break                                # сбой метода
        beta = (rho_new / rho) * (alpha / omega)
        p = r + beta * (p - omega * v)
        v = A @ p
        alpha = rho_new / (r_hat @ v)
        s = r - alpha * v
        if np.linalg.norm(s) / norm_b < TOLERANCE:
            x = x + alpha * p
            history.append(relative_residual(A, b, x))
            break
        t = A @ s
        omega = (t @ s) / (t @ t)
        x = x + alpha * p + omega * s
        r = s - omega * t
        rho = rho_new
        history.append(np.linalg.norm(r) / norm_b)
        if history[-1] < TOLERANCE or omega == 0.0:
            break
    return x, history

# ============================================================
# 5. ЗАПУСК
# ============================================================
A, b = build_variant_o()
# A, b = read_system_from_file("system.txt")   # <- так можно задать свою СЛАУ
n = len(b)

print(f"Размер системы n = {n}, симметричная: {is_symmetric(A)}")
if not is_symmetric(A):
    print("Матрица несимметричная -> градиентный спуск и CG работают с нормальной системой A^T A x = A^T b")

# --- прямые методы ---
x_gauss = gauss_with_pivoting(A, b)
x_lu = lu_solve(A, b)
print(f"Гаусс: невязка = {relative_residual(A, b, x_gauss):.2e}")
print(f"LU:    невязка = {relative_residual(A, b, x_lu):.2e}")

# --- итерационные методы + график ---
iterative_methods = [
    ("Якоби", jacobi),
    ("Зейдель", seidel),
    (f"Верхняя релаксация (ω={OMEGA})", lambda A, b: sor(A, b, OMEGA)),
    ("Градиентный спуск", gradient_descent),
    ("Минимальные невязки", minimal_residual),
    ("Сопряжённые градиенты", conjugate_gradients),
    ("BiCGStab", bicgstab),
]

plt.figure(figsize=(10, 6))
for name, method in iterative_methods:
    x, history = method(A, b)
    print(f"{name}: итераций = {len(history) - 1}, невязка = {history[-1]:.2e}, "
          f"max|x - x_гаусс| = {np.abs(x - x_gauss).max():.2e}")
    plt.semilogy(range(len(history)), history, marker="o", label=name)

plt.axhline(TOLERANCE, color="gray", linestyle="--", label="критерий останова")
plt.xlabel("номер итерации k")
plt.ylabel("относительная невязка ||b - A x_k|| / ||b||")
plt.title("Сходимость итерационных методов, вариант о)")
plt.grid(True, which="both")
plt.legend()
plt.show()