import math
import matplotlib.pyplot as plt

# ============================================================
# 1. Точка, в которой вычисляем производную
# ============================================================
x0 = 1.0

# ============================================================
# 2. Пять функций из задания
# ============================================================
def sin_x2(x):
    return math.sin(x**2)

def cos_sin(x):
    return math.cos(math.sin(x))

def exp_sin_cos(x):
    return math.exp(math.sin(math.cos(x)))

def ln_x3(x):
    return math.log(x + 3)

def sqrt_x3(x):
    return (x + 3)**0.5

# ============================================================
# 3. Точные (аналитические) производные этих функций
# ============================================================
def d_sin_x2(x):
    return 2 * x * math.cos(x**2)

def d_cos_sin(x):
    return -math.sin(math.sin(x)) * math.cos(x)

def d_exp_sin_cos(x):
    return math.exp(math.sin(math.cos(x))) * math.cos(math.cos(x)) * (-math.sin(x))

def d_ln_x3(x):
    return 1 / (x + 3)

def d_sqrt_x3(x):
    return 0.5 / (x + 3)**0.5

# ============================================================
# 4. Пять формул численного дифференцирования из задания
#    Каждая принимает: функцию f, точку x, шаг h
# ============================================================
def forward_difference(f, x, h):          # формула 1: правая разность
    return (f(x + h) - f(x)) / h

def backward_difference(f, x, h):         # формула 2: левая разность
    return (f(x) - f(x - h)) / h

def central_difference(f, x, h):          # формула 3: центральная разность
    return (f(x + h) - f(x - h)) / (2 * h)

def central_order4(f, x, h):              # формула 4
    part_h  = (f(x + h)     - f(x - h))     / (2 * h)
    part_2h = (f(x + 2 * h) - f(x - 2 * h)) / (4 * h)
    return (4 / 3) * part_h - (1 / 3) * part_2h

def central_order6(f, x, h):              # формула 5
    part_h  = (f(x + h)     - f(x - h))     / (2 * h)
    part_2h = (f(x + 2 * h) - f(x - 2 * h)) / (4 * h)
    part_3h = (f(x + 3 * h) - f(x - 3 * h)) / (6 * h)
    return (3 / 2) * part_h - (3 / 5) * part_2h + (1 / 10) * part_3h

# ============================================================
# 5. Шаги: h_n = 2 / 2^n, n = 1..21  (от 1 до ~9.5e-7)
# ============================================================
steps = [2 / 2**n for n in range(1, 22)]

# ============================================================
# 6. Собираем всё в списки, чтобы не дублировать код
# ============================================================
functions        = [sin_x2, cos_sin, exp_sin_cos, ln_x3, sqrt_x3]
exact_derivatives = [d_sin_x2, d_cos_sin, d_exp_sin_cos, d_ln_x3, d_sqrt_x3]
function_titles  = ["sin(x^2)", "cos(sin(x))", "exp(sin(cos(x)))",
                    "ln(x+3)", "(x+3)^0.5"]

methods       = [forward_difference, backward_difference, central_difference,
                 central_order4, central_order6]
method_labels = ["1: правая, O(h)", "2: левая, O(h)", "3: центральная, O(h^2)",
                 "4: O(h^4)", "5: O(h^6)"]

# ============================================================
# 7. Для каждой функции — отдельное окно с 5 графиками
# ============================================================
for f, exact_derivative, title in zip(functions, exact_derivatives, function_titles):

    exact_value = exact_derivative(x0)      # точное значение производной в x0

    plt.figure(figsize=(9, 6))              # новое окно для каждой функции

    for method, label in zip(methods, method_labels):
        errors = []                         # погрешность для каждого шага
        for h in steps:
            approx_value = method(f, x0, h)             # численная производная
            error = abs(approx_value - exact_value)     # абсолютная погрешность
            errors.append(max(error, 1e-16))            # log(0) не существует — страховка

        plt.loglog(steps, errors, marker="o", label=label)  # log по ОБЕИМ осям

    plt.title("Погрешность для f(x) = " + title + ",  x0 = " + str(x0))
    plt.xlabel("шаг h")
    plt.ylabel("абсолютная погрешность")
    plt.grid(True, which="both")            # сетка и для крупных, и для мелких делений
    plt.legend()

plt.show()                                  # показать все 5 окон сразу