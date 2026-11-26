"""
NUMERICAL ANALYSIS
Lab 11 — Composite Trapezoidal Rule

Task 1: User-defined integration
Task 2: Comparison with built-in integration
Task 3: Pollutant load using measured data
"""

import os
import numpy as np
import matplotlib
# Use a non-interactive backend if no display is available (safe for VS Code terminals/headless)
if os.environ.get("DISPLAY", "") == "" and os.name != "nt":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import integrate
import sympy as sp


# ============================================================
# COMMON FUNCTION — Get mathematical function from user
# ============================================================

def get_function():
    x = sp.Symbol('x')

    print("\nEnter your mathematical function.")
    print("Examples: x**2, sin(x), cos(x), exp(x), x**3 + 2*x")
    expression = input("Enter f(x) = ")

    try:
        expr = sp.sympify(
            expression,
            locals={
                'x': x,
                'sin': sp.sin,
                'cos': sp.cos,
                'tan': sp.tan,
                'exp': sp.exp,
                'log': sp.log,
                'sqrt': sp.sqrt,
                'pi': sp.pi,
                'E': sp.E
            },
            convert_xor=True
        )

        if expr.free_symbols - {x}:
            raise ValueError("Only variable x is allowed.")

        f = sp.lambdify(x, expr, modules=['numpy'])
        return f, expr, x

    except Exception as e:
        print("Invalid mathematical function:", e)
        return None, None, None


# ============================================================
# COMMON FUNCTION — Composite Trapezoidal Rule
# ============================================================

def composite_trapezoidal(f, a, b, n, verbose=True):
    if n < 1:
        raise ValueError("Number of strips must be at least 1.")

    h = (b - a) / n
    x_values = np.linspace(a, b, n + 1)
    y_values = np.array([f(xi) for xi in x_values], dtype=float)

    interior_sum = np.sum(y_values[1:-1])
    bracket = y_values[0] + y_values[-1] + 2 * interior_sum
    integral = (h / 2) * bracket

    if verbose:
        print("\n========== TRAPEZOIDAL CALCULATION ==========")
        print(f"Lower limit (a) = {a}")
        print(f"Upper limit (b) = {b}")
        print(f"Number of strips (n) = {n}")
        print(f"Step size (h) = (b-a)/n = {h:.6f}")

        print("\nFunction values:")
        for i in range(len(x_values)):
            print(f"x{i} = {x_values[i]:.4f}, f(x{i}) = {y_values[i]:.6f}")

        print(f"\nSum of interior values = {interior_sum:.6f}")
        print(f"Weighted bracket = {bracket:.6f}")
        print(f"\nIntegral = (h/2) * bracket")
        print(f"Integral = ({h:.6f}/2) * {bracket:.6f}")
        print(f"\nFinal Integral = {integral:.10f}")

    return integral


# ============================================================
# TASK 1 — USER DEFINED COMPOSITE TRAPEZOIDAL RULE
# ============================================================

def task1():
    print("\n")
    print("=" * 55)
    print("TASK 01 — COMPOSITE TRAPEZOIDAL RULE")
    print("=" * 55)

    print("\nSTEP 1: Testing the routine with a known function")
    print("Function: f(x) = x^2")
    print("Interval: [0, 1]")
    print("Exact integral = 1/3 = 0.333333")

    test_f = lambda x: x**2
    test_result = composite_trapezoidal(test_f, 0, 1, 10)
    exact_test = 1 / 3

    print(f"\nExact value = {exact_test:.10f}")
    print(f"Calculated value = {test_result:.10f}")
    print(f"Absolute error = {abs(exact_test - test_result):.10f}")

    print("\nSTEP 2: Enter your own function and interval")
    f, expr, x = get_function()
    if f is None:
        return

    try:
        a = float(input("Enter lower limit (a): "))
        b = float(input("Enter upper limit (b): "))
        n = int(input("Enter number of strips (n): "))
    except ValueError:
        print("Invalid numeric input.")
        return

    if n < 1 or a >= b:
        print("Invalid input. Ensure n >= 1 and a < b.")
        return

    print(f"\nYour function: f(x) = {expr}")
    result = composite_trapezoidal(f, a, b, n)

    exact_expr = sp.integrate(expr, (x, a, b))
    print("\n========== FINAL RESULT ==========")
    print(f"Function = {expr}")
    print(f"Interval = [{a}, {b}]")
    print(f"Number of strips = {n}")
    print(f"Trapezoidal Integral = {result:.10f}")

    if exact_expr.is_number:
        try:
            exact_value = float(exact_expr.evalf())
            print(f"Exact Integral = {exact_value:.10f}")
            print(f"Absolute Error = {abs(result - exact_value):.10f}")
        except (TypeError, ValueError):
            print("Exact numerical value could not be calculated.")
    else:
        print("Analytical exact value is not available.")

    print("\nTask 01 completed.")


# ============================================================
# TASK 2 — COMPARISON WITH BUILT-IN INTEGRATION
# ============================================================

def task2():
    print("\n")
    print("=" * 55)
    print("TASK 02 — COMPARISON WITH BUILT-IN ROUTINE")
    print("=" * 55)

    f, expr, x = get_function()
    if f is None:
        return

    try:
        a = float(input("Enter lower limit (a): "))
        b = float(input("Enter upper limit (b): "))
        n1 = int(input("Enter first number of strips (n1): "))
        n2 = int(input("Enter second number of strips (n2): "))
    except ValueError:
        print("Invalid numeric input.")
        return

    if a >= b:
        print("Invalid interval. Lower limit must be smaller.")
        return

    # Ensure two DIFFERENT values of n so a comparison is meaningful
    if n1 < 1:
        n1 = 4
    if n2 < 1:
        n2 = n1 * 4
    if n1 == n2:
        print(f"Note: n1 == n2 == {n1}; using n2 = 4*n1 = {n1 * 4} for comparison.")
        n2 = n1 * 4

    library_value, library_error = integrate.quad(f, a, b)

    print("\n========== BUILT-IN INTEGRATION ==========")
    print(f"Function = {expr}")
    print(f"Interval = [{a}, {b}]")
    print(f"Library Integral (SciPy quad) = {library_value:.12f}")
    print(f"Library error estimate = {library_error:.3e}")

    results = []
    for n in [n1, n2]:
        trap = composite_trapezoidal(f, a, b, n, verbose=False)
        abs_diff = abs(trap - library_value)
        pct_diff = (abs_diff / abs(library_value) * 100.0) if library_value != 0 else float('nan')
        results.append([n, trap, library_value, abs_diff, pct_diff])

    # ---- Console table ----
    print("\n========== COMPARISON TABLE ==========")
    print(f"{'n':<8}{'Trapezoidal':<17}{'Library':<17}{'Abs Diff':<15}{'% Diff':<12}")
    print("-" * 69)
    for row in results:
        print(
            f"{row[0]:<8}"
            f"{row[1]:<17.8f}"
            f"{row[2]:<17.8f}"
            f"{row[3]:<15.6e}"
            f"{row[4]:<12.6f}"
        )
    print("-" * 69)

    print("\nReference Method: scipy.integrate.quad()")
    print("Reason: It uses adaptive numerical quadrature and estimates its integration error.")
    print("The trapezoidal rule generally becomes more accurate as n increases.")

    # ---- SAVE COMPARISON TABLE AS IMAGE ----
    fig, ax = plt.subplots(figsize=(11, 3.0))
    ax.axis("off")
    cell_text = []
    for row in results:
        cell_text.append([
            str(row[0]),
            f"{row[1]:.10f}",
            f"{row[2]:.10f}",
            f"{row[3]:.3e}",
            f"{row[4]:.6f}"
        ])
    col_labels = ["n", "Trapezoidal", "Library (quad)", "Abs. diff", "% diff"]
    table = ax.table(cellText=cell_text, colLabels=col_labels,
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    ax.set_title(
        f"Task 2 — Comparison for f(x) = {expr}  on [{a}, {b}]\n"
        f"Reference (quad) = {library_value:.12f}",
        fontsize=11
    )
    plt.tight_layout()
    fig1_path = "task2_comparison_table.png"
    plt.savefig(fig1_path, dpi=200)
    plt.close(fig)
    print(f"\nComparison table image saved as {fig1_path}")

    # ---- SAVE BAR CHART COMPARING VALUES ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    n_vals = [row[0] for row in results]
    trap_vals = [row[1] for row in results]
    lib_vals = [row[2] for row in results]
    xpos = np.arange(len(n_vals))
    width = 0.35
    ax.bar(xpos - width/2, trap_vals, width, label="Trapezoidal", color="steelblue")
    ax.bar(xpos + width/2, lib_vals, width, label="Library (quad)", color="orange")
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"n={n}" for n in n_vals])
    ax.set_ylabel("Integral value")
    ax.set_title(f"Task 2 — Trapezoidal vs Built-in (f(x) = {expr})")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig2_path = "task2_comparison_bar.png"
    plt.savefig(fig2_path, dpi=200)
    plt.close(fig)
    print(f"Comparison bar chart saved as {fig2_path}")

    print("\nTask 02 completed.")


# ============================================================
# TASK 3 — POLLUTANT LOAD USING MEASURED DATA
# ============================================================

def task3():
    print("\n")
    print("=" * 55)
    print("TASK 03 — POLLUTANT LOAD FROM MEASURED DATA")
    print("=" * 55)

    time = np.arange(0, 25, 1, dtype=float)
    concentration = np.array([
        12, 14, 15, 17, 20, 23, 27,
        30, 32, 31, 29, 26, 24,
        22, 21, 23, 25, 28, 30,
        29, 26, 22, 18, 15, 14
    ], dtype=float)

    a = time[0]
    b = time[-1]
    n = len(time) - 1
    h = (b - a) / n

    print("\nSTEP 1: Given measured data")
    print(f"Number of readings = {len(time)}")
    print(f"Lower limit (a) = {a} hours")
    print(f"Upper limit (b) = {b} hours")
    print(f"Number of strips (n) = {n}")
    print(f"Step size (h) = {h} hour")

    print("\nSTEP 2: Composite Trapezoidal Calculation")
    interior_sum = np.sum(concentration[1:-1])
    bracket = concentration[0] + concentration[-1] + 2 * interior_sum
    integral = (h / 2) * bracket

    print(f"First concentration = {concentration[0]} mg/L")
    print(f"Last concentration = {concentration[-1]} mg/L")
    print(f"Sum of interior concentrations = {interior_sum:.4f}")
    print(f"Weighted bracket = {bracket:.4f}")
    print(f"\nIntegral = (h/2) * bracket")
    print(f"Integral = ({h}/2) * {bracket:.4f}")
    print(f"\nTotal integral = {integral:.4f} mg.h/L")

    print("\nSTEP 3: Physical Interpretation")
    print("This integral represents the integrated pollutant")
    print("concentration over the 24-hour monitoring period.")
    print("Units = (mg/L) x hours = mg.h/L")
    print("Actual pollutant mass would require river discharge information.")

    peak_index = np.argmax(concentration)
    print("\nSTEP 4: Maximum Concentration")
    print(f"Maximum concentration = {concentration[peak_index]} mg/L")
    print(f"Occurs at time = {time[peak_index]} hours")

    strip_areas = (h / 2) * (concentration[:-1] + concentration[1:])
    top_indices = np.argsort(strip_areas)[::-1][:5]
    print("\nTop 5 contributing intervals:")
    for i in top_indices:
        print(f"{time[i]:.0f}-{time[i+1]:.0f} hours: {strip_areas[i]:.2f} mg.h/L")

    # ---- PLOT 1: Concentration vs Time ----
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(time, concentration, marker='o', linestyle='-', linewidth=2,
            label='Measured Concentration')
    ax.fill_between(time, concentration, alpha=0.2, label='Area under the curve')
    ax.scatter(time[peak_index], concentration[peak_index],
               color='red', s=80, zorder=5, label='Maximum Concentration')
    ax.annotate(
        f"Maximum = {concentration[peak_index]} mg/L",
        xy=(time[peak_index], concentration[peak_index]),
        xytext=(time[peak_index] + 2, concentration[peak_index] + 2),
        arrowprops=dict(arrowstyle='->')
    )
    ax.set_title("Pollutant Concentration at River Monitoring Station")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Concentration (mg/L)")
    ax.set_xticks(np.arange(0, 25, 2))
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plot_path = "task3_pollutant_graph.png"
    plt.savefig(plot_path, dpi=300)
    plt.close(fig)
    print(f"\nGraph saved as {plot_path}")

    # ---- PLOT 2: Strip contribution bar chart ----
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(time[:-1] + 0.5, strip_areas, width=0.8,
           color="teal", edgecolor="black", alpha=0.75)
    ax.set_xlabel("Strip midpoint time (hours)")
    ax.set_ylabel("Strip area (mg.h/L)")
    ax.set_title("Task 3 — Contribution of each 1-hour strip to the total load")
    ax.set_xticks(np.arange(0, 25, 2))
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    bar_path = "task3_strip_contributions.png"
    plt.savefig(bar_path, dpi=200)
    plt.close(fig)
    print(f"Strip contribution chart saved as {bar_path}")

    print("\n========== OBSERVATION ==========")
    print("Concentration initially increases from 12 mg/L and reaches 32 mg/L at hour 8.")
    print("After hour 8, concentration decreases, with a second rise around hours 16 to 18.")
    print("The intervals with higher concentrations contribute more area to the total integral.")
    print("The peak concentration occurs at hour 8, while concentration remains relatively")
    print("high around hours 4 to 10 and 16 to 20.")
    print(f"\nFinal 24-hour integrated concentration = {integral:.4f} mg.h/L")

    print("\nTask 03 completed.")


# ============================================================
# MAIN MENU
# ============================================================

def main():
    while True:
        print("\n")
        print("=" * 55)
        print("       NUMERICAL ANALYSIS — LAB 11")
        print("       COMPOSITE TRAPEZOIDAL RULE")
        print("=" * 55)
        print("1. Task 01 — User Defined Integration")
        print("2. Task 02 — Built-in Integration Comparison")
        print("3. Task 03 — Pollutant Load from Measured Data")
        print("0. Exit")
        print("=" * 55)

        choice = input("Enter your choice: ").strip()

        if choice == "1":
            task1()
        elif choice == "2":
            task2()
        elif choice == "3":
            task3()
        elif choice == "0":
            print("\nProgram terminated.")
            break
        else:
            print("\nInvalid choice. Please try again.")


if __name__ == "__main__":
    main()