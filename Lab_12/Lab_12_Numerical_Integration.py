import tkinter as tk
from tkinter import ttk, messagebox
import math
import os
import numpy as np

import matplotlib
matplotlib.use("TkAgg")

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ============================================================
# OUTPUT FOLDER
# ============================================================

BASE_FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(BASE_FOLDER, "Lab_12_Outputs")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ============================================================
# FUNCTIONS
# ============================================================

FUNCTIONS = {
    "sin(x)": "sin(x)",
    "cos(x)": "cos(x)",
    "x^2": "x**2",
    "1 / (1 + x^2)": "1 / (1 + x**2)",
    "exp(-x^2)": "exp(-x**2)",
    "x * exp(x)": "x * exp(x)",
    "sqrt(1 + x^2)": "sqrt(1 + x**2)",
    "ln(1 + x)": "log(1 + x)"
}

ALLOWED = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "abs": abs,
    "pi": math.pi,
    "e": math.e
}


def make_function(expression):

    expression = expression.replace("^", "**")

    def f(x):
        return eval(
            expression,
            {"__builtins__": {}},
            {"x": x, **ALLOWED}
        )

    return f


def get_values(f, a, b, n):

    h = (b - a) / n

    x_values = []
    y_values = []

    for i in range(n + 1):

        x = a + i * h
        y = float(f(x))

        if not math.isfinite(y):
            raise ValueError("Function produced an invalid value.")

        x_values.append(x)
        y_values.append(y)

    return h, x_values, y_values


# ============================================================
# 1. COMPOSITE TRAPEZOIDAL RULE
# ============================================================

def trapezoidal_rule(f, a, b, n):

    h, x, y = get_values(f, a, b, n)

    result = (h / 2) * (
        y[0] +
        2 * sum(y[1:n]) +
        y[n]
    )

    return result, h, x, y, "Trapezoidal rule applied to all intervals."


# ============================================================
# 2. COMPOSITE SIMPSON'S 1/3 RULE
# ============================================================

def simpson_13_rule(f, a, b, n):

    h, x, y = get_values(f, a, b, n)

    main = n if n % 2 == 0 else n - 1

    result = 0.0

    if main >= 2:

        total = y[0] + y[main]

        for i in range(1, main):

            if i % 2 == 1:
                total += 4 * y[i]
            else:
                total += 2 * y[i]

        result += (h / 3) * total

    remaining = n - main

    if remaining == 1:
        result += (h / 2) * (y[main] + y[n])

    note = (
        f"Simpson's 1/3: {main} intervals; "
        f"Trapezoidal: {remaining} intervals."
    )

    return result, h, x, y, note


# ============================================================
# 3. COMPOSITE SIMPSON'S 3/8 RULE
# ============================================================

def simpson_38_rule(f, a, b, n):

    h, x, y = get_values(f, a, b, n)

    main = (n // 3) * 3

    result = 0.0

    if main >= 3:

        total = y[0] + y[main]

        for i in range(1, main):

            if i % 3 == 0:
                total += 2 * y[i]
            else:
                total += 3 * y[i]

        result += (3 * h / 8) * total

    remaining = n - main

    for i in range(main, n):
        result += (h / 2) * (y[i] + y[i + 1])

    note = (
        f"Simpson's 3/8: {main} intervals; "
        f"Trapezoidal: {remaining} intervals."
    )

    return result, h, x, y, note


# ============================================================
# 4. WEDDLE'S RULE
# ============================================================

def weddle_rule(f, a, b, n):

    h, x, y = get_values(f, a, b, n)

    main = (n // 6) * 6

    result = 0.0

    for start in range(0, main, 6):

        result += (3 * h / 10) * (
            y[start]
            + 5 * y[start + 1]
            + y[start + 2]
            + 6 * y[start + 3]
            + y[start + 4]
            + 5 * y[start + 5]
            + y[start + 6]
        )

    remaining = n - main

    for i in range(main, n):
        result += (h / 2) * (y[i] + y[i + 1])

    note = (
        f"Weddle's rule: {main} intervals; "
        f"Trapezoidal: {remaining} intervals."
    )

    return result, h, x, y, note


# ============================================================
# 5. BOOLE'S RULE
# ============================================================

def boole_rule(f, a, b, n):

    h, x, y = get_values(f, a, b, n)

    main = (n // 4) * 4

    result = 0.0

    for start in range(0, main, 4):

        result += (2 * h / 45) * (
            7 * y[start]
            + 32 * y[start + 1]
            + 12 * y[start + 2]
            + 32 * y[start + 3]
            + 7 * y[start + 4]
        )

    remaining = n - main

    for i in range(main, n):
        result += (h / 2) * (y[i] + y[i + 1])

    note = (
        f"Boole's rule: {main} intervals; "
        f"Trapezoidal: {remaining} intervals."
    )

    return result, h, x, y, note


# ============================================================
# NUMERICAL REFERENCE USING ADAPTIVE SIMPSON
# ============================================================

def reference_integral(f, a, b, tolerance=1e-10):

    def simpson(left, right, f_left, f_mid, f_right):

        return (
            (right - left) / 6
        ) * (
            f_left + 4 * f_mid + f_right
        )

    def recurse(left, right, f_left, f_mid, f_right,
                whole, tol, depth):

        mid = (left + right) / 2

        left_mid = (left + mid) / 2
        right_mid = (mid + right) / 2

        f_left_mid = f(left_mid)
        f_right_mid = f(right_mid)

        left_area = simpson(
            left, mid,
            f_left, f_left_mid, f_mid
        )

        right_area = simpson(
            mid, right,
            f_mid, f_right_mid, f_right
        )

        combined = left_area + right_area

        if depth <= 0 or abs(combined - whole) <= 15 * tol:

            return combined + (combined - whole) / 15

        return (
            recurse(
                left, mid,
                f_left, f_left_mid, f_mid,
                left_area, tol / 2, depth - 1
            )
            +
            recurse(
                mid, right,
                f_mid, f_right_mid, f_right,
                right_area, tol / 2, depth - 1
            )
        )

    mid = (a + b) / 2

    fa = f(a)
    fm = f(mid)
    fb = f(b)

    whole = simpson(a, b, fa, fm, fb)

    return recurse(
        a, b, fa, fm, fb,
        whole, tolerance, 20
    )


# ============================================================
# SAVE TABLE AS PNG
# ============================================================

def save_table(title, columns, rows, filename):

    fig = Figure(figsize=(10, max(2.5, len(rows) * 0.35 + 1.5)))

    ax = fig.add_subplot(111)
    ax.axis("off")

    ax.set_title(title, fontsize=13, pad=15)

    table = ax.table(
        cellText=rows,
        colLabels=columns,
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)

    fig.tight_layout()

    path = os.path.join(OUTPUT_FOLDER, filename)

    fig.savefig(path, dpi=200, bbox_inches="tight")

    return path


# ============================================================
# MAIN GUI APPLICATION
# ============================================================

class NumericalIntegrationApp:

    def __init__(self, root):

        self.root = root

        self.root.title("Numerical Analysis | Lab 12")
        self.root.geometry("1250x900")
        self.root.minsize(1000, 750)

        self.root.configure(bg="#F3F5F9")

        self.f = None
        self.a = None
        self.b = None
        self.n = None
        self.expression = ""

        self.results = {}

        self.setup_style()
        self.create_layout()


    # ========================================================
    # STYLE
    # ========================================================

    def setup_style(self):

        style = ttk.Style()

        style.theme_use("clam")

        style.configure(
            "TNotebook",
            background="#F3F5F9",
            borderwidth=0
        )

        style.configure(
            "TNotebook.Tab",
            font=("Segoe UI", 10, "bold"),
            padding=[18, 10],
            background="#E2E8F0"
        )

        style.map(
            "TNotebook.Tab",
            background=[("selected", "#FFFFFF")],
            foreground=[("selected", "#17365D")]
        )

        style.configure(
            "TButton",
            font=("Segoe UI", 10, "bold"),
            padding=9
        )

        style.configure(
            "Treeview",
            font=("Segoe UI", 10),
            rowheight=27
        )

        style.configure(
            "Treeview.Heading",
            font=("Segoe UI", 10, "bold")
        )


    # ========================================================
    # MAIN LAYOUT
    # ========================================================

    def create_layout(self):

        header = tk.Frame(
            self.root,
            bg="#17365D",
            height=95
        )

        header.pack(fill="x")
        header.pack_propagate(False)

        tk.Label(
            header,
            text="NUMERICAL ANALYSIS",
            bg="#17365D",
            fg="white",
            font=("Segoe UI", 21, "bold")
        ).pack(anchor="w", padx=28, pady=(15, 0))

        tk.Label(
            header,
            text="LAB 12  |  NEWTON-COTES NUMERICAL INTEGRATION",
            bg="#17365D",
            fg="#DCE6F1",
            font=("Segoe UI", 10)
        ).pack(anchor="w", padx=30, pady=3)

        self.notebook = ttk.Notebook(self.root)

        self.notebook.pack(
            fill="both",
            expand=True,
            padx=18,
            pady=15
        )

        self.home_tab = tk.Frame(
            self.notebook,
            bg="#F3F5F9"
        )

        self.results_tab = tk.Frame(
            self.notebook,
            bg="#F3F5F9"
        )

        self.notebook.add(self.home_tab, text="  INPUT & METHODS  ")
        self.notebook.add(self.results_tab, text="  RESULTS & GRAPHS  ")

        self.create_home_tab()
        self.create_results_tab()


    # ========================================================
    # HOME TAB (SCROLLABLE)
    # ========================================================

    def create_home_tab(self):

        main_canvas = tk.Canvas(self.home_tab, bg="#F3F5F9", highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.home_tab, orient="vertical", command=main_canvas.yview)
        
        scrollable_frame = tk.Frame(main_canvas, bg="#F3F5F9")

        scrollable_frame.bind(
            "<Configure>",
            lambda e: main_canvas.configure(
                scrollregion=main_canvas.bbox("all")
            )
        )

        main_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        main_canvas.configure(yscrollcommand=scrollbar.set)

        main_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        container = tk.Frame(
            scrollable_frame,
            bg="#F3F5F9"
        )

        container.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=15
        )

        # Left input panel
        left = tk.Frame(
            container,
            bg="white",
            highlightbackground="#D8DEE9",
            highlightthickness=1
        )

        left.pack(
            side="left",
            fill="both",
            expand=True,
            padx=(0, 12)
        )

        tk.Label(
            left,
            text="Integration Inputs",
            bg="white",
            fg="#17365D",
            font=("Segoe UI", 16, "bold")
        ).pack(anchor="w", padx=22, pady=(22, 5))

        tk.Label(
            left,
            text="Enter the function and integration limits.",
            bg="white",
            fg="#64748B",
            font=("Segoe UI", 9)
        ).pack(anchor="w", padx=22, pady=(0, 20))

        self.function_var = tk.StringVar(value="sin(x)")

        self.add_label(left, "Select a function")

        self.function_dropdown = ttk.Combobox(
            left,
            textvariable=self.function_var,
            values=list(FUNCTIONS.keys()) + ["Custom Function"],
            state="readonly",
            font=("Segoe UI", 10)
        )

        self.function_dropdown.pack(
            fill="x",
            padx=22,
            pady=(0, 12)
        )

        self.function_dropdown.bind(
            "<<ComboboxSelected>>",
            self.change_function
        )

        self.add_label(left, "Function expression")

        self.function_entry = ttk.Entry(
            left,
            font=("Segoe UI", 11)
        )

        self.function_entry.pack(
            fill="x",
            padx=22,
            pady=(0, 12)
        )

        self.function_entry.insert(0, "sin(x)")

        self.add_label(left, "Lower limit (a)")

        self.a_entry = ttk.Entry(left, font=("Segoe UI", 11))
        self.a_entry.pack(fill="x", padx=22, pady=(0, 12))
        self.a_entry.insert(0, "0")

        self.add_label(left, "Upper limit (b)")

        self.b_entry = ttk.Entry(left, font=("Segoe UI", 11))
        self.b_entry.pack(fill="x", padx=22, pady=(0, 12))
        self.b_entry.insert(0, "0.6")

        self.add_label(left, "Number of intervals (n)")

        self.n_entry = ttk.Entry(left, font=("Segoe UI", 11))
        self.n_entry.pack(fill="x", padx=22, pady=(0, 12))
        self.n_entry.insert(0, "6")

        self.input_info_var = tk.StringVar(
            value="n = 6     |     h = 0.100000"
        )
        self.input_info_label = tk.Label(
            left,
            textvariable=self.input_info_var,
            bg="#E0F2FE",
            fg="#075985",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=8
        )
        self.input_info_label.pack(fill="x", padx=22, pady=(0, 18))

        for entry in (self.a_entry, self.b_entry, self.n_entry):
            entry.bind("<KeyRelease>", self.update_input_info)

        ttk.Button(
            left,
            text="VALIDATE & SAVE INPUTS",
            command=self.validate_inputs
        ).pack(fill="x", padx=22, pady=5)

        ttk.Button(
            left,
            text="LOAD & RUN LECTURE EXAMPLE",
            command=self.run_lecture_example
        ).pack(fill="x", padx=22, pady=(5, 20))

        # Right methods panel
        right = tk.Frame(
            container,
            bg="white",
            highlightbackground="#D8DEE9",
            highlightthickness=1
        )

        right.pack(
            side="right",
            fill="both",
            expand=True
        )

        tk.Label(
            right,
            text="Choose Integration Method",
            bg="white",
            fg="#17365D",
            font=("Segoe UI", 16, "bold")
        ).pack(anchor="w", padx=22, pady=(22, 5))

        tk.Label(
            right,
            text="Select one method or compare all five methods.",
            bg="white",
            fg="#64748B",
            font=("Segoe UI", 9)
        ).pack(anchor="w", padx=22, pady=(0, 20))

        self.method_buttons = []

        methods = [
            ("1", "Composite Trapezoidal Rule", self.run_trapezoidal),
            ("2", "Simpson's 1/3 Rule", self.run_simpson13),
            ("3", "Simpson's 3/8 Rule", self.run_simpson38),
            ("4", "Weddle's Rule", self.run_weddle),
            ("5", "Boole's Rule", self.run_boole)
        ]

        for number, name, command in methods:

            row = tk.Frame(right, bg="#F8FAFC")

            row.pack(
                fill="x",
                padx=22,
                pady=4
            )

            tk.Label(
                row,
                text=number,
                bg="#DCE6F1",
                fg="#17365D",
                font=("Segoe UI", 12, "bold"),
                width=4,
                height=1
            ).pack(side="left", padx=8, pady=5)

            ttk.Button(
                row,
                text=name,
                command=command
            ).pack(
                side="left",
                fill="x",
                expand=True,
                padx=5,
                pady=5
            )

        ttk.Separator(right).pack(
            fill="x",
            padx=22,
            pady=12
        )

        row_all = tk.Frame(right, bg="#F8FAFC")
        row_all.pack(fill="x", padx=22, pady=4)

        tk.Label(
            row_all,
            text="6",
            bg="#16A34A",
            fg="white",
            font=("Segoe UI", 12, "bold"),
            width=4,
            height=1
        ).pack(side="left", padx=8, pady=5)

        ttk.Button(
            row_all,
            text="RUN ALL FIVE RULES & COMPARE",
            command=self.run_all
        ).pack(
            side="left",
            fill="x",
            expand=True,
            padx=5,
            pady=5,
            ipady=8
        )

        tk.Label(
            right,
            text=(
                "Results include numerical values, function tables,\n"
                "area-under-curve graphs and comparison plots."
            ),
            bg="white",
            fg="#64748B",
            font=("Segoe UI", 9),
            justify="left"
        ).pack(anchor="w", padx=22, pady=12)


    def add_label(self, parent, text):

        tk.Label(
            parent,
            text=text,
            bg="white",
            fg="#334155",
            font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", padx=22, pady=(5, 5))


    def update_input_info(self, event=None):

        try:

            a = float(self.a_entry.get())
            b = float(self.b_entry.get())
            n = int(self.n_entry.get())

            if n <= 0 or b <= a:
                raise ValueError

            h = (b - a) / n

            self.input_info_var.set(
                f"n = {n}     |     h = {h:.6f}     |     "
                f"[a, b] = [{a}, {b}]"
            )

            self.input_info_label.config(bg="#E0F2FE", fg="#075985")

        except Exception:

            self.input_info_var.set("n = ?     |     h = ?")

            self.input_info_label.config(bg="#FEE2E2", fg="#991B1B")


    # ========================================================
    # RESULTS TAB
    # ========================================================

    def create_results_tab(self):

        self.result_title = tk.Label(
            self.results_tab,
            text="Calculation Results",
            bg="#F3F5F9",
            fg="#17365D",
            font=("Segoe UI", 17, "bold")
        )

        self.result_title.pack(anchor="w", padx=20, pady=(15, 5))

        self.result_info = tk.Label(
            self.results_tab,
            text="Run an integration method to display its results.",
            bg="#F3F5F9",
            fg="#64748B",
            font=("Segoe UI", 10)
        )

        self.result_info.pack(anchor="w", padx=20, pady=5)

        self.result_params = tk.Label(
            self.results_tab,
            text="n = --     |     h = --     |     a = --     |     b = --",
            bg="#FEF3C7",
            fg="#92400E",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=8
        )

        self.result_params.pack(fill="x", padx=20, pady=(0, 8))

        self.result_value = tk.Label(
            self.results_tab,
            text="Integral Approximation: --",
            bg="#E0F2FE",
            fg="#075985",
            font=("Segoe UI", 14, "bold"),
            padx=15,
            pady=12
        )

        self.result_value.pack(
            fill="x",
            padx=20,
            pady=10
        )

        self.result_notebook = ttk.Notebook(self.results_tab)

        self.result_notebook.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=10
        )

        self.graph_tab = tk.Frame(self.result_notebook, bg="white")
        self.table_tab = tk.Frame(self.result_notebook, bg="white")
        self.comparison_tab = tk.Frame(self.result_notebook, bg="white")

        self.result_notebook.add(self.graph_tab, text="  AREA GRAPH  ")
        self.result_notebook.add(self.table_tab, text="  FUNCTION VALUES  ")
        self.result_notebook.add(self.comparison_tab, text="  COMPARISON  ")

        self.graph_container = self.graph_tab
        self.table_container = self.table_tab
        self.comparison_container = self.comparison_tab

        self.graph_canvas = None
        self.comparison_canvas = None

        self.create_values_table()


    def create_values_table(self):

        columns = ("i", "x(i)", "f(x(i))")

        self.values_table = ttk.Treeview(
            self.table_container,
            columns=columns,
            show="headings"
        )

        for column in columns:

            self.values_table.heading(
                column,
                text=column
            )

            self.values_table.column(
                column,
                anchor="center",
                width=180
            )

        self.values_table.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=20
        )


    # ========================================================
    # FUNCTION DROPDOWN
    # ========================================================

    def change_function(self, event=None):

        choice = self.function_var.get()

        self.function_entry.delete(0, tk.END)

        if choice in FUNCTIONS:

            self.function_entry.insert(
                0,
                FUNCTIONS[choice]
            )


    # ========================================================
    # INPUT VALIDATION
    # ========================================================

    def validate_inputs(self):

        try:

            self.expression = self.function_entry.get().strip()

            if not self.expression:
                raise ValueError("Please enter a function.")

            self.a = float(self.a_entry.get())
            self.b = float(self.b_entry.get())
            self.n = int(self.n_entry.get())

            if self.n <= 0:
                raise ValueError("Number of intervals must be positive.")

            if self.b <= self.a:
                raise ValueError("Upper limit must be greater than lower limit.")

            self.f = make_function(self.expression)

            get_values(self.f, self.a, self.b, self.n)

            self.results = {}

            self.save_input_table()

            self.update_input_info()

            messagebox.showinfo(
                "Inputs Accepted",
                (
                    "Inputs validated successfully.\n\n"
                    f"Function  : {self.expression}\n"
                    f"Limits    : [{self.a}, {self.b}]\n"
                    f"Intervals : {self.n}\n"
                    f"Step (h)  : {(self.b - self.a) / self.n:.6f}\n\n"
                    "You can now select an integration method."
                )
            )

            return True

        except Exception as error:

            messagebox.showerror(
                "Input Error",
                str(error)
            )

            return False


    # ========================================================
    # LECTURE EXAMPLE BUTTON
    # ========================================================

    def run_lecture_example(self):

        self.function_var.set("sin(x)")

        self.function_entry.delete(0, tk.END)
        self.function_entry.insert(0, "sin(x)")

        self.a_entry.delete(0, tk.END)
        self.a_entry.insert(0, "0")

        self.b_entry.delete(0, tk.END)
        self.b_entry.insert(0, "0.6")

        self.n_entry.delete(0, tk.END)
        self.n_entry.insert(0, "6")

        if self.validate_inputs():

            self.run_trapezoidal()


    # ========================================================
    # SAVE INPUT TABLE
    # ========================================================

    def save_input_table(self):

        rows = [
            ["Function", self.expression],
            ["Lower limit", str(self.a)],
            ["Upper limit", str(self.b)],
            ["Intervals", str(self.n)],
            ["Step size", str((self.b - self.a) / self.n)]
        ]

        save_table(
            "Lab 12 - Input Parameters",
            ["Parameter", "Value"],
            rows,
            "01_Input_Table.png"
        )


    # ========================================================
    # RUN A SINGLE RULE
    # ========================================================

    def execute_rule(self, name, function):

        if self.f is None:

            if not self.validate_inputs():
                return

        try:

            result, h, x, y, note = function(
                self.f,
                self.a,
                self.b,
                self.n
            )

            self.results[name] = {
                "result": result,
                "h": h,
                "x": x,
                "y": y,
                "note": note
            }

            self.show_single_result(name)

        except Exception as error:

            messagebox.showerror(
                "Calculation Error",
                str(error)
            )


    # ========================================================
    # INDIVIDUAL METHOD BUTTONS
    # ========================================================

    def run_trapezoidal(self):
        self.execute_rule("Trapezoidal Rule", trapezoidal_rule)

    def run_simpson13(self):
        self.execute_rule("Simpson's 1/3 Rule", simpson_13_rule)

    def run_simpson38(self):
        self.execute_rule("Simpson's 3/8 Rule", simpson_38_rule)

    def run_weddle(self):
        self.execute_rule("Weddle's Rule", weddle_rule)

    def run_boole(self):
        self.execute_rule("Boole's Rule", boole_rule)


    # ========================================================
    # SHOW INDIVIDUAL RESULT AND AREA GRAPH
    # ========================================================

    def show_single_result(self, name):

        data = self.results[name]

        result = data["result"]

        self.result_title.config(text=name)

        self.result_info.config(
            text=(
                f"Function: {self.expression}     |     "
                f"Limits: [{self.a}, {self.b}]     |     "
                f"Intervals: {self.n}     |     "
                f"Step size: {data['h']:.6f}"
            )
        )

        self.result_params.config(
            text=(
                f"n = {self.n}     |     "
                f"h = {data['h']:.6f}     |     "
                f"a = {self.a}     |     "
                f"b = {self.b}     |     "
                f"Method = {name}"
            )
        )

        self.result_value.config(
            text=f"Integral Approximation = {result:.10f}"
        )

        self.result_notebook.select(self.graph_tab)

        self.notebook.select(self.results_tab)

        self.draw_area_graph(
            self.graph_container,
            name,
            data
        )

        self.fill_values_table(
            data["x"],
            data["y"]
        )

        self.save_individual_graph(name, data)


    # ========================================================
    # DRAW AREA UNDER CURVE GRAPH
    # ========================================================

    def draw_area_graph(self, parent, name, data):

        for widget in parent.winfo_children():
            widget.destroy()

        fig = Figure(figsize=(10, 5.5), dpi=100)

        ax = fig.add_subplot(111)

        x_plot = np.linspace(self.a, self.b, 500)

        y_plot = [
            self.f(float(value))
            for value in x_plot
        ]

        ax.plot(
            x_plot,
            y_plot,
            linewidth=2.5,
            label="Function f(x)"
        )

        ax.fill_between(
            x_plot,
            y_plot,
            0,
            alpha=0.25,
            label="Area under curve"
        )

        ax.scatter(
            data["x"],
            data["y"],
            s=40,
            zorder=3,
            label="Evaluation points"
        )

        for x_value, y_value in zip(data["x"], data["y"]):

            ax.vlines(
                x_value,
                0,
                y_value,
                linestyles="dotted",
                alpha=0.45
            )

        ax.axhline(0, linewidth=0.8)

        ax.set_title(
            f"{name} - Area Under the Curve   "
            f"(n = {self.n}, h = {data['h']:.6f})",
            fontsize=14,
            fontweight="bold"
        )

        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")

        ax.grid(True, alpha=0.3)
        ax.legend()

        fig.tight_layout()

        self.graph_canvas = FigureCanvasTkAgg(
            fig,
            master=parent
        )

        self.graph_canvas.draw()

        self.graph_canvas.get_tk_widget().pack(
            fill="both",
            expand=True,
            padx=10,
            pady=10
        )


    def save_individual_graph(self, name, data):

        fig = Figure(figsize=(9, 5), dpi=150)

        ax = fig.add_subplot(111)

        x_plot = np.linspace(self.a, self.b, 500)

        y_plot = [
            self.f(float(value))
            for value in x_plot
        ]

        ax.plot(
            x_plot,
            y_plot,
            linewidth=2,
            label="f(x)"
        )

        ax.fill_between(
            x_plot,
            y_plot,
            0,
            alpha=0.25,
            label="Area under curve"
        )

        ax.scatter(
            data["x"],
            data["y"],
            label="Evaluation points"
        )

        ax.set_title(
            f"{name} - Area Under Curve   "
            f"(n = {self.n}, h = {data['h']:.6f})"
        )
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.grid(True)
        ax.legend()

        fig.tight_layout()

        filename = name.replace(" ", "_").replace("'", "")

        fig.savefig(
            os.path.join(
                OUTPUT_FOLDER,
                filename + "_Area_Graph.png"
            ),
            dpi=200
        )


    # ========================================================
    # FUNCTION VALUES TABLE
    # ========================================================

    def fill_values_table(self, x, y):

        for item in self.values_table.get_children():
            self.values_table.delete(item)

        rows = []

        for i in range(len(x)):

            self.values_table.insert(
                "",
                "end",
                values=(
                    i,
                    f"{x[i]:.6f}",
                    f"{y[i]:.6f}"
                )
            )

            rows.append([
                str(i),
                f"{x[i]:.6f}",
                f"{y[i]:.6f}"
            ])

        save_table(
            "Lab 12 - Function Values",
            ["i", "x(i)", "f(x(i))"],
            rows,
            "02_Function_Values_Table.png"
        )


    # ========================================================
    # RUN ALL FIVE RULES
    # ========================================================

    def run_all(self):

        if self.f is None:

            if not self.validate_inputs():
                return

        methods = {
            "Trapezoidal Rule": trapezoidal_rule,
            "Simpson's 1/3 Rule": simpson_13_rule,
            "Simpson's 3/8 Rule": simpson_38_rule,
            "Weddle's Rule": weddle_rule,
            "Boole's Rule": boole_rule
        }

        try:

            self.results = {}

            for name, function in methods.items():

                result, h, x, y, note = function(
                    self.f,
                    self.a,
                    self.b,
                    self.n
                )

                self.results[name] = {
                    "result": result,
                    "h": h,
                    "x": x,
                    "y": y,
                    "note": note
                }

            self.fill_values_table(
                self.results["Trapezoidal Rule"]["x"],
                self.results["Trapezoidal Rule"]["y"]
            )

            self.show_comparison()

        except Exception as error:

            messagebox.showerror(
                "Comparison Error",
                str(error)
            )


    # ========================================================
    # COMPARISON: ALL REQUIRED GRAPHS (SAVED SEPARATELY)
    # + INTERVAL ANALYSIS TEXT PANEL
    # ========================================================

    def show_comparison(self):

        reference = reference_integral(
            self.f,
            self.a,
            self.b
        )

        names = list(self.results.keys())

        values = [
            self.results[name]["result"]
            for name in names
        ]

        errors = [
            abs(value - reference)
            for value in values
        ]

        best_index = errors.index(min(errors))
        best_name = names[best_index]
        best_h = self.results[best_name]["h"]

        self.result_title.config(
            text="Comparison of All Five Newton-Cotes Rules"
        )

        self.result_info.config(
            text=(
                f"Function: {self.expression}     |     "
                f"Limits: [{self.a}, {self.b}]     |     "
                f"Intervals: {self.n}"
            )
        )

        self.result_params.config(
            text=(
                f"n = {self.n}     |     "
                f"h = {best_h:.6f}     |     "
                f"a = {self.a}     |     "
                f"b = {self.b}     |     "
                f"Best = {best_name}"
            )
        )

        self.result_value.config(
            text=(
                f"Best Approximation: {best_name}     |     "
                f"Value: {values[best_index]:.10f}"
            )
        )

        self.result_notebook.select(self.comparison_tab)

        self.notebook.select(self.results_tab)

        for widget in self.comparison_container.winfo_children():
            widget.destroy()

        # ==========================================
        # TOP: Table & Interval Analysis Text
        # ==========================================
        top_frame = tk.Frame(self.comparison_container, bg="white")
        top_frame.pack(fill="x", padx=10, pady=10)

        # Table Frame
        table_frame = tk.Frame(top_frame, bg="white")
        table_frame.pack(side="left", fill="both", expand=True)

        columns = ("Method", "Approximation", "Absolute Error")
        comparison_table = ttk.Treeview(
            table_frame, columns=columns, show="headings", height=5
        )

        for column in columns:
            comparison_table.heading(column, text=column)
            comparison_table.column(column, anchor="center", width=150)

        comparison_table.pack(fill="both", expand=True)

        comparison_rows = []
        for i, name in enumerate(names):
            comparison_table.insert(
                "",
                "end",
                values=(
                    name,
                    f"{values[i]:.10f}",
                    f"{errors[i]:.8e}"
                )
            )
            comparison_rows.append([
                name,
                f"{values[i]:.10f}",
                f"{errors[i]:.8e}",
                "BEST" if i == best_index else ""
            ])

        # Interval Analysis Text Panel
        info_frame = tk.Frame(
            top_frame, 
            bg="#F0FDF4", 
            highlightbackground="#16A34A", 
            highlightthickness=1
        )
        info_frame.pack(side="right", fill="both", expand=True, padx=(15, 0))

        info_text = (
            f"⭐ BEST RULE: {best_name} ⭐\n\n"
            f"• Rule requires intervals in multiples of: "
            f"{'6' if 'Weddle' in best_name else '4' if 'Boole' in best_name else '3' if '3/8' in best_name else '2' if '1/3' in best_name else '1 (any)'}.\n"
            f"• With n = {self.n}, this rule processed {self.results[best_name]['note'].split(';')[0].split(':')[1].strip() if ':' in self.results[best_name]['note'] else f'all {self.n}'} intervals using its core formula.\n"
        )
        
        if "WEDDLE" in best_name.upper() or "BOOLE" in best_name.upper():
            info_text += "• High-degree rules yield the absolute lowest error for smooth functions like this."
        elif "SIMPSON" in best_name.upper():
            info_text += "• Simpson's rules yield high accuracy by fitting parabolas or cubics."
        else:
            info_text += "• Trapezoidal rule is linear, generally less accurate for curves."

        tk.Label(
            info_frame, 
            text=info_text, 
            bg="#F0FDF4", 
            fg="#166534", 
            font=("Segoe UI", 9), 
            justify="left", 
            wraplength=380,
            padx=10,
            pady=10
        ).pack(fill="both", expand=True)

        # ==========================================
        # BOTTOM: SAVED SEPARATELY + CANVAS DISPLAY
        # ==========================================
        # Create the main figure to display in GUI
        fig = Figure(figsize=(13, 15), dpi=100)
        
        colors = [
            "#16A34A" if i == best_index else "#3976A8"
            for i in range(len(names))
        ]
        x_idx = list(range(len(names)))

        # 1. Bar Chart
        ax1 = fig.add_subplot(511)
        bars = ax1.bar(names, values, color=colors)
        ax1.axhline(reference, color="#DC2626", linestyle="--", linewidth=1.5, label="Numerical reference")
        ax1.set_title("Bar Chart - Integral Approximations", fontweight="bold")
        ax1.set_ylabel("Integral value")
        ax1.tick_params(axis="x", rotation=10)
        ax1.grid(axis="y", alpha=0.25)
        ax1.legend()
        for bar, value in zip(bars, values):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.5f}", ha="center", va="bottom", fontsize=8)
            
        # SAVE BAR CHART INDIVIDUALLY
        fig_bar = Figure(figsize=(10, 4), dpi=150)
        ax_bar = fig_bar.add_subplot(111)
        bars_b = ax_bar.bar(names, values, color=colors)
        ax_bar.axhline(reference, color="#DC2626", linestyle="--", linewidth=1.5, label="Numerical reference")
        ax_bar.set_title("Bar Chart - Integral Approximations", fontweight="bold")
        ax_bar.set_ylabel("Integral value")
        ax_bar.tick_params(axis="x", rotation=10)
        ax_bar.grid(axis="y", alpha=0.25)
        ax_bar.legend()
        for bar, value in zip(bars_b, values):
            ax_bar.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.5f}", ha="center", va="bottom", fontsize=8)
        fig_bar.tight_layout()
        fig_bar.savefig(os.path.join(OUTPUT_FOLDER, "Comparison_Bar_Chart.png"), bbox_inches="tight")

        # 2. Scatter Plot
        ax2 = fig.add_subplot(512)
        ax2.scatter(names, errors, s=90, color="#E58A28", edgecolors="black")
        ax2.set_title("Scatter Plot - Absolute Error", fontweight="bold")
        ax2.set_ylabel("Absolute error")
        ax2.tick_params(axis="x", rotation=10)
        ax2.grid(True, alpha=0.3)
        
        # SAVE SCATTER PLOT INDIVIDUALLY
        fig_scatter = Figure(figsize=(10, 4), dpi=150)
        ax_scat = fig_scatter.add_subplot(111)
        ax_scat.scatter(names, errors, s=90, color="#E58A28", edgecolors="black")
        ax_scat.set_title("Scatter Plot - Absolute Error", fontweight="bold")
        ax_scat.set_ylabel("Absolute error")
        ax_scat.tick_params(axis="x", rotation=10)
        ax_scat.grid(True, alpha=0.3)
        fig_scatter.tight_layout()
        fig_scatter.savefig(os.path.join(OUTPUT_FOLDER, "Comparison_Scatter_Plot.png"), bbox_inches="tight")

        # 3. Line Graph
        ax3 = fig.add_subplot(513)
        ax3.plot(x_idx, values, marker="o", linewidth=2.2, color="#17365D", label="Approximation per rule")
        ax3.axhline(reference, color="#DC2626", linestyle="--", linewidth=1.6, label="Numerical reference")
        ax3.scatter([best_index], [values[best_index]], s=160, color="#16A34A", edgecolors="black", zorder=4, label=f"Best: {best_name}")
        for i, v in enumerate(values):
            ax3.text(i, v, f"{v:.5f}", ha="center", va="bottom", fontsize=8)
        ax3.set_xticks(x_idx)
        ax3.set_xticklabels(names, rotation=10)
        ax3.set_title("Line Graph - Approximation Trend Across Rules", fontweight="bold")
        ax3.set_ylabel("Integral value")
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc="best", fontsize=8)

        # SAVE LINE GRAPH INDIVIDUALLY
        fig_line = Figure(figsize=(10, 4), dpi=150)
        ax_line = fig_line.add_subplot(111)
        ax_line.plot(x_idx, values, marker="o", linewidth=2.2, color="#17365D", label="Approximation per rule")
        ax_line.axhline(reference, color="#DC2626", linestyle="--", linewidth=1.6, label="Numerical reference")
        ax_line.scatter([best_index], [values[best_index]], s=160, color="#16A34A", edgecolors="black", zorder=4, label=f"Best: {best_name}")
        for i, v in enumerate(values):
            ax_line.text(i, v, f"{v:.5f}", ha="center", va="bottom", fontsize=8)
        ax_line.set_xticks(x_idx)
        ax_line.set_xticklabels(names, rotation=10)
        ax_line.set_title("Line Graph - Approximation Trend Across Rules", fontweight="bold")
        ax_line.set_ylabel("Integral value")
        ax_line.grid(True, alpha=0.3)
        ax_line.legend(loc="best", fontsize=8)
        fig_line.tight_layout()
        fig_line.savefig(os.path.join(OUTPUT_FOLDER, "Comparison_Line_Graph.png"), bbox_inches="tight")

        # 4. Error-Bar Chart
        ax4 = fig.add_subplot(514)
        bars_err = ax4.bar(names, errors, color=colors, edgecolor="black")
        for bar, err in zip(bars_err, errors):
            ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{err:.2e}", ha="center", va="bottom", fontsize=8)
        ax4.set_title("Error-Bar Chart - Absolute Error per Rule", fontweight="bold")
        ax4.set_ylabel("|error|")
        ax4.tick_params(axis="x", rotation=10)
        ax4.grid(axis="y", alpha=0.25)
        
        # SAVE ERROR BAR INDIVIDUALLY
        fig_err = Figure(figsize=(10, 4), dpi=150)
        ax_err = fig_err.add_subplot(111)
        bars_e = ax_err.bar(names, errors, color=colors, edgecolor="black")
        for bar, err in zip(bars_e, errors):
            ax_err.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{err:.2e}", ha="center", va="bottom", fontsize=8)
        ax_err.set_title("Error-Bar Chart - Absolute Error per Rule", fontweight="bold")
        ax_err.set_ylabel("|error|")
        ax_err.tick_params(axis="x", rotation=10)
        ax_err.grid(axis="y", alpha=0.25)
        fig_err.tight_layout()
        fig_err.savefig(os.path.join(OUTPUT_FOLDER, "Comparison_Error_Bar.png"), bbox_inches="tight")

        # 5. Function Curve
        ax5 = fig.add_subplot(515)
        x_plot = np.linspace(self.a, self.b, 500)
        y_plot = [self.f(float(value)) for value in x_plot]
        ax5.plot(x_plot, y_plot, color="#17365D", linewidth=2.2, label="f(x)")
        ax5.fill_between(x_plot, y_plot, 0, alpha=0.25, color="#60A5FA", label="Area under curve")
        markers = ["o", "s", "^", "D", "P"]
        for idx, name in enumerate(names):
            d = self.results[name]
            ax5.scatter(d["x"], d["y"], marker=markers[idx % len(markers)], s=28, label=name)
        ax5.set_title(f"Function Curve - Integration Area (n = {self.n})", fontweight="bold")
        ax5.set_xlabel("x")
        ax5.set_ylabel("f(x)")
        ax5.grid(True, alpha=0.3)
        ax5.legend(fontsize=7, loc="best")
        
        # SAVE FUNCTION CURVE INDIVIDUALLY
        fig_curve = Figure(figsize=(10, 4), dpi=150)
        ax_curve = fig_curve.add_subplot(111)
        ax_curve.plot(x_plot, y_plot, color="#17365D", linewidth=2.2, label="f(x)")
        ax_curve.fill_between(x_plot, y_plot, 0, alpha=0.25, color="#60A5FA", label="Area under curve")
        for idx, name in enumerate(names):
            d = self.results[name]
            ax_curve.scatter(d["x"], d["y"], marker=markers[idx % len(markers)], s=28, label=name)
        ax_curve.set_title(f"Function Curve - Integration Area (n = {self.n})", fontweight="bold")
        ax_curve.set_xlabel("x")
        ax_curve.set_ylabel("f(x)")
        ax_curve.grid(True, alpha=0.3)
        ax_curve.legend(fontsize=7, loc="best")
        fig_curve.tight_layout()
        fig_curve.savefig(os.path.join(OUTPUT_FOLDER, "Comparison_Function_Curve.png"), bbox_inches="tight")

        # Finalize main canvas display
        fig.tight_layout(pad=2.0)
        self.comparison_canvas = FigureCanvasTkAgg(fig, master=self.comparison_container)
        self.comparison_canvas.draw()
        self.comparison_canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

        # Save the combined image too just in case
        fig.savefig(os.path.join(OUTPUT_FOLDER, "08_Comparison_Graphs_Combined.png"), dpi=200, bbox_inches="tight")

        # Save the final comparison table
        save_table(
            "Comparison of All Five Rules",
            ["Method", "Approximation", "Absolute Error", "Selection"],
            comparison_rows,
            "09_Comparison_Table.png"
        )

        messagebox.showinfo(
            "Comparison Completed",
            (
                f"Best approximation: {best_name}\n\n"
                f"Numerical reference: {reference:.10f}\n\n"
                f"n = {self.n}   |   h = {self.results[names[0]]['h']:.6f}\n\n"
                "All individual comparison graphs have been saved to the folder."
            )
        )


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = NumericalIntegrationApp(root)

    root.mainloop()