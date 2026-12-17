import os
import math
import tkinter as tk
from tkinter import ttk, messagebox

import sympy as sp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ----------------------------- Configuration -----------------------------

OUTPUT_DIR = os.path.join(os.getcwd(), "Lab_13")
os.makedirs(OUTPUT_DIR, exist_ok=True)

x, y = sp.symbols("x y")
ALLOWED_LOCALS = {
    "x": x, "y": y,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
    "sinh": sp.sinh, "cosh": sp.cosh,
    "pi": sp.pi, "E": sp.E,
}


def parse_expression(expression):
    """Parse a user expression containing x, y and common SymPy functions."""
    expr = sp.sympify(expression, locals=ALLOWED_LOCALS)
    if not expr.free_symbols.issubset({x, y}):
        raise ValueError("Use only x and y as variables.")
    return expr


def total_derivative(expr, rhs):
    """Apply d/dx = partial/partial x + y' * partial/partial y."""
    return sp.diff(expr, x) + rhs * sp.diff(expr, y)


def format_number(value, decimals):
    return f"{float(value):.{decimals}f}"


# ----------------------------- Scrollable Frame Helper -----------------------------

class ScrollableFrame(ttk.Frame):
    def __init__(self, container, *args, **kwargs):
        super().__init__(container, *args, **kwargs)
        canvas = tk.Canvas(self, borderwidth=0, bg="white", highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.scrollable_frame = tk.Frame(canvas, bg="white")

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Mousewheel scrolling support
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")


# ----------------------------- Main application -----------------------------

class TaylorODEApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Numerical Analysis | Lab 13 - Taylor Series Method")
        self.root.geometry("1300x850")
        self.root.minsize(1100, 700)
        self.root.configure(bg="#eef2f7")

        self.last_results = None
        self._configure_style()
        self._create_menu()
        self._create_layout()
        self.load_example("x**2*y - 1", "0", "1", "4", "0.1", "7", "")

    def _configure_style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TNotebook", background="#eef2f7", borderwidth=0)
        style.configure("TNotebook.Tab", padding=(24, 10), font=("Segoe UI", 10, "bold"),
                        background="#e2e8f0", foreground="#475569")
        style.map("TNotebook.Tab", 
                  background=[("selected", "#ffffff"), ("active", "#f8fafc")],
                  foreground=[("selected", "#2563eb"), ("active", "#0f172a")])
        
        style.configure("Treeview", rowheight=30, font=("Segoe UI", 9), background="white", fieldbackground="white")
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"), background="#f1f5f9")
        
        style.configure("TLabel", background="#eef2f7", font=("Segoe UI", 10))
        style.configure("Header.TLabel", background="#172554", foreground="white",
                        font=("Segoe UI", 18, "bold"), padding=15)
        style.configure("Sub.TLabel", background="#172554", foreground="#dbeafe",
                        font=("Segoe UI", 10), padding=(15, 0, 15, 15))
        style.configure("CardLabel.TLabel", background="white", foreground="#334155", font=("Segoe UI", 9, "bold"))
        
        style.configure("Accent.TButton", font=("Segoe UI", 11, "bold"),
                        padding=(10, 12), background="#2563eb", foreground="white")
        style.map("Accent.TButton", background=[("active", "#1d4ed8")])
        style.configure("Clear.TButton", font=("Segoe UI", 11), padding=(10, 12))

    def _create_menu(self):
        menubar = tk.Menu(self.root)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Save All Results", command=self.save_all)
        file_menu.add_command(label="Clear", command=self.clear)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.destroy)
        menubar.add_cascade(label="File", menu=file_menu)

        examples = tk.Menu(menubar, tearoff=0)
        examples.add_command(
            label="Example 1: y' = x + y",
            command=lambda: self.load_example("x + y", "0", "1", "4", "0.1, 0.2", "5", "")
        )
        examples.add_command(
            label="Example 2: y' = x(y - 1)",
            command=lambda: self.load_example("x*(y - 1)", "0", "2", "4", "0.1, 0.2", "4", "")
        )
        examples.add_command(
            label="Example 3: y' = x^2 - y",
            command=lambda: self.load_example("x**2 - y", "0", "1", "5", "0.1, 0.2, 0.3", "6", "")
        )
        menubar.add_cascade(label="Examples", menu=examples)

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="Method Formula", command=self.show_formula)
        help_menu.add_command(label="Instructions", command=self.show_instructions)
        menubar.add_cascade(label="Help", menu=help_menu)
        self.root.config(menu=menubar)

    def _create_layout(self):
        header = tk.Frame(self.root, bg="#172554")
        header.pack(fill="x")
        ttk.Label(header, text="LAB 13  |  TAYLOR SERIES METHOD", style="Header.TLabel").pack(anchor="w")
        ttk.Label(header, text="Numerical solution of first-order ordinary differential equations",
                  style="Sub.TLabel").pack(anchor="w")

        body_paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg="#eef2f7", bd=0, sashwidth=6, sashrelief="flat")
        body_paned.pack(fill="both", expand=True, padx=14, pady=14)

        # ================= LEFT SIDE: INPUTS =================
        left_frame = tk.Frame(body_paned, bg="#eef2f7")
        body_paned.add(left_frame, minsize=350, width=380)

        input_card = tk.LabelFrame(left_frame, text=" Problem Inputs ", bg="white",
                                   fg="#1e3a8a", font=("Segoe UI", 11, "bold"), padx=10, pady=10)
        input_card.pack(fill="both", expand=True)

        # Pinned Bottom Frame (Buttons)
        bottom_frame = tk.Frame(input_card, bg="white")
        bottom_frame.pack(side="bottom", fill="x", pady=(10, 0))

        ttk.Button(bottom_frame, text="Calculate", style="Accent.TButton", command=self.calculate).pack(fill="x", pady=(0, 8))
        ttk.Button(bottom_frame, text="Clear", style="Clear.TButton", command=self.clear).pack(fill="x")
        
        tk.Label(bottom_frame, text=f"Output folder:\n{OUTPUT_DIR}", bg="white",
                 fg="#94a3b8", font=("Segoe UI", 8), justify="left", wraplength=300).pack(anchor="w", pady=(10, 0))

        # Scrollable Top Frame (Inputs)
        scroll_frame = ScrollableFrame(input_card)
        scroll_frame.pack(side="top", fill="both", expand=True)
        fields_frame = scroll_frame.scrollable_frame

        self.entries = {}
        fields = [
            ("ode", "First-order ODE (f(x,y))", "x + y"),
            ("x0", "Initial x₀", "0"),
            ("y0", "Initial y₀", "1"),
            ("n", "Highest derivative order n", "4"),
            ("points", "Target x point(s), comma-separated", "0.1, 0.2, 0.3"),
            ("decimals", "Decimal places", "5"),
            ("exact", "Optional exact solution y(x)", ""),
        ]

        for key, label, default in fields:
            cell = tk.Frame(fields_frame, bg="white")
            cell.pack(fill="x", pady=(0, 10), padx=5) 
            
            ttk.Label(cell, text=label, style="CardLabel.TLabel").pack(anchor="w", pady=(0, 3))
            entry = ttk.Entry(cell, font=("Consolas", 11))
            entry.pack(fill="x")
            entry.insert(0, default)
            self.entries[key] = entry

        # ================= RIGHT SIDE: OUTPUT TABS =================
        right_frame = tk.Frame(body_paned, bg="#eef2f7")
        body_paned.add(right_frame, minsize=600)

        self.notebook = ttk.Notebook(right_frame)
        self.notebook.pack(fill="both", expand=True)

        self.steps_tab = tk.Frame(self.notebook, bg="white")
        self.table_tab = tk.Frame(self.notebook, bg="white")
        self.results_tab = tk.Frame(self.notebook, bg="white")
        self.graph_tab = tk.Frame(self.notebook, bg="white")
        
        self.notebook.add(self.steps_tab, text="Step-by-Step Derivation")
        self.notebook.add(self.table_tab, text="Derivative Table")
        self.notebook.add(self.results_tab, text="Final Results")
        self.notebook.add(self.graph_tab, text="Graph")

        self.steps_text = self._make_text_area(self.steps_tab)
        self._make_table(self.table_tab)
        self.results_text = self._make_text_area(self.results_tab)
        self.graph_frame = self.graph_tab
        self.canvas = None

    def _make_text_area(self, parent):
        frame = tk.Frame(parent, bg="white", padx=15, pady=15)
        frame.pack(fill="both", expand=True)
        text = tk.Text(frame, wrap="word", font=("Consolas", 10),
                       bg="#f8fafc", fg="#0f172a", relief="flat",
                       padx=15, pady=15, spacing1=3)
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        return text

    def _make_table(self, parent):
        container = tk.Frame(parent, bg="white", padx=15, pady=15)
        container.pack(fill="both", expand=True)
        columns = ("order", "derivative", "value", "term")
        self.tree = ttk.Treeview(container, columns=columns, show="headings")
        headings = [
            ("order", "Order (k)", 80),
            ("derivative", "Symbolic derivative y⁽ᵏ⁾", 390),
            ("value", "Value at (x₀, y₀)", 170),
            ("term", "Taylor term", 390),
        ]
        for col, heading, width in headings:
            self.tree.heading(col, text=heading)
            self.tree.column(col, width=width, anchor="w")
        yscroll = ttk.Scrollbar(container, orient="vertical", command=self.tree.yview)
        xscroll = ttk.Scrollbar(container, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        container.rowconfigure(0, weight=1)
        container.columnconfigure(0, weight=1)

    # ----------------------------- Calculation -----------------------------

    def calculate(self):
        try:
            rhs = parse_expression(self.entries["ode"].get().strip())
            x0 = float(self.entries["x0"].get())
            y0 = float(self.entries["y0"].get())
            n = int(self.entries["n"].get())
            decimals = int(self.entries["decimals"].get())
            targets = [float(v.strip()) for v in self.entries["points"].get().split(",") if v.strip()]

            if not targets:
                raise ValueError("Enter at least one target x point.")
            if not 1 <= n <= 12:
                raise ValueError("The highest derivative order must be between 1 and 12.")
            if not 0 <= decimals <= 12:
                raise ValueError("Decimal places must be between 0 and 12.")

            exact_expr = None
            exact_input = self.entries["exact"].get().strip()
            if exact_input:
                exact_expr = sp.sympify(exact_input, locals=ALLOWED_LOCALS)
                if not exact_expr.free_symbols.issubset({x}):
                    raise ValueError("The optional exact solution must be an expression in x only.")

            derivatives = [None, rhs]
            current = rhs
            for order in range(2, n + 1):
                current = sp.simplify(total_derivative(current, rhs))
                derivatives.append(current)

            substitutions = {x: x0, y: y0}
            values = [None] + [
                float(sp.N(expr.subs(substitutions)))
                for expr in derivatives[1:]
            ]

            terms = [None]
            for order in range(1, n + 1):
                terms.append(values[order] / math.factorial(order))

            approximations = []
            for target in targets:
                h = target - x0
                contributions = [
                    values[k] * h**k / math.factorial(k)
                    for k in range(1, n + 1)
                ]
                approx = y0 + sum(contributions)
                exact_value = float(sp.N(exact_expr.subs(x, target))) if exact_expr is not None else None
                abs_error = abs(approx - exact_value) if exact_value is not None else None
                rel_error = abs_error / abs(exact_value) if exact_value not in (None, 0) else None
                approximations.append({
                    "x": target, "h": h, "contributions": contributions,
                    "approx": approx, "exact": exact_value,
                    "abs_error": abs_error, "rel_error": rel_error
                })

            self.last_results = {
                "rhs": rhs, "x0": x0, "y0": y0, "n": n, "decimals": decimals,
                "targets": targets, "derivatives": derivatives, "values": values,
                "terms": terms, "approximations": approximations,
                "exact_expr": exact_expr
            }
            self._display_steps()
            self._display_table()
            self._display_results()
            self._display_graph()
            self._export_images()
            self.notebook.select(self.steps_tab)
            messagebox.showinfo("Calculation Complete",
                                f"Taylor approximation completed.\nVisuals saved in:\n{OUTPUT_DIR}")

        except Exception as exc:
            messagebox.showerror("Input / Calculation Error", str(exc))

    # ----------------------------- Display output -----------------------------

    def _display_steps(self):
        r = self.last_results
        d = r["decimals"]
        out = []
        out.append("STEP 1 - GIVEN INITIAL VALUE PROBLEM")
        out.append(f"y' = {sp.sstr(r['rhs'])}")
        out.append(f"Initial condition: y({r['x0']}) = {r['y0']}")
        out.append(f"Highest derivative order: n = {r['n']}")
        out.append("")
        out.append("STEP 2 - TOTAL DIFFERENTIATION")
        out.append("For any expression g(x,y):")
        out.append("D(g) = ∂g/∂x + y' (∂g/∂y) = ∂g/∂x + f(x,y) ∂g/∂y")
        out.append("")
        out.append("STEP 3 - SUCCESSIVE SYMBOLIC DERIVATIVES")
        for k in range(1, r["n"] + 1):
            out.append(f"y^({k}) = {sp.sstr(r['derivatives'][k])}")
            out.append(
                f"y^({k})({r['x0']}, {r['y0']}) = "
                f"{format_number(r['values'][k], d)}"
            )
            out.append("")
        out.append("STEP 4 - TAYLOR SERIES POLYNOMIAL")
        out.append(f"y(x) ≈ y₀ + Σ[k=1..{r['n']}] y⁽ᵏ⁾(x₀)/(k!) (x - x₀)^k")
        series_parts = [format_number(r["y0"], d)]
        for k in range(1, r["n"] + 1):
            coeff = r["terms"][k]
            series_parts.append(
                f"({format_number(coeff, d)})*(x - ({r['x0']}))^{k}"
            )
        out.append("y(x) ≈ " + " + ".join(series_parts))
        out.append("")
        out.append("STEP 5 - SUBSTITUTION AT EACH TARGET POINT")
        for item in r["approximations"]:
            out.append(f"\nAt x = {item['x']}:  h = x - x₀ = {item['h']}")
            out.append(f"y({item['x']}) ≈ {format_number(r['y0'], d)}")
            for k, contribution in enumerate(item["contributions"], start=1):
                out.append(
                    f"  + y^({k})(x₀) * h^{k}/{k}! "
                    f"= {format_number(contribution, d)}"
                )
            out.append(f"  Final: y({item['x']}) ≈ {format_number(item['approx'], d)}")

        self.steps_text.delete("1.0", "end")
        self.steps_text.insert("1.0", "\n".join(out))

    def _display_table(self):
        r = self.last_results
        d = r["decimals"]
        for row in self.tree.get_children():
            self.tree.delete(row)
        self.table_rows = []
        for k in range(1, r["n"] + 1):
            term = (
                f"({format_number(r['values'][k], d)}/{k}!)"
                f" * (x - ({r['x0']}))^{k}"
            )
            row = (
                str(k), sp.sstr(r["derivatives"][k]),
                format_number(r["values"][k], d), term
            )
            self.tree.insert("", "end", values=row)
            self.table_rows.append(row)

    def _display_results(self):
        r = self.last_results
        d = r["decimals"]
        lines = [
            "FINAL TAYLOR APPROXIMATION RESULTS",
            f"ODE: y' = {sp.sstr(r['rhs'])}",
            f"Initial condition: y({r['x0']}) = {r['y0']}",
            f"Taylor polynomial degree: {r['n']}",
            ""
        ]
        for item in r["approximations"]:
            lines.append(f"Target point x = {item['x']}")
            lines.append(f"Approximated y({item['x']}) = {format_number(item['approx'], d)}")
            if item["exact"] is not None:
                lines.append(f"Exact y({item['x']})         = {format_number(item['exact'], d)}")
                lines.append(f"Absolute error              = {format_number(item['abs_error'], d)}")
                if item["rel_error"] is not None:
                    lines.append(f"Relative error               = {format_number(item['rel_error'], d)}")
                else:
                    lines.append("Relative error               = Not defined (exact value is zero)")
            lines.append("-" * 55)
        lines.append(f"\nImages and CSV are saved in: {OUTPUT_DIR}")
        self.results_text.delete("1.0", "end")
        self.results_text.insert("1.0", "\n".join(lines))

    def _display_graph(self):
        if self.canvas:
            self.canvas.get_tk_widget().destroy()

        r = self.last_results
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        fig.suptitle("Taylor Series Method - Derivative Contributions", fontsize=13, fontweight="bold")

        orders = list(range(1, r["n"] + 1))
        derivative_values = [r["values"][k] for k in orders]
        axes[0].bar([str(k) for k in orders], derivative_values)
        axes[0].set_title("Derivative values at initial point")
        axes[0].set_xlabel("Derivative order k")
        axes[0].set_ylabel("y⁽ᵏ⁾(x₀)")
        axes[0].grid(axis="y", alpha=0.25)

        x_min = min([r["x0"]] + r["targets"])
        x_max = max([r["x0"]] + r["targets"])
        if math.isclose(x_min, x_max):
            x_min -= 0.5
            x_max += 0.5
        grid = np.linspace(x_min, x_max, 250)
        curve = []
        for point in grid:
            h = point - r["x0"]
            curve.append(r["y0"] + sum(
                r["values"][k] * h**k / math.factorial(k)
                for k in range(1, r["n"] + 1)
            ))
        axes[1].plot(grid, curve, label=f"Taylor polynomial (degree {r['n']})")
        target_y = [item["approx"] for item in r["approximations"]]
        axes[1].scatter(r["targets"], target_y, marker="o", label="Target approximations")
        if r["exact_expr"] is not None:
            exact_curve = [float(sp.N(r["exact_expr"].subs(x, point))) for point in grid]
            axes[1].plot(grid, exact_curve, linestyle="--", label="Exact solution")
        axes[1].set_title("Taylor approximation across target points")
        axes[1].set_xlabel("x")
        axes[1].set_ylabel("y(x)")
        axes[1].grid(alpha=0.25)
        axes[1].legend(fontsize=8)
        fig.tight_layout()

        self.canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
        plt.close(fig)

    # ----------------------------- Export files -----------------------------

    def _export_images(self):
        r = self.last_results
        d = r["decimals"]

        fig, ax = plt.subplots(figsize=(15, max(3.2, 0.55 * (r["n"] + 2))))
        ax.axis("off")
        headers = ["Order (k)", "Symbolic derivative", "Value at (x₀,y₀)", "Taylor term"]
        table = ax.table(cellText=self.table_rows, colLabels=headers,
                         cellLoc="left", colLoc="left", loc="center",
                         colWidths=[0.08, 0.34, 0.17, 0.41])
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.7)
        ax.set_title("Lab 13 - Taylor Series Derivative Table", fontsize=14, pad=18)
        fig.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, "derivatives_table.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)

        df = pd.DataFrame(self.table_rows,
                          columns=["Order", "Symbolic Derivative", "Value at Initial Point", "Taylor Term"])
        df.to_csv(os.path.join(OUTPUT_DIR, "derivatives_table.csv"), index=False)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        orders = list(range(1, r["n"] + 1))
        axes[0].bar([str(k) for k in orders], [r["values"][k] for k in orders])
        axes[0].set_title("Numerical values of derivatives at initial point")
        axes[0].set_xlabel("Derivative order")
        axes[0].set_ylabel("Derivative value")
        axes[0].grid(axis="y", alpha=0.25)

        x_min = min([r["x0"]] + r["targets"])
        x_max = max([r["x0"]] + r["targets"])
        if math.isclose(x_min, x_max):
            x_min -= 0.5
            x_max += 0.5
        grid = np.linspace(x_min, x_max, 300)
        curve = [
            r["y0"] + sum(r["values"][k] * (point-r["x0"])**k / math.factorial(k)
                          for k in range(1, r["n"] + 1))
            for point in grid
        ]
        axes[1].plot(grid, curve, label="Taylor polynomial")
        axes[1].scatter(r["targets"], [a["approx"] for a in r["approximations"]],
                        label="Target points", zorder=3)
        if r["exact_expr"] is not None:
            axes[1].plot(grid, [float(sp.N(r["exact_expr"].subs(x, p))) for p in grid],
                         "--", label="Exact solution")
        axes[1].set_title("Taylor approximation curve")
        axes[1].set_xlabel("x")
        axes[1].set_ylabel("y(x)")
        axes[1].grid(alpha=0.25)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, "derivatives_graph.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)

        lines = [
            "TAYLOR SERIES METHOD - STEP-BY-STEP SUBSTITUTION",
            f"ODE: y' = {sp.sstr(r['rhs'])}",
            f"Initial condition: y({r['x0']}) = {r['y0']}",
            "",
            "Taylor polynomial:"
        ]
        for k in range(1, r["n"] + 1):
            lines.append(
                f"  + [{format_number(r['values'][k], d)} / {k}!]"
                f" (x - ({r['x0']}))^{k}"
            )
        lines.append("")
        for item in r["approximations"]:
            lines.append(f"x = {item['x']}, h = {item['h']}")
            lines.append(f"y({item['x']}) = {format_number(r['y0'], d)}")
            for k, contribution in enumerate(item["contributions"], 1):
                lines.append(
                    f"  + [{format_number(r['values'][k], d)}/{k}!]"
                    f"({item['h']})^{k} = {format_number(contribution, d)}"
                )
            lines.append(f"  = {format_number(item['approx'], d)}")
            lines.append("")
        fig_height = max(5, 0.32 * len(lines))
        fig, ax = plt.subplots(figsize=(14, fig_height))
        ax.axis("off")
        ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left",
                family="monospace", fontsize=9, transform=ax.transAxes)
        fig.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, "series_steps.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)

        result_rows = []
        for item in r["approximations"]:
            result_rows.append({
                "Target x": item["x"],
                "Taylor approximation": item["approx"],
                "Exact value": item["exact"],
                "Absolute error": item["abs_error"],
                "Relative error": item["rel_error"]
            })
        pd.DataFrame(result_rows).to_csv(
            os.path.join(OUTPUT_DIR, "final_results.csv"), index=False
        )

    # ----------------------------- Menu actions -----------------------------

    def save_all(self):
        if not self.last_results:
            messagebox.showwarning("No Results", "Calculate the ODE before saving results.")
            return
        try:
            self._export_images()
            messagebox.showinfo("Saved", f"All output files saved in:\n{OUTPUT_DIR}")
        except Exception as exc:
            messagebox.showerror("Save Error", str(exc))

    def clear(self):
        for entry in self.entries.values():
            entry.delete(0, "end")
        self.steps_text.delete("1.0", "end")
        self.results_text.delete("1.0", "end")
        for row in self.tree.get_children():
            self.tree.delete(row)
        if self.canvas:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None
        self.last_results = None

    def load_example(self, ode, x0, y0, n, points, decimals, exact):
        values = {
            "ode": ode, "x0": x0, "y0": y0, "n": n,
            "points": points, "decimals": decimals, "exact": exact
        }
        for key, value in values.items():
            self.entries[key].delete(0, "end")
            self.entries[key].insert(0, value)

    def show_formula(self):
        messagebox.showinfo(
            "Taylor Series Formula",
            "For y' = f(x,y), with y(x₀)=y₀:\n\n"
            "y(x) ≈ y₀ + y'(x₀)(x-x₀) + y''(x₀)(x-x₀)²/2! + ...\n"
            "+ y⁽ⁿ⁾(x₀)(x-x₀)ⁿ/n!\n\n"
            "Successive derivatives are obtained by total differentiation:\n"
            "D(g) = ∂g/∂x + f(x,y) ∂g/∂y."
        )

    def show_instructions(self):
        messagebox.showinfo(
            "Instructions",
            "1. Enter the right-hand side f(x,y), not the text y' =.\n"
            "2. Enter x₀ and y₀ from y(x₀)=y₀.\n"
            "3. Enter the highest derivative order n.\n"
            "4. Enter one or more target x-values separated by commas.\n"
            "5. Set decimal places and click Calculate.\n"
            "6. Optionally enter an exact y(x) expression for error comparison.\n\n"
            "Use ** for powers, e.g. x**2. Use sin(x), cos(x), exp(x), log(x)."
        )


if __name__ == "__main__":
    root = tk.Tk()
    app = TaylorODEApp(root)
    root.mainloop()