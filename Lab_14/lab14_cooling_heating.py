"""
LAB 14: NUMERICAL MODELING OF COOLING AND HEATING PROCESSES USING ODEs
Method: Taylor Series Method
Runs BOTH cooling and heating simulations together.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import math
import os

import numpy as np
import pandas as pd
import sympy as sp

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ==========================================
# 1. OUTPUT DIRECTORY
# ==========================================

OUTPUT_FOLDER = "Lab_14"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ==========================================
# 2. TAYLOR SERIES CALCULATION
# ==========================================

def solve_taylor(T0, Ta, k, t_start, t_end, N, order):

    t, T = sp.symbols("t T")
    f = -k * (T - Ta)

    derivatives = [T]
    current_expression = T

    for _ in range(order):
        current_expression = (
            sp.diff(current_expression, t)
            + f * sp.diff(current_expression, T)
        )
        current_expression = sp.simplify(current_expression)
        derivatives.append(current_expression)

    h = (t_end - t_start) / N

    times = [t_start]
    taylor_values = [T0]
    analytical_values = [
        Ta + (T0 - Ta) * math.exp(-k * (t_start - t_start))
    ]

    calculation_steps = []
    current_time = float(t_start)
    current_temperature = float(T0)

    for step_number in range(1, N + 1):

        next_time = t_start + step_number * h
        old_temperature = current_temperature

        terms = []
        derivative_values = []
        total_increment = 0

        for n in range(1, order + 1):

            derivative_value = float(
                derivatives[n].subs({
                    t: current_time,
                    T: current_temperature
                }).evalf()
            )

            derivative_values.append(derivative_value)

            term = derivative_value * (h ** n) / math.factorial(n)
            terms.append(term)
            total_increment += term

        current_temperature = old_temperature + total_increment

        exact_temperature = (
            Ta + (T0 - Ta) * math.exp(-k * (next_time - t_start))
        )

        absolute_error = abs(current_temperature - exact_temperature)

        if abs(exact_temperature) > 1e-12:
            relative_error = (absolute_error / abs(exact_temperature)) * 100
        else:
            relative_error = 0.0

        times.append(next_time)
        taylor_values.append(current_temperature)
        analytical_values.append(exact_temperature)

        calculation_steps.append({
            "Step": step_number,
            "Current Time": current_time - h,
            "Next Time": next_time,
            "Step Size": h,
            "Previous Temperature": old_temperature,
            "Derivative Values": derivative_values,
            "Taylor Terms": terms,
            "Total Increment": total_increment,
            "Taylor Temperature": current_temperature,
            "Analytical Temperature": exact_temperature,
            "Absolute Error": absolute_error,
            "Relative Error (%)": relative_error
        })

        current_time = next_time

    results = pd.DataFrame({
        "Time": times,
        "Taylor Temperature": taylor_values,
        "Analytical Temperature": analytical_values
    })

    results["Absolute Error"] = (
        results["Taylor Temperature"]
        - results["Analytical Temperature"]
    ).abs()

    denominator = results["Analytical Temperature"].abs()

    results["Relative Error (%)"] = np.where(
        denominator > 1e-12,
        results["Absolute Error"] / denominator * 100,
        0
    )

    return results, derivatives, calculation_steps, h


def solve_taylor_order(T0, Ta, k, t_start, t_end, N, order):
    """Return (times, taylor_values) for a single Taylor order."""
    results, _, _, _ = solve_taylor(T0, Ta, k, t_start, t_end, N, order)
    return results["Time"].to_numpy(), results["Taylor Temperature"].to_numpy()


def analytical_temperature(T0, Ta, k, times):
    times = np.asarray(times, dtype=float)
    return Ta + (T0 - Ta) * np.exp(-k * times)


# ==========================================
# 3. MAIN GUI APPLICATION
# ==========================================

class Lab14Application:

    def __init__(self, root):

        self.root = root
        self.root.title("Lab 14 - Newton's Law of Cooling and Heating")
        self.root.geometry("1450x920")
        self.root.minsize(1150, 750)

        # Style tweaks for larger readability
        style = ttk.Style(self.root)
        style.configure("Treeview", rowheight=28, font=("Segoe UI", 10))
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
        style.configure("TNotebook.Tab", padding=[8, 4], font=("Segoe UI", 9))
        style.configure("TLabel", font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 10), padding=5)

        self.data = {}
        self.graphs = {}

        self.build_ui()

    # ======================================
    # UI CONSTRUCTION
    # ======================================

    def build_ui(self):

        title = ttk.Label(
            self.root,
            text="LAB 14: COOLING AND HEATING PROCESSES USING ODEs",
            font=("Arial", 18, "bold")
        )
        title.pack(pady=(8, 2))

        subtitle = ttk.Label(
            self.root,
            text="Newton's Law of Cooling | Taylor Series Method",
            font=("Arial", 11)
        )
        subtitle.pack(pady=(0, 6))

        self.build_input_section()
        self.build_buttons()
        self.build_notebook()
        self.build_status_bar()

    # --------------------------------------
    # COMPACT PARAMETER SECTION
    # --------------------------------------

    def build_input_section(self):

        # Single outer frame holding everything neatly together
        outer = ttk.LabelFrame(self.root, text="Model Parameters")
        outer.pack(fill="x", padx=10, pady=4)

        self.entries = {}

        # --- Row 0: Cooling | Heating | Shared (all side-by-side) ---
        cooling_frame = ttk.LabelFrame(outer, text="Cooling Simulation")
        cooling_frame.grid(row=0, column=0, padx=6, pady=4, sticky="nsew")

        heating_frame = ttk.LabelFrame(outer, text="Heating Simulation")
        heating_frame.grid(row=0, column=1, padx=6, pady=4, sticky="nsew")

        shared_frame = ttk.LabelFrame(outer, text="Common Numerical Parameters")
        shared_frame.grid(row=0, column=2, padx=6, pady=4, sticky="nsew")

        cooling_fields = [
            ("T0 (°C)", "100"),
            ("Ta (°C)", "25"),
            ("k", "0.1")
        ]
        self.add_fields_grid(cooling_frame, "Cooling", cooling_fields)

        heating_fields = [
            ("T0 (°C)", "20"),
            ("Ta (°C)", "80"),
            ("k", "0.1")
        ]
        self.add_fields_grid(heating_frame, "Heating", heating_fields)

        shared_fields = [
            ("Start Time", "0"),
            ("End Time", "10"),
            ("Steps (N)", "10"),
            ("Taylor Order", "4")
        ]
        self.add_fields_grid(shared_frame, "Shared", shared_fields)

        outer.columnconfigure(0, weight=1)
        outer.columnconfigure(1, weight=1)
        outer.columnconfigure(2, weight=1)

        # Model formula line
        model_label = ttk.Label(
            self.root,
            text=(
                "ODE: dT/dt = -k(T - Ta)    |    "
                "Analytical: T(t) = Ta + (T0 - Ta)e^(-k(t-t0))"
            ),
            font=("Arial", 10, "bold")
        )
        model_label.pack(pady=3)

    def add_fields_grid(self, parent, prefix, fields):
        """Place label + entry pairs compactly inside a frame."""
        for i, (label, default) in enumerate(fields):
            ttk.Label(parent, text=label).grid(
                row=i, column=0, padx=(8, 4), pady=4, sticky="e"
            )
            entry = ttk.Entry(parent, width=12)
            entry.insert(0, default)
            entry.grid(row=i, column=1, padx=(0, 10), pady=4, sticky="w")
            self.entries[f"{prefix}_{label}"] = entry

    # --------------------------------------
    # BUTTONS
    # --------------------------------------

    def build_buttons(self):

        button_frame = ttk.Frame(self.root)
        button_frame.pack(fill="x", padx=10, pady=4)

        ttk.Button(
            button_frame,
            text="Calculate Both Simulations",
            command=self.calculate
        ).pack(side="left", padx=4)

        ttk.Button(
            button_frame,
            text="Save All Outputs",
            command=self.save_outputs
        ).pack(side="left", padx=4)

        ttk.Button(
            button_frame,
            text="Clear Results",
            command=self.clear_results
        ).pack(side="left", padx=4)

        self.step_label = ttk.Label(
            button_frame,
            text="Calculated Step Size: Not calculated yet",
            font=("Arial", 10, "bold")
        )
        self.step_label.pack(side="right", padx=10)

    # --------------------------------------
    # NOTEBOOK
    # --------------------------------------

    def build_notebook(self):

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=6)

        # Result tables
        self.create_result_tab("Cooling")
        self.create_result_tab("Heating")

        # Text tabs
        self.create_text_tab("Cooling Derivatives", "Cooling Derivatives")
        self.create_text_tab("Heating Derivatives", "Heating Derivatives")
        self.create_text_tab("Cooling Calculations", "Cooling Calculations")
        self.create_text_tab("Heating Calculations", "Heating Calculations")

        # Graph tabs (14 total)
        graph_names = [
            "Cooling Taylor",
            "Cooling Analytical",
            "Cooling Comparison",
            "Cooling Error",
            "Heating Taylor",
            "Heating Analytical",
            "Heating Comparison",
            "Heating Error",
            "Cooling Orders 1-4",
            "Cooling Error Log",
            "Cooling Step Size",
            "Heating Orders 1-4",
            "Heating Error Log",
            "Heating Step Size"
        ]

        for name in graph_names:
            self.create_graph_tab(name)

    def create_result_tab(self, mode):

        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=f"{mode} Results")

        columns = ("time", "taylor", "analytical", "absolute", "relative")
        tree = ttk.Treeview(frame, columns=columns, show="headings", height=18)

        headings = [
            ("time", "Time"),
            ("taylor", "Taylor Temperature (°C)"),
            ("analytical", "Analytical Temperature (°C)"),
            ("absolute", "Absolute Error"),
            ("relative", "Relative Error (%)")
        ]

        for col, heading in headings:
            tree.heading(col, text=heading)
            tree.column(col, width=240, anchor="center")

        vsb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        hsb = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")

        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        self.data[f"{mode}_tree"] = tree

    def create_text_tab(self, tab_name, key):

        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=tab_name)

        text_area = tk.Text(frame, font=("Consolas", 10), wrap="word")
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=text_area.yview)
        text_area.configure(yscrollcommand=scrollbar.set)

        text_area.pack(side="left", fill="both", expand=True, padx=5, pady=5)
        scrollbar.pack(side="right", fill="y")

        self.data[f"{key}_text"] = text_area

    def create_graph_tab(self, name):

        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=name)

        figure = Figure(figsize=(9, 5.2), dpi=100)
        axes = figure.add_subplot(111)
        axes.grid(True)

        canvas = FigureCanvasTkAgg(figure, master=frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)

        self.graphs[name] = {
            "frame": frame,
            "figure": figure,
            "axes": axes,
            "canvas": canvas
        }

    # --------------------------------------
    # STATUS BAR
    # --------------------------------------

    def build_status_bar(self):

        self.status = ttk.Label(
            self.root,
            text="Enter parameters and click Calculate Both Simulations."
        )
        self.status.pack(anchor="w", padx=12, pady=3)

    # ======================================
    # INPUT VALIDATION
    # ======================================

    def get_value(self, key):
        return float(self.entries[key].get())

    def get_parameters(self):

        t_start = self.get_value("Shared_Start Time")
        t_end = self.get_value("Shared_End Time")
        N = self.get_value("Shared_Steps (N)")
        order = self.get_value("Shared_Taylor Order")

        c_T0 = self.get_value("Cooling_T0 (°C)")
        c_Ta = self.get_value("Cooling_Ta (°C)")
        c_k = self.get_value("Cooling_k")

        h_T0 = self.get_value("Heating_T0 (°C)")
        h_Ta = self.get_value("Heating_Ta (°C)")
        h_k = self.get_value("Heating_k")

        if c_k <= 0 or h_k <= 0:
            raise ValueError("Both cooling constants must be greater than zero.")

        if t_end <= t_start:
            raise ValueError("Ending time must be greater than starting time.")

        if not N.is_integer() or N <= 0:
            raise ValueError("Number of steps must be a positive whole number.")

        if not order.is_integer() or not 1 <= order <= 10:
            raise ValueError("Taylor order must be a whole number from 1 to 10.")

        if c_T0 <= c_Ta:
            raise ValueError(
                "For cooling, initial temperature must be greater than ambient."
            )

        if h_T0 >= h_Ta:
            raise ValueError(
                "For heating, initial temperature must be lower than ambient."
            )

        return {
            "Cooling": (c_T0, c_Ta, c_k, t_start, t_end, int(N), int(order)),
            "Heating": (h_T0, h_Ta, h_k, t_start, t_end, int(N), int(order))
        }

    # ======================================
    # MAIN CALCULATION
    # ======================================

    def calculate(self):

        try:

            parameters = self.get_parameters()

            for mode in ["Cooling", "Heating"]:

                results, derivatives, steps, h = solve_taylor(*parameters[mode])

                self.data[mode] = {
                    "results": results,
                    "derivatives": derivatives,
                    "steps": steps,
                    "h": h,
                    "parameters": parameters[mode]
                }

                self.display_results(mode)
                self.display_derivatives(mode)
                self.display_step_calculations(mode)

                self.draw_graphs(mode)
                self.draw_order_comparison_graphs(mode)
                self.draw_error_log_graph(mode)
                self.draw_stepsize_convergence_graph(mode)

            h = self.data["Cooling"]["h"]

            self.step_label.config(
                text=f"Calculated Step Size: h = {h:.8f}"
            )

            self.status.config(
                text="Cooling and heating simulations completed successfully."
            )

            messagebox.showinfo(
                "Calculation Complete",
                "Both cooling and heating simulations have been calculated.\n"
                f"Calculated step size: {h:.8f}"
            )

        except Exception as error:
            messagebox.showerror("Calculation Error", str(error))

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    def display_results(self, mode):

        tree = self.data[f"{mode}_tree"]

        for item in tree.get_children():
            tree.delete(item)

        results = self.data[mode]["results"]

        for _, row in results.iterrows():
            tree.insert(
                "", "end",
                values=(
                    f"{row['Time']:.5f}",
                    f"{row['Taylor Temperature']:.8f}",
                    f"{row['Analytical Temperature']:.8f}",
                    f"{row['Absolute Error']:.10f}",
                    f"{row['Relative Error (%)']:.8f}"
                )
            )

    # ======================================
    # DISPLAY DERIVATIVES
    # ======================================

    def display_derivatives(self, mode):

        text_area = self.data[f"{mode} Derivatives_text"]
        text_area.delete("1.0", "end")

        parameters = self.data[mode]["parameters"]
        T0, Ta, k = parameters[:3]
        derivatives = self.data[mode]["derivatives"]

        text_area.insert("end", f"{mode.upper()} SIMULATION\n")
        text_area.insert("end", "=" * 60 + "\n\n")
        text_area.insert("end", f"Initial Temperature = {T0}\n")
        text_area.insert("end", f"Ambient Temperature = {Ta}\n")
        text_area.insert("end", f"Constant k = {k}\n\n")
        text_area.insert("end", "GOVERNING ODE\ndT/dt = -k(T - Ta)\n\n")
        text_area.insert("end", "SUCCESSIVE SYMBOLIC DERIVATIVES\n\n")

        for i, expression in enumerate(derivatives[1:], start=1):
            text_area.insert(
                "end",
                f"Derivative {i}:\nd^{i}T/dt^{i} = {sp.sstr(expression)}\n\n"
            )

        text_area.insert(
            "end",
            "\nTAYLOR SERIES FORMULA\n\n"
            "T(t+h) = T(t) + T'(t)h + T''(t)h^2/2! + T'''(t)h^3/3! + ...\n"
        )

    # ======================================
    # DISPLAY STEP-BY-STEP
    # ======================================

    def display_step_calculations(self, mode):

        text_area = self.data[f"{mode} Calculations_text"]
        text_area.delete("1.0", "end")

        entry = self.data[mode]
        steps = entry["steps"]
        T0, Ta, k, t_start, t_end, N, order = entry["parameters"]
        h = entry["h"]

        text_area.insert(
            "end", f"{mode.upper()} - DETAILED TAYLOR SERIES CALCULATIONS\n"
        )
        text_area.insert("end", "=" * 65 + "\n\n")
        text_area.insert("end", "STEP SIZE CALCULATION\n\n")
        text_area.insert("end", "h = (Ending Time - Starting Time) / Number of Steps\n")
        text_area.insert("end", f"h = ({t_end} - {t_start}) / {N}\n")
        text_area.insert("end", f"h = {h:.8f}\n\n")

        for item in steps:
            text_area.insert("end", "\n" + "=" * 65 + "\n")
            text_area.insert("end", f"STEP {item['Step']}\n")
            text_area.insert("end", "=" * 65 + "\n\n")
            text_area.insert("end", f"Current Time = {item['Current Time']:.8f}\n")
            text_area.insert("end", f"Next Time = {item['Next Time']:.8f}\n")
            text_area.insert("end", f"Step Size h = {item['Step Size']:.8f}\n")
            text_area.insert(
                "end",
                f"Previous Temperature = {item['Previous Temperature']:.10f}\n\n"
            )

            text_area.insert("end", "SUCCESSIVE DERIVATIVE VALUES\n\n")
            for n, value in enumerate(item["Derivative Values"], start=1):
                text_area.insert("end", f"T^({n}) = {value:.10f}\n")

            text_area.insert("end", "\nTAYLOR SERIES TERMS\n\n")
            for n, term in enumerate(item["Taylor Terms"], start=1):
                text_area.insert("end", f"Term {n} = {term:.12f}\n")

            text_area.insert(
                "end", f"\nTotal Increment = {item['Total Increment']:.12f}\n"
            )
            text_area.insert("end", "\nTAYLOR APPROXIMATION\n")
            text_area.insert(
                "end",
                f"T(next) = {item['Previous Temperature']:.10f} + "
                f"{item['Total Increment']:.12f}\n"
            )
            text_area.insert(
                "end", f"T(next) = {item['Taylor Temperature']:.10f}\n\n"
            )
            text_area.insert("end", "ANALYTICAL SOLUTION\n")
            text_area.insert(
                "end", f"T(next) = {item['Analytical Temperature']:.10f}\n\n"
            )
            text_area.insert("end", "ERROR ANALYSIS\n")
            text_area.insert(
                "end", f"Absolute Error = {item['Absolute Error']:.12f}\n"
            )
            text_area.insert(
                "end", f"Relative Error = {item['Relative Error (%)']:.8f}%\n"
            )

    # ======================================
    # ORIGINAL 4 GRAPHS PER MODE
    # ======================================

    def draw_graphs(self, mode):

        df = self.data[mode]["results"]
        times = df["Time"]
        taylor = df["Taylor Temperature"]
        analytical = df["Analytical Temperature"]
        absolute = df["Absolute Error"]
        relative = df["Relative Error (%)"]

        # Taylor Graph
        name = f"{mode} Taylor"
        axes = self.graphs[name]["axes"]
        axes.clear()
        axes.plot(times, taylor, marker="o", label="Taylor Series Method")
        axes.set_title(f"{mode} - Temperature Using Taylor Series Method")
        axes.set_xlabel("Time")
        axes.set_ylabel("Temperature (°C)")
        axes.legend()
        axes.grid(True)
        self.finish_graph(name)

        # Analytical Graph
        name = f"{mode} Analytical"
        axes = self.graphs[name]["axes"]
        axes.clear()
        axes.plot(times, analytical, marker="s", linestyle="--",
                  label="Analytical Solution")
        axes.set_title(f"{mode} - Temperature Using Analytical Solution")
        axes.set_xlabel("Time")
        axes.set_ylabel("Temperature (°C)")
        axes.legend()
        axes.grid(True)
        self.finish_graph(name)

        # Comparison Graph
        name = f"{mode} Comparison"
        axes = self.graphs[name]["axes"]
        axes.clear()
        axes.plot(times, taylor, marker="o", label="Taylor Series Method")
        axes.plot(times, analytical, linestyle="--", marker="s",
                  label="Analytical Solution")
        axes.set_title(f"{mode} - Numerical vs Analytical")
        axes.set_xlabel("Time")
        axes.set_ylabel("Temperature (°C)")
        axes.legend()
        axes.grid(True)
        self.finish_graph(name)

        # Error Graph
        name = f"{mode} Error"
        axes = self.graphs[name]["axes"]
        axes.clear()
        axes.plot(times, absolute, marker="o", label="Absolute Error")
        axes.plot(times, relative, marker="s", linestyle="--",
                  label="Relative Error (%)")
        axes.set_title(f"{mode} - Error Analysis")
        axes.set_xlabel("Time")
        axes.set_ylabel("Error")
        axes.legend()
        axes.grid(True)
        self.finish_graph(name)

    # ======================================
    # NEW GRAPH 1: Taylor orders 1–4 vs analytical
    # ======================================

    def draw_order_comparison_graphs(self, mode):

        name = f"{mode} Orders 1-4"
        axes = self.graphs[name]["axes"]
        axes.clear()

        T0, Ta, k, t_start, t_end, N, order = self.data[mode]["parameters"]
        times = self.data[mode]["results"]["Time"].to_numpy()
        analytical = analytical_temperature(T0, Ta, k, times)

        axes.plot(times, analytical, linestyle="--", linewidth=2,
                  label="Analytical")

        for ord_value in range(1, 5):
            _, values = solve_taylor_order(
                T0, Ta, k, t_start, t_end, N, ord_value
            )
            axes.plot(times, values, marker="o", markersize=4,
                      label=f"Taylor order {ord_value}")

        axes.set_title(f"{mode}: Taylor Orders 1–4 vs Analytical Solution")
        axes.set_xlabel("Time")
        axes.set_ylabel("Temperature (°C)")
        axes.legend(fontsize=8)
        axes.grid(True)

        self.finish_graph(name)

    # ======================================
    # NEW GRAPH 2: Absolute error vs time (log scale)
    # ======================================

    def draw_error_log_graph(self, mode):

        name = f"{mode} Error Log"
        axes = self.graphs[name]["axes"]
        axes.clear()

        df = self.data[mode]["results"]
        times = df["Time"].to_numpy()
        error_values = df["Absolute Error"].to_numpy()

        positive = np.where(error_values > 0, error_values, np.nan)

        axes.semilogy(times, positive, marker="o", label="Absolute Error")

        axes.set_title(f"{mode}: Absolute Error vs Time (Log Scale)")
        axes.set_xlabel("Time")
        axes.set_ylabel("Absolute Error (log scale)")
        axes.legend()
        axes.grid(True, which="both")

        self.finish_graph(name)

    # ======================================
    # NEW GRAPH 3: Error at t = 60 vs step size (log–log)
    # ======================================

    def draw_stepsize_convergence_graph(self, mode):

        name = f"{mode} Step Size"
        axes = self.graphs[name]["axes"]
        axes.clear()

        T0, Ta, k, t_start, _, _, order = self.data[mode]["parameters"]

        target_time = 60.0
        step_sizes = [0.25, 0.5, 1.0, 2.0, 4.0]
        errors = []

        for step in step_sizes:
            n_steps = max(1, int(round((target_time - t_start) / step)))
            res, _, _, _ = solve_taylor(
                T0, Ta, k, t_start, target_time, n_steps, order
            )
            idx = (res["Time"] - target_time).abs().idxmin()
            err = float(res.loc[idx, "Absolute Error"])
            if err <= 0:
                err = 1e-16
            errors.append(err)

        axes.loglog(step_sizes, errors, marker="o",
                    label=f"Absolute error at t = {target_time}")

        axes.set_title(
            f"{mode}: Error at t = {target_time} vs Step Size (Log–Log)"
        )
        axes.set_xlabel("Step Size h (log scale)")
        axes.set_ylabel("Absolute Error (log scale)")
        axes.legend()
        axes.grid(True, which="both")

        self.finish_graph(name)

    def finish_graph(self, name):

        graph = self.graphs[name]
        graph["figure"].tight_layout()
        graph["canvas"].draw()

    # ======================================
    # SAVE ALL OUTPUTS
    # ======================================

    def save_outputs(self):

        if "Cooling" not in self.data or "Heating" not in self.data:
            messagebox.showwarning(
                "No Results",
                "Please calculate both simulations first."
            )
            return

        try:

            for mode in ["Cooling", "Heating"]:

                lower = mode.lower()
                results = self.data[mode]["results"]

                results.to_csv(
                    os.path.join(OUTPUT_FOLDER, f"lab14_{lower}_results.csv"),
                    index=False
                )

                with open(
                    os.path.join(OUTPUT_FOLDER, f"lab14_{lower}_step_by_step.txt"),
                    "w", encoding="utf-8"
                ) as file:
                    file.write(
                        self.data[f"{mode} Calculations_text"].get("1.0", "end")
                    )

                with open(
                    os.path.join(OUTPUT_FOLDER, f"lab14_{lower}_derivatives.txt"),
                    "w", encoding="utf-8"
                ) as file:
                    file.write(f"{mode} simulation\nODE: dT/dt = -k(T - Ta)\n\n")
                    derivatives = self.data[mode]["derivatives"]
                    for i, expression in enumerate(derivatives[1:], start=1):
                        file.write(f"Derivative {i}: {sp.sstr(expression)}\n")

                graph_names = [
                    f"{mode} Taylor",
                    f"{mode} Analytical",
                    f"{mode} Comparison",
                    f"{mode} Error",
                    f"{mode} Orders 1-4",
                    f"{mode} Error Log",
                    f"{mode} Step Size"
                ]
                filenames = [
                    f"lab14_{lower}_taylor_graph.png",
                    f"lab14_{lower}_analytical_graph.png",
                    f"lab14_{lower}_comparison_graph.png",
                    f"lab14_{lower}_error_graph.png",
                    f"lab14_{lower}_orders_1to4_vs_analytical.png",
                    f"lab14_{lower}_absolute_error_logscale.png",
                    f"lab14_{lower}_error_vs_stepsize_loglog.png"
                ]

                for graph_name, filename in zip(graph_names, filenames):
                    self.graphs[graph_name]["figure"].savefig(
                        os.path.join(OUTPUT_FOLDER, filename),
                        dpi=300,
                        bbox_inches="tight"
                    )

            messagebox.showinfo(
                "Output Saved",
                "All output files saved successfully in Lab_14 folder.\n\n"
                "Includes 14 graphs per run."
            )

            self.status.config(
                text=f"All files saved in {os.path.abspath(OUTPUT_FOLDER)}"
            )

        except Exception as error:
            messagebox.showerror("Saving Error", str(error))

    # ======================================
    # CLEAR RESULTS
    # ======================================

    def clear_results(self):

        for mode in ["Cooling", "Heating"]:

            tree = self.data.get(f"{mode}_tree")
            if tree:
                for item in tree.get_children():
                    tree.delete(item)

            for key in [f"{mode} Derivatives_text",
                        f"{mode} Calculations_text"]:
                text_area = self.data.get(key)
                if text_area:
                    text_area.delete("1.0", "end")

        for graph in self.graphs.values():
            graph["axes"].clear()
            graph["axes"].grid(True)
            graph["canvas"].draw()

        for mode in ["Cooling", "Heating"]:
            self.data.pop(mode, None)

        self.step_label.config(
            text="Calculated Step Size: Not calculated yet"
        )

        self.status.config(text="Results cleared.")


# ==========================================
# 4. RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    root = tk.Tk()
    app = Lab14Application(root)
    root.mainloop()